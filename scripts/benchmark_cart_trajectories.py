"""Compare PCA clusters and a conditional diffusion classifier on held-out CART motion."""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

from sample_cart_manifold import CLASSES, STEPS


NUM_CLASSES = len(CLASSES)
METHODS = ('pca_kmeans', 'pca_class_kmeans', 'diffusion')
DOMAINS = ('recorded', 'single_finger_noise', 'multi_finger_noise')
TIMESTEPS = (.16, .27, .39, .52, .66, .80)


def blocked_split(source, fold, test_per_anchor, rng, manifest):
    train, labels, test, test_labels, domain, group = [], [], [], [], [], []
    for label, name in enumerate(CLASSES):
        info = manifest['categories'][label]
        if info['gesture'] != name:
            raise ValueError('Dataset manifest is out of order')
        with np.load(source / (name + '.npz'), allow_pickle=False) as file:
            samples = file['qpos_rad']
            parents = file['anchor_id']
            membership = file['anchor_fold']
            is_test = membership[parents] == fold
            mode = file['mode']
            q0 = file['seed_qpos_rad']
            train.append(samples[~is_test])
            labels.append(np.full((~is_test).sum(), label))
            for anchor in np.flatnonzero(membership == fold):
                tests = [q0[anchor:anchor+1]]
                for noise_mode in (0, 1):
                    eligible = np.flatnonzero(is_test & (parents == anchor) & (mode == noise_mode))
                    rows = rng.choice(eligible, min(len(eligible), test_per_anchor), replace=False)
                    tests.append(samples[rows])
                key = f"{info['recording_id']}:{anchor}"
                for space, rows in enumerate(tests):
                    test.append(rows)
                    test_labels.extend([label] * len(rows))
                    domain.extend([space] * len(rows))
                    group.extend([key] * len(rows))
    return (np.concatenate(train), np.concatenate(labels), np.concatenate(test),
            np.asarray(test_labels), np.asarray(domain), group)


def squared_distances(x, centers):
    return (x.square().sum(1, keepdim=True) + centers.square().sum(1) - 2*x @ centers.T).clamp_min_(0)


def kmeans(x, count, restarts):
    best = float('inf')
    best_centers = None
    for _ in range(restarts):
        first = torch.randint(len(x), (1,), device=x.device)
        centers = [x[first]]
        d = squared_distances(x, centers[0]).squeeze(1)
        for _ in range(1, count):
            sample = torch.multinomial(d + 1e-9, 1)
            centers.append(x[sample])
            distances = squared_distances(x, centers[-1]).squeeze(1)
            d = torch.minimum(d, distances)
        centers = torch.cat(centers)
        for iteration in range(65):
            assigned = squared_distances(x, centers).argmin(1)
            mass = torch.bincount(assigned, minlength=count)
            sums = torch.zeros_like(centers).index_add_(0, assigned, x)
            newer = torch.where(mass[:, None] > 0, sums / mass[:, None].clamp_min(1), centers)
            movement = (centers - newer).square().sum()
            centers = newer
            if iteration % 5 == 4 and movement.item() < 1e-6:
                break
        objective = squared_distances(x, centers).amin(1).mean().item()
        if objective < best:
            best, best_centers = objective, centers
    return best_centers


def classify_pca(train, labels, test, output):
    x = train.flatten(1)
    centre = x.mean(0)
    count = 32
    _, singular, components = torch.pca_lowrank(x, q=count + 8, center=True, niter=4)
    basis = components[:, :count].contiguous()
    z = (x - centre) @ basis
    query = (test.flatten(1) - centre) @ basis
    centers = kmeans(z, NUM_CLASSES, restarts=4)
    cluster = squared_distances(z, centers).argmin(1)
    votes = torch.bincount(NUM_CLASSES * cluster + labels, minlength=NUM_CLASSES ** 2)
    table = votes.reshape(NUM_CLASSES, NUM_CLASSES).cpu().numpy()
    rows, columns = linear_sum_assignment(table, maximize=True)
    decode = torch.empty(NUM_CLASSES, dtype=torch.long, device=train.device)
    decode[rows] = torch.as_tensor(columns, device=train.device)
    by_class = torch.stack([kmeans(z[labels == label], 4, restarts=2) for label in range(NUM_CLASSES)])
    query_distances = squared_distances(query, by_class.flatten(0, 1)).reshape(-1, NUM_CLASSES, 4)
    estimated = dict(pca_kmeans=decode[squared_distances(query, centers).argmin(1)].cpu().tolist(),
                     pca_class_kmeans=query_distances.amin(-1).argmin(1).cpu().tolist())
    variance = (singular[:count].square().sum() / (x - centre).square().sum()).item()
    torch.save(dict(centre=centre.cpu(), basis=basis.cpu(), global_centers=centers.cpu(),
                    cluster_to_class=decode.cpu(), class_centers=by_class.cpu(),
                    explained_variance_fraction=variance), output / 'pca.pt')
    return estimated, variance


class Denoiser(nn.Module):
    def __init__(self, features, width=384):
        super().__init__()
        self.register_buffer('frequencies', math.pi * (2. ** torch.arange(8)))
        self.time_encoder = nn.Sequential(nn.Linear(16, width), nn.SiLU(), nn.Linear(width, width))
        self.classes = nn.Embedding(NUM_CLASSES, width)
        self.input = nn.Linear(features, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2), nn.SiLU(),
                          nn.Linear(width * 2, width)) for _ in range(4)
        ])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, features))

    def forward(self, x, t, label):
        phase = t[:, None] * self.frequencies
        cond = self.time_encoder(torch.cat((phase.sin(), phase.cos()), dim=-1)) + self.classes(label)
        h = self.input(x.flatten(1))
        for block in self.blocks:
            h = h + .5 * block(h + cond)
        return self.output(h).reshape_as(x)


def diffusion_coefficients(t):
    angle = (t * (math.pi / 2))[:, None, None]
    return angle.cos(), angle.sin()


def spectral_coordinates(train, test, target):
    device = train.device
    count = 12
    frames = torch.arange(STEPS, device=device) + .5
    modes = torch.arange(count, device=device)
    basis = (math.pi * frames[:, None] * modes / STEPS).cos() * math.sqrt(2 / STEPS)
    basis[:, 0] /= math.sqrt(2)
    original_energy = train.square().sum()
    train = (train.transpose(1, 2) @ basis).transpose(1, 2)
    test = (test.transpose(1, 2) @ basis).transpose(1, 2)
    energy_fraction = (train.square().sum() / original_energy).item()
    mean = train.mean(0)
    scale = train.std(0).clamp_min(.20)
    torch.save(dict(basis=basis.cpu(), mean=mean.cpu(), scale=scale.cpu(),
                    retained_energy_fraction=energy_fraction), target / 'diffusion_spectral_coordinates.pt')
    return (train - mean) / scale, (test - mean) / scale, energy_fraction


def train_diffusion(train, labels, epochs, batch, output, velocity):
    gpu = train.device.type == 'cuda'
    model = Denoiser(train.shape[1] * train.shape[2]).to(train.device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=.01, fused=gpu)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=9e-5)
    history = []
    for epoch in range(epochs):
        losses = []
        for ids in torch.randperm(len(train), device=train.device).split(batch):
            x = train[ids]
            t = torch.rand(len(x), device=train.device) * .96 + .02
            noise = torch.randn_like(x)
            alpha, sigma = diffusion_coefficients(t)
            noisy = alpha * x + sigma * noise
            expected = alpha * noise - sigma * x if velocity else noise
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(train.device.type, dtype=torch.bfloat16, enabled=gpu):
                estimate = model(noisy, t, labels[ids])
            loss = (estimate.float() - expected).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), .008)
                losses.append(loss.detach())
        schedule.step()
        history.append(torch.stack(losses).mean().item())
        if epoch == 0 or (epoch + 1) % 4 == 0 or epoch + 1 == epochs:
            print(f'{output.name} diffusion epoch {epoch+1}/{epochs} loss {history[-1]:.5f}', flush=True)
    torch.save(dict(state_dict={key: value.cpu() for key, value in ema.state_dict().items()},
                    train_loss=history, epochs=epochs, classes=CLASSES, noise_schedule='VP cosine',
                    features=tuple(train.shape[1:]), prediction='velocity' if velocity else 'epsilon'),
               output / 'diffusion.pt')
    return ema, history


@torch.inference_mode()
def diffusion_classifier(model, test, draws, velocity):
    """Score all labels on identical noise, averaged across forward diffusion levels."""
    device = test.device
    gpu = device.type == 'cuda'
    candidates = torch.arange(NUM_CLASSES, device=device)
    all_scores = []
    for x in test.split(128):
        errors = torch.zeros((len(x), NUM_CLASSES), device=device)
        labels = candidates.repeat(len(x))
        for level in TIMESTEPS:
            t = torch.full((len(x),), level, device=device)
            alpha, sigma = diffusion_coefficients(t)
            for _ in range(draws):
                noise = torch.randn_like(x)
                noisy = alpha * x + sigma * noise
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=gpu):
                    predicted = model(noisy.repeat_interleave(NUM_CLASSES, dim=0),
                                      t.repeat_interleave(NUM_CLASSES), labels)
                predicted = predicted.float().reshape(len(x), NUM_CLASSES, *x.shape[1:])
                if velocity:
                    predicted = sigma[:, None] * noisy[:, None] + alpha[:, None] * predicted
                residual = predicted - noise[:, None]
                errors += residual.square().mean(dim=(2, 3))
        all_scores.append(errors / (len(TIMESTEPS) * draws))
    scores = torch.cat(all_scores).cpu().numpy()
    return scores.argmin(1).tolist(), scores


def metrics(truth, predicted):
    confusion = np.bincount(NUM_CLASSES * truth + predicted, minlength=NUM_CLASSES ** 2)
    confusion = confusion.reshape(NUM_CLASSES, NUM_CLASSES)
    tp = confusion.diagonal()
    rows = confusion.sum(1)
    columns = confusion.sum(0)
    return dict(samples=len(truth), accuracy=float(tp.sum() / len(truth)),
                balanced_accuracy=float((tp / np.maximum(rows, 1)).mean()),
                macro_f1=float((2*tp / np.maximum(rows+columns, 1)).mean()),
                confusion=confusion.tolist())


def benchmark(source, destination, device, epochs, batch, test_per_anchor, draws, seed, only_fold, space):
    manifest = json.loads((source / 'manifest.json').read_text())
    rng = np.random.default_rng(seed)
    destination.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision('high')
    truth, domains, groups, folds, errors = [], [], [], [], []
    predictions = {method: [] for method in METHODS}
    fold_reports = []
    spectral = space == 'spectral'
    for fold in range(manifest['folds']) if only_fold is None else [only_fold]:
        start = time.monotonic()
        torch.manual_seed(seed + fold)
        target = destination / f'fold_{fold}'
        target.mkdir(exist_ok=True)
        train, label, test, y, domain, group = blocked_split(source, fold, test_per_anchor, rng, manifest)
        train = torch.from_numpy(train).to(device)
        test = torch.from_numpy(test).to(device)
        label = torch.from_numpy(label).to(device)
        mean = train.mean((0, 1))
        scale = train.std((0, 1)).clamp_min(.12)
        train.sub_(mean).div_(scale)
        test.sub_(mean).div_(scale)
        torch.save(dict(joint_mean=mean.cpu(), joint_scale=scale.cpu()), target / 'normalization.pt')
        print(f'{target.name}: {len(train)} train, {len(test)} test, {len(set(group))} held-out anchors', flush=True)
        classified, variance = classify_pca(train, label, test, target)
        energy = 1.
        if spectral:
            train, test, energy = spectral_coordinates(train, test, target)
        denoiser, history = train_diffusion(train, label, epochs, batch, target, spectral)
        classified['diffusion'], score = diffusion_classifier(denoiser, test, draws, spectral)
        errors.extend(score)
        fold_reports.append(dict(fold=fold, train=len(train), test=len(y), held_out_anchors=len(set(group)),
                                 pca_variance=variance, final_diffusion_loss=history[-1],
                                 diffusion_retained_energy_fraction=energy,
                                 elapsed_seconds=round(time.monotonic() - start, 1)))
        for method, values in classified.items():
            predictions[method].extend(values)
            clean = domain == 0
            key = metrics(y[clean], np.asarray(values)[clean])
            print(f"{target.name} {method} recorded accuracy {key['accuracy']:.1%}", flush=True)
        truth.extend(y)
        domains.extend(domain)
        groups.extend(group)
        folds.extend([fold] * len(y))

    truth, domains = map(np.asarray, (truth, domains))
    np.savez_compressed(destination / 'test_predictions.npz', truth=truth, domains=domains,
                        fold=folds, anchor=groups, diffusion_label_error=errors, **predictions)
    reports = {}
    for method, values in predictions.items():
        predicted = np.asarray(values)
        reports[method] = {}
        for name, selected in [*[(name, domains == i) for i, name in enumerate(DOMAINS)],
                               ('all_perturbed', domains > 0)]:
            if selected.any():
                reports[method][name] = metrics(truth[selected], predicted[selected])
    settings = dict(epochs=epochs, batch=batch, test_perturbations_per_mode_per_anchor=test_per_anchor,
                    diffusion_eval_noise_draws_per_timestep=draws, diffusion_eval_timesteps=TIMESTEPS,
                    diffusion_space=space,
                    pca_components=32, class_centers=4, seed=seed,
                    split='3 chronological blocks per gesture recording; all variants follow the source anchor',
                    device=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU')
    summary = dict(classes=CLASSES, domains=DOMAINS, settings=settings, folds=fold_reports,
                   dataset=dict(anchors=sum(c['anchors'] for c in manifest['categories']),
                                total_samples=manifest['total_samples']),
                   metrics=reports)
    (destination / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({m: {d: round(item['accuracy'], 4) for d, item in report.items()}
                      for m, report in reports.items()}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--test-per-anchor', type=int, default=12)
    parser.add_argument('--noise-draws', type=int, default=4)
    parser.add_argument('--diffusion-space', choices=('temporal', 'spectral'), default='spectral')
    parser.add_argument('--seed', type=int, default=7205)
    parser.add_argument('--fold', type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    benchmark(args.source, args.output, torch.device(args.device), args.epochs, args.batch,
              args.test_per_anchor, args.noise_draws, args.seed, args.fold, args.diffusion_space)
