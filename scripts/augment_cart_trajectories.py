"""Generate wide, finger-specific perturbations of the recorded CART demonstrations."""

import argparse
import json
from pathlib import Path

import numpy as np

from sample_cart_manifold import CLASSES, STEPS


FOLDS = 3
MAX_ACTIVE_RAD = 0.48
MAX_OTHER_RAD = 0.28
PHASE = np.linspace(0, 1, STEPS, dtype=np.float32)


def perturb(seed, involved, finger_mask, lower, upper, rng):
    """Vary motion shape and timing while retaining the measured terminal pose."""
    count = len(finger_mask)
    seed_fingers = seed.reshape(STEPS, 5, 4)
    u = PHASE[None, :, None]
    # This phase map is monotone for all sampled coefficients.
    timing = rng.uniform(-.82, .82, (count, 1, 5)) * finger_mask[:, None, :]
    time = u + timing * u * (1 - u)
    warped = np.empty((count, STEPS, 5, 4), np.float32)
    for finger in range(5):
        for joint in range(4):
            warped[:, :, finger, joint] = np.interp(
                time[:, :, finger], PHASE, seed_fingers[:, finger, joint])

    harmonics = np.cos(np.pi * np.arange(4)[:, None] * PHASE).astype(np.float32)
    shape = rng.normal(0., 1., (count, 4, 5, 4)).astype(np.float32)
    shape = np.einsum('nkfj,kt->ntfj', shape, harmonics, optimize=True) / 2
    # Correlate flexion across a finger. Keep abduction on a smaller scale.
    curl = rng.normal(0., .52, (count, 1, 5, 1)).astype(np.float32)
    shape += curl * np.array([.85, .12, 1., .68], np.float32)
    strength = rng.uniform(.10, .40, (count, 1, 1, 1))
    taper = (np.maximum(np.sin(np.pi * PHASE), 0.) ** 1.2).reshape(1, STEPS, 1, 1)
    shape = shape * taper * strength * np.array([.9, .52, 1., .78], np.float32)

    # On uninvolved fingers, use weaker changes that model accompanying motion.
    scale = np.where(involved, 1., .55)[None, None, :, None]
    delta = (warped - seed_fingers + shape) * scale
    limit = np.where(involved, MAX_ACTIVE_RAD, MAX_OTHER_RAD)[None, None, :, None]
    peak = np.max(np.abs(delta), axis=(1, 3), keepdims=True)
    delta *= np.minimum(1., limit / np.maximum(peak, 1e-6))
    delta *= finger_mask[:, None, :, None]
    delta[:, [0, -1]] = 0.
    return np.clip(seed + delta.reshape(count, STEPS, 20), lower, upper).astype(np.float32)


def select_fingers(count, involved, rng):
    # Always perturb at least one finger participating in the recorded gesture.
    multi = np.arange(count) % 2 == 1
    first = rng.choice(np.flatnonzero(involved), size=count)
    size = np.where(multi, rng.integers(2, 5, size=count), 1)
    draws = rng.random((count, 5)) + .28 * involved
    draws[np.arange(count), first] = 2.
    rank = np.argsort(np.argsort(-draws, axis=-1), axis=-1)
    return rank < size[:, None], multi


def build(source, output, per_class, seed):
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    reports = []
    for gesture in CLASSES:
        with np.load(source / (gesture + '.npz'), allow_pickle=False) as previous:
            fields = ('seed_qpos_rad', 'seed_finger_mask', 'seed_frame_ranges', 'seed_duration_ms',
                      'joint_names', 'lower_rad', 'upper_rad', 'recording_id')
            anchors = {name: previous[name] for name in fields}
        q0 = anchors['seed_qpos_rad']
        if len(q0) < FOLDS or per_class < 2 * len(q0):
            raise ValueError(f'{gesture} needs enough samples for both modes at every anchor')
        lower = anchors['lower_rad'].astype(np.float32)
        upper = anchors['upper_rad'].astype(np.float32)
        time_order = np.argsort(anchors['seed_frame_ranges'][:, 0])
        folds = np.empty(len(q0), np.uint8)
        for fold, rows in enumerate(np.array_split(time_order, FOLDS)):
            folds[rows] = fold

        anchor_id = np.arange(per_class, dtype=np.int16) % len(q0)
        rows_by_anchor = np.argsort(anchor_id, kind='stable')
        rows_by_anchor = np.split(rows_by_anchor, np.cumsum(np.bincount(anchor_id))[:-1])
        q = np.empty((per_class, STEPS, 20), np.float32)
        mode = np.empty(per_class, np.uint8)
        perturbed_fingers = np.empty(per_class, np.uint8)
        for index, rows in enumerate(rows_by_anchor):
            bits = int(anchors['seed_finger_mask'][index]) << 1
            bits |= int(gesture.startswith('pinch_') or gesture == 'fist')
            involved = (bits >> np.arange(5) & 1).astype(bool)
            chosen, multi = select_fingers(len(rows), involved, rng)
            q[rows] = perturb(q0[index], involved, chosen, lower, upper, rng)
            mode[rows] = multi
            perturbed_fingers[rows] = chosen @ (1 << np.arange(5))
        duration = anchors['seed_duration_ms'][anchor_id] * rng.uniform(.68, 1.42, per_class)
        np.testing.assert_array_equal(q[:, [0, -1]], q0[anchor_id][:, [0, -1]])
        peak = np.abs(q - q0[anchor_id]).max(axis=(1, 2))
        assert peak.max() <= MAX_ACTIVE_RAD + 1e-6 and np.all(peak > 0)
        path = output / (gesture + '.npz')
        with path.with_suffix('.pending').open('wb') as stream:
            np.savez_compressed(stream, **anchors, qpos_rad=q, phase=PHASE,
                                anchor_id=anchor_id, anchor_fold=folds, mode=mode,
                                perturb_finger_mask=perturbed_fingers, duration_ms=duration)
        path.with_suffix('.pending').replace(path)
        report = dict(gesture=gesture, recording_id=str(anchors['recording_id']), anchors=len(q0),
                      samples=per_class, single=int((mode == 0).sum()), multi=int((mode == 1).sum()),
                      source_anchors_per_fold=np.bincount(folds).tolist(),
                      sample_counts_per_fold=np.bincount(folds[anchor_id]).tolist(),
                      peak_delta_rad_percentiles=np.percentile(peak, [10, 50, 90, 100]).tolist())
        reports.append(report)
        print(json.dumps(report), flush=True)
    manifest = dict(schema='cart_wide_finger_trajectories_v1', seed=seed, total_samples=per_class * len(CLASSES),
                    frames_per_sample=STEPS, folds=FOLDS, finger_mask_order=['thumb','index','middle','ring','little'],
                    active_limit_rad=MAX_ACTIVE_RAD, other_limit_rad=MAX_OTHER_RAD, categories=reports)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Directory containing the archived CART manifold demonstrations')
    parser.add_argument('output', type=Path)
    parser.add_argument('--per-class', type=int, default=8192)
    parser.add_argument('--seed', type=int, default=20261205)
    args = parser.parse_args()
    build(args.source, args.output, args.per_class, args.seed)
