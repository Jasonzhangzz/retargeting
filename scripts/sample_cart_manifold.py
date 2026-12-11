"""Sample open-to-contact Wuji2 trajectories around nearby recorded demonstrations."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

STEPS = 64
PHASE = np.linspace(0., 1., STEPS)
FINGERS = ('index', 'middle', 'ring', 'little')
CLASSES = tuple(f'{kind}_{n}' for kind in ('pinch', 'fold') for n in range(1, 5)) + ('fist',)
GAP_MS = 120.
NOISE_BUDGET_RAD = .12


def capture(folder):
    """Read either a copied repository capture or its original Devbox files."""
    if (folder/'card.npz').is_file():
        return tuple(folder/name for name in ('glove.npz', 'card.npz', 'emf.npz'))
    return (folder/'trajectory'/'glove'/'trajectory.npz',
            folder/'trajectory'/'card'/'trajectory.npz', folder/'emf.npz')


def gesture_signal(gesture, positions, glove_q, names):
    count = 4 if gesture == 'fist' else int(gesture[-1])
    if gesture.startswith('pinch_'):
        # Relative EMF separation is independent of global hand motion.
        scores = -np.linalg.norm(positions[:, 1:] - positions[:, :1], axis=-1)
        scores /= .10
    else:
        terms = ('mcp_flexion','pip_flexion','dip_flexion') if gesture == 'fist' else ('pip_flexion','dip_flexion')
        indices = [[names.index(f'right_{finger}_{part}') for part in terms] for finger in FINGERS]
        scores = glove_q[:, indices].mean(-1)
    scores = gaussian_filter1d(scores, 1.85, axis=0, mode='nearest')
    order = np.argsort(-scores, axis=1)[:, :count]
    score = np.take_along_axis(scores, order, axis=1).mean(1)
    return score, np.sort(order, axis=-1)


def select_windows(gesture, timestamps, epochs, positions, glove_q, names, robot_q, span, evidence):
    # Never turn a dropout or reconnection into a synthetic transition.
    cuts = np.r_[0, np.flatnonzero((np.diff(timestamps) <= 0) | (np.diff(timestamps) > GAP_MS)
                                   | (epochs[1:] != epochs[:-1])) + 1, len(timestamps)]
    windows = []
    for first, stop in zip(cuts, cuts[1:]):
        if stop-first < 10:
            continue
        times = timestamps[first:stop]
        score, order = gesture_signal(gesture, positions[first:stop], glove_q[first:stop], names)
        # The onset must have a meaningful approach as measured in the glove.
        stride = max(3, round(220./np.median(np.diff(times))))
        prominence = max(.075, .10 * np.ptp(score))
        peaks, _ = find_peaks(score, distance=stride, prominence=prominence)
        previous_end = -1
        for peak in peaks:
            # Include the actual observed contact when it lies on the same
            # closure plateau with the same selected fingers.
            near = (abs(times-times[peak]) <= 190.) & (score >= score[peak] - .045)
            near &= (order == order[peak]).all(-1)
            sensed = np.flatnonzero(near & (evidence[first:stop] > 0).any(-1))
            end = min(sensed, key=lambda i: (-score[i],abs(i-peak))) if len(sensed) else peak
            earliest = max(previous_end + 1, int(np.searchsorted(times, times[end] - 2400.)))
            latest = min(end - 7, int(np.searchsorted(times, times[end] - 190., side='right')) - 1)
            if latest <= earliest:
                continue
            opened = score[earliest:latest+1].min()
            travel = score[end] - opened
            if travel < .115:
                continue
            open_frames = np.flatnonzero(score[earliest:latest + 1] <= opened + .12*travel)
            start = earliest + int(open_frames[-1])
            if np.linalg.norm((robot_q[first+end] - robot_q[first+start]) / span) < .12:
                continue
            windows.append((first+start, first+end, int(sum(1 << finger for finger in order[end]))))
            previous_end = end
    return windows


def alignment(angles, timestamps, span):
    elapsed = (timestamps - timestamps[0]) / (timestamps[-1] - timestamps[0])
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(angles, axis=0) / span, axis=-1))]
    parameter = .55*elapsed + .45*arc/arc[-1]
    q = np.stack([np.interp(PHASE, parameter, values) for values in angles.T], axis=-1)
    return q, np.interp(PHASE, parameter, timestamps - timestamps[0])


def match_and_sample(seeds, patterns, lower, upper, count, rng):
    """Match by initial pose and approach, then perturb locally along the exemplar."""
    span = upper - lower
    features = np.concatenate((seeds[:, 0], .65*(seeds[:, 17] - seeds[:, 0])), axis=-1) / np.tile(span, 2)
    perturbed = rng.permutation(np.arange(count) % len(seeds))
    query = features[perturbed] + rng.normal(0, .019, (count, features.shape[-1]))
    distances = ((features[None] - query[:, None])**2).sum(-1)
    distances[patterns[perturbed, None] != patterns[None]] = np.inf
    anchor = distances.argmin(1)
    samples = np.empty((count, STEPS, 20), np.float32)
    envelope = np.sin(np.pi*PHASE)**2
    envelope[[0,-1]] = 0
    # Smooth low-frequency coefficients never perturb the opening or the
    # recorded contact endpoint. Local modes share the exemplar's finger set.
    harmonics = np.stack([np.cos(np.pi*k*PHASE) for k in range(3)], axis=-1)
    for i, exemplar in enumerate(seeds):
        selected = np.flatnonzero(anchor == i)
        if not len(selected):
            continue
        group = np.flatnonzero(patterns == patterns[i])
        distance = ((features[group] - features[i])**2).sum(1)
        neighbours = seeds[group[np.argsort(distance)[:7]]]
        population = (neighbours - neighbours.mean(0)).reshape(len(neighbours), -1)
        _, singular, modes = np.linalg.svd(population, full_matrices=False)
        use = min(4, int(np.count_nonzero(singular > .025)))
        local_noise = np.zeros((len(selected), STEPS, 20))
        if use:
            basis = (modes[:use]*singular[:use, None]/np.sqrt(max(1, len(neighbours)-1))).reshape(use, STEPS, 20)
            coeff = np.clip(rng.normal(0, .24, (len(selected), use)), -.52, .52)
            local_noise += np.einsum('nr,rtj->ntj', coeff, basis)
        # A bounded smooth residual still permits samples when only one seed
        # demonstrates a given finger combination.
        scale = np.minimum(.023, .034*np.ptp(exemplar, axis=0)+.004)
        white = rng.normal(0, 1, (len(selected), 3, 20))
        local_noise += (harmonics[None] @ white)*scale / np.sqrt(3.)
        delta = local_noise * envelope[None, :, None]
        motion_budget = np.maximum(np.linalg.norm(np.diff(delta, axis=1), axis=2).max(1), 1e-9)
        peak = np.maximum(np.max(np.abs(delta), axis=(1, 2)), 1e-9)
        shrink = np.minimum(1., np.minimum(NOISE_BUDGET_RAD/peak, .041/motion_budget))
        samples[selected] = np.clip(exemplar + delta*shrink[:, None, None], lower, upper)
    return samples, anchor, query


def run(recording_root, index_file, output, count, random_seed, inspect=False):
    from retarget.baseline.geort.adapter import RobotAdapter

    robot = RobotAdapter()
    lower, upper = robot.lower, robot.upper
    rng = np.random.default_rng(random_seed)
    index = {x['gesture']:x for x in json.loads(index_file.read_text())['recordings']}
    if set(index) != set(CLASSES):
        raise ValueError('The recording index must contain the nine distinct CART actions')
    if not inspect:
        output.mkdir(parents=True, exist_ok=True)
    summary = []
    for gesture in CLASSES:
        ref = index[gesture]
        folder = recording_root/ref['recording_id']
        if not folder.is_dir():
            folder = recording_root/gesture
        glove_path, card_path, emf_path = capture(folder)
        with (np.load(glove_path, allow_pickle=False) as glove,
              np.load(card_path, allow_pickle=False) as card,
              np.load(emf_path, allow_pickle=False) as emf):
            timestamps = card['timestamps_ms']
            if (not np.array_equal(timestamps, glove['timestamps_ms'])
                    or not np.array_equal(timestamps, emf['timestamps_ms'])
                    or not np.all(np.diff(timestamps) > 0)):
                raise ValueError(f'{gesture}: glove, CARD and raw EMF time axes differ')
            original = card['qpos_rad']
            if (original.shape != (ref['frames'],20) or not np.isfinite(original).all()
                    or card['joint_names'].tolist() != list(robot.joint_names)):
                raise ValueError(f'{gesture}: CARD joints do not match Wuji2')
            q = np.clip(original, lower, upper)
            windows = select_windows(gesture, timestamps, card['input_stream_epoch'], emf['positions_m'],
                glove['qpos_rad'], glove['joint_names'].tolist(), q, upper-lower, glove['contact_evidence'])
        if len(windows) < 2:
            raise ValueError(f'{gesture}: too few valid approaches ({len(windows)})')
        print(gesture, 'recorded frames', len(q), 'approaches', len(windows), 'finger sets',
              sorted({p for _, _, p in windows}), flush=True)
        if inspect:
            continue
        aligned = [alignment(q[a:b+1], timestamps[a:b+1], upper-lower) for a,b,_ in windows]
        seeds, timing = map(np.asarray, zip(*aligned))
        patterns = np.array([p for _,_,p in windows], dtype=np.uint8)
        samples, anchor, queries = match_and_sample(seeds, patterns, lower, upper, count, rng)
        np.testing.assert_array_equal(samples[:, [0,-1]], seeds.astype(np.float32)[anchor][:, [0,-1]])
        path = output/(gesture+'.npz')
        with path.with_suffix('.pending').open('wb') as stream:
            np.savez_compressed(stream, qpos_rad=samples, seed_qpos_rad=seeds.astype(np.float32),
                seed_index=anchor.astype(np.int32), query_normalized=queries.astype(np.float32),
                seed_duration_ms=timing[:,-1], seed_timestamps_ms=timing,
                seed_frame_ranges=np.array([[a,b] for a,b,_ in windows], np.int32),
                seed_finger_mask=patterns, joint_names=robot.joint_names, lower_rad=lower, upper_rad=upper,
                recording_id=ref['recording_id'], gesture=gesture, phase=PHASE,
                schema='cart_matched_closing_manifold_v1')
        path.with_suffix('.pending').replace(path)
        summary.append(dict(ref, samples=count, approach_seeds=len(seeds), finger_masks=np.unique(patterns).tolist()))
    if summary:
        (output/'manifest.json').write_text(json.dumps(dict(schema='cart_matched_closing_manifold_v1',
            action_classes=len(summary), total_samples=count*len(summary), frames_per_sample=STEPS,
            random_seed=random_seed, joint_noise_budget_rad=NOISE_BUDGET_RAD, categories=summary),
            ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('recording_root', type=Path)
    ap.add_argument('index_file', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--count', type=int, default=2048)
    ap.add_argument('--seed', type=int, default=23)
    ap.add_argument('--inspect', action='store_true')
    args = ap.parse_args()
    if args.count < 1:
        ap.error('--count must be positive')
    run(args.recording_root, args.index_file, args.output, args.count, args.seed, args.inspect)
