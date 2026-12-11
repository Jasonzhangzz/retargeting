"""Plot the pooled CART pose manifold and alpha-composite real Wuji2 sample poses."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
import mujoco
import numpy as np
from PIL import Image

from retarget.baseline.geort.adapter import RobotAdapter


INK = '#21382f'
COLORS = ('#0072B2', '#6B4AAA', '#A73C69', '#D55E66',
          '#007F65', '#568726', '#B98504', '#D76C28', '#536678')
LABELS = ('Pinch 1','Pinch 2','Pinch 3','Pinch 4','Fold 1','Fold 2','Fold 3','Fold 4','Fist')
ORDER = tuple(f'{kind}_{n}' for kind in ('pinch','fold') for n in range(1,5)) + ('fist',)


def projected_trajectories(samples, bounds, rng):
    lower, upper = bounds
    draws = []
    count = 0
    total = np.zeros(len(lower))
    second_moment = np.zeros((len(lower), len(lower)))
    for item in samples:
        q = item['qpos_rad']
        normalized = (q - lower) / (upper - lower)
        points = normalized.reshape(-1, len(lower))
        count += len(points)
        total += points.sum(axis=0)
        second_moment += points.T @ points
        drawn = rng.choice(len(q), min(120, len(q)), replace=False)
        draws.append(normalized[drawn])
    centre = total / count
    covariance = second_moment / count - np.outer(centre, centre)
    values, vectors = np.linalg.eigh(covariance)
    basis = vectors[:, -2:][:, ::-1]
    # Give each axis a consistent orientation across BLAS implementations.
    basis *= np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(2)])
    projected = [(draw - centre) @ basis for draw in draws]
    variance = 100 * values[-2:][::-1] / values.sum()
    return projected, variance


class PoseRenderer:
    def __init__(self, robot):
        self.robot = robot
        self.renderer = mujoco.Renderer(robot.model, height=360, width=360)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [.003, .015, -.074]
        self.camera.distance = .305
        self.camera.azimuth = 126
        self.camera.elevation = 11

    def pose(self, q, color, opacity):
        rob = self.robot
        rob.data.qpos[:] = 0
        rob.data.qpos[6:] = q
        mujoco.mj_forward(rob.model, rob.data)
        self.renderer.update_scene(rob.data, camera=self.camera)
        base = np.asarray(to_rgb(color))
        for i in range(self.renderer.scene.ngeom):
            geom = self.renderer.scene.geoms[i]
            geom.rgba[:] = np.r_[base, 1.]
        rgb = self.renderer.render().copy()
        self.renderer.enable_segmentation_rendering()
        labels = self.renderer.render().copy()
        self.renderer.disable_segmentation_rendering()
        alpha = np.where(labels[..., 0] >= 0, round(255 * opacity), 0).astype(np.uint8)
        result = Image.fromarray(np.dstack((rgb, alpha)), 'RGBA')
        return result.transpose(Image.Transpose.ROTATE_180)

    def overlay(self, samples, color):
        seed_q = samples['seed_qpos_rad']
        pattern = samples['seed_finger_mask']
        dominant = np.bincount(pattern).argmax()
        ids = np.flatnonzero(pattern == dominant)
        endpoints = seed_q[ids,-1]
        exemplar = ids[np.linalg.norm(endpoints - np.median(endpoints,axis=0),axis=1).argmin()]
        near = np.flatnonzero(samples['seed_index'] == exemplar)
        if not len(near):
            near = np.arange(len(samples['qpos_rad']))
        # Three sampled poses from the same local chart, with increasing closure.
        sample_ids = near[np.linspace(0, len(near)-1, 3).astype(int)]
        image = Image.new('RGBA', (360,360))
        for row, phase, opacity in zip(sample_ids, (25,43,59), (.24,.35,.54), strict=True):
            image = Image.alpha_composite(image, self.pose(samples['qpos_rad'][row,phase],color,opacity))
        return image

    def close(self):
        self.renderer.close()


def render(source, output):
    manifest = json.loads((source/'manifest.json').read_text())
    assert tuple(r['gesture'] for r in manifest['categories']) == ORDER
    fields = ('qpos_rad', 'joint_names', 'seed_qpos_rad', 'seed_finger_mask', 'seed_index')
    captures = []
    for name in ORDER:
        with np.load(source/(name+'.npz'), allow_pickle=False) as data:
            captures.append({field: data[field] for field in fields})
    for item in captures:
        if item['joint_names'].tolist() != captures[0]['joint_names'].tolist():
            raise ValueError('Joint order differs between manifold classes')
    robot = RobotAdapter()
    if list(robot.joint_names) != captures[0]['joint_names'].tolist():
        raise ValueError('The figure mesh and data use different native joint orders')
    plots, variance = projected_trajectories(captures,(robot.lower,robot.upper),np.random.default_rng(88))

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':INK,'axes.labelcolor':INK})
    figure = plt.figure(figsize=(11.4,3.10), facecolor='white')
    cloud = figure.add_axes([.072,.155,.505,.75], facecolor='#f7faf8')
    cloud.set_axisbelow(True)
    cloud.grid(linestyle=(0,(2,3)), color='#d3ddd8', lw=.55)
    for spine in cloud.spines.values():
        spine.set_color('#baccc3')
    for xy, color in zip(plots, COLORS, strict=True):
        cloud.add_collection(LineCollection(xy[::2], colors=[to_rgb(color)],alpha=.105,linewidths=.6))
        nodes = xy[:,::5].reshape(-1,2)
        cloud.scatter(*nodes.T, s=2.1, c=color, alpha=.13, edgecolors='none')
        subset = xy[:,[24,48,63],:].reshape(len(xy),-1)
        middle = np.linalg.norm(subset - np.median(subset,axis=0),axis=1).argmin()
        cloud.plot(*xy[middle].T, color=color, lw=.95, alpha=.8)
        cloud.scatter(*xy[middle,-1], s=15, c=color, edgecolors='white', linewidths=.4, zorder=5)
    bounds = np.concatenate([xy.reshape(-1,2) for xy in plots])
    ranges = np.percentile(bounds,[.1,99.9],axis=0)
    padding = .07 * np.ptp(ranges,axis=0)
    cloud.set_xlim(ranges[0,0]-padding[0],ranges[1,0]+padding[0])
    cloud.set_ylim(ranges[0,1]-padding[1],ranges[1,1]+padding[1])
    cloud.tick_params(labelcolor='#556960', color='#859a90', length=2, labelsize=8)
    cloud.set_xlabel(f'PC 1 ({variance[0]:.0f}%)',labelpad=2)
    cloud.set_ylabel(f'PC 2 ({variance[1]:.0f}%)',labelpad=2)
    figure.text(.073,.936,'Shared joint-pose embedding',weight='bold',fontsize=11)
    figure.text(.605,.936,'Sampled Wuji2 poses',weight='bold',fontsize=11)
    renderer = PoseRenderer(robot)
    try:
        overlays = [renderer.overlay(data,color) for data,color in zip(captures,COLORS,strict=True)]
    finally:
        renderer.close()
    # All poses share one crop and one camera, so the visual spread is comparable.
    boxes = [image.getbbox() for image in overlays]
    crop = (min(box[0] for box in boxes),min(box[1] for box in boxes),
            max(box[2] for box in boxes),max(box[3] for box in boxes))
    for i,(image,label,color) in enumerate(zip(overlays,LABELS,COLORS,strict=True)):
        row,col = divmod(i,3)
        x=.593 + col*.126
        y=.646 - row*.277
        pose = figure.add_axes([x,y,.116,.228])
        pose.imshow(image.crop(crop))
        pose.axis('off')
        figure.text(x+.058,y-.008,label,ha='center',va='top',color=color,fontsize=8.6,weight='bold')
    output.parent.mkdir(parents=True,exist_ok=True)
    figure.savefig(output,dpi=300,facecolor='white',metadata={'Title':'Demo-conditioned Wuji2 motion manifold',
        'Description':f"One PCA fit across all {manifest['total_samples']:,} sampled trajectories. "
                      "Up to 120 sampled trajectories per class contribute drawn poses or traces. "
                      "Each hand image overlays three translucent poses sampled around one demonstration."})
    plt.close(figure)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    render(args.samples,args.output)
