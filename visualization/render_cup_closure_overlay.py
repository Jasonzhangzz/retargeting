"""Redraw the cup panel of the closure-directions figure from its archived poses."""

import json
import re

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path
from matplotlib.patheffects import withStroke
import numpy as np
from PIL import Image, PngImagePlugin
from scipy.spatial.transform import Rotation

from render_pencil_contact_overlay import (
    EXPORT, ROOT, actor, decode, detail_basis, fitted_pose, mesh_data, view_layer,
)


SOURCE = ROOT / 'figs/closure-directions.png'
OUTPUT = SOURCE.with_name('closure-directions-v2.png')
WHITE = '#ffffff'
GAP = '#34393d'
ARROW = '#e74126'


def render_cup(panel, size):
    html = (EXPORT / 'viewer.html').read_text(encoding='utf-8')
    tag = re.search(r'<script\b(?=[^>]*\bid="data")[^>]*>(.*?)</script>', html, re.S)
    archive = json.loads(tag[1])
    case = archive['cases'][panel['object']]
    robot = archive['robot']
    owner = decode(robot['owner'], 'u1')
    faces = decode(robot['f'], '<u4', 3)
    local = decode(robot['v'], '<f4', 3) * panel['robot_mesh_scale']
    q_open = np.asarray(panel['opened_joint_positions_rad'])
    q_closed = np.asarray(panel['closed_joint_positions_rad'])
    deltas = dict(zip(panel['joint_names'], np.rad2deg(q_open - q_closed), strict=True))
    opened, pads_open, _ = fitted_pose(case['meta'], 'card', local, owner, deltas)
    closed, pads_closed, current_q = fitted_pose(case['meta'], 'card', local, owner, {})
    np.testing.assert_allclose(current_q, q_closed, atol=1e-9, rtol=0)
    for pads, field in ((pads_open, 'opened_pad_m'), (pads_closed, 'closed_pad_m')):
        np.testing.assert_allclose(pads, [row[field] for row in panel['contacts']], atol=1e-8, rtol=0)

    with Image.open(EXPORT / panel['reference_image']) as reference:
        basis = np.asarray(json.loads(reference.info['Pose provenance'])['camera_basis'])
    yaw, pitch, roll = panel['camera_yaw_pitch_roll_deg']
    basis = detail_basis(basis, yaw, pitch)
    rotation = Rotation.from_rotvec(np.deg2rad(roll) * basis[:, 2])
    basis[:, :2] = rotation.apply(basis[:, :2].T).T

    cup = decode(case['obj'], '<f4', 3)
    cloud = np.vstack((opened, cup)) @ basis
    lower, upper = cloud.min(axis=0), cloud.max(axis=0)
    center = ((lower + upper) / 2) @ basis.T
    width, height = size
    dx, dy = (upper - lower)[:2]
    span = 1.13 * max(dy, dx * height / width)

    links = owner[faces[:, 0]]
    palm = links == 0
    pivot = links % 4 == 2
    pads = (links % 4 == 0) & ~palm
    actors = []
    for mask, color in ((palm, '#aeb3b4'), (pivot, '#777d80'), (pads, '#82878a'),
                        (~(palm | pivot | pads), '#c1c5c7')):
        actors.append(actor(mesh_data(closed, faces[mask]), color))
    # Both poses have the same palm geometry. Render it once to keep the overlap clean.
    actors.append(actor(mesh_data(opened, faces[~palm]), '#9fa5a9', .35))
    cup_actor = actor(mesh_data(cup, decode(case['f'], '<u4', 3)), '#a4b5ab')
    cup_actor.GetProperty().SetSpecular(.065)
    actors.append(cup_actor)
    return view_layer(actors, basis, center, span, size, background=WHITE)


def annotate(image, project, contacts):
    width, height = image.size
    figure = Figure(figsize=(width / 72, height / 72), dpi=72)
    canvas = FigureCanvasAgg(figure)
    figure.patch.set_alpha(0)
    axis = figure.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    axis.set_axis_off()

    for row in contacts:
        opened, closed, nearest = (project(row[key]) for key in
                                   ('opened_pad_m', 'closed_pad_m', 'closest_object_point_m'))
        axis.plot(*np.stack((opened, nearest)).T, color=GAP, linewidth=5,
                  linestyle=(0, (2.1, 1.35)),
                  path_effects=[withStroke(linewidth=9, foreground=WHITE)])
        axis.plot(*opened, 'o', markerfacecolor=GAP, markeredgecolor=WHITE,
                  markersize=13, markeredgewidth=2.5, zorder=4)
        axis.plot(*nearest, 'o', markerfacecolor=WHITE, markeredgecolor=GAP,
                  markersize=13, markeredgewidth=2.5, zorder=4)

        delta = closed - opened
        length = np.linalg.norm(delta)
        normal = np.array([-delta[1], delta[0]]) / length
        start = opened + .04 * delta + 18 * normal
        end = closed - .08 * delta + 17 * normal
        control = (start + end) / 2 + max(29, .38 * length) * normal
        curve = Path((start, control, end), (Path.MOVETO, Path.CURVE3, Path.CURVE3))
        axis.add_patch(FancyArrowPatch(path=curve, arrowstyle='-|>', color=ARROW,
                                       linewidth=6, mutation_scale=34, zorder=5,
                                       path_effects=[withStroke(linewidth=10, foreground=WHITE)]))

    canvas.draw()
    overlay = Image.fromarray(np.asarray(canvas.buffer_rgba()))
    return Image.alpha_composite(image.convert('RGBA'), overlay).convert('RGB')


def main():
    with Image.open(SOURCE) as original:
        provenance = json.loads(original.info['Pose provenance'])
        dpi = original.info['dpi']
        edited = original.convert('RGB')
    width, height = edited.size
    # Original axes bounds in figure coordinates. Preserve the captions and the pinch panel.
    left, top = round(.507 * width), round(.023 * height)
    size = round(.487 * width), round(.787 * height)
    panel = provenance['panels'][1]
    image, project = render_cup(panel, size)
    edited.paste(annotate(image, project, panel['contacts']), (left, top))

    panel['appearance'] = 'The archived open pose is translucent. The archived grasp is opaque.'
    provenance['panels'][0]['arrow'] = provenance['arrow']
    panel['arrow'] = 'Illustrative arcs in the projected direction from the open pads to the closed pads.'
    provenance['arrow'] = 'Illustrated closing direction from the open pose toward the closed pose.'
    png = PngImagePlugin.PngInfo()
    png.add_itxt('Pose provenance', json.dumps(provenance))
    edited.save(OUTPUT, dpi=dpi, pnginfo=png, optimize=True)


if __name__ == '__main__':
    main()
