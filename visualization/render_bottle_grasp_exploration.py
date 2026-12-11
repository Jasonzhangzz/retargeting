"""Overlay two contact adjustments on a common Wuji2 bottle-grasp pose.

Run /usr/bin/python3 visualization/render_bottle_grasp_exploration.py from the repo root.
"""
import json
import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin
from scipy.spatial.transform import Rotation

from render_pencil_contact_overlay import EXPORT, ROOT, actor, decode, mesh_data, view_layer


HAND = '#51575C'
GHOST = '#C7C9CC'
BOTTLE = '#78887F'
CAP = '#5B695F'
ARROW = '#E83F22'
INK = '#24292C'
GAP = '#30363A'
WHITE = '#FFFFFF'
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')
TIP_LINKS = np.arange(4, 21, 4)
PROXIMAL_LINKS = (3, 6, 10, 14, 18)
SERIF = '/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf'
ANNOTATION_SCALE = 3
PROFILE = np.array([
    [-.050, .0263], [-.047, .0267], [.026, .0344], [.043, .0348], [.053, .0345],
    [.060, .0318], [.069, .0224], [.077, .0153], [.081, .0130], [.092, .0130],
    [.093, .0155], [.103, .0155], [.105, .0140],
])


def load_case():
    html = (EXPORT / 'viewer.html').read_text(encoding='utf-8')
    match = re.search(r'<script\b(?=[^>]*\bid="data")[^>]*>(.*?)</script>', html, re.S)
    package = json.loads(match[1])
    case = package['cases']['tapered_cup']
    raw = decode(case['raw'], '<f4', 3)
    transformed = decode(case['obj'], '<f4', 3)
    axes = np.asarray(case['meta']['fit']['wrist_to_object_rotation'])
    origin = (transformed - raw @ axes).mean(axis=0)
    return package['robot'], case['meta'], axes, origin


def lathe(profile, bottom=True, top=True):
    angles = np.linspace(0, 2*np.pi, 128, endpoint=False)
    n = len(angles)
    z, radius = profile.T
    vertices = np.stack((radius[:, None] * np.cos(angles),
                         radius[:, None] * np.sin(angles),
                         np.broadcast_to(z[:, None], (len(z), n))), axis=-1).reshape(-1, 3)
    faces = []
    for ring in range(len(z) - 1):
        for index in range(n):
            a, b = ring*n + index, ring*n + (index+1) % n
            faces.extend(((a, b, b+n), (a, b+n, a+n)))
    if bottom:
        faces.extend((len(vertices), (i+1) % n, i) for i in range(n))
    if top:
        last = (len(z)-1)*n
        faces.extend((len(vertices)+1, last+i, last+(i+1) % n) for i in range(n))
    vertices = np.vstack((vertices, [0, 0, z[0]], [0, 0, z[-1]]))
    return mesh_data(vertices, np.asarray(faces))


def surface_distance(points):
    z = points[..., 2]
    radius = np.interp(z, *PROFILE.T)
    return np.maximum.reduce((np.linalg.norm(points[..., :2], axis=-1) - radius,
                              PROFILE[0, 0] - z, z - PROFILE[-1, 0]))


class Hand:
    def __init__(self):
        mesh, meta, object_axes, origin = load_case()
        archive = meta['contact_refined_methods']['card']
        self.positions = (np.asarray(archive['link_positions_m']) - origin) @ object_axes.T
        self.rotations = object_axes @ np.asarray(archive['link_rotations'])
        self.vertices = decode(mesh['v'], '<f4', 3) * meta['robot_mesh_scale']
        self.faces = decode(mesh['f'], '<u4', 3)
        self.owner = decode(mesh['owner'], 'u1')
        self.q = np.asarray(archive['joint_positions_rad'])
        skeleton = ET.parse(ROOT / 'data/grasp/assets/wuji2/right.xml')
        joints = [skeleton.find(f'.//joint[@name="{name}"]') for name in archive['joint_names']]
        self.axes = np.array([np.fromstring(joint.get('axis'), sep=' ') for joint in joints])
        self.limits = np.array([np.fromstring(joint.get('range'), sep=' ') for joint in joints]).T - self.q
        audit = meta['contact_refined_audit']['card']
        pads = (np.array([audit[name]['hand_point_m'] for name in DIGITS]) - origin) @ object_axes.T
        self.pad_local = np.einsum('nij,ni->nj', self.rotations[TIP_LINKS], pads - self.positions[TIP_LINKS])
        self.palm_vertices = np.flatnonzero(self.owner == 0)

    def transforms(self, deltas, wrist):
        positions, rotations = self.positions.copy(), self.rotations.copy()
        for index in np.flatnonzero(deltas):
            link = index + 1
            chain = slice(link, 4 * (index // 4 + 1) + 1)
            tilt = Rotation.from_rotvec(deltas[index] * (rotations[link] @ self.axes[index])).as_matrix()
            positions[chain] = (positions[chain] - positions[link]) @ tilt.T + positions[link]
            rotations[chain] = tilt @ rotations[chain]
        turn = Rotation.from_rotvec(wrist[:3]).as_matrix()
        positions = (positions - self.positions[0]) @ turn.T + self.positions[0] + wrist[3:]
        return positions, turn @ rotations

    def pose(self, degrees, wrist):
        delta = np.clip(np.deg2rad(degrees), *self.limits)
        positions, rotations = self.transforms(delta, wrist)
        surface = np.einsum('nij,nj->ni', rotations[self.owner], self.vertices) + positions[self.owner]
        pads = np.einsum('nij,nj->ni', rotations[TIP_LINKS], self.pad_local) + positions[TIP_LINKS]
        return surface, pads


def comparison_poses(hand):
    closed_angles = np.zeros(20)
    closed_angles[2::4] = [-1.36, -.34, -2.41, -3.37, -4.73]
    open_angles = np.array([-3, 0, -13, -7, -5, 0, -10, -10, -5, 0, -12, -10,
                            -5, 0, -13, -11, -5, 0, -8, -11])
    wrist_roll = np.array([-.11, 0., -.07, .001, .0102, -.002])
    reference = hand.pose(.55 * closed_angles + .45 * open_angles, .5 * wrist_roll)

    # Fit the pads to the bottle with the wrist held back.
    finger_angles = closed_angles.copy()
    finger_angles[12:] = [-1.2542, 1.1765, -1.5162, .6721, -1.6996, 2.0376, -.1768, 1.4760]
    fingers_near = hand.pose(finger_angles, np.zeros(6))

    # Seat the palm and open the proximal links away from the bottle.
    palm_angles = [-8.5508, -10.3336, -14.8735, -4.34, -24.2886, -.1731, -6.3292, -6.20,
                   -3.0995, -.0002, -8.3558, -6.20, -3.10, 0., -9.3406, -6.82,
                   -3.1008, .0002, -6.7574, -6.82]
    palm_wrist = np.array([-.0441578, .0021089, -.1447936, .0038749, .0151925, .0020998])
    palm_near = hand.pose(palm_angles, palm_wrist)

    poses = (reference, fingers_near, palm_near)
    reference_palm, far_palm, near_palm = (
        surface_distance(vertices[hand.palm_vertices]).min() for vertices, _ in poses
    )
    reference_pads, near_pads, far_pads = (surface_distance(pads) for _, pads in poses)
    proximal_gaps = np.array([
        [surface_distance(vertices[hand.owner == link]).min() for link in PROXIMAL_LINKS]
        for vertices, _ in (reference, palm_near)
    ])
    if (not 0 <= near_palm < .001 < reference_palm < far_palm
            or not np.all(far_pads > reference_pads) or np.any(near_pads < 0)
            or not np.all(near_pads < np.minimum(reference_pads, .001))
            or not np.all(proximal_gaps[1] > np.maximum(proximal_gaps[0], 0))):
        raise ValueError('The illustrated poses do not show the intended contact trade-off.')
    return poses


def arrow(draw, start, end, outline=True):
    direction = end - start
    length = np.linalg.norm(direction)
    direction /= length
    normal = np.array([-direction[1], direction[0]])
    base = end - min(22., .55 * length) * direction
    shape = [start - 4 * normal, base - 4 * normal, base - 11 * normal,
             end, base + 11 * normal, base + 4 * normal, start + 4 * normal]
    points = [tuple(ANNOTATION_SCALE * point) for point in shape]
    if outline:
        draw.line(points + points[:1], fill=WHITE, width=5 * ANNOTATION_SCALE, joint='curve')
    draw.polygon(points, fill=ARROW)


def dashed_gap(draw, start, end, endpoints=True):
    length = np.linalg.norm(end - start)
    direction = (end - start) / length
    radius = 7 if endpoints else 0
    count = max(1, round((length - 2 * radius) / 17))
    step = (length - 2 * radius) / count
    for offset in radius + (np.arange(count) + .5) * step:
        half_dash = .32 * step
        pair = [tuple(ANNOTATION_SCALE * (start + (offset + edge) * direction))
                for edge in (-half_dash, half_dash)]
        if endpoints:
            draw.line(pair, fill=WHITE, width=9 * ANNOTATION_SCALE)
        draw.line(pair, fill=GAP, width=5 * ANNOTATION_SCALE)
    if endpoints:
        for (x, y), fill, rim in ((start, WHITE, GAP), (end, GAP, WHITE)):
            bounds = (x - radius, y - radius, x + radius, y + radius)
            draw.ellipse(tuple(ANNOTATION_SCALE * value for value in bounds),
                         fill=fill, outline=rim, width=3 * ANNOTATION_SCALE)


def bottle_wall(point):
    wall = point.copy()
    wall[:2] *= np.interp(point[2], *PROFILE.T) / np.linalg.norm(point[:2])
    return wall


def mark_motion(draw, start, end, wall=None):
    if wall is not None:
        dashed_gap(draw, wall, end)
        direction = (end - start) / np.linalg.norm(end - start)
        normal = np.array([-direction[1], direction[0]])
        if np.dot(wall - end, normal) > 0:
            normal *= -1
        start = start + 17 * normal
        end = end + 17 * normal
    arrow(draw, start, end)


def with_annotations(image, overlay):
    marks = overlay.resize(image.size, Image.Resampling.LANCZOS)
    return Image.alpha_composite(image.convert('RGBA'), marks).convert('RGB')


def label_panels(canvas, panel_width, panel_height, separator):
    draw = ImageDraw.Draw(canvas)
    caption = ImageFont.truetype(SERIF, 65)
    legend = ImageFont.truetype(SERIF, 55)
    for column, title in enumerate(('(a) Finger approach', '(b) Palm approach')):
        x = column * (panel_width + separator) + panel_width / 2
        draw.text((x, panel_height + 28), title, font=caption, fill=INK, anchor='mm')

    labels = ('Contact gap', 'Motion direction')
    symbol_width, label_gap, item_gap = 148, 34, 218
    widths = [symbol_width + label_gap + draw.textlength(label, font=legend) for label in labels]
    x = (canvas.width - sum(widths) - item_gap) / 2
    y = panel_height + 111
    symbols = Image.new('RGBA', (ANNOTATION_SCALE * canvas.width, ANNOTATION_SCALE * 32))
    symbol_draw = ImageDraw.Draw(symbols)
    for symbol, label, width in zip((dashed_gap, arrow), labels, widths, strict=True):
        symbol(symbol_draw, np.array([x, 16.]), np.array([x + symbol_width, 16.]), False)
        draw.text((x + symbol_width + label_gap, y), label, font=legend, fill=INK, anchor='lm')
        x += width + item_gap
    symbols = symbols.resize((canvas.width, 32), Image.Resampling.LANCZOS)
    canvas.paste(symbols, (0, y - 16), symbols)


def compose(output):
    hand = Hand()
    reference, *alternatives = comparison_poses(hand)
    cap_start = 9
    bottle = lathe(PROFILE[:cap_start+1], top=False)
    cap = lathe(PROFILE[cap_start:], bottom=False)
    eye = np.array([-1., .20, .12])
    eye /= np.linalg.norm(eye)
    right = np.cross([0., 0., 1.], eye)
    right /= np.linalg.norm(right)
    basis = np.column_stack((right, np.cross(eye, right), eye))
    bottle_size = np.array([[x, y, z] for x in (-.035, .035)
                            for y in (-.035, .035) for z in PROFILE[[0, -1], 0]])
    cloud = np.vstack((bottle_size, reference[0], *(pose[0] for pose in alternatives))) @ basis
    center = ((cloud.max(axis=0) + cloud.min(axis=0)) / 2) @ basis.T
    panel_width, panel_height = 1080, 820
    width, height = np.ptp(cloud, axis=0)[:2]
    span = 1.11 * max(height, width * panel_height / panel_width)
    separator = 22
    canvas = Image.new('RGB', (2 * panel_width + separator, panel_height + 165), WHITE)
    for column, pose in enumerate(alternatives):
        scene = [actor(mesh_data(reference[0], hand.faces), HAND),
                 actor(mesh_data(pose[0], hand.faces), GHOST, .54),
                 actor(bottle, BOTTLE, .42), actor(cap, CAP)]
        panel, project = view_layer(scene, basis, center, span, (panel_width, panel_height), background=WHITE)
        overlay = Image.new('RGBA', (ANNOTATION_SCALE * panel_width, ANNOTATION_SCALE * panel_height))
        draw = ImageDraw.Draw(overlay)
        palm = np.argmin(surface_distance(pose[0][hand.palm_vertices]))
        palm = hand.palm_vertices[palm]
        palm_wall = project(bottle_wall(pose[0][palm])) if column == 0 else None
        mark_motion(draw, project(reference[0][palm]), project(pose[0][palm]), palm_wall)
        if column == 0:
            for digit in (1, 2, 3):
                arrow(draw, project(reference[1][digit]), project(pose[1][digit]))
        else:
            # Witnesses on the index and ring proximal meshes with readable projected gaps.
            for vertex in (17936, 30834):
                point = pose[0][vertex]
                mark_motion(draw, project(reference[0][vertex]), project(point),
                            project(bottle_wall(point)))
        canvas.paste(with_annotations(panel, overlay), (column * (panel_width + separator), 0))

    label_panels(canvas, panel_width, panel_height, separator)
    info = PngImagePlugin.PngInfo()
    info.add_text('Description', 'The opaque Wuji2 hand is the same illustrative reference pose in both panels. '
                  'Left: the finger pads approach the bottle while the palm retreats. '
                  'Right: the palm approaches the bottle while the proximal finger links retreat.')
    canvas.save(output, dpi=(300, 300), pnginfo=info)


if __name__ == '__main__':
    compose(ROOT / 'figs/bottle-grasp-contact-first-v2.png')
