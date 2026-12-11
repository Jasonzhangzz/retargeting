"""Render the paper-cup and pencil panels from the archived Wuji2 comparison."""
import argparse
from io import BytesIO
from itertools import permutations
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import center_of_mass, label

from render_bottle_grasp_exploration import BOTTLE, HAND, WHITE
from render_pencil_contact_overlay import EXPORT, actor, decode, fitted_pose, mesh_data, view_layer


METHODS = ('wuji-retargeting', 'geort', 'card', 'cart')
CONTACT = '#25EE51'
CLEARANCE = '#FF7A21'


def marks(image):
    red, green, blue = np.asarray(image.convert('RGB'), dtype=np.int16).transpose(2, 0, 1)
    contact = (green > 140) & (green > red + 45) & (green > blue + 35)
    clearance = (red > 190) & (green > 55) & (green < 178) & (blue < 100) & (red > green + 45)
    for color, mask in ((CONTACT, contact), (CLEARANCE, clearance)):
        components, count = label(mask)
        area = np.bincount(components.ravel())
        indices = np.flatnonzero(area[1:] >= 35) + 1
        for index, (y, x) in zip(indices, center_of_mass(mask, components, indices), strict=True):
            yield np.array([x, y]), color, area[index] < 100


def match_camera(meta, reference):
    basis = np.asarray(meta['camera_basis'])
    points = np.array([row['hand_point_m'] for row in meta['per_digit']]) @ basis[:, :2]
    points[:, 1] *= -1
    targets = [point for point, _, _ in marks(reference)]
    if len(points) != len(targets):
        raise ValueError('The archived camera and all-contact panel have different landmark counts.')
    design = np.column_stack((points.ravel(), np.tile(np.eye(2), (len(points), 1))))
    best_error = np.inf
    for order in permutations(targets):
        pixels = np.ravel(order)
        fit = np.linalg.lstsq(design, pixels, rcond=None)[0]
        error = np.linalg.norm(design @ fit - pixels)
        if fit[0] > 0 and error < best_error:
            best_error = error
            scale, x, y = fit
    if best_error > 1:
        raise ValueError('The reconstructed camera does not align with the archived panel.')
    width, height = reference.size
    center = basis @ np.array([(width / 2 - x) / scale, (y - height / 2) / scale, 0])
    return basis, center, height / scale


def paint_marks(panel, original):
    draw = ImageDraw.Draw(panel)
    points = list(marks(original))
    gap_starts = [point for point, color, small in points if color == CLEARANCE and not small]
    for point, _, small in points:
        if small:
            start = min(gap_starts, key=lambda other: np.linalg.norm(other - point))
            draw.line((tuple(start), tuple(point)), fill=WHITE, width=14)
            draw.line((tuple(start), tuple(point)), fill=CLEARANCE, width=7)
    for (x, y), color, small in points:
        radius = 6 if small else 15 if color == CONTACT else 12
        draw.ellipse((x-radius-1, y-radius-1, x+radius+1, y+radius+1), fill=WHITE)
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color, outline='#242A2D', width=2)


def render_panels(export, presentation, output):
    html = (export / 'viewer.html').read_text(encoding='utf-8')
    match = re.search(r'<script\b(?=[^>]*\bid="data")[^>]*>(.*?)</script>', html, re.S)
    package = json.loads(match[1])
    mesh = package['robot']
    triangles = decode(mesh['f'], '<u4', 3)
    owner = decode(mesh['owner'], 'u1')
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(presentation) as deck:
        for name, key, start in (('cup', 'tapered_cup', 15), ('pencil', 'pencil', 19)):
            case = package['cases'][key]
            local = decode(mesh['v'], '<f4', 3) * case['meta']['robot_mesh_scale']
            obj = mesh_data(decode(case['obj'], '<f4', 3), decode(case['f'], '<u4', 3))
            originals = [Image.open(BytesIO(deck.read(f'ppt/media/image{i}.png')))
                         for i in range(start, start + len(METHODS))]
            metadata = []
            for method in METHODS:
                with Image.open(export / 'single-poses' / f'{name}-{method}.png') as archive:
                    metadata.append(json.loads(archive.info['Pose provenance']))
            basis, center, span = match_camera(metadata[-1], originals[-1])
            # Set camera depth near the wrist-frame geometry, preserving the fitted image plane.
            origin = np.asarray(case['meta']['contact_refined_methods']['card']['link_positions_m'])[0]
            center += (origin @ basis[:, 2]) * basis[:, 2]

            for method, base, original, saved in zip(METHODS, ('wuji', 'wuji', 'card', 'card'),
                                                      originals, metadata, strict=True):
                vertices, _, joints = fitted_pose(case['meta'], base, local, owner, saved['perturbation_deg'])
                np.testing.assert_allclose(joints, saved['joint_positions_rad'], atol=1e-7, rtol=0)
                actors = (actor(mesh_data(vertices, triangles), HAND), actor(obj, BOTTLE, .42))
                panel, _ = view_layer(actors, basis, center, span, original.size, background=WHITE)
                paint_marks(panel, original)
                panel.save(output / f'{name}-{method}.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('presentation', type=Path, help='Presentation containing the original comparison images.')
    parser.add_argument('output', type=Path)
    parser.add_argument('--export', type=Path, default=EXPORT)
    args = parser.parse_args()
    render_panels(args.export, args.presentation, args.output)
