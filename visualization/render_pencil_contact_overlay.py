"""Render the archived pencil grasp with CARD and a perturbed Wuji pose.

Run from the repository root with Python, NumPy, SciPy, Pillow and VTK:
    /usr/bin/python3 visualization/render_pencil_contact_overlay.py
"""
import argparse
from base64 import b64decode
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin
from scipy.spatial.transform import Rotation
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy


ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / 'output/moxian_object_grasps'
CONTACT_MM = 1.5
PERTURBATION_DEG = {'r_thumb_mcp': -3.0, 'r_index_finger_pip': -4.0}
DIGITS = ('Thumb', 'Index', 'Middle')
GREEN = '#0b9e5a'
ORANGE = '#e46619'
INK = '#172633'
PANEL = '#f3f5f6'
SOLID = '#8ea9c3'
GHOST = '#ad978e'
PENCIL = '#d8a95d'


def decode(blob, dtype, columns=None):
    array = np.frombuffer(b64decode(blob), dtype=dtype)
    return array if columns is None else array.reshape(-1, columns)


def load_export(folder):
    html = (folder / 'viewer.html').read_text(encoding='utf-8')
    data_tag = re.search(r'<script\b(?=[^>]*\bid="data")[^>]*>(.*?)</script>', html, re.S)
    if data_tag is None:
        raise ValueError('The grasp viewer has no embedded geometry export.')
    export = json.loads(data_tag[1])
    pencil = export['cases']['pencil']
    with ZipFile(folder / 'meshes-and-poses.zip') as package:
        meta = json.loads(package.read('poses.json'))['samples']['pencil']
    if meta != pencil['meta']:
        raise ValueError('Pose metadata and viewer geometry are from different exports.')
    with Image.open(folder / 'single-poses/pencil-wuji-retargeting.png') as original:
        overview_basis = np.asarray(json.loads(original.info['Pose provenance'])['camera_basis'])
    return (
        meta, overview_basis,
        decode(pencil['obj'], '<f4', 3), decode(pencil['f'], '<u4', 3),
        decode(export['robot']['v'], '<f4', 3), decode(export['robot']['f'], '<u4', 3),
        decode(export['robot']['owner'], 'u1'),
    )


def fitted_pose(meta, method, local, owner, perturbation):
    saved = meta['contact_refined_methods'][method]
    positions = np.array(saved['link_positions_m'])
    rotations = np.array(saved['link_rotations'])
    joint_positions = np.array(saved['joint_positions_rad'])
    hand = ET.parse(ROOT / 'data/grasp/assets/wuji2/right.xml')
    for joint_name, degrees in perturbation.items():
        index = saved['joint_names'].index(joint_name)
        joint = hand.find(f'.//worldbody//joint[@name="{joint_name}"]')
        axis = np.fromstring(joint.attrib['axis'], sep=' ')
        low, high = np.fromstring(joint.attrib['range'], sep=' ')
        delta = np.deg2rad(degrees)
        joint_positions[index] += delta
        if not low <= joint_positions[index] <= high:
            raise ValueError(f'Perturbation would exceed the range of {joint_name}.')
        pivot = index + 1
        terminal = 4 * (index // 4 + 1) + 1
        descendants = slice(pivot, terminal)
        rotation = Rotation.from_rotvec(delta * (rotations[pivot] @ axis)).as_matrix()
        positions[descendants] = (positions[descendants] - positions[pivot]) @ rotation.T + positions[pivot]
        rotations[descendants] = rotation @ rotations[descendants]
    vertices = np.einsum('nij,nj->ni', rotations[owner], local) + positions[owner]
    pads = np.array(meta['refinement_checks'][method]['local_pad_centers_m'])
    pad_links = np.arange(4, 4 * len(pads) + 1, 4)
    pad_points = np.einsum('nij,nj->ni', rotations[pad_links], pads) + positions[pad_links]
    return vertices, pad_points, joint_positions


def mesh_data(vertices, triangles):
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(vertices, dtype=np.float32), deep=True))
    cells = vtk.vtkCellArray()
    offsets = np.arange(0, triangles.size + 1, 3, dtype=np.int64)
    indices = np.ascontiguousarray(triangles.ravel(), dtype=np.int64)
    cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True), numpy_to_vtkIdTypeArray(indices, deep=True))
    mesh = vtk.vtkPolyData()
    mesh.SetPoints(points)
    mesh.SetPolys(cells)
    return mesh


def pad_witnesses(pad_points, object_mesh):
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(object_mesh)
    locator.BuildLocator()
    rows = []
    for digit, point in zip(DIGITS, pad_points, strict=True):
        nearest = [0.0, 0.0, 0.0]
        polygon, sub_id, squared = vtk.reference(0), vtk.reference(0), vtk.reference(0.0)
        locator.FindClosestPoint(point, nearest, polygon, sub_id, squared)
        cell = object_mesh.GetCell(int(polygon))
        a, b, c = (np.asarray(cell.GetPoints().GetPoint(i)) for i in range(3))
        normal = np.cross(b - a, c - a)
        if np.dot(point - nearest, normal) <= 0:
            raise ValueError(f'{digit} pad is inside the pencil mesh.')
        rows.append(dict(digit=digit, pad_m=point.tolist(), pencil_m=nearest, gap_mm=float(squared) ** .5 * 1000))
    return rows


def rgb(hex_color):
    return tuple(int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))


def actor(mesh, color, opacity=1.0):
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(mesh)
    normals.SetFeatureAngle(62)
    normals.ConsistencyOn()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(normals.GetOutputPort())
    result = vtk.vtkActor()
    result.SetMapper(mapper)
    material = result.GetProperty()
    material.SetColor(*rgb(color))
    material.SetOpacity(opacity)
    material.SetAmbient(.31)
    material.SetDiffuse(.69)
    material.SetSpecular(.22)
    material.SetSpecularPower(30)
    return result


def view_layer(actors, basis, center, span, size, background=PANEL):
    width, height = size
    scene = vtk.vtkRenderer()
    scene.SetBackground(*rgb(background))
    scene.SetUseDepthPeeling(True)
    scene.SetMaximumNumberOfPeels(48)
    scene.SetOcclusionRatio(0.0)
    window = vtk.vtkRenderWindow()
    window.OffScreenRenderingOn()
    window.SetAlphaBitPlanes(1)
    window.SetMultiSamples(0)
    window.SetSize(2 * width, 2 * height)
    window.AddRenderer(scene)
    for model in actors:
        scene.AddActor(model)

    camera = scene.GetActiveCamera()
    right, up, view = basis.T
    camera.SetPosition(*(center + .70 * view))
    camera.SetFocalPoint(*center)
    camera.SetViewUp(*up)
    camera.ParallelProjectionOn()
    camera.SetParallelScale(span / 2)
    camera.SetClippingRange(.40, 1.05)
    scene.AutomaticLightCreationOff()
    for offset, intensity in ((-.55 * right + .75 * up + view, .95), (.90 * right - .27 * up + .45 * view, .38)):
        key = vtk.vtkLight()
        key.SetLightTypeToSceneLight()
        key.SetPosition(*(center + offset))
        key.SetFocalPoint(*center)
        key.SetIntensity(intensity)
        scene.AddLight(key)
    window.Render()
    if any(model.GetProperty().GetOpacity() < 1 for model in actors) and not scene.GetLastRenderingUsedDepthPeeling():
        raise RuntimeError('The OpenGL renderer could not depth-sort the translucent fingers.')

    capture = vtk.vtkWindowToImageFilter()
    capture.SetInput(window)
    capture.ReadFrontBufferOff()
    capture.Update()
    pixels = vtk_to_numpy(capture.GetOutput().GetPointData().GetScalars())
    tile = Image.fromarray(pixels.reshape(2 * height, 2 * width, 3)[::-1]).resize(size, Image.Resampling.LANCZOS)
    window.Finalize()

    def project(point):
        x, y = (np.asarray(point) - center) @ basis[:, :2]
        return np.array([width / 2 + x * height / span, height / 2 - y * height / span])

    return tile, project


def paint_witnesses(tile, project, witnesses):
    draw = ImageDraw.Draw(tile)
    for row in witnesses:
        pad = project(row['pad_m'])
        pencil = project(row['pencil_m'])
        separated = row['gap_mm'] > CONTACT_MM
        color = ORANGE if separated else GREEN
        if separated:
            vector = pad - pencil
            length = np.linalg.norm(vector)
            for start in np.arange(0, length, 8):
                a, b = pencil + vector * (np.array([start, min(start + 4, length)]) / length)[:, None]
                draw.line([tuple(a), tuple(b)], fill='white', width=5)
                draw.line([tuple(a), tuple(b)], fill=color, width=3)
            dot(draw, pencil, 5, 'white', ORANGE)
        dot(draw, pad if separated else pencil, 7, color, 'white')


def dot(draw, point, r, fill, outline=None):
    x, y = point
    draw.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=outline, width=2)


def detail_basis(overview_basis, yaw, pitch):
    right, up, view = overview_basis.T
    view = Rotation.from_rotvec(np.deg2rad(pitch) * right).apply(view)
    view = Rotation.from_rotvec(np.deg2rad(yaw) * up).apply(view)
    right = np.cross(up, view)
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(view, right), view))


def compose(fitted, ghost, full_ghost, pencil, overview_basis, witnesses, cloud):
    margin, gutter = 32, 24
    detail_size = (548, 452)
    overview_size = (1060, 2 * detail_size[1] + gutter)
    width = overview_size[0] + 2 * detail_size[0] + 2 * gutter + 2 * margin
    image = Image.new('RGB', (width, overview_size[1] + 2 * margin + 58), 'white')

    projected_cloud = cloud @ overview_basis
    vmin, vmax = projected_cloud.min(0), projected_cloud.max(0)
    overview_center = ((vmin + vmax) / 2) @ overview_basis.T
    span = 1.10 * max(vmax[1] - vmin[1], (vmax[0] - vmin[0]) * overview_size[1] / overview_size[0])
    tile, _ = view_layer((fitted, pencil, ghost), overview_basis, overview_center, span, overview_size)
    image.paste(tile, (margin, margin))

    detail_span = .037
    # Each finger gets a view nearly tangent to its local pencil surface.
    # Use that same view, crop and magnification for CARD and Wuji.
    for digit, (yaw, pitch) in enumerate(((0, -21), (-12, 12))):
        basis = detail_basis(overview_basis, yaw, pitch)
        center = np.mean([row[digit]['pencil_m'] for row in witnesses], axis=0)
        top = margin + digit * (detail_size[1] + gutter)
        for method, model in enumerate((fitted, full_ghost)):
            row = witnesses[method][digit]
            tile, project = view_layer((model, pencil), basis, center, detail_span, detail_size)
            paint_witnesses(tile, project, [row])
            x = margin + overview_size[0] + gutter + method * (detail_size[0] + gutter)
            image.paste(tile, (x, top))

    draw = ImageDraw.Draw(image)
    legend_font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 26)
    legend = (
        (GREEN, f'Contact ≤ {CONTACT_MM:g} mm'),
        (ORANGE, f'Phantom contact > {CONTACT_MM:g} mm'),
    )
    legend_widths = [26 + draw.textlength(label, font=legend_font) for _, label in legend]
    legend_gap = 70
    x = (width - sum(legend_widths) - legend_gap) / 2
    y = margin + overview_size[1] + 45
    for (color, label), item_width in zip(legend, legend_widths, strict=True):
        dot(draw, (x + 8, y), 8, color)
        draw.text((x + 26, y), label, font=legend_font, fill=INK, anchor='lm')
        x += item_width + legend_gap
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path, default=EXPORT)
    parser.add_argument('--output', type=Path, default=EXPORT / 'pencil-card-wuji-contact-overlay.png')
    args = parser.parse_args()
    meta, basis, obj_v, obj_f, hand_v, hand_f, owner = load_export(args.export)
    local = hand_v * meta['robot_mesh_scale']
    card_v, card_pads, card_q = fitted_pose(meta, 'card', local, owner, {})
    wuji_v, wuji_pads, wuji_q = fitted_pose(meta, 'wuji', local, owner, PERTURBATION_DEG)
    reference_v, reference_pads, _ = fitted_pose(meta, 'wuji', local, owner, {})
    np.testing.assert_array_equal(wuji_pads[2], reference_pads[2])
    perturbed_links = np.isin(owner, [3, 4, 7, 8])
    np.testing.assert_array_equal(wuji_v[~perturbed_links], reference_v[~perturbed_links])
    obj_mesh = mesh_data(obj_v, obj_f)
    card_rows, wuji_rows = (pad_witnesses(pads, obj_mesh) for pads in (card_pads, wuji_pads))
    if ([row['gap_mm'] <= CONTACT_MM for row in card_rows] != [True, True, True] or
            [row['gap_mm'] <= CONTACT_MM for row in wuji_rows] != [False, False, True]):
        raise ValueError('The perturbed grasp does not match the intended contact pattern.')

    ghost_faces = hand_f[np.all((owner[hand_f] >= 1) & (owner[hand_f] <= 8), axis=1)]
    solid = actor(mesh_data(card_v, hand_f), SOLID)
    digits = actor(mesh_data(wuji_v, ghost_faces), GHOST, .38)
    full_ghost = actor(mesh_data(wuji_v, hand_f), GHOST, .42)
    pencil = actor(obj_mesh, PENCIL)
    image = compose(solid, digits, full_ghost, pencil, basis, (card_rows, wuji_rows),
                    np.concatenate([obj_v, card_v, wuji_v]))
    provenance = PngImagePlugin.PngInfo()
    provenance.add_itxt('Pose provenance', json.dumps({
        'source': 'viewer.html embedded pencil geometry and meshes-and-poses.zip',
        'seed_row': meta['row'], 'source_description': meta['provenance'], 'contact_threshold_mm': CONTACT_MM,
        'card': {'pose': 'contact_refined_methods.card', 'joint_positions_rad': card_q.tolist(), 'witnesses': card_rows},
        'wuji': {'pose': 'contact_refined_methods.wuji', 'perturbation_deg': PERTURBATION_DEG,
                 'joint_positions_rad': wuji_q.tolist(), 'witnesses': wuji_rows},
    }))
    image.save(args.output, pnginfo=provenance, dpi=(300, 300), optimize=True)
    print(args.output)
    for label, rows in (('CARD', card_rows), ('Wuji + perturbation', wuji_rows)):
        print(label, ', '.join(f"{row['digit']} {row['gap_mm']:.2f} mm" for row in rows))


if __name__ == '__main__':
    main()
