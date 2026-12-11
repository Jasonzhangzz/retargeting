"""Serve solved Moxian object grasps and reference meshes from a frozen geometry export."""
import argparse
import json
from pathlib import Path
import threading
import time

import numpy as np
import viser


OBJECTS = {'尺寸对照（伸直）': 'reference', '牛奶盒': 'carton', '杯子': 'cup', '纸杯形杯': 'tapered_cup', '马克杯': 'mug', '记号笔': 'marker', '细铅笔': 'pencil'}
PANELS = ('物体网格', 'Moxian 输入', 'wuji-retargeting', 'CARD')
VIEWS = {'carton': (1, -.75, .43), 'cup': (-.7, 1, .55), 'mug': (.85, -1, .75),
         'marker': (.8, .85, .3), 'pencil': (1, -.8, .5), 'tapered_cup': (1, .3, .5)}
OBJECT_COLOR = (207, 145, 65)
GLOVE_COLOR = (108, 171, 146)
ROBOT_COLOR = (114, 151, 190)


def basis(direction, up):
    front = np.asarray(direction) / np.linalg.norm(direction)
    right = np.cross(up, front)
    right /= np.linalg.norm(right)
    return np.stack([right, -front, np.cross(front, right)], axis=1)


def read_samples(folder):
    footprint_path = folder / 'wall-footprints.json'
    footprints = json.loads(footprint_path.read_text()) if footprint_path.is_file() else {}
    with np.load(folder / 'robot.npz') as robot:
        owners, local, faces = robot['owner'], robot['v'], robot['f']
    samples = {}
    for key, view in VIEWS.items():
        pose_path = folder / f'{key}-pose.json'
        if key == 'tapered_cup' and not pose_path.exists():
            continue
        meta = json.loads(pose_path.read_text())
        with np.load(folder / f'{key}-view.npz') as mesh:
            object_faces = mesh['obj_f']
            rotate = basis(view, (0, 0, 1))
            if key == 'tapered_cup' and meta.get('fit'):
                rotate = np.asarray(meta['fit']['wrist_to_object_rotation']).T @ rotate
            obj, glove = mesh['obj_v'] @ rotate, mesh['glove_v'] @ rotate
            variants = {'': meta['methods']}
            if meta.get('contact_refined_methods'):
                variants['_corrected'] = meta['contact_refined_methods']
            surfaces = {}
            scaled = local * meta.get('robot_mesh_scale', 1.)
            for variant, poses in variants.items():
                hands = [(glove, mesh['glove_f'], GLOVE_COLOR)]
                for method in ('wuji', 'card'):
                    pose = poses[method]
                    vertices = (np.einsum('nij,nj->ni', np.asarray(pose['link_rotations'])[owners], scaled)
                                + np.asarray(pose['link_positions_m'])[owners])
                    hands.append((vertices @ rotate, faces, ROBOT_COLOR))
                surfaces[variant] = hands
            scene = np.concatenate([obj] + [v for hands in surfaces.values() for v, _, _ in hands])
            center = (scene.max(0) + scene.min(0)) / 2
            raw_basis = basis((-1, .65, -.3), (0, 1, 0)) if key == 'mug' else basis((1.2, -2.2, 1.18), (0, 0, 1))
            raw = (mesh['raw_v'] * np.asarray(meta['object_scale'])) @ raw_basis
            raw -= (raw.max(0) + raw.min(0)) / 2
            for variant, hands in surfaces.items():
                meshes = [[(raw, object_faces, OBJECT_COLOR)]]
                for vertices, triangles, color in hands:
                    meshes.append([(obj - center, object_faces, OBJECT_COLOR), (vertices - center, triangles, color)])
                sample = dict(meta)
                central_pads = meta.get('fit', {}).get('central_pads')
                if central_pads:
                    sample['pad_samples'] = np.asarray(central_pads['sample_point_m']) @ rotate - center
                if variant and 'phalanx_contacts' in meta.get('refinement_checks', {}).get('wuji', {}):
                    sample['contact_pairs'] = []
                    for method in ('wuji', 'card'):
                        rows = meta['refinement_checks'][method]['phalanx_contacts']
                        pairs = np.asarray([[r['source_point_m'], r['robot_point_m']] for r in rows])
                        sample['contact_pairs'].append(pairs @ rotate - center)
                    if key == 'tapered_cup' and footprints:
                        colors = dict(thumb=(176, 99, 37), index=(21, 120, 120), middle=(54, 95, 156),
                                      ring=(128, 80, 153), little=(171, 62, 87))
                        sample['footprints'] = []
                        for method in ('glove', 'wuji', 'card'):
                            points, point_colors = [], []
                            for region, xyz in footprints[method].items():
                                if xyz:
                                    points.extend(xyz)
                                    point_colors.extend([colors[region.split('_')[0]]] * len(xyz))
                            sample['footprints'].append((np.asarray(points) @ rotate - center,
                                                         np.asarray(point_colors, dtype=np.uint8)))
                if 'pad_audit' in meta:
                    audit = dict(meta['pad_audit'])
                    if variant:
                        audit.update(meta['contact_refined_audit'])
                    sample['witnesses'] = []
                    for method in ('glove', 'wuji', 'card'):
                        pairs = [[digit['hand_point_m'], digit['object_point_m']] for digit in audit[method].values()]
                        sample['witnesses'].append(np.asarray(pairs) @ rotate - center)
                samples[key + variant] = sample, meshes
    cup_path = folder / 'paper-cup-thin-wall.obj'
    thin_wall = cup_path.exists()
    if not thin_wall:
        cup_path = folder / 'paper-cup-shape.obj'
    if cup_path.exists() and 'tapered_cup' not in samples:
        import trimesh
        cup = trimesh.load(cup_path, force='mesh', process=False)
        vertices = np.asarray(cup.vertices) @ basis((1.2, -2.2, 1.18), (0, 0, 1))
        vertices -= (vertices.max(0) + vertices.min(0)) / 2
        samples['tapered_cup'] = {'thin_wall': thin_wall}, [[(vertices, np.asarray(cup.faces), OBJECT_COLOR)]]
    ref_path = folder / 'length-reference.npz'
    if not ref_path.exists():
        return samples
    with np.load(ref_path) as ref:
        meshes = []
        for key, color in [('glove', GLOVE_COLOR), ('robot', ROBOT_COLOR), ('marker', OBJECT_COLOR)]:
            meshes.append([(ref[key + '_v'], ref[key + '_f'], color)])
        samples['reference'] = {}, meshes
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18089)
    args = parser.parse_args()
    samples = read_samples(args.folder)
    server = viser.ViserServer(host=args.host, port=args.port, label='Moxian 抓取对照')
    server.scene.set_up_direction('+z')
    server.scene.world_axes.visible = False
    server.gui.configure_theme(control_layout='collapsible', control_width='small', show_share_button=False,
                               brand_color=(47, 107, 89))

    @server.on_client_connect
    def connect(client):
        gui = client.gui
        gui.add_markdown('## Moxian 抓取对照')
        obj = gui.add_dropdown('物体', tuple(label for label, key in OBJECTS.items() if key in samples), initial_value='纸杯形杯' if 'tapered_cup' in samples else '细铅笔')
        layout = gui.add_dropdown('显示', ('四图对照',) + PANELS)
        variant = gui.add_dropdown('机械手姿态', ('附加接触 IK', '方法原始输出'))
        witnesses = gui.add_checkbox('标出指腹位置', initial_value=False)
        translucent = gui.add_checkbox('半透明杯壁', initial_value=False)
        overlay = gui.add_checkbox('叠加手套与逐指接触点', initial_value=False)
        reset = gui.add_button('重置视角')
        info = gui.add_markdown('')
        gui.add_markdown('金色为物体，绿色为 Moxian，蓝色为 Wuji 机械手。CARD 的接触输入取自距物体表面 4 mm 以内的手部采样点。')
        handles = []
        lock = threading.RLock()
        camera_distance = 1.0

        def reset_camera():
            with lock, client.atomic():
                client.camera.up_direction = (0., 0., 1.)
                client.camera.fov = np.deg2rad(34.)
                client.camera.position = np.array([0., -camera_distance, 0.])
                client.camera.look_at = np.zeros(3)

        def draw(_=None, *, keep_camera=False):
            nonlocal camera_distance
            with lock, client.atomic():
                key = OBJECTS[obj.value]
                variant.visible = key + '_corrected' in samples
                corrected = variant.visible and variant.value == '附加接触 IK'
                meta, meshes = samples[key + '_corrected' if corrected else key]
                witnesses.visible = 'witnesses' in meta
                translucent.visible = 'pad_samples' in meta
                overlay.visible = 'contact_pairs' in meta
                is_reference = key == 'reference'
                layout.visible = len(meshes) == 4
                if len(meshes) != 4 or layout.value == '四图对照':
                    selected = list(range(len(meshes)))
                else:
                    selected = [PANELS.index(layout.value)]
                points = np.concatenate([v for i in selected for v, _, _ in meshes[i]])
                extents = np.abs(points).max(0) * 2
                width = max(extents[0], .085) * 1.24
                height = max(extents[2], .085) * 1.30
                bounds = []
                for handle in handles:
                    handle.remove()
                handles.clear()
                for i in selected:
                    offset = np.array([((i % 2) - .5) * width, 0., (.5 - i // 2) * height]) if len(selected) == 4 else np.zeros(3)
                    if is_reference:
                        offset = np.array([.14 * (i - 1), 0., -.14])
                    for n, (v, f, color) in enumerate(meshes[i]):
                        opacity = .25 if translucent.visible and translucent.value and i > 0 and n == 0 else 1.
                        handles.append(client.scene.add_mesh_simple(f'/panel{i}/mesh{n}', v, f, position=offset,
                                                                    color=color, opacity=opacity, side='double', cast_shadow=False))
                        bounds.extend([v.min(0) + offset, v.max(0) + offset])
                    if i and witnesses.visible and witnesses.value:
                        pairs = meta['witnesses'][i - 1] + offset
                        handles.append(client.scene.add_point_cloud(f'/panel{i}/pads',
                            points=pairs[:, 0].astype(np.float32), colors=(196, 47, 87), point_size=.0025))
                        handles.append(client.scene.add_line_segments(f'/panel{i}/gaps',
                            points=pairs.astype(np.float32), colors=(196, 47, 87), line_width=2.))
                        if i == 1 and 'pad_samples' in meta:
                            around = meta['pad_samples'][:, 1:].reshape(-1, 3) + offset
                            handles.append(client.scene.add_point_cloud('/panel1/nearby',
                                points=around.astype(np.float32), colors=(255, 209, 48), point_size=.0014))
                    if i >= 2 and overlay.visible and overlay.value:
                        glove_v, glove_f, glove_color = meshes[1][1]
                        handles.append(client.scene.add_mesh_simple(f'/panel{i}/glove', glove_v, glove_f,
                            position=offset, color=glove_color, opacity=.22, side='double', cast_shadow=False))
                        pairs = (meta['contact_pairs'][i - 2] + offset).astype(np.float32)
                        for index, color in enumerate(((255, 183, 35), (194, 37, 99))):
                            handles.append(client.scene.add_point_cloud(f'/panel{i}/matched{index}',
                                points=pairs[:, index], colors=color, point_size=.0025))
                        handles.append(client.scene.add_line_segments(f'/panel{i}/correspondence',
                            points=pairs, colors=(76, 54, 41), line_width=2.))
                    if i > 0 and overlay.visible and overlay.value and 'footprints' in meta:
                        xyz, colors = meta['footprints'][i - 1]
                        handles.append(client.scene.add_point_cloud(f'/panel{i}/footprint',
                            points=(xyz + offset).astype(np.float32), colors=colors, point_size=.0015))
                    label_pos = offset + np.array([0., 0., height * .44])
                    label = PANELS[i]
                    if corrected and i >= 2:
                        label += ' + 接触 IK'
                    if is_reference:
                        label = ('Moxian · 280 mm', 'Wuji2 · 200 mm', '记号笔 · 140 mm')[i]
                        label_pos = offset + [0., 0., (.28, .20, .14)[i] + .012]
                    handles.append(client.scene.add_label(f'/panel{i}/label', label, position=label_pos,
                                                          anchor='bottom-center', font_screen_scale=.92))
                    bounds.append(label_pos)
                x, y, z = np.max(np.abs(bounds), axis=0)
                aspect = max(.15, client.camera.aspect)
                camera_distance = y + 1.18 * max(z, x/aspect) / np.tan(np.deg2rad(17))
                if is_reference:
                    info.content = ('**实物尺寸对照**\n\n三者共用同一比例。手套底边、Wuji2 腕部和笔底对齐；机械手腕部下方可见安装座。')
                elif key == 'tapered_cup' and len(meshes) == 1:
                    wall = '薄壁网格，杯身径向壁厚为杯高的 0.5%。' if meta['thin_wall'] else '原始网格。'
                    info.content = f'**纸杯形杯**\n\n{wall}敞口、无把、杯底较窄。当前 Moxian 数据中未找到配对抓取。'
                else:
                    dims = np.asarray(meta['native_aabb_dimensions_m']) * 1000
                    dimensions = ' × '.join(f'{v:.1f}' for v in sorted(dims, reverse=True))
                    cal = meta.get('scale_calibration')
                    size_note = (f"伸直参考长度：Moxian 底边至中指尖 {cal['glove_target_m']*1000:.0f} mm，"
                                 f"Wuji2 腕部至中指尖 {cal['robot_target_m']*1000:.0f} mm。") if cal else ''
                    heading = f"{obj.value} · 样本 #{meta['row']}"
                    if meta.get('generated'):
                        heading = f"{obj.value} · 合成抓取"
                        if 'pad_samples' in meta:
                            gaps = np.asarray(meta['fit']['central_pads']['sample_gap_mm'])
                            size_note += '\n\n五指末节指腹中央距杯壁（mm）' + '、'.join(
                                f'{finger} {row[0]:.2f}' for finger, row in zip('拇食中环小', gaps)) + '。'
                            size_note += f' 每指另验四个邻点，最大间隙 {gaps[:, 1:].max():.2f} mm。玫红点为指腹中央，黄点为邻点。'
                        else:
                            clearances = list(meta['triangle_audit']['minimum_finger_triangle_gap_mm'].values())
                            size_note += f"\n\n手套指腹到物体三角面的最小间隙 {min(clearances):.3f}–{max(clearances):.3f} mm。"
                            if key == 'pencil':
                                size_note += ' 铅笔沿用数据集样本 #502 的长度，两个横截面方向各缩小 10%。'
                        audit = meta['contact_refined_audit'] if corrected else meta['pad_audit']
                        for method, name in [('wuji', 'wuji-retargeting'), ('card', 'CARD')]:
                            g = [row['signed_gap_mm'] for row in audit[method].values()]
                            size_note += f"\n\n{name} 指腹有符号间隙 {min(g):.2f} 至 {max(g):.2f} mm。"
                            if 'contact_pairs' in meta:
                                checks = meta['refinement_checks'][method]
                                error = checks['source_target_error_mm']
                                size_note += f" 同名指腹到手套目标的平均偏差 {np.mean(error):.2f} mm。"
                                if 'thumb_mcp_ip_deg' in checks:
                                    mcp, ip = checks['thumb_mcp_ip_deg']
                                    size_note += f" 拇指 MCP {mcp:+.1f}°，IP {ip:+.1f}°。"
                                regions = checks['phalanx_contacts']
                                if regions and 'robot_within_2mm' in regions[0]:
                                    close = sum(row['robot_within_2mm'] for row in regions)
                                    size_note += f" 手套贴近物体的 {len(regions)} 个指段中，机械手有 {close} 个也在 2 mm 以内。"
                        if 'contact_pairs' in meta:
                            size_note += '\n\n叠加模式中，黄点是手套指节的接触目标，玫红点是机械手同名指节的对应位置。'
                            if 'footprints' in meta:
                                size_note += ' 杯壁上的五色点分别表示各指在 2 mm 以内的区域。'
                        size_note += '\n\n负值表示进入物体外轮廓。附加接触 IK 会改变方法输出的关节角与腕部位姿。'
                    info.content = f"**{heading}**\n\n{meta['category']} · 接触采样点 {meta['active_taxels']} / 460\n\n物体包围盒 {dimensions} mm\n\n{size_note}"
                if not keep_camera:
                    reset_camera()

        obj.on_update(draw)
        layout.on_update(draw)
        variant.on_update(lambda _: draw(keep_camera=True))
        witnesses.on_update(lambda _: draw(keep_camera=True))
        translucent.on_update(lambda _: draw(keep_camera=True))
        overlay.on_update(lambda _: draw(keep_camera=True))
        reset.on_click(lambda _: reset_camera())
        draw()

    while True:
        time.sleep(60)


if __name__ == '__main__':
    main()
