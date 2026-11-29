"""Render labeled banknote scenes with Blender's bundled Python."""
import argparse
import csv
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
SIZES_MM = {
    1: (115, 57), 5: (120, 59), 10: (125, 61), 20: (130, 64),
    50: (135, 66), 100: (140, 68), 500: (145, 70),
    **dict.fromkeys((1000, 5000, 10000, 20000), (150, 72)),
}
CORNERS = [f"{axis}{i}" for i in range(1, 5) for axis in "xy"]


def wallet_section(width, v, strips, fold_deg):
    # Walk along the paper in equal arc-length steps. A narrow rounded ridge
    # turns into broad, relaxed shoulders; the crease drifts across the note.
    center = 0.49 + 0.025 * (v - 0.5) + 0.004 * math.sin(math.pi * v)
    peak = math.radians(fold_deg / 2) * (0.90 + 0.10 * v)
    points = [(0, 0)]
    for i in range(strips):
        d = (i + 0.5) / strips - center
        a = -peak * math.tanh(d / 0.008) * math.exp(-abs(d) / (0.18 + 0.025 * v))
        x, z = points[-1]
        points.append((x + width / strips * math.cos(a), z + width / strips * math.sin(a)))
    # Rest both ends on the tabletop without flattening the ridge.
    end_x, end_z = points[-1]
    pitch = math.atan2(end_z, end_x)
    c, s = math.cos(pitch), math.sin(pitch)
    span = math.hypot(end_x, end_z)
    return [(x * c + z * s - span / 2, z * c - x * s + 0.0001) for x, z in points]


def round_fold(distance, radius, angle):
    """Follow a circular crease then continue along its tangent (metres)."""
    if distance <= 0:
        return distance, 0
    turn = min(distance / radius, angle)
    tail = max(0, distance - radius * angle)
    return (radius * math.sin(turn) + tail * math.cos(turn),
            radius * (1 - math.cos(turn)) + tail * math.sin(turn))


def cross_fold_point(width, height, u, v):
    # Lengthwise fold nearly shut; a small registration offset leaves the
    # lower edge exposed. Then wrap both layers around a common cross crease.
    x, z = round_fold((u - 0.52) * width, 0.00065, math.radians(179))
    radius = 0.0045 - z
    y, dz = round_fold((v - 0.54) * height, radius, math.radians(158))
    return x + 0.26 * width, y + 0.25 * height, z + dz + 0.0001


def released_section(width, v, strips, strength):
    # Two half-folds in the same direction leave three crease lines when
    # opened. Two ridges and a valley reflect the reversed inner ply.
    heights = (0, 0.061 + 0.009 * v, 0.095 - 0.016 * v, 0, 0.025 + 0.007 * v)
    shoulders = (0.002, 0.008, 0.020, 0.024)

    def profile(u):
        t = min(4, max(0, 4 * u))
        i = min(int(t), 3)
        t -= i
        return (1-t)**2 * heights[i] + 2*t*(1-t) * shoulders[i] + t*t * heights[i+1]

    step = width / strips
    elevations = []
    for i in range(strips + 1):
        u = i / strips
        # Round each crease over ~1 mm rather than shading a knife edge.
        z = width * strength * (profile(u - 0.004) + 2 * profile(u) + profile(u + 0.004)) / 4
        elevations.append(z)
    zs = np.array(elevations)
    dz = np.diff(zs)
    if np.max(abs(dz)) < step:
        xs = np.r_[0, np.cumsum(np.sqrt(step**2 - dz**2))]
    else:
        # The steepest panel cannot reach the requested height in its old
        # horizontal span. Contract the profile to keep total paper length.
        lo, hi = 0.0, step
        for _ in range(32):
            mid = (lo + hi) / 2
            if np.hypot(mid, dz).sum() > width:
                hi = mid
            else:
                lo = mid
        xs = np.arange(strips + 1) * mid
    return list(zip(xs - xs[-1] / 2, zs - zs.min() + 0.0001))


def make_note(denom, side, lift_mm, fold_deg, wallet_deg, stacked_fold, strength):
    width, height = (d / 1000 for d in SIZES_MM[denom])
    if stacked_fold == "parallel":
        strips, rows = 384, 12
    elif stacked_fold == "cross":
        strips, rows = 240, 96
    else:
        strips, rows = (160, 12) if wallet_deg else (32, 1)
    stride = rows + 1
    sections = None
    if stacked_fold == "parallel":
        sections = [released_section(width, j / rows, strips, strength) for j in range(stride)]
    elif wallet_deg:
        sections = [wallet_section(width, j / rows, strips, wallet_deg) for j in range(stride)]
    verts, faces = [], []
    for i in range(strips + 1):
        u = i / strips
        z = 0.00015 + lift_mm / 1000 * max(0, 2 * u - 1) ** 2
        x = width * (u - 0.5)
        if fold_deg and u > 0.75:
            # Rotate the last quarter about the crease without stretching the scan.
            flap = width * (u - 0.75)
            angle = math.radians(fold_deg)
            x = width * 0.25 + flap * math.cos(angle)
            z += flap * math.sin(angle)
        for j in range(stride):
            px, pz = sections[j][i] if sections else (x, z)
            verts.append(cross_fold_point(width, height, u, j / rows) if stacked_fold == "cross" else
                         (px, (j / rows - 0.5) * height, pz))
            if i < strips and j < rows:
                k = stride * i + j
                faces.append((k, k + stride, k + stride + 1, k + 1))
    mesh = bpy.data.meshes.new("Paper")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    uv = mesh.uv_layers.new(name="Scan UV")
    reverse = mesh.uv_layers.new(name="Reverse UV")
    for loop in mesh.loops:
        i, j = divmod(loop.vertex_index, stride)
        v = j / rows
        uv.uv[loop.index].vector = (i / strips, v)
        reverse.uv[loop.index].vector = (1 - i / strips, v)
    if not fold_deg:
        mesh.shade_smooth()
    obj = bpy.data.objects.new(f"{denom} tugrik", mesh)
    bpy.context.scene.collection.objects.link(obj)

    mat = bpy.data.materials.new("Printed paper")
    mesh.materials.append(mat)
    tree = mat.node_tree
    mix = tree.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    geometry = tree.nodes.new("ShaderNodeNewGeometry")
    tree.links.new(geometry.outputs["Backfacing"], mix.inputs[0])
    for slot, face, uv_map in ((6, side, uv), (7, "back" if side == "front" else "front", reverse)):
        coords = tree.nodes.new("ShaderNodeUVMap")
        coords.uv_map = uv_map.name
        scan = tree.nodes.new("ShaderNodeTexImage")
        scan.image = bpy.data.images.load(str(ROOT / "data/templates" / f"{denom}_{face}.jpg"), check_existing=True)
        scan.extension = "EXTEND"
        tree.links.new(coords.outputs["UV"], scan.inputs["Vector"])
        tree.links.new(scan.outputs["Color"], mix.inputs[slot])
    bsdf = tree.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.85
    tree.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    return obj, (rows, stride * strips + rows, stride * strips, 0)


def aim(obj):
    obj.rotation_euler = (-obj.location).to_track_quat("-Z", "Y").to_euler()


def scatter(note, occupied, rng, stack=False, edge_pair=False):
    """Separate, stack, or lightly overlap the rotated footprints."""
    bpy.context.view_layer.update()
    box = [note.matrix_world @ Vector(note.bound_box[i]) for i in (0, 4, 6, 2)]
    axes = [Vector((edge.x, edge.y)).normalized() for edge in (box[1]-box[0], box[3]-box[0])]
    footprint = [Vector((p.x, p.y)) for p in box]
    for attempt in range(1000):
        span = 0.10 + attempt * 0.0007
        offset = Vector((rng.uniform(-span, span), rng.uniform(-span, span) * 0.72)) if occupied else Vector((0, 0))
        points = [p + offset for p in footprint]
        def penetration(other, axis):
            a = [p.dot(axis) for p in points]
            b = [p.dot(axis) for p in other]
            return min(max(a) - min(b), max(b) - min(a))
        depths = [min(penetration(other, axis) for axis in axes + other_axes)
                  for other, other_axes in occupied]
        fits = (0.004 < depths[0] < 0.011) if edge_pair else (any(d >= -0.001 for d in depths) == stack)
        if not occupied or fits:
            note.location.x, note.location.y = offset
            occupied.append((points, axes))
            return
    raise RuntimeError("Could not place all notes on the table")


def place_on_stack(note, supports):
    """Drop a rigid creased sheet onto the top envelope of the earlier sheets."""
    bpy.context.view_layer.update()
    mesh = note.data
    verts = [note.matrix_world @ v.co for v in mesh.vertices]
    faces = [p.vertices[:] for p in mesh.polygons]
    dz = 0.0
    for p in verts:
        for tree in supports:
            hit = tree.ray_cast((p.x, p.y, 1), (0, 0, -1))[0]
            if hit is not None:
                dz = max(dz, hit.z - p.z + 0.00015)
    # An edge-edge contact between samples can be higher than any vertex hit.
    while True:
        tree = BVHTree.FromPolygons([(p.x, p.y, p.z + dz) for p in verts], faces)
        if not any(tree.overlap(lower) for lower in supports):
            break
        dz += 0.00025
    note.location.z += dz
    supports.append(tree)


def dress_surface(tree, kind, rng):
    nodes, link = tree.nodes, tree.links.new
    mapping = nodes.new("ShaderNodeMapping")
    link(nodes.new("ShaderNodeTexCoord").outputs["Object"], mapping.inputs["Vector"])
    mapping.inputs["Rotation"].default_value.z = rng.uniform(-1.4, 1.4)
    mapping.inputs["Location"].default_value.x = rng.random()
    coord = mapping.outputs["Vector"]

    def texture(node_type, scale):
        node = nodes.new(node_type)
        link(coord, node.inputs["Vector"])
        node.inputs["Scale"].default_value = scale
        return node

    if kind == "linen":
        threads = []
        for axis in ("X", "Y"):
            weave = texture("ShaderNodeTexWave", 240)
            weave.bands_direction = axis
            weave.inputs["Distortion"].default_value = 0.65
            threads.append(weave.outputs["Fac"])
        mix = nodes.new("ShaderNodeMath")
        mix.operation = "MULTIPLY"
        for socket, thread in zip(mix.inputs, threads):
            link(thread, socket)
        fac = mix.outputs[0]
        stops = [(0, (.18,.13,.08)), (1, (.52,.43,.31))]
    elif kind == "terrazzo":
        chips = texture("ShaderNodeTexVoronoi", 260)
        fac = chips.outputs["Distance"]
        stops = [(.18,(.055,.060,.055)), (.23,(.30,.18,.12)), (.36,(.75,.68,.57)), (.42,(.39,.40,.37))]
    else:
        scale, stretch, distortion, stops = {
            "oak": (38, (0.6,12,1), 0.9, [(.24,(.12,.05,.018)), (.47,(.34,.17,.065)), (.7,(.52,.32,.15))]),
            "slate": (220, (1,1.8,1), 0.35, [(.20,(.033,.045,.050)), (.8,(.11,.14,.15))]),
            "marble": (13, (1,2,1), 1.6, [(.40,(.65,.63,.59)), (.49,(.81,.79,.74)),
                                             (.52,(.24,.25,.24)), (.54,(.68,.67,.62)), (.7,(.80,.79,.73))]),
        }[kind]
        mapping.inputs["Scale"].default_value = stretch
        grain = texture("ShaderNodeTexNoise", scale)
        grain.inputs["Distortion"].default_value = distortion
        fac = grain.outputs[0]
    ramp = nodes.new("ShaderNodeValToRGB")
    elements = ramp.color_ramp.elements
    for i, (pos, color) in enumerate(stops):
        stop = elements[i] if i < 2 else elements.new(pos)
        stop.position, stop.color = pos, (*color, 1)
    link(fac, ramp.inputs[0])
    bsdf = nodes.get("Principled BSDF")
    link(ramp.outputs[0], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.38 if kind in ("marble", "terrazzo") else 0.83
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.00008
    bump.inputs["Strength"].default_value = 0.18
    link(fac, bump.inputs["Height"])
    link(bump.outputs[0], bsdf.inputs["Normal"])


def render_case(args, cases, idx, rng, output):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = False
    if args.device == "OPTIX":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.refresh_devices()
        if not any(d.type == "OPTIX" for d in prefs.devices):
            raise RuntimeError("No OptiX GPU found; use --device CPU on this host")
        for d in prefs.devices:
            d.use = d.type == "OPTIX"
        scene.cycles.device = "GPU"
    scene.render.resolution_x = args.width
    scene.render.resolution_y = round(args.width * 0.75)
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Standard"
    notes, occupied, supports = [], [], []
    multi = len(cases) > 1
    for denom, side in cases:
        strength = round(rng.uniform(*args.strength), 4) if args.stacked_fold == "parallel" else None
        lift = 0 if args.fold_deg or args.wallet_deg or args.stacked_fold or idx % 3 == 0 else rng.uniform(3, 14)
        note, corners = make_note(denom, side, lift, args.fold_deg, args.wallet_deg, args.stacked_fold, strength)
        angle = rng.uniform(-165, 165) if multi else rng.uniform(-17, 17)
        if multi and args.light_stack:
            angle = rng.uniform(-32, 32)
        note.rotation_euler.z = math.radians(angle)
        if multi:
            scatter(note, occupied, rng, args.stack, edge_pair=args.light_stack and len(occupied) == 1)
            if args.stack or (args.light_stack and len(notes) < 2):
                place_on_stack(note, supports)
        notes.append((note, corners, denom, side, lift, angle, strength))
    if multi:
        pts = [p for footprint, _ in occupied for p in footprint]
        center = [(min(p[i] for p in pts) + max(p[i] for p in pts)) / 2 for i in (0, 1)]
        for note, *_ in notes:
            note.location -= Vector((*center, 0))

    bpy.ops.mesh.primitive_plane_add(size=2)
    table = bpy.context.object
    mat = bpy.data.materials.new("Tabletop")
    table.data.materials.append(mat)
    tree = mat.node_tree
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = rng.uniform(100, 240)
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    base = rng.choice(((0.18, 0.09, 0.04), (0.12, 0.16, 0.18), (0.24, 0.22, 0.18)))
    for stop, gain in zip(ramp.color_ramp.elements, (0.55, 1.45)):
        stop.color = (*[c * gain for c in base], 1)
    tree.links.new(noise.outputs[0], ramp.inputs[0])
    tree.links.new(ramp.outputs[0], tree.nodes["Principled BSDF"].inputs["Base Color"])
    if getattr(args, "surface", None):
        dress_surface(tree, args.surface, rng)

    scene.world = bpy.data.worlds.new("Ambient")
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.26, 0.26, 0.26, 1)
    bpy.ops.object.light_add(type="AREA", location=(rng.uniform(-0.15, 0.15), -0.10, 0.22))
    light = bpy.context.object
    aim(light)
    light.data.energy = rng.uniform(0.48, 0.70)
    light.data.size = rng.uniform(0.07, 0.20)
    if args.wallet_deg or args.stacked_fold:
        # Rake a soft light across the ridge so the far shoulder casts its own shadow.
        scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.52
        light.location = (-0.19, 0.09, 0.13)
        aim(light)
        light.data.size = 0.065
        light.data.energy = 0.67
    if multi:
        # Cover the whole group without bleaching the note nearest the lamp.
        light.location *= 3
        light.data.energy *= 7
        light.data.size *= 3
    tilt = math.radians(rng.uniform(4, 38))
    dist = SIZES_MM[denom][0] / 1000 * rng.uniform(1.35, 1.55)
    if args.stacked_fold == "cross":
        dist *= 0.58
        tilt = math.radians(38)
    bpy.ops.object.camera_add(location=(0, -dist * math.sin(tilt), dist * math.cos(tilt)))
    cam = bpy.context.object
    cam.data.lens = 36
    cam.data.clip_start = 0.01
    aim(cam)
    scene.camera = cam
    bpy.context.view_layer.update()
    if multi:
        bounds = [note.matrix_world @ Vector(p) for note, *_ in notes for p in note.bound_box]
        for _ in range(24):
            projected = [world_to_camera_view(scene, cam, p) for p in bounds]
            if all(p.z > 0 and 0.04 < p.x < 0.96 and 0.04 < p.y < 0.96 for p in projected):
                break
            cam.location *= 1.12
            bpy.context.view_layer.update()
        else:
            raise RuntimeError("Could not frame all notes")
    filename = f"{idx:05}_scene.png" if multi else f"{idx:05}_{denom}_{side}.png"
    rows = []
    for instance, (note, corners, denom, side, lift, angle, strength) in enumerate(notes):
        xy, visible = project_corners(scene, cam, note, corners)
        rows.append([filename, denom, side, *xy, args.seed, idx, round(lift, 3), round(angle, 2),
                     args.fold_deg, args.wallet_deg, int(bool(args.stacked_fold)), *visible,
                     args.stacked_fold or "", instance, strength])
    target = output / "images" / filename
    if target.exists():
        raise FileExistsError(target)
    scene.render.filepath = str(target)
    bpy.ops.render.render(write_still=True)
    if args.save_scene and idx == 0:
        bpy.ops.file.pack_all()
        scene.render.filepath = "//images/" + filename
        bpy.ops.wm.save_as_mainfile(filepath=str(output / "prototype.blend"), copy=True,
                                    relative_remap=False)
    return rows


def project_corners(scene, cam, note, corners):
    xy, visible = [], []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for k in corners:
        point = note.matrix_world @ note.data.vertices[k].co
        p = world_to_camera_view(scene, cam, point)
        if not (0 < p.x < 1 and 0 < p.y < 1 and p.z > 0):
            raise RuntimeError("Note outside camera frame")
        xy.extend((round(p.x * scene.render.resolution_x, 2), round((1 - p.y) * scene.render.resolution_y, 2)))
        ray = point - cam.location
        blocked = scene.ray_cast(depsgraph, cam.location, ray.normalized(), distance=ray.length - 1e-5)[0]
        visible.append(int(not blocked))
    return xy, visible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Dataset directory")
    parser.add_argument("--append", action="store_true", help="Continue numbering an existing labeled batch")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--stack", action="store_true", help="Allow overlapping notes on separate layers")
    layout.add_argument("--light-stack", action="store_true", help="Only one pair overlaps at the edges")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--notes", type=int, default=1, choices=range(1, 9), help="Notes per image")
    parser.add_argument("--strength", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="Released fold height multiplier range (default: 0.05 2.5)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("CPU", "OPTIX"), default="CPU")
    parser.add_argument("--save-scene", action="store_true", help="Pack and save the first scene")
    folds = parser.add_mutually_exclusive_group()
    folds.add_argument("--double-fold", dest="stacked_fold", action="store_const", const="parallel",
                       help="Released right-to-left double fold with three residual vertical creases")
    folds.add_argument("--cross-fold", dest="stacked_fold", action="store_const", const="cross",
                       help="Fold in half, then across the perpendicular axis")
    folds.add_argument("--fold-deg", type=float, default=0, help="Fold the right quarter up (0-45 degrees)")
    folds.add_argument("--wallet-deg", type=float, default=0,
                       help="Reopened wallet crease, nominal change in slope (0-150 degrees)")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.count < 1 or args.width < 16 or args.samples < 1:
        parser.error("Use count >= 1, width >= 16 and samples >= 1")
    if args.strength is not None and args.stacked_fold != "parallel":
        parser.error("--strength applies only to --double-fold")
    args.strength = args.strength or (0.05, 2.5)
    if not 0 <= args.strength[0] <= args.strength[1] <= 2.5:
        parser.error("Use 0 <= minimum strength <= maximum strength <= 2.5")
    if args.append and args.save_scene:
        parser.error("--save-scene is for new datasets only")
    if not 0 <= args.fold_deg <= 45:
        parser.error("--fold-deg must be between 0 and 45")
    if not 0 <= args.wallet_deg <= 150:
        parser.error("--wallet-deg must be between 0 and 150")
    if not bpy.app.background or bpy.data.filepath:
        parser.error("Run in a fresh background Blender process without an input .blend")
    output = args.out.resolve()
    header = ["file", "denom", "side", *CORNERS, "seed", "index", "lift_mm", "rotation_deg",
              "fold_deg", "wallet_deg", "double_fold", "visible1", "visible2", "visible3", "visible4",
              "fold_axes", "instance", "fold_strength"]
    labels = output / "labels.csv"
    start = 0
    if args.append:
        with labels.open(newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != header or not (output / "images").is_dir():
                parser.error("Not a compatible labeled dataset")
            start = max((int(row["index"]) for row in reader), default=-1) + 1
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "images").mkdir()
    rng = random.Random(args.seed)
    cases = [(d, s) for d in SIZES_MM for s in ("front", "back")]
    with labels.open("a" if args.append else "x", newline="") as f:
        writer = csv.writer(f)
        if not args.append:
            writer.writerow(header)
        for i in range(args.count):
            group = []
            for j in range(args.notes):
                k = (i * args.notes + j) % len(cases)
                if k == 0:
                    rng.shuffle(cases)
                group.append(cases[k])
            writer.writerows(render_case(args, group, start + i, rng, output))
            f.flush()


if __name__ == "__main__":
    main()
