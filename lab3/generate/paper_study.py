"""Matched Cycles close-ups of a banknote resting on rumpled linen."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_render import ROOT, SIZES_MM, dress_surface, project_corners

# Fibre IOR is literature-based; sheet-scale gloss controls are estimates,
# not glossmeter readings. See the paper optics references in details.md.
PAPER_OPTICS = dict(profile="matte_cotton_v1", ior=1.55, specular_ior_level=0.18,
                    roughness_min=0.84, roughness_max=0.95, sheen_weight=0.0)


def linen(x, y):
    warp = x + 0.44*y + 0.003*np.sin(65*y)
    return (0.0033*np.sin(126*warp) + 0.0013*np.cos(153*y - 36*x)
            + 0.0006*np.sin(220*warp + 45*y))


def settle(floor, rest, pitch, softness):
    # Small-slope plate, free edges: minimize squared curvature departure
    # from the creased rest sheet plus gravity, constrained above the linen.
    rigidity = 0.0006 * (0.0006 ** softness)  # illustrative bending rigidity, N m
    load = 0.09 * 9.81 * pitch**4 / rigidity
    z = floor.copy()
    ahead = z.copy()
    for i in range(1800):
        d = ahead - rest
        xx = np.diff(d, n=2, axis=1)
        yy = np.diff(d, n=2, axis=0)
        xy = 2*np.diff(np.diff(d, axis=0), axis=1)
        grad = np.full_like(d, load)
        grad[:, :-2] += xx
        grad[:, 1:-1] -= 2*xx
        grad[:, 2:] += xx
        grad[:-2] += yy
        grad[1:-1] -= 2*yy
        grad[2:] += yy
        grad[:-1, :-1] += xy
        grad[1:, 1:] += xy
        grad[1:, :-1] -= xy
        grad[:-1, 1:] -= xy
        new = np.maximum(floor, ahead - grad/64)
        ahead = new + (i / (i+3)) * (new-z)
        z = new
    return z, rigidity


def grid(name, x, y, z):
    h, w = z.shape
    verts = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    ids = np.arange(h*w).reshape(h, w)
    faces = np.stack((ids[:-1,:-1], ids[:-1,1:], ids[1:,1:], ids[1:,:-1]), axis=-1)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.reshape(-1, 4).tolist())
    mesh.update()
    mesh.shade_smooth()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def paper_material(note, denom, side, w, h):
    mesh = note.data
    uv = mesh.uv_layers.new(name="Print")
    loops = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loops)
    uv.uv.foreach_set("vector", np.column_stack((loops % w/(w-1), loops//w/(h-1))).astype("f").ravel())
    mat = bpy.data.materials.new("Cotton paper / printed face")
    mesh.materials.append(mat)
    tree = mat.node_tree
    nodes, link = tree.nodes, tree.links.new
    bsdf = nodes["Principled BSDF"]
    scan = nodes.new("ShaderNodeTexImage")
    scan.image = bpy.data.images.load(str(ROOT/"data/templates"/f"{denom}_{side}.jpg"))
    scan.extension = "EXTEND"
    link(scan.outputs["Color"], bsdf.inputs["Base Color"])
    coords = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (0.7, 2.1, 1)
    link(coords.outputs["Object"], mapping.inputs["Vector"])
    fiber = nodes.new("ShaderNodeTexNoise")
    fiber.inputs["Scale"].default_value = 2600
    link(mapping.outputs["Vector"], fiber.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.000045
    bump.inputs["Strength"].default_value = 0.32
    link(fiber.outputs[0], bump.inputs["Height"])
    ink = nodes.new("ShaderNodeBump")
    ink.invert = True
    ink.inputs["Distance"].default_value = 0.000022
    ink.inputs["Strength"].default_value = 0.22
    link(scan.outputs["Color"], ink.inputs["Height"])
    link(bump.outputs[0], ink.inputs["Normal"])
    link(ink.outputs[0], bsdf.inputs["Normal"])
    rough = nodes.new("ShaderNodeMapRange")
    rough.inputs["To Min"].default_value = PAPER_OPTICS["roughness_min"]
    rough.inputs["To Max"].default_value = PAPER_OPTICS["roughness_max"]
    link(fiber.outputs[0], rough.inputs[0])
    link(rough.outputs[0], bsdf.inputs["Roughness"])
    edge = bpy.data.materials.new("Unprinted cut edge")
    edge_bsdf = edge.node_tree.nodes["Principled BSDF"]
    edge_bsdf.inputs["Base Color"].default_value = (.56,.46,.32,1)
    edge_bsdf.inputs["Roughness"].default_value = PAPER_OPTICS["roughness_max"]
    for shader in (bsdf, edge_bsdf):
        shader.inputs["IOR"].default_value = PAPER_OPTICS["ior"]
        shader.inputs["Specular IOR Level"].default_value = PAPER_OPTICS["specular_ior_level"]
        shader.inputs["Sheen Weight"].default_value = PAPER_OPTICS["sheen_weight"]
    mesh.materials.append(edge)
    shell = note.modifiers.new("Paper gauge / 0.10 mm", "SOLIDIFY")
    shell.thickness = 0.00010
    shell.material_offset_rim = 1
    shell.material_offset = 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--denom", type=int, choices=SIZES_MM, default=1000)
    parser.add_argument("--side", choices=("front", "back"), default="front")
    parser.add_argument("--benchmark", action="store_true", help="Render all faces at softness 0.30, 640x480, 50 mm f/8")
    parser.add_argument("--softness", nargs="+", type=float, default=[0.12, 0.90])
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--save-scenes", action="store_true", help="Pack and save each settled scene")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    if (not bpy.app.background or bpy.data.filepath or args.width < 64 or args.samples < 1
            or not all(0 <= s <= 1 for s in args.softness)):
        parser.error("Use a fresh background process, softness 0..1 and positive render settings")
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    if args.benchmark:
        args.width, args.softness = 640, [0.30]
    cases = ((d, s) for d in SIZES_MM for s in ("front", "back")) if args.benchmark else [(args.denom, args.side)]
    records = []
    for denom, side in cases:
        records.extend(render_note(args, dest, denom, side))
        (dest/"labels.json").write_text(json.dumps(records,indent=2)+"\n")


def render_note(args, dest, denom, side):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = False
    scene.cycles.seed = 23
    scene.render.resolution_x, scene.render.resolution_y = args.width, round(args.width*(0.75 if args.benchmark else 0.7))
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new("Skylight")
    hdr = Path(bpy.utils.system_resource("DATAFILES"))/"studiolights/world/courtyard.exr"
    env = scene.world.node_tree.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(hdr))
    bg = scene.world.node_tree.nodes["Background"]
    scene.world.node_tree.links.new(env.outputs[0], bg.inputs[0])
    bg.inputs["Strength"].default_value = 0.27
    gx, gy = np.meshgrid(np.linspace(-.20,.20,241), np.linspace(-.16,.16,193))
    cloth = grid("Linen / rumpled weave", gx, gy, linen(gx,gy))
    fabric = bpy.data.materials.new("Natural flax")
    cloth.data.materials.append(fabric)
    dress_surface(fabric.node_tree, "linen", random.Random(31))
    # Keep the weave fine and low contrast; broad folds should read before threads.
    for node in fabric.node_tree.nodes:
        if node.type == "TEX_WAVE":
            node.inputs["Scale"].default_value = 570
            node.inputs["Distortion"].default_value = 2.1
        elif node.type == "VALTORGB":
            node.color_ramp.elements[0].color = (0.30,0.23,0.16,1)
            node.color_ramp.elements[1].color = (0.47,0.38,0.28,1)
    fabric.node_tree.nodes["Principled BSDF"].inputs["Sheen Weight"].default_value = 0.34
    bpy.ops.object.light_add(type="AREA", location=(-0.12,0.09,0.15))
    light = bpy.context.object
    light.rotation_euler = (-light.location).to_track_quat("-Z","Y").to_euler()
    light.data.shape = "RECTANGLE"
    light.data.size, light.data.size_y = 0.115, 0.16
    light.data.energy = 0.78
    light.data.color = (1.0,0.94,0.84)
    width, height = (mm/1000 for mm in SIZES_MM[denom])
    bpy.ops.object.camera_add(location=(0.006,-0.10,0.27))
    cam = bpy.context.object
    target = Vector((0,0,.002))
    if args.benchmark:
        cam.data.lens = 50
        cam.data.sensor_width = 36
        distance = width*1.30*cam.data.lens/cam.data.sensor_width
        cam.location = target + (cam.location-target).normalized()*distance
        cam.data.dof.aperture_blades = 9
    else:
        cam.data.lens = (cam.location-target).length*36/(width*1.23)
    cam.rotation_euler = (target-cam.location).to_track_quat("-Z","Y").to_euler()
    cam.data.clip_start = 0.01
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = (cam.location-target).length
    cam.data.dof.aperture_fstop = 8 if args.benchmark else 13
    scene.camera = cam
    w, h = 101, round(100*height/width)+1
    x,y = np.meshgrid(np.linspace(-width/2,width/2,w),np.linspace(-height/2,height/2,h))
    u, v = 2*x/width, 2*y/height
    # Feather a shallow waviness into the cut perimeter and soften the tips.
    x += u**9 * (.00022*np.sin(16*v) - .0013*v**16)
    y += v**9 * (.00020*np.sin(25*u + v) - .0008*u**16)
    floor = linen(x,y) + 0.00019
    rest = (.0026*np.exp(-abs(x+.035*y)/.011)
            + .0013*np.exp(-abs(x-width*.26+.05*y)/.008)
            + .0024*u**6*v**4
            + .0018*np.exp(-abs(x + .66*y - .063)/.0025) * np.clip(u,0,1)**2)
    note = grid("Banknote", x,y,floor)
    paper_material(note,denom,side,w,h)
    records = []
    for i, softness in enumerate(args.softness):
        z, rigidity = settle(floor,rest,width/(w-1),softness)
        note.data.vertices.foreach_set("co", np.stack((x,y,z),axis=-1).astype("f").ravel())
        note.data.update()
        bpy.context.view_layer.update()
        xy, visible = project_corners(scene,cam,note,((h-1)*w,h*w-1,w-1,0))
        name = f"{i:02d}_{denom}_{side}_softness_{softness:.2f}.png"
        scene.render.filepath = str(dest/name)
        bpy.ops.render.render(write_still=True)
        if args.save_scenes:
            bpy.ops.file.pack_all()
            scene.render.filepath = "//" + name
            bpy.ops.wm.save_as_mainfile(filepath=str(dest/Path(name).with_suffix(".blend")),
                                        copy=True, relative_remap=False)
        records.append(dict(file=name, denom=denom, side=side, softness=softness,
                            paper_optics=PAPER_OPTICS,
                            renderer="CYCLES", samples=args.samples, seed=scene.cycles.seed,
                            focal_length_mm=cam.data.lens, sensor_width_mm=cam.data.sensor_width,
                            aperture_f=cam.data.dof.aperture_fstop, aperture_blades=cam.data.dof.aperture_blades,
                            focus_distance_m=cam.data.dof.focus_distance,
                            rigidity_Nm=rigidity, mean_bridge_gap_mm=float((z-floor).mean()*1000),
                            max_bridge_gap_mm=float((z-floor).max()*1000), corners_xy=xy, visible=visible))
    return records


if __name__ == "__main__":
    main()
