"""Photorealistic Cycles PBR shaders, 3D lighting rigs, and physical shadow blockers."""
from __future__ import annotations

import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

from realistic_paper import PAPER_THICKNESS_M, linen_height

SURFACES = (
    "walnut_desk",
    "light_oak_table",
    "glossy_quartz",
    "rumpled_linen",
    "matte_desk_mat",
    "honed_concrete",
)

LIGHTING_RIGS = (
    "window_daylight",
    "ceiling_indoor",
    "warm_desk_lamp",
    "cast_shadow_blocker",
    "mixed_temp",
    "dim_evening",
)


def kelvin_to_rgb(kelvin: float) -> tuple[float, float, float]:
    """Approximate blackbody RGB tint in linear light for Cycles lights."""
    t = max(1800.0, min(12000.0, kelvin)) / 100.0
    if t <= 66.0:
        r = 1.0
        g = max(0.0, min(1.0, (99.4708025861 * math.log(t) - 161.1195681661) / 255.0))
        b = 0.0 if t <= 19.0 else max(0.0, min(1.0, (138.5177312231 * math.log(t - 10.0) - 305.0447927307) / 255.0))
    else:
        r = max(0.0, min(1.0, (329.698727446 * ((t - 60.0) ** -0.1332047592)) / 255.0))
        g = max(0.0, min(1.0, (288.1221695283 * ((t - 60.0) ** -0.0755148492)) / 255.0))
        b = 1.0
    # Convert sRGB approximation to linear RGB and normalize max channel to 1.
    lin = tuple(c ** 2.2 for c in (r, g, b))
    mx = max(lin)
    return tuple(c / mx for c in lin)


def _set_ramp(ramp, stops: list[tuple[float, tuple[float, float, float]]]):
    elems = ramp.color_ramp.elements
    while len(elems) > 2:
        elems.remove(elems[-1])
    for i, (pos, col) in enumerate(stops):
        e = elems[i] if i < 2 else elems.new(pos)
        e.position = pos
        e.color = (*col, 1.0)


def _load_image_cached(path: Path):
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = "sRGB"
    return img


def apply_banknote_material(
    obj,
    front_path: Path,
    back_path: Path,
    denom: int,
    wear: float,
    rng: np.random.Generator,
):
    """Assign physically calibrated cotton banknote shader (cotton_banknote_v2)."""
    mesh = obj.data
    mat = bpy.data.materials.new(f"Banknote_{denom}_{int(rng.integers(100000))}")
    mat.use_nodes = True
    mesh.materials.append(mat)
    tree = mat.node_tree
    nodes, link = tree.nodes, tree.links.new
    bsdf = nodes["Principled BSDF"]

    # Double-sided scan lookup via FrontUV / BackUV + Geometry Backfacing.
    geo = nodes.new("ShaderNodeNewGeometry")
    mix_side = nodes.new("ShaderNodeMix")
    mix_side.data_type = "RGBA"
    link(geo.outputs["Backfacing"], mix_side.inputs[0])

    for slot, img_path, uv_name in ((6, front_path, "FrontUV"), (7, back_path, "BackUV")):
        uv = nodes.new("ShaderNodeUVMap")
        uv.uv_map = uv_name
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = _load_image_cached(img_path)
        tex.extension = "EXTEND"
        tex.interpolation = "Cubic"
        link(uv.outputs["UV"], tex.inputs["Vector"])
        link(tex.outputs["Color"], mix_side.inputs[slot])

    # Subtle per-note circulation patina + physical crease-line handling wear.
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "crease_wear"

    # Subtle grime/warmth along real physical creases and edges (5-14% max).
    wear_scale = nodes.new("ShaderNodeMath")
    wear_scale.operation = "MULTIPLY"
    wear_scale.inputs[1].default_value = float(0.04 + 0.11 * wear)
    link(attr.outputs["Fac"], wear_scale.inputs[0])

    grime = nodes.new("ShaderNodeMix")
    grime.data_type = "RGBA"
    grime.blend_type = "MULTIPLY"
    grime.inputs[7].default_value = (0.80, 0.75, 0.66, 1.0)
    link(wear_scale.outputs[0], grime.inputs[0])
    link(mix_side.outputs[2], grime.inputs[6])

    # Subtle per-note overall paper reflectance / age variation (keeps notes distinct in piles).
    tone = nodes.new("ShaderNodeMix")
    tone.data_type = "RGBA"
    tone.blend_type = "MULTIPLY"
    tone.inputs[0].default_value = 1.0
    age_warm = float(rng.uniform(0.0, 0.055) * (0.4 + 0.6 * wear))
    bright = float(rng.uniform(0.92, 1.03) - 0.05 * wear)
    tone.inputs[7].default_value = (bright, bright * (1.0 - 0.4 * age_warm), bright * (1.0 - age_warm), 1.0)
    link(grime.outputs[2], tone.inputs[6])
    link(tone.outputs[2], bsdf.inputs["Base Color"])

    # Cotton rag paper fiber micro-texture + intaglio ink relief.
    uv_front = nodes.new("ShaderNodeUVMap")
    uv_front.uv_map = "FrontUV"
    fmap = nodes.new("ShaderNodeMapping")
    fmap.inputs["Scale"].default_value = (1.1, 2.8, 1.0)
    fmap.inputs["Location"].default_value = (float(rng.random()), float(rng.random()), 0.0)
    link(uv_front.outputs["UV"], fmap.inputs["Vector"])

    fiber = nodes.new("ShaderNodeTexNoise")
    fiber.inputs["Scale"].default_value = 420.0
    fiber.inputs["Detail"].default_value = 6.0
    fiber.inputs["Roughness"].default_value = 0.65
    link(fmap.outputs["Vector"], fiber.inputs["Vector"])

    bump_fiber = nodes.new("ShaderNodeBump")
    bump_fiber.inputs["Distance"].default_value = 0.000045
    bump_fiber.inputs["Strength"].default_value = float(0.20 + 0.14 * wear)
    link(fiber.outputs["Fac"], bump_fiber.inputs["Height"])

    bump_ink = nodes.new("ShaderNodeBump")
    bump_ink.invert = True
    bump_ink.inputs["Distance"].default_value = 0.000018
    bump_ink.inputs["Strength"].default_value = 0.16
    link(mix_side.outputs[2], bump_ink.inputs["Height"])
    link(bump_fiber.outputs["Normal"], bump_ink.inputs["Normal"])
    link(bump_ink.outputs["Normal"], bsdf.inputs["Normal"])

    # Spatially varying cotton paper roughness (matte 0.82-0.96, slightly softer/duller when worn).
    rough_map = nodes.new("ShaderNodeMapRange")
    rough_map.inputs["To Min"].default_value = float(0.82 + 0.04 * wear)
    rough_map.inputs["To Max"].default_value = float(0.93 + 0.03 * wear)
    link(fiber.outputs["Fac"], rough_map.inputs["Value"])

    # Subtle metallic security-thread reflection glint on denominations >= 50.
    if denom >= 50:
        sep = nodes.new("ShaderNodeSeparateXYZ")
        link(uv_front.outputs["UV"], sep.inputs["Vector"])
        # Vertical windowed security thread sits around u ~ 0.57-0.60 on Mongolian tugrik.
        u_sub = nodes.new("ShaderNodeMath")
        u_sub.operation = "SUBTRACT"
        u_sub.inputs[1].default_value = 0.585
        link(sep.outputs["X"], u_sub.inputs[0])
        u_abs = nodes.new("ShaderNodeMath")
        u_abs.operation = "ABSOLUTE"
        link(u_sub.outputs[0], u_abs.inputs[0])
        strip = nodes.new("ShaderNodeMapRange")
        strip.clamp = True
        strip.inputs["From Min"].default_value = 0.003
        strip.inputs["From Max"].default_value = 0.0065
        strip.inputs["To Min"].default_value = 1.0
        strip.inputs["To Max"].default_value = 0.0
        link(u_abs.outputs[0], strip.inputs["Value"])

        # Dashed windowing along V
        v_wave = nodes.new("ShaderNodeTexWave")
        v_wave.bands_direction = "Y"
        v_wave.inputs["Scale"].default_value = 4.5
        link(uv_front.outputs["UV"], v_wave.inputs["Vector"])
        v_step = nodes.new("ShaderNodeMapRange")
        v_step.clamp = True
        v_step.inputs["From Min"].default_value = 0.42
        v_step.inputs["From Max"].default_value = 0.58
        link(v_wave.outputs["Fac"], v_step.inputs["Value"])

        thread_mask = nodes.new("ShaderNodeMath")
        thread_mask.operation = "MULTIPLY"
        link(strip.outputs["Result"], thread_mask.inputs[0])
        link(v_step.outputs["Result"], thread_mask.inputs[1])

        metal_val = nodes.new("ShaderNodeMath")
        metal_val.operation = "MULTIPLY"
        metal_val.inputs[1].default_value = 0.42
        link(thread_mask.outputs[0], metal_val.inputs[0])
        link(metal_val.outputs[0], bsdf.inputs["Metallic"])

        rough_mix = nodes.new("ShaderNodeMix")
        rough_mix.data_type = "FLOAT"
        rough_mix.inputs[3].default_value = 0.24
        link(thread_mask.outputs[0], rough_mix.inputs[0])
        link(rough_map.outputs["Result"], rough_mix.inputs[2])
        link(rough_mix.outputs[0], bsdf.inputs["Roughness"])
    else:
        link(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    # Cotton optical constants (Oren-Nayar rough diffuse + faint fuzz sheen + subtle translucency).
    bsdf.inputs["IOR"].default_value = 1.55
    bsdf.inputs["Specular IOR Level"].default_value = 0.17
    bsdf.inputs["Diffuse Roughness"].default_value = 0.62
    bsdf.inputs["Sheen Weight"].default_value = float(0.03 + 0.05 * wear)
    bsdf.inputs["Sheen Roughness"].default_value = 0.78
    bsdf.inputs["Subsurface Weight"].default_value = 0.035
    bsdf.inputs["Subsurface Scale"].default_value = 0.0005
    if "Thin Wall" in bsdf.inputs:
        bsdf.inputs["Thin Wall"].default_value = True

    # Warm unprinted cotton cut edge (0.10 mm Solidify rim).
    edge_mat = bpy.data.materials.new(f"CottonEdge_{denom}")
    edge_mat.use_nodes = True
    e_bsdf = edge_mat.node_tree.nodes["Principled BSDF"]
    e_bsdf.inputs["Base Color"].default_value = (0.64, 0.58, 0.50, 1.0)
    e_bsdf.inputs["Roughness"].default_value = 0.94
    e_bsdf.inputs["Diffuse Roughness"].default_value = 0.65
    e_bsdf.inputs["IOR"].default_value = 1.55
    e_bsdf.inputs["Specular IOR Level"].default_value = 0.16
    mesh.materials.append(edge_mat)

    solid = obj.modifiers.new("PaperThickness", "SOLIDIFY")
    solid.thickness = PAPER_THICKNESS_M
    solid.offset = 0.0
    solid.material_offset_rim = 1
    # Keep back face using material slot 0 (with Backfacing UV) so underside print is visible!
    solid.material_offset = 0


def apply_prop_material(obj, tex_path: Path, kind: str, rng: np.random.Generator):
    """Assign realistic thermal paper (receipt) or glossy PVC (card) material."""
    mesh = obj.data
    mat = bpy.data.materials.new(f"Prop_{kind}_{int(rng.integers(100000))}")
    mat.use_nodes = True
    mesh.materials.append(mat)
    tree = mat.node_tree
    nodes, link = tree.nodes, tree.links.new
    bsdf = nodes["Principled BSDF"]

    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = "FrontUV"
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = _load_image_cached(tex_path)
    tex.extension = "EXTEND"
    link(uv.outputs["UV"], tex.inputs["Vector"])

    if kind == "card":
        # Glossy laminated PVC bank/transit card (0.76 mm thick, rounded corners).
        link(tex.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["IOR"].default_value = 1.52
        bsdf.inputs["Roughness"].default_value = float(rng.uniform(0.18, 0.30))
        bsdf.inputs["Coat Weight"].default_value = 0.45
        bsdf.inputs["Coat Roughness"].default_value = float(rng.uniform(0.08, 0.18))
        # Subtle micro-scratches on used plastic cards
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 140.0
        noise.inputs["Detail"].default_value = 4.0
        link(uv.outputs["UV"], noise.inputs["Vector"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.00002
        bump.inputs["Strength"].default_value = 0.06
        link(noise.outputs["Fac"], bump.inputs["Height"])
        link(bump.outputs["Normal"], bsdf.inputs["Normal"])

        edge = bpy.data.materials.new("CardEdge")
        edge.use_nodes = True
        edge.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.72, 0.72, 0.70, 1.0)
        edge.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.35
        mesh.materials.append(edge)
        solid = obj.modifiers.new("CardThickness", "SOLIDIFY")
        solid.thickness = 0.00076
        solid.offset = 0.0
        solid.material_offset_rim = 1
        solid.material_offset = 1
    else:
        # Thin coated thermal receipt paper (slightly smoother than cotton banknote).
        geo = nodes.new("ShaderNodeNewGeometry")
        mix_back = nodes.new("ShaderNodeMix")
        mix_back.data_type = "RGBA"
        mix_back.inputs[7].default_value = (0.76, 0.74, 0.69, 1.0)
        link(geo.outputs["Backfacing"], mix_back.inputs[0])
        link(tex.outputs["Color"], mix_back.inputs[6])
        link(mix_back.outputs[2], bsdf.inputs["Base Color"])

        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 320.0
        noise.inputs["Detail"].default_value = 5.0
        link(uv.outputs["UV"], noise.inputs["Vector"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.00003
        bump.inputs["Strength"].default_value = 0.14
        link(noise.outputs["Fac"], bump.inputs["Height"])
        link(bump.outputs["Normal"], bsdf.inputs["Normal"])

        bsdf.inputs["Roughness"].default_value = float(rng.uniform(0.62, 0.76))
        bsdf.inputs["Diffuse Roughness"].default_value = 0.45
        bsdf.inputs["Specular IOR Level"].default_value = 0.24
        bsdf.inputs["Subsurface Weight"].default_value = 0.04
        bsdf.inputs["Subsurface Scale"].default_value = 0.0004

        solid = obj.modifiers.new("ReceiptThickness", "SOLIDIFY")
        solid.thickness = 0.000065
        solid.offset = 0.0


def build_tabletop(surface: str, rng: np.random.Generator, surface_seed: int):
    """Build a photorealistic 3D tabletop mesh and PBR shader."""
    if surface == "rumpled_linen":
        gx, gy = np.meshgrid(np.linspace(-0.75, 0.75, 221), np.linspace(-0.65, 0.65, 191))
        gz = linen_height(gx, gy, surface_seed)
        h, w = gz.shape
        verts = np.stack((gx, gy, gz), axis=-1).reshape(-1, 3)
        ids = np.arange(h * w, dtype=np.int32).reshape(h, w)
        faces = np.stack((ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]), axis=-1).reshape(-1, 4)
        mesh = bpy.data.meshes.new("Tabletop_Linen")
        mesh.from_pydata(verts.tolist(), [], faces.tolist())
        mesh.update()
        mesh.shade_smooth()
        table = bpy.data.objects.new("Tabletop", mesh)
        bpy.context.scene.collection.objects.link(table)
    else:
        bpy.ops.mesh.primitive_plane_add(size=2.4, location=(0.0, 0.0, 0.0))
        table = bpy.context.object
        table.name = "Tabletop"

    mat = bpy.data.materials.new(f"Surface_{surface}")
    mat.use_nodes = True
    table.data.materials.append(mat)
    tree = mat.node_tree
    nodes, link = tree.nodes, tree.links.new
    bsdf = nodes["Principled BSDF"]

    tc = nodes.new("ShaderNodeTexCoord")
    mp = nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value.z = float(rng.uniform(-math.pi, math.pi))
    mp.inputs["Location"].default_value = (float(rng.uniform(-4, 4)), float(rng.uniform(-4, 4)), 0.0)
    link(tc.outputs["Object"], mp.inputs["Vector"])
    coord = mp.outputs["Vector"]

    if surface in ("walnut_desk", "light_oak_table"):
        # Authentic non-periodic wood grain: stretched multi-octave organic noise
        # (never regular sine corduroy stripes!) + fine parallel vessel pores + subtle plank joints.
        mp_grain = nodes.new("ShaderNodeMapping")
        mp_grain.inputs["Scale"].default_value = (18.0, 1.15, 1.0)
        link(coord, mp_grain.inputs["Vector"])

        grain_main = nodes.new("ShaderNodeTexNoise")
        grain_main.inputs["Scale"].default_value = float(rng.uniform(1.6, 2.5))
        grain_main.inputs["Detail"].default_value = 9.0
        grain_main.inputs["Roughness"].default_value = 0.64
        grain_main.inputs["Distortion"].default_value = float(rng.uniform(0.35, 0.75))
        link(mp_grain.outputs["Vector"], grain_main.inputs["Vector"])

        # Fine crisp wood fibers strictly parallel to the Y grain
        mp_fiber = nodes.new("ShaderNodeMapping")
        mp_fiber.inputs["Scale"].default_value = (95.0, 4.0, 1.0)
        link(coord, mp_fiber.inputs["Vector"])
        fibers = nodes.new("ShaderNodeTexNoise")
        fibers.inputs["Scale"].default_value = 2.8
        fibers.inputs["Detail"].default_value = 8.0
        fibers.inputs["Roughness"].default_value = 0.70
        link(mp_fiber.outputs["Vector"], fibers.inputs["Vector"])

        # Micro-pores for subtle dark wood grain ticks & roughness variation
        mp_pore = nodes.new("ShaderNodeMapping")
        mp_pore.inputs["Scale"].default_value = (210.0, 12.0, 1.0)
        link(coord, mp_pore.inputs["Vector"])
        pores = nodes.new("ShaderNodeTexNoise")
        pores.inputs["Scale"].default_value = 3.2
        pores.inputs["Detail"].default_value = 6.0
        pores.inputs["Roughness"].default_value = 0.72
        link(mp_pore.outputs["Vector"], pores.inputs["Vector"])

        # Subtle broad natural color variation across the tabletop
        mp_broad = nodes.new("ShaderNodeMapping")
        mp_broad.inputs["Scale"].default_value = (2.8, 0.5, 1.0)
        link(coord, mp_broad.inputs["Vector"])
        broad = nodes.new("ShaderNodeTexNoise")
        broad.inputs["Scale"].default_value = 1.6
        broad.inputs["Detail"].default_value = 3.0
        link(mp_broad.outputs["Vector"], broad.inputs["Vector"])

        grain_blend = nodes.new("ShaderNodeMix")
        grain_blend.data_type = "FLOAT"
        grain_blend.inputs[0].default_value = 0.36
        link(grain_main.outputs["Fac"], grain_blend.inputs[2])
        link(fibers.outputs["Fac"], grain_blend.inputs[3])

        grain_fine = nodes.new("ShaderNodeMix")
        grain_fine.data_type = "FLOAT"
        grain_fine.inputs[0].default_value = 0.22
        link(grain_blend.outputs[0], grain_fine.inputs[2])
        link(pores.outputs["Fac"], grain_fine.inputs[3])

        grain_final = nodes.new("ShaderNodeMix")
        grain_final.data_type = "FLOAT"
        grain_final.inputs[0].default_value = 0.20
        link(grain_fine.outputs[0], grain_final.inputs[2])
        link(broad.outputs["Fac"], grain_final.inputs[3])

        ramp = nodes.new("ShaderNodeValToRGB")
        if surface == "walnut_desk":
            # Calibrated to real walnut laminate desk in data/camera/IMG_3122..IMG_3138
            v_shift = float(rng.uniform(0.84, 1.16))
            _set_ramp(ramp, [
                (0.28, tuple(c * v_shift for c in (0.045, 0.028, 0.017))),
                (0.48, tuple(c * v_shift for c in (0.084, 0.056, 0.035))),
                (0.66, tuple(c * v_shift for c in (0.118, 0.080, 0.050))),
                (0.84, tuple(c * v_shift for c in (0.148, 0.104, 0.066))),
            ])
            r_min, r_max, coat_w, coat_r = 0.28, 0.46, 0.16, 0.26
        else:
            v_shift = float(rng.uniform(0.86, 1.12))
            _set_ramp(ramp, [
                (0.28, tuple(c * v_shift for c in (0.195, 0.132, 0.070))),
                (0.48, tuple(c * v_shift for c in (0.275, 0.196, 0.112))),
                (0.66, tuple(c * v_shift for c in (0.345, 0.252, 0.150))),
                (0.84, tuple(c * v_shift for c in (0.405, 0.302, 0.185))),
            ])
            r_min, r_max, coat_w, coat_r = 0.35, 0.54, 0.10, 0.34
        link(grain_final.outputs[0], ramp.inputs["Fac"])
        link(ramp.outputs["Color"], bsdf.inputs["Base Color"])

        rmap = nodes.new("ShaderNodeMapRange")
        rmap.inputs["To Min"].default_value = r_min
        rmap.inputs["To Max"].default_value = r_max
        link(pores.outputs["Fac"], rmap.inputs["Value"])
        link(rmap.outputs["Result"], bsdf.inputs["Roughness"])
        bsdf.inputs["Coat Weight"].default_value = coat_w
        bsdf.inputs["Coat Roughness"].default_value = coat_r

        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.00009
        bump.inputs["Strength"].default_value = 0.14
        link(pores.outputs["Fac"], bump.inputs["Height"])
        link(bump.outputs["Normal"], bsdf.inputs["Normal"])

    elif surface == "glossy_quartz":
        # Modeled on IMG_3144.JPG: bright warm-white glossy countertop with soft marble wisps.
        vein_wave = nodes.new("ShaderNodeTexWave")
        vein_wave.wave_type = "BANDS"
        vein_wave.bands_direction = "DIAGONAL"
        vein_wave.inputs["Scale"].default_value = float(rng.uniform(1.5, 2.6))
        vein_wave.inputs["Distortion"].default_value = float(rng.uniform(4.5, 8.5))
        vein_wave.inputs["Detail"].default_value = 5.0
        vein_wave.inputs["Detail Roughness"].default_value = 0.62
        link(coord, vein_wave.inputs["Vector"])

        cloud = nodes.new("ShaderNodeTexNoise")
        cloud.inputs["Scale"].default_value = 4.2
        cloud.inputs["Detail"].default_value = 5.0
        link(coord, cloud.inputs["Vector"])

        vein_mix = nodes.new("ShaderNodeMix")
        vein_mix.data_type = "FLOAT"
        vein_mix.inputs[0].default_value = 0.45
        link(vein_wave.outputs["Fac"], vein_mix.inputs[2])
        link(cloud.outputs["Fac"], vein_mix.inputs[3])

        # Soft natural quartz veining (like the subtle gray diagonal wisp in IMG_3144.JPG).
        ramp = nodes.new("ShaderNodeValToRGB")
        warm = float(rng.uniform(-0.015, 0.015))
        _set_ramp(ramp, [
            (0.05, (0.42 + warm, 0.425, 0.418 - warm)),
            (0.22, (0.56 + warm, 0.560, 0.545 - warm)),
            (0.55, (0.65 + warm, 0.648, 0.630 - warm)),
            (0.92, (0.71 + warm, 0.705, 0.684 - warm)),
        ])
        link(vein_mix.outputs[0], ramp.inputs["Fac"])
        link(ramp.outputs["Color"], bsdf.inputs["Base Color"])

        micro = nodes.new("ShaderNodeTexNoise")
        micro.inputs["Scale"].default_value = 180.0
        micro.inputs["Detail"].default_value = 4.0
        link(coord, micro.inputs["Vector"])

        rmap = nodes.new("ShaderNodeMapRange")
        rmap.inputs["To Min"].default_value = 0.09
        rmap.inputs["To Max"].default_value = 0.16
        link(micro.outputs["Fac"], rmap.inputs["Value"])
        link(rmap.outputs["Result"], bsdf.inputs["Roughness"])
        bsdf.inputs["Specular IOR Level"].default_value = 0.54
        bsdf.inputs["Coat Weight"].default_value = 0.50
        bsdf.inputs["Coat Roughness"].default_value = 0.11

        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.000015
        bump.inputs["Strength"].default_value = 0.04
        link(micro.outputs["Fac"], bump.inputs["Height"])
        link(bump.outputs["Normal"], bsdf.inputs["Normal"])

    elif surface == "rumpled_linen":
        # Natural woven flax linen cloth with subtle yarn slubs and 3D folds.
        threads = []
        for axis in ("X", "Y"):
            w = nodes.new("ShaderNodeTexWave")
            w.bands_direction = axis
            w.inputs["Scale"].default_value = 390.0
            w.inputs["Distortion"].default_value = 2.0
            w.inputs["Detail"].default_value = 3.0
            link(coord, w.inputs["Vector"])
            threads.append(w.outputs["Fac"])
        weave = nodes.new("ShaderNodeMath")
        weave.operation = "MULTIPLY"
        link(threads[0], weave.inputs[0])
        link(threads[1], weave.inputs[1])

        slub = nodes.new("ShaderNodeTexNoise")
        slub.inputs["Scale"].default_value = 35.0
        slub.inputs["Detail"].default_value = 5.0
        link(coord, slub.inputs["Vector"])

        fab = nodes.new("ShaderNodeMix")
        fab.data_type = "FLOAT"
        fab.inputs[0].default_value = 0.35
        link(weave.outputs[0], fab.inputs[2])
        link(slub.outputs["Fac"], fab.inputs[3])

        # Vary between natural oatmeal flax, muted sage-gray linen, and warm beige cotton.
        palette = rng.choice([
            ((0.22, 0.17, 0.12), (0.37, 0.30, 0.22)),
            ((0.24, 0.24, 0.22), (0.38, 0.37, 0.34)),
            ((0.16, 0.18, 0.20), (0.28, 0.30, 0.33)),
        ])
        ramp = nodes.new("ShaderNodeValToRGB")
        _set_ramp(ramp, [(0.15, tuple(float(c) for c in palette[0])),
                         (0.85, tuple(float(c) for c in palette[1]))])
        link(fab.outputs[0], ramp.inputs["Fac"])
        link(ramp.outputs["Color"], bsdf.inputs["Base Color"])

        bsdf.inputs["Roughness"].default_value = 0.91
        bsdf.inputs["Diffuse Roughness"].default_value = 0.72
        bsdf.inputs["Sheen Weight"].default_value = 0.35
        bsdf.inputs["Sheen Roughness"].default_value = 0.65
        bsdf.inputs["Specular IOR Level"].default_value = 0.18

        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.00011
        bump.inputs["Strength"].default_value = 0.24
        link(weave.outputs[0], bump.inputs["Height"])
        link(bump.outputs["Normal"], bsdf.inputs["Normal"])

    elif surface == "matte_desk_mat":
        # Dark pebbled faux-leather / felt desk mat (high-contrast dark surface).
        pebble = nodes.new("ShaderNodeTexVoronoi")
        pebble.inputs["Scale"].default_value = 440.0
        link(coord, pebble.inputs["Vector"])

        mottle = nodes.new("ShaderNodeTexNoise")
        mottle.inputs["Scale"].default_value = 14.0
        mottle.inputs["Detail"].default_value = 5.0
        link(coord, mottle.inputs["Vector"])

        blend = nodes.new("ShaderNodeMix")
        blend.data_type = "FLOAT"
        blend.inputs[0].default_value = 0.45
        link(pebble.outputs["Distance"], blend.inputs[2])
        link(mottle.outputs["Fac"], blend.inputs[3])

        palette = rng.choice([
            ((0.022, 0.025, 0.030), (0.048, 0.054, 0.064)),  # dark charcoal
            ((0.024, 0.032, 0.048), (0.048, 0.062, 0.088)),  # deep navy desk mat
            ((0.036, 0.030, 0.026), (0.068, 0.058, 0.050)),  # dark espresso leather
        ])
        ramp = nodes.new("ShaderNodeValToRGB")
        _set_ramp(ramp, [(0.20, tuple(float(c) for c in palette[0])),
                         (0.85, tuple(float(c) for c in palette[1]))])
        link(blend.outputs[0], ramp.inputs["Fac"])
        link(ramp.outputs["Color"], bsdf.inputs["Base Color"])

        rmap = nodes.new("ShaderNodeMapRange")
        rmap.inputs["To Min"].default_value = 0.58
        rmap.inputs["To Max"].default_value = 0.80
        link(pebble.outputs["Distance"], rmap.inputs["Value"])
        link(rmap.outputs["Result"], bsdf.inputs["Roughness"])
        bsdf.inputs["Sheen Weight"].default_value = 0.14
        bsdf.inputs["Sheen Roughness"].default_value = 0.6

        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.00014
        bump.inputs["Strength"].default_value = 0.22
        link(pebble.outputs["Distance"], bump.inputs["Height"])
        link(bump.outputs["Normal"], bsdf.inputs["Normal"])

    else:  # honed_concrete
        # Matte honed concrete / limestone cafe tabletop with subtle mineral aggregate.
        macro = nodes.new("ShaderNodeTexNoise")
        macro.inputs["Scale"].default_value = 5.5
        macro.inputs["Detail"].default_value = 6.0
        macro.inputs["Roughness"].default_value = 0.65
        link(coord, macro.inputs["Vector"])

        fine = nodes.new("ShaderNodeTexNoise")
        fine.inputs["Scale"].default_value = 120.0
        fine.inputs["Detail"].default_value = 8.0
        fine.inputs["Roughness"].default_value = 0.72
        link(coord, fine.inputs["Vector"])

        mix_c = nodes.new("ShaderNodeMix")
        mix_c.data_type = "FLOAT"
        mix_c.inputs[0].default_value = 0.35
        link(macro.outputs["Fac"], mix_c.inputs[2])
        link(fine.outputs["Fac"], mix_c.inputs[3])

        tone_shift = float(rng.uniform(0.82, 1.18))
        ramp = nodes.new("ShaderNodeValToRGB")
        _set_ramp(ramp, [
            (0.22, tuple(c * tone_shift for c in (0.125, 0.122, 0.116))),
            (0.55, tuple(c * tone_shift for c in (0.205, 0.200, 0.190))),
            (0.85, tuple(c * tone_shift for c in (0.275, 0.268, 0.254))),
        ])
        link(mix_c.outputs[0], ramp.inputs["Fac"])
        link(ramp.outputs["Color"], bsdf.inputs["Base Color"])

        rmap = nodes.new("ShaderNodeMapRange")
        rmap.inputs["To Min"].default_value = 0.48
        rmap.inputs["To Max"].default_value = 0.74
        link(fine.outputs["Fac"], rmap.inputs["Value"])
        link(rmap.outputs["Result"], bsdf.inputs["Roughness"])
        bsdf.inputs["Diffuse Roughness"].default_value = 0.55

        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.00016
        bump.inputs["Strength"].default_value = 0.16
        link(fine.outputs["Fac"], bump.inputs["Height"])
        link(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return table


def _setup_world_hdri(scene, exr_name: str, strength: float, rot_z: float, tint: tuple[float, float, float] = (1, 1, 1)):
    world = bpy.data.worlds.new(f"World_{exr_name}")
    world.use_nodes = True
    scene.world = world
    tree = world.node_tree
    nodes, link = tree.nodes, tree.links.new
    bg = nodes["Background"]
    hdr_path = Path(bpy.utils.system_resource("DATAFILES")) / "studiolights/world" / exr_name
    tc = nodes.new("ShaderNodeTexCoord")
    mp = nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value.z = rot_z
    env = nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(hdr_path), check_existing=True)
    link(tc.outputs["Generated"], mp.inputs["Vector"])
    link(mp.outputs["Vector"], env.inputs["Vector"])

    mul = nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs[0].default_value = 1.0
    mul.inputs[7].default_value = (*tint, 1.0)
    link(env.outputs["Color"], mul.inputs[6])
    link(mul.outputs[2], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = strength


def _add_area_light(name: str, loc: tuple[float, float, float], target: Vector,
                    energy: float, size_x: float, size_y: float, kelvin: float, shape: str = "RECTANGLE"):
    bpy.ops.object.light_add(type="AREA", location=loc)
    obj = bpy.context.object
    obj.name = name
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()
    obj.data.shape = shape
    obj.data.size = size_x
    if shape == "RECTANGLE":
        obj.data.size_y = size_y
    obj.data.energy = energy
    obj.data.color = kelvin_to_rgb(kelvin)
    return obj


def _add_shadow_blocker(key_loc: Vector, target: Vector, rng: np.random.Generator) -> str:
    """Place a physical 3D shadow-casting blocker between the key light and notes."""
    blocker_kind = str(rng.choice(["phone_hand", "window_blinds", "book_edge"]))
    ray = target - key_loc
    dist = ray.length
    # Place blocker roughly halfway between key light and tabletop, out of camera view.
    frac = float(rng.uniform(0.42, 0.58))
    anchor = key_loc + ray * frac
    # Local orthonormal basis perpendicular to the light ray
    z_axis = (-ray).normalized()
    up_ref = Vector((0, 0, 1)) if abs(z_axis.z) < 0.92 else Vector((1, 0, 0))
    x_axis = up_ref.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()

    mat = bpy.data.materials.new("ShadowBlocker")
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.04, 0.04, 0.04, 1.0)

    def place_box(name: str, center: Vector, sx: float, sy: float, sz: float):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
        o = bpy.context.object
        o.name = name
        o.scale = (sx, sy, sz)
        o.rotation_euler = z_axis.to_track_quat("Z", "Y").to_euler()
        o.data.materials.append(mat)
        # Invisible to camera rays so it never blocks the lens directly, only casts real shadows!
        o.visible_camera = False
        o.visible_glossy = False
        return o

    # Offset slightly so shadow cuts across ~35-65% of the note area (partial shadow!)
    lateral = float(rng.uniform(-0.04, 0.04)) * dist
    if blocker_kind == "phone_hand":
        # Rounded phone + hand silhouette casting photographer's shadow over part of the desk
        pos = anchor + x_axis * (lateral + 0.06) + y_axis * float(rng.uniform(-0.04, 0.04))
        place_box("Blocker_PhoneBody", pos, 0.15, 0.24, 0.012)
        place_box("Blocker_Wrist", pos - y_axis * 0.16, 0.085, 0.18, 0.018)
    elif blocker_kind == "window_blinds":
        # Three parallel window blind slats casting realistic striped penumbra bands
        for k in (-1, 0, 1):
            pos = anchor + y_axis * (k * 0.095 + lateral * 0.5)
            place_box(f"Blocker_Slat_{k+1}", pos, 0.70, 0.038, 0.008)
    else:
        # Solid edge of a nearby shelf/book/person casting a clean physical half-shadow
        side_sign = float(rng.choice([-1.0, 1.0]))
        pos = anchor + x_axis * (side_sign * 0.19 + lateral * 0.6)
        place_box("Blocker_Edge", pos, 0.36, 0.55, 0.02)
    return blocker_kind


def setup_lighting(scene, rig: str, rng: np.random.Generator, scene_radius: float = 0.22) -> dict:
    """Configure bundled HDRI + physical Cycles lights + optional 3D shadow blocker."""
    target = Vector((0.0, 0.0, 0.004))
    scale = max(1.0, scene_radius / 0.18)
    az = float(rng.uniform(0.0, 2.0 * math.pi))
    rot_world = float(rng.uniform(0.0, 2.0 * math.pi))
    info = {"rig": rig}

    if rig == "window_daylight":
        hdr = str(rng.choice(["interior.exr", "courtyard.exr"]))
        _setup_world_hdri(scene, hdr, strength=float(rng.uniform(0.28, 0.48)), rot_z=rot_world)
        elev = math.radians(float(rng.uniform(34, 56)))
        dist = 0.85 * scale
        loc = (dist * math.cos(elev) * math.cos(az), dist * math.cos(elev) * math.sin(az), dist * math.sin(elev))
        kelvin = float(rng.uniform(5400, 6600))
        _add_area_light("Key_Window", loc, target, energy=float(rng.uniform(16, 26)) * scale * scale,
                        size_x=0.55 * scale, size_y=0.75 * scale, kelvin=kelvin)
        info.update(hdri=hdr, key_kelvin=round(kelvin))

    elif rig == "ceiling_indoor":
        _setup_world_hdri(scene, "interior.exr", strength=float(rng.uniform(0.26, 0.42)), rot_z=rot_world)
        # Main soft ceiling fixture almost overhead
        dist = 1.05 * scale
        elev = math.radians(float(rng.uniform(62, 82)))
        loc = (dist * math.cos(elev) * math.cos(az), dist * math.cos(elev) * math.sin(az), dist * math.sin(elev))
        kelvin = float(rng.uniform(3600, 4600))
        _add_area_light("Key_Ceiling", loc, target, energy=float(rng.uniform(22, 34)) * scale * scale,
                        size_x=0.75 * scale, size_y=0.75 * scale, kelvin=kelvin, shape="DISK")
        # Secondary small recessed ceiling downlight (produces subtle natural spotlight glint on quartz!)
        az2 = az + float(rng.uniform(1.8, 3.6))
        loc2 = (0.38 * scale * math.cos(az2), 0.38 * scale * math.sin(az2), 0.95 * scale)
        _add_area_light("Accent_Downlight", loc2, target, energy=float(rng.uniform(4.5, 9.0)) * scale * scale,
                        size_x=0.09, size_y=0.09, kelvin=float(rng.uniform(3200, 4000)), shape="DISK")
        info.update(hdri="interior.exr", key_kelvin=round(kelvin))

    elif rig == "warm_desk_lamp":
        # Modeled on IMG_3138.JPG: low raking warm lamp + cool ambient shadow fill.
        _setup_world_hdri(scene, "courtyard.exr", strength=float(rng.uniform(0.11, 0.22)),
                          rot_z=rot_world, tint=(0.76, 0.86, 1.0))
        elev = math.radians(float(rng.uniform(21, 35)))
        dist = 0.65 * scale
        loc = (dist * math.cos(elev) * math.cos(az), dist * math.cos(elev) * math.sin(az), dist * math.sin(elev))
        kelvin = float(rng.uniform(2700, 3300))
        _add_area_light("Key_DeskLamp", loc, target, energy=float(rng.uniform(14, 24)) * scale * scale,
                        size_x=0.14 * scale, size_y=0.14 * scale, kelvin=kelvin, shape="DISK")
        info.update(hdri="courtyard.exr", key_kelvin=round(kelvin), elevation_deg=round(math.degrees(elev), 1))

    elif rig == "cast_shadow_blocker":
        # Strong directional light + real 3D physical blocker casting realistic penumbra shadow + cool fill!
        hdr = str(rng.choice(["courtyard.exr", "interior.exr"]))
        _setup_world_hdri(scene, hdr, strength=float(rng.uniform(0.16, 0.28)),
                          rot_z=rot_world, tint=(0.82, 0.90, 1.0))
        elev = math.radians(float(rng.uniform(36, 58)))
        dist = 0.90 * scale
        loc = Vector((dist * math.cos(elev) * math.cos(az), dist * math.cos(elev) * math.sin(az), dist * math.sin(elev)))
        kelvin = float(rng.uniform(3400, 5600))
        _add_area_light("Key_ShadowLight", tuple(loc), target, energy=float(rng.uniform(26, 40)) * scale * scale,
                        size_x=0.12 * scale, size_y=0.12 * scale, kelvin=kelvin, shape="DISK")
        blocker = _add_shadow_blocker(loc, target, rng)
        info.update(hdri=hdr, key_kelvin=round(kelvin), blocker=blocker)

    elif rig == "mixed_temp":
        # Physically accurate mixed color temperature: warm desk lamp on one side, cool daylight on opposite!
        _setup_world_hdri(scene, "interior.exr", strength=float(rng.uniform(0.14, 0.24)), rot_z=rot_world)
        dist = 0.80 * scale
        elev1 = math.radians(float(rng.uniform(28, 46)))
        loc1 = (dist * math.cos(elev1) * math.cos(az), dist * math.cos(elev1) * math.sin(az), dist * math.sin(elev1))
        k_warm = float(rng.uniform(2550, 3150))
        _add_area_light("Lamp_Warm", loc1, target, energy=float(rng.uniform(13, 22)) * scale * scale,
                        size_x=0.26 * scale, size_y=0.26 * scale, kelvin=k_warm, shape="DISK")
        az2 = az + math.pi + float(rng.uniform(-0.45, 0.45))
        elev2 = math.radians(float(rng.uniform(34, 54)))
        loc2 = (dist * math.cos(elev2) * math.cos(az2), dist * math.cos(elev2) * math.sin(az2), dist * math.sin(elev2))
        k_cool = float(rng.uniform(7000, 9200))
        _add_area_light("Window_Cool", loc2, target, energy=float(rng.uniform(12, 20)) * scale * scale,
                        size_x=0.50 * scale, size_y=0.65 * scale, kelvin=k_cool)
        info.update(hdri="interior.exr", warm_kelvin=round(k_warm), cool_kelvin=round(k_cool))

    else:  # dim_evening
        _setup_world_hdri(scene, "night.exr", strength=float(rng.uniform(0.18, 0.34)), rot_z=rot_world)
        elev = math.radians(float(rng.uniform(35, 62)))
        dist = 0.90 * scale
        loc = (dist * math.cos(elev) * math.cos(az), dist * math.cos(elev) * math.sin(az), dist * math.sin(elev))
        kelvin = float(rng.uniform(2900, 3900))
        _add_area_light("Key_DimIndoor", loc, target, energy=float(rng.uniform(6, 12)) * scale * scale,
                        size_x=0.45 * scale, size_y=0.45 * scale, kelvin=kelvin)
        info.update(hdri="night.exr", key_kelvin=round(kelvin))

    return info
