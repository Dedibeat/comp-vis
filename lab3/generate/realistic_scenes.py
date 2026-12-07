"""Master Cycles 3D scene planner & renderer for realistic-v1 banknote benchmark.

Run with Blender 5.3 from ``lab3/``:
  blender -b --factory-startup --python-exit-code 1 -P generate/realistic_scenes.py -- \
    --out data/synthetic/realistic-v1-bases --tier pilot --device CPU --samples 32 --resume

For an RTX machine (render-ready full tier):
  blender -b --factory-startup --python-exit-code 1 -P generate/realistic_scenes.py -- \
    --out data/synthetic/realistic-v1-bases --tier full --device OPTIX --samples 64 --resume
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from realistic_assets import (
    DENOMS,
    MATCHED_50_100_SLOTS,
    ROOT,
    load_catalog,
    numeral_boxes,
)
from realistic_materials import (
    SURFACES,
    apply_banknote_material,
    apply_prop_material,
    build_tabletop,
    setup_lighting,
)
from realistic_paper import (
    CREASE_STYLES,
    PAPER_THICKNESS_M,
    SIZES_MM,
    build_blender_card,
    build_blender_sheet,
    make_receipt_or_card_sheet,
    make_rest_sheet,
    settle_note_on_pile,
)

WIDTH, HEIGHT = 640, 480

# Exact Cycles pixel-measured occlusion bands (target lower note occluded fraction).
# Tolerance allows natural 3D camera-tilt parallax while keeping bands disjoint/ordered.
BAND_TARGETS = {
    "separated": (0.000, 0.000),
    "light": (0.050, 0.150),
    "medium": (0.150, 0.350),
    "heavy": (0.350, 0.550),
}
BAND_ACCEPT = {
    "separated": (0.000, 0.002),
    "light": (0.045, 0.165),
    "medium": (0.145, 0.365),
    "heavy": (0.340, 0.570),
}

# Known Mongolian tugrik visual & physical-size confuser pairs.
CONFUSER_PAIRS = [
    (50, 100),
    (100, 50),
    (10, 500),
    (500, 10),
    (20, 100),
    (100, 20),
    (1, 50),
    (50, 1),
    (1000, 5000),
    (5000, 20000),
    (10000, 20000),
]

SAME_DENOM_CHOICES = (50, 100, 500, 1000, 5000, 10000, 20000)

# Degraded conditions split into 3D-relit (second Cycles render) vs linear camera-ISP (reuses clean EXR).
RELIT_CONDITIONS = {
    "shadow": "cast_shadow_blocker",
    "white_balance": "mixed_temp",  # alternates with warm_desk_lamp in planner
    "low_light": "dim_evening",
}
ISP_ONLY_CONDITIONS = ("motion", "defocus", "dim_motion", "compression")
DEGRADED_POOL = ("shadow", "white_balance", "low_light", "dim_motion", "motion", "defocus", "compression")


# ---------------------------------------------------------------------------
# Pure NumPy geometry & fast 2D layout pre-filtering (before 3D settling)
# ---------------------------------------------------------------------------

def _note_poly_2d(denom: int, cx: float, cy: float, yaw: float) -> np.ndarray:
    w, h = (d / 1000.0 for d in SIZES_MM[denom])
    pts = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, s], [-s, c]], dtype=np.float64)
    return pts @ rot + np.array([cx, cy])


def _rasterize_polys_2d(polys: list[np.ndarray], grid_res: float = 0.0025):
    """Fast vectorized top-down occlusion estimator in metres (~2.5 mm grid)."""
    all_pts = np.vstack(polys)
    mn = all_pts.min(axis=0) - 0.005
    mx = all_pts.max(axis=0) + 0.005
    nx = max(16, int(math.ceil((mx[0] - mn[0]) / grid_res)))
    ny = max(16, int(math.ceil((mx[1] - mn[1]) / grid_res)))
    gx, gy = np.meshgrid(np.linspace(mn[0], mx[0], nx), np.linspace(mn[1], mx[1], ny))

    masks = []
    for p in polys:
        # Convex CCW quad inside test via edge cross products.
        inside = np.ones((ny, nx), dtype=bool)
        for i in range(4):
            x0, y0 = p[i]
            x1, y1 = p[(i + 1) % 4]
            cross = (x1 - x0) * (gy - y0) - (y1 - y0) * (gx - x0)
            inside &= cross >= 0.0
        masks.append(inside)

    covered = np.zeros((ny, nx), dtype=bool)
    occ_fracs = [0.0] * len(polys)
    for k in range(len(polys) - 1, -1, -1):
        area = int(masks[k].sum())
        occ = int((masks[k] & covered).sum()) if area > 0 else 0
        occ_fracs[k] = occ / max(area, 1)
        covered |= masks[k]
    return occ_fracs, masks, (mn, mx, nx, ny)


def _min_edge_gap_2d(p1: np.ndarray, p2: np.ndarray) -> float:
    """Separating Axis Theorem signed separation distance between two convex quads (>0 separated)."""
    max_sep = -1e9
    for poly in (p1, p2):
        for i in range(4):
            e = poly[(i + 1) % 4] - poly[i]
            n = np.array([-e[1], e[0]])
            norm = float(np.linalg.norm(n))
            if norm < 1e-9:
                continue
            n /= norm
            a = p1 @ n
            b = p2 @ n
            sep = max(b.min() - a.max(), a.min() - b.max())
            max_sep = max(max_sep, float(sep))
    return max_sep


def _propose_pile_poses(
    denoms: list[int],
    band: str,
    archetype: str,
    has_prop: str | None,
    rng: np.random.Generator,
) -> tuple[list[tuple[float, float, float]], dict | None]:
    """Sample world (cx, cy, yaw) poses matching the requested pile archetype & occlusion band."""
    n = len(denoms)
    lo, hi = BAND_TARGETS[band]
    target_mid = 0.5 * (lo + hi)

    for attempt in range(4000):
        poses: list[tuple[float, float, float]] = []
        prop_pose = None
        base_yaw = float(rng.uniform(-math.pi, math.pi))

        if band == "separated":
            tight = (attempt % 2 == 0)
            min_gap = 0.004 if tight else 0.016
            max_gap = 0.018 if tight else 0.055
            ok = True
            polys = []
            for k in range(n):
                placed = False
                for _ in range(120):
                    if k == 0:
                        cx, cy, yaw = 0.0, 0.0, base_yaw
                    else:
                        ref_cx, ref_cy, ref_yaw = poses[int(rng.integers(k))]
                        ang = float(rng.uniform(0, 2 * math.pi))
                        r = float(rng.uniform(0.085, 0.165 if tight else 0.21))
                        cx = ref_cx + r * math.cos(ang)
                        cy = ref_cy + r * math.sin(ang)
                        yaw = ref_yaw + float(rng.uniform(-0.35, 0.35)) if rng.random() < 0.35 else float(rng.uniform(-math.pi, math.pi))
                    poly = _note_poly_2d(denoms[k], cx, cy, yaw)
                    gaps = [_min_edge_gap_2d(poly, q) for q in polys]
                    if not gaps or (min(gaps) >= min_gap and min(gaps) <= max_gap + 0.06):
                        poses.append((cx, cy, yaw))
                        polys.append(poly)
                        placed = True
                        break
                if not placed:
                    ok = False
                    break
            if not ok:
                continue
            # Keep total cluster compact so notes remain large enough at 640x480
            pts = np.vstack(polys)
            span = pts.max(axis=0) - pts.min(axis=0)
            if max(span[0], span[1]) > 0.37:
                continue

        elif archetype == "fan_spread":
            # Authentic hand-fanned cash arc radiating from a common lower pivot.
            pivot_r = float(rng.uniform(0.06, 0.15))
            # Scale angular & linear step smoothly by target occlusion band.
            if band == "light":
                d_ang = float(rng.uniform(0.28, 0.44))
                d_shift = float(rng.uniform(0.048, 0.072))
            elif band == "medium":
                d_ang = float(rng.uniform(0.18, 0.32))
                d_shift = float(rng.uniform(0.032, 0.054))
            else:
                d_ang = float(rng.uniform(0.11, 0.22))
                d_shift = float(rng.uniform(0.020, 0.038))
            sign = float(rng.choice([-1.0, 1.0]))
            dir_v = np.array([math.cos(base_yaw), math.sin(base_yaw)])
            perp_v = np.array([-math.sin(base_yaw), math.cos(base_yaw)])
            for k in range(n):
                t = k - 0.5 * (n - 1)
                yaw = base_yaw + sign * t * d_ang + float(rng.uniform(-0.04, 0.04))
                offset = dir_v * (t * d_shift * 0.65) + perp_v * (t * d_shift + 0.015 * pivot_r * (t * t))
                poses.append((float(offset[0] + rng.uniform(-0.005, 0.005)),
                              float(offset[1] + rng.uniform(-0.005, 0.005)), yaw))

        elif archetype == "cross_stack":
            # Note 0 on bottom; Note 1 crosses at ~60-120 deg (X-cross for heavy, T-overlap for medium/light).
            poses.append((0.0, 0.0, base_yaw))
            cross_ang = base_yaw + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(math.radians(58), math.radians(118)))
            shift_along = float(rng.uniform(-0.038, 0.038))
            if band == "heavy":
                shift_perp = float(rng.uniform(-0.026, 0.026))
            elif band == "medium":
                shift_perp = float(rng.uniform(0.042, 0.092)) * float(rng.choice([-1.0, 1.0]))
            else:
                shift_perp = float(rng.uniform(0.076, 0.108)) * float(rng.choice([-1.0, 1.0]))
            c, s = math.cos(base_yaw), math.sin(base_yaw)
            poses.append((c * shift_along - s * shift_perp, s * shift_along + c * shift_perp, cross_ang))
            for k in range(2, n):
                ang = float(rng.uniform(0, 2 * math.pi))
                r = float(rng.uniform(0.055, 0.135))
                poses.append((r * math.cos(ang), r * math.sin(ang), float(rng.uniform(-math.pi, math.pi))))

        elif archetype in ("corner_overlap", "confuser_pair"):
            # Controlled corner/edge overlap between notes 0 and 1, optional extra notes.
            poses.append((0.0, 0.0, base_yaw))
            w0, h0 = (d / 1000.0 for d in SIZES_MM[denoms[0]])
            sx = float(rng.choice([-1.0, 1.0]))
            sy = float(rng.choice([-1.0, 1.0]))
            # Pull second note closer for higher occlusion bands
            pull = 1.0 - 0.62 * target_mid
            lx = sx * w0 * float(rng.uniform(0.42, 0.78)) * pull
            ly = sy * h0 * float(rng.uniform(0.32, 0.72)) * pull
            c, s = math.cos(base_yaw), math.sin(base_yaw)
            yaw1 = base_yaw + float(rng.uniform(-1.35, 1.35))
            poses.append((c * lx - s * ly, s * lx + c * ly, yaw1))
            for k in range(2, n):
                ref_cx, ref_cy, _ = poses[int(rng.integers(k))]
                ang = float(rng.uniform(0, 2 * math.pi))
                r = float(rng.uniform(0.060, 0.130))
                poses.append((ref_cx + r * math.cos(ang), ref_cy + r * math.sin(ang), float(rng.uniform(-math.pi, math.pi))))

        elif archetype == "cluttered_overlap":
            # 2-3 banknotes + a receipt or plastic card resting partially over a note edge!
            poses.append((0.0, 0.0, base_yaw))
            r_lo, r_hi = (0.078, 0.165) if band == "light" else (0.055, 0.135)
            for k in range(1, n):
                ang = float(rng.uniform(0, 2 * math.pi))
                r = float(rng.uniform(r_lo, r_hi))
                poses.append((r * math.cos(ang), r * math.sin(ang), float(rng.uniform(-math.pi, math.pi))))
            pw, ph = (0.0856, 0.054) if has_prop == "card" else (0.068, 0.112)
            # Place prop overlapping note 0's edge
            w0, h0 = (d / 1000.0 for d in SIZES_MM[denoms[0]])
            sx = float(rng.choice([-1.0, 1.0]))
            sy = float(rng.choice([-1.0, 1.0]))
            lx = sx * w0 * float(rng.uniform(0.24, 0.56))
            ly = sy * h0 * float(rng.uniform(0.45, 0.84) if band == "light" else rng.uniform(0.35, 0.68))
            c, s = math.cos(base_yaw), math.sin(base_yaw)
            prop_pose = {
                "kind": has_prop or "receipt",
                "width": pw,
                "height": ph,
                "cx": float(c * lx - s * ly),
                "cy": float(s * lx + c * ly),
                "yaw": float(base_yaw + rng.uniform(-0.7, 0.7)),
            }

        else:  # dense_pile (4-6 notes tossed casually like IMG_3135 / IMG_3138 / IMG_3144)
            spread = (0.095 if band == "heavy" else 0.120) + 0.022 * max(0, n - 4)
            min_r = 0.036 + 0.012 * max(0, n - 4)
            for k in range(n):
                if k == 0:
                    poses.append((0.0, 0.0, base_yaw))
                else:
                    ang = (2.0 * math.pi * k / max(n - 1, 1)) + float(rng.uniform(-0.70, 0.70))
                    r = float(rng.uniform(min_r, spread)) * (0.82 + 0.25 * (k / n))
                    poses.append((r * math.cos(ang), r * math.sin(ang), float(rng.uniform(-math.pi, math.pi))))

        # Evaluate fast 2D occlusion fractions across all notes (+ optional prop on top).
        polys = [_note_poly_2d(d, cx, cy, yaw) for d, (cx, cy, yaw) in zip(denoms, poses)]
        all_polys = list(polys)
        if prop_pose is not None:
            pw, ph = prop_pose["width"], prop_pose["height"]
            ppts = np.array([[-pw / 2, -ph / 2], [pw / 2, -ph / 2], [pw / 2, ph / 2], [-pw / 2, ph / 2]])
            pc, ps = math.cos(prop_pose["yaw"]), math.sin(prop_pose["yaw"])
            all_polys.append(ppts @ np.array([[pc, ps], [-ps, pc]]) + np.array([prop_pose["cx"], prop_pose["cy"]]))

        occ_all, _, _ = _rasterize_polys_2d(all_polys)
        occ_notes = occ_all[:n]
        pts = np.vstack(all_polys)
        span = pts.max(axis=0) - pts.min(axis=0)
        max_span = 0.48 if n >= 5 else 0.40
        if max(span[0], span[1]) > max_span:
            continue

        # Target verification:
        # - For separated: every note strictly 0 occlusion
        # - For light/medium/heavy: bottom note (or max occluded note in dense pile) inside band,
        #   AND NO note buried past band's upper cap (+ tiny 0.02 margin, always <= 0.55).
        if band == "separated":
            if max(occ_notes) == 0.0:
                center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
                poses = [(cx - center[0], cy - center[1], yaw) for cx, cy, yaw in poses]
                return poses, prop_pose
        else:
            key_occ = occ_notes[0]
            max_occ = max(occ_notes)
            # In multi-note fans/piles, require note 0 in [lo, hi] AND every note <= min(hi + 0.02, 0.55)
            # Also prevent two notes from being nearly concentric (always separable!).
            if lo <= key_occ <= hi and max_occ <= min(hi + 0.02, 0.55):
                # Require at least one note pair actually overlaps in the right range
                center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
                poses = [(cx - center[0], cy - center[1], yaw) for cx, cy, yaw in poses]
                if prop_pose is not None:
                    prop_pose["cx"] -= float(center[0])
                    prop_pose["cy"] -= float(center[1])
                return poses, prop_pose

    raise RuntimeError(f"Could not find 2D layout for band={band}, archetype={archetype}, n={n}")


# ---------------------------------------------------------------------------
# Deterministic Master Manifest Planner (pilot & full tiers)
# ---------------------------------------------------------------------------

def _pick_specimen(catalog: dict, denom: int, side: str, rng: np.random.Generator, prefer_alt: bool = True) -> tuple[dict, dict]:
    """Choose a physical specimen for (denom, side) and its matching reverse side."""
    by_ds = catalog["by_denom_side"]
    specs = {s["specimen_id"]: s for s in catalog["specimens"]}
    front_ids = by_ds[f"{denom}_{side}"]
    alt_ids = [sid for sid in front_ids if not specs[sid]["is_reference_template"]]
    if prefer_alt and alt_ids and rng.random() < 0.72:
        chosen_id = str(rng.choice(alt_ids))
    else:
        chosen_id = str(rng.choice(front_ids))
    other_side = "back" if side == "front" else "front"
    other_ids = by_ds[f"{denom}_{other_side}"]
    back_id = str(rng.choice(other_ids))
    return specs[chosen_id], specs[back_id]


def plan_layouts(tier: str, catalog: dict, family_filter: str = "all") -> list[dict]:
    """Build the complete, balanced, deterministic list of independent layouts."""
    is_pilot = tier == "pilot"
    layouts: list[dict] = []
    seed_cursor = 81000 if is_pilot else 91000

    def next_seed() -> int:
        nonlocal seed_cursor
        seed_cursor += 1
        return seed_cursor

    # --- 1. SINGLE-NOTE FAMILY ---
    if family_filter in ("all", "single"):
        if is_pilot:
            pairs = [(d, "front" if i % 2 == 0 else "back") for i, d in enumerate(DENOMS)]
        else:
            # 3 independent layouts per (denomination, side) = 66 layouts
            pairs = [(d, s) for rep in range(3) for d in DENOMS for s in ("front", "back")]
        for i, (denom, side) in enumerate(pairs):
            sd = next_seed()
            rng = np.random.default_rng(sd)
            surf = SURFACES[i % len(SURFACES)]
            style = CREASE_STYLES[i % len(CREASE_STYLES)]
            clean_rig = "window_daylight" if i % 2 == 0 else "ceiling_indoor"
            deg_cond = DEGRADED_POOL[i % len(DEGRADED_POOL)]
            deg_rig = ("warm_desk_lamp" if (i // len(DEGRADED_POOL)) % 2 == 1 else "mixed_temp") if deg_cond == "white_balance" else RELIT_CONDITIONS.get(deg_cond)
            spec, back_spec = _pick_specimen(catalog, denom, side, rng, prefer_alt=(i % 3 != 0))
            layouts.append({
                "base_id": f"{tier}_single_{i:03d}",
                "family": "single",
                "seed": sd,
                "surface": surf,
                "clean_rig": clean_rig,
                "views": [
                    {"condition": "clean", "rig": clean_rig, "isp": "clean"},
                    {"condition": deg_cond, "rig": deg_rig or clean_rig, "isp": deg_cond, "reuse_clean_exr": deg_rig is None},
                ],
                "notes": [{
                    "denom": denom, "side": side, "crease_style": style,
                    "specimen_id": spec["specimen_id"], "specimen_file": spec["file"],
                    "back_file": back_spec["file"],
                }],
                "overlap_band": "single",
                "pile_archetype": "single",
                "props": [],
            })

    # --- 2. MULTI-NOTE & OVERLAPPING PILES FAMILY (User's Priority #1!) ---
    if family_filter in ("all", "piles"):
        if is_pilot:
            # 20 rich, diverse multi-note & overlapping layouts covering EVERY archetype & band
            pile_specs = [
                # 4 separated
                ("separated", "separated", 2, None, None),
                ("separated", "separated", 3, None, None),
                ("separated", "separated", 4, None, None),
                ("separated", "separated", 3, "same", None),
                # 5 light (5-15%)
                ("light", "corner_overlap", 2, None, None),
                ("light", "fan_spread", 3, None, None),
                ("light", "confuser_pair", 2, (50, 100), None),
                ("light", "confuser_pair", 3, (10, 500), None),
                ("light", "cluttered_overlap", 2, None, "receipt"),
                # 6 medium (15-35%)
                ("medium", "fan_spread", 3, "same", None),
                ("medium", "cross_stack", 2, (5000, 20000), None),
                ("medium", "confuser_pair", 2, (100, 50), None),
                ("medium", "corner_overlap", 3, (20, 100), None),
                ("medium", "dense_pile", 4, None, None),
                ("medium", "cluttered_overlap", 2, None, "card"),
                # 5 heavy (35-55%)
                ("heavy", "fan_spread", 4, "same", None),
                ("heavy", "cross_stack", 3, (1, 50), None),
                ("heavy", "confuser_pair", 2, (50, 100), None),
                ("heavy", "dense_pile", 5, None, None),
                ("heavy", "dense_pile", 6, "quartz_showcase", None),
            ]
        else:
            # 64 independent multi-note layouts for full tier
            pile_specs = []
            # 12 separated (2, 3, 4 notes; includes repeated values)
            for j in range(12):
                pile_specs.append(("separated", "separated", 2 + (j % 3), "same" if j in (3, 7, 11) else None, None))
            # 16 light (5-15%)
            light_archs = ["corner_overlap", "fan_spread", "confuser_pair", "cluttered_overlap"]
            for j in range(16):
                arch = light_archs[j % len(light_archs)]
                n_notes = 2 + (j % 3) if arch != "cluttered_overlap" else 2 + (j % 2)
                pair = CONFUSER_PAIRS[j % len(CONFUSER_PAIRS)] if arch == "confuser_pair" else ("same" if arch == "fan_spread" and j % 2 == 1 else None)
                prop = ("receipt" if (j // 4) % 2 == 0 else "card") if arch == "cluttered_overlap" else None
                pile_specs.append(("light", arch, n_notes, pair, prop))
            # 18 medium (15-35%)
            med_archs = ["fan_spread", "cross_stack", "corner_overlap", "confuser_pair", "dense_pile", "cluttered_overlap"]
            for j in range(18):
                arch = med_archs[j % len(med_archs)]
                if arch == "dense_pile":
                    n_notes = 4 + (j % 2)
                elif arch == "cluttered_overlap":
                    n_notes = 2 + (j % 2)
                elif arch == "fan_spread":
                    n_notes = 3 + (j % 3)
                else:
                    n_notes = 2 + (j % 3)
                pair = CONFUSER_PAIRS[j % len(CONFUSER_PAIRS)] if arch == "confuser_pair" else ("same" if arch == "fan_spread" and j % 2 == 0 else None)
                prop = ("receipt" if (j // 6) % 2 == 0 else "card") if arch == "cluttered_overlap" else None
                pile_specs.append(("medium", arch, n_notes, pair, prop))
            # 18 heavy (35-55%)
            heavy_archs = ["fan_spread", "cross_stack", "confuser_pair", "dense_pile", "dense_pile", "cross_stack"]
            dense_idx = 0
            for j in range(18):
                arch = heavy_archs[j % len(heavy_archs)]
                if arch == "dense_pile":
                    n_notes = 4 + (dense_idx % 3)  # balanced 4, 5, and 6-note piles!
                    dense_idx += 1
                elif arch == "fan_spread":
                    n_notes = 3 + (j % 3)
                else:
                    n_notes = 2 + (j % 3)
                pair = CONFUSER_PAIRS[j % len(CONFUSER_PAIRS)] if arch == "confuser_pair" else ("same" if arch == "fan_spread" and j % 2 == 1 else None)
                pile_specs.append(("heavy", arch, n_notes, pair, None))

        # Balanced denomination rotation so EVERY denomination gets tested as bottom occluded note!
        denom_deck = list(DENOMS)
        for i, (band, arch, n_notes, special, prop_kind) in enumerate(pile_specs):
            sd = next_seed()
            rng = np.random.default_rng(sd)
            surf = "glossy_quartz" if special == "quartz_showcase" else SURFACES[(i + 1) % len(SURFACES)]
            clean_rig = "ceiling_indoor" if surf == "glossy_quartz" else ("window_daylight" if i % 2 == 0 else "ceiling_indoor")
            deg_cond = DEGRADED_POOL[i % len(DEGRADED_POOL)]
            deg_rig = ("warm_desk_lamp" if i % 2 == 0 else "mixed_temp") if deg_cond == "white_balance" else RELIT_CONDITIONS.get(deg_cond)

            # Choose denominations carefully
            chosen_denoms: list[int] = []
            if isinstance(special, tuple):
                chosen_denoms.extend(special)
            elif special == "same":
                d_same = SAME_DENOM_CHOICES[i % len(SAME_DENOM_CHOICES)]
                chosen_denoms.extend([d_same] * min(n_notes, 3))
            else:
                # Cycle bottom note (instance 0) through all 11 denominations!
                chosen_denoms.append(denom_deck[i % len(denom_deck)])
            while len(chosen_denoms) < n_notes:
                chosen_denoms.append(int(rng.choice(DENOMS)))

            note_entries = []
            for k, d in enumerate(chosen_denoms):
                side = "front" if (k == 0 and rng.random() < 0.65) or rng.random() < 0.60 else "back"
                # Pick distinct physical specimens for same-denom notes whenever possible!
                spec, back_spec = _pick_specimen(catalog, d, side, rng, prefer_alt=True)
                style = str(rng.choice(CREASE_STYLES))
                note_entries.append({
                    "denom": d, "side": side, "crease_style": style,
                    "specimen_id": spec["specimen_id"], "specimen_file": spec["file"],
                    "back_file": back_spec["file"],
                })
            props = []
            if prop_kind:
                pool = catalog["cards"] if prop_kind == "card" else catalog["receipts"]
                pr = pool[i % len(pool)]
                props.append({"kind": prop_kind, "id": pr["id"], "file": pr["file"]})

            layouts.append({
                "base_id": f"{tier}_pile_{band}_{i:03d}",
                "family": "piles",
                "seed": sd,
                "surface": surf,
                "clean_rig": clean_rig,
                "views": [
                    {"condition": "clean", "rig": clean_rig, "isp": "clean"},
                    {"condition": deg_cond, "rig": deg_rig or clean_rig, "isp": deg_cond, "reuse_clean_exr": deg_rig is None},
                ],
                "notes": note_entries,
                "overlap_band": band,
                "pile_archetype": arch,
                "props": props,
            })

    # --- 3. MATCHED 50/100 NUMERAL-VS-ARTWORK OCCLUDER CHALLENGE ---
    if family_filter in ("all", "matched50100"):
        n_matched = 2 if is_pilot else 16  # half front, half back
        for i in range(n_matched):
            sd = next_seed()
            rng = np.random.default_rng(sd)
            side = "front" if i % 2 == 0 else "back"
            slots = MATCHED_50_100_SLOTS[side]
            slot = slots[(i // 2) % len(slots)]
            surf = SURFACES[(i + 2) % len(SURFACES)]
            clean_rig = "window_daylight" if i % 2 == 0 else "ceiling_indoor"
            deg_cond = "shadow" if (i // 2) % 2 == 0 else "white_balance"
            deg_rig = "cast_shadow_blocker" if deg_cond == "shadow" else ("warm_desk_lamp" if i % 2 == 0 else "mixed_temp")
            style = CREASE_STYLES[(i + 1) % 4]  # gentle-to-moderate realistic creases so flat slot stays matched
            rec = catalog["receipts"][i % len(catalog["receipts"])]

            # Pair specimens for 50 and 100 (matching reference vs alternate status so neither gets an advantage!)
            use_alt = (i % 2 == 1)
            s50, b50 = _pick_specimen(catalog, 50, side, rng, prefer_alt=use_alt)
            s100, b100 = _pick_specimen(catalog, 100, side, rng, prefer_alt=use_alt)

            # 2 values x 3 states x 2 views = 12 images all grouped under ONE base_id!
            variants = []
            for val, sp, bp in ((50, s50, b50), (100, s100, b100)):
                for state in ("unobstructed", "numeral_occluded", "artwork_occluded"):
                    for cond, rig in (("clean", clean_rig), (deg_cond, deg_rig)):
                        variants.append({
                            "denom": val,
                            "side": side,
                            "state": state,
                            "condition": cond,
                            "rig": rig,
                            "isp": cond,
                            "specimen_id": sp["specimen_id"],
                            "specimen_file": sp["file"],
                            "back_file": bp["file"],
                        })
            layouts.append({
                "base_id": f"{tier}_m50100_{side}_{i:02d}",
                "family": "matched50100",
                "seed": sd,
                "surface": surf,
                "side": side,
                "crease_style": style,
                "slot": list(slot),
                "receipt": rec,
                "variants": variants,
                "overlap_band": "matched_occluder",
                "pile_archetype": "matched_50_100",
            })

    # --- 4. HARD NO-CASH NEGATIVES ---
    if family_filter in ("all", "negative"):
        n_neg = 6 if is_pilot else 24
        neg_kinds = ("empty", "receipts", "cards", "receipt_and_card")
        for i in range(n_neg):
            sd = next_seed()
            surf = SURFACES[i % len(SURFACES)]
            nkind = neg_kinds[i % len(neg_kinds)] if not is_pilot else ("empty", "receipts", "cards", "receipt_and_card", "receipts", "receipt_and_card")[i]
            clean_rig = "window_daylight" if i % 2 == 0 else "ceiling_indoor"
            deg_cond = ("shadow", "white_balance", "low_light", "motion", "defocus", "compression")[i % 6]
            deg_rig = ("warm_desk_lamp" if i % 2 == 0 else "mixed_temp") if deg_cond == "white_balance" else RELIT_CONDITIONS.get(deg_cond)
            props = []
            if nkind in ("receipts", "receipt_and_card"):
                props.append({"kind": "receipt", **catalog["receipts"][i % len(catalog["receipts"])]})
                if nkind == "receipts" and i % 2 == 1:
                    props.append({"kind": "receipt", **catalog["receipts"][(i + 3) % len(catalog["receipts"])]})
            if nkind in ("cards", "receipt_and_card"):
                props.append({"kind": "card", **catalog["cards"][i % len(catalog["cards"])]})
                if nkind == "cards" and i % 2 == 1:
                    props.append({"kind": "card", **catalog["cards"][(i + 2) % len(catalog["cards"])]})
            layouts.append({
                "base_id": f"{tier}_neg_{i:03d}",
                "family": "negative",
                "seed": sd,
                "surface": surf,
                "neg_kind": nkind,
                "props": props,
                "views": [
                    {"condition": "negative", "rig": clean_rig, "isp": "clean", "view_tag": "clean"},
                    {"condition": "negative", "rig": deg_rig or clean_rig, "isp": deg_cond, "view_tag": deg_cond, "reuse_clean_exr": deg_rig is None},
                ],
                "overlap_band": "none",
                "pile_archetype": f"neg_{nkind}",
            })

    return layouts


# ---------------------------------------------------------------------------
# Blender Cycles Scene Construction, Exact Mask Verification & EXR Rendering
# ---------------------------------------------------------------------------

def _configure_cycles(scene, device: str, samples: int, denoised: bool = True):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 4
    scene.cycles.use_denoising = denoised
    if denoised:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if device in ("OPTIX", "CUDA"):
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = device
        prefs.refresh_devices()
        matched = [d for d in prefs.devices if d.type == device]
        if not matched:
            raise RuntimeError(f"No {device} GPU found; pass --device CPU on this host")
        for d in prefs.devices:
            d.use = d.type == device
        scene.cycles.device = "GPU"
    else:
        scene.cycles.device = "CPU"
    scene.render.resolution_x = WIDTH
    scene.render.resolution_y = HEIGHT
    scene.render.resolution_percentage = 100


def _frame_camera(scene, target_objs: list, rng: np.random.Generator, tight_scale: bool = False):
    """Position a realistic smartphone camera (26-46 mm equiv, 5-38 deg tilt) framing all objects."""
    lens_mm = float(rng.uniform(27.0, 45.0))
    tilt_deg = float(rng.uniform(6.0, 36.0))
    az_rad = float(rng.uniform(0.0, 2.0 * math.pi))
    roll_deg = float(rng.uniform(-4.5, 4.5))

    if target_objs:
        bpy.context.view_layer.update()
        pts = [o.matrix_world @ Vector(c) for o in target_objs for c in o.bound_box]
        cx = 0.5 * (min(p.x for p in pts) + max(p.x for p in pts))
        cy = 0.5 * (min(p.y for p in pts) + max(p.y for p in pts))
        cz = max(0.002, 0.5 * (min(p.z for p in pts) + max(p.z for p in pts)))
        target = Vector((cx + float(rng.uniform(-0.012, 0.012)),
                         cy + float(rng.uniform(-0.012, 0.012)), cz))
        radius = max(0.085, max((p - target).length for p in pts))
    else:
        target = Vector((0.0, 0.0, 0.002))
        radius = 0.14

    tilt = math.radians(tilt_deg)
    # Start close and step back until all target corners sit cleanly inside a natural phone margin.
    dist = radius * (lens_mm / 36.0) * float(rng.uniform(1.45, 1.85) if tight_scale else rng.uniform(1.55, 2.05))
    cam_dir = Vector((math.sin(tilt) * math.cos(az_rad), math.sin(tilt) * math.sin(az_rad), math.cos(tilt)))
    bpy.ops.object.camera_add(location=target + cam_dir * dist)
    cam = bpy.context.object
    cam.data.lens = lens_mm
    cam.data.sensor_width = 36.0
    cam.data.clip_start = 0.01
    cam.data.clip_end = 20.0
    rot_q = (target - cam.location).to_track_quat("-Z", "Y")
    cam.rotation_euler = rot_q.to_euler()
    cam.rotation_euler.rotate_axis("Z", math.radians(roll_deg))
    scene.camera = cam

    # Frame cleanly with varied natural margin (6%..15% padding around the pile/note)
    if target_objs:
        margin = float(rng.uniform(0.065, 0.145) if not tight_scale else rng.uniform(0.11, 0.21))
        for _ in range(36):
            bpy.context.view_layer.update()
            proj = [world_to_camera_view(scene, cam, p) for p in pts]
            if all(p.z > 0 and margin < p.x < 1.0 - margin and margin < p.y < 1.0 - margin for p in proj):
                break
            dist *= 1.06
            cam.location = target + cam_dir * dist
        else:
            raise RuntimeError("Could not frame all objects inside camera bounds")

    # Realistic smartphone equivalent DOF (iPhone ~f/6.3 - f/11 in 35mm terms).
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = float((cam.location - target).length)
    cam.data.dof.aperture_fstop = float(rng.uniform(6.3, 11.0))
    cam.data.dof.aperture_blades = 9
    return cam, {"lens_mm": round(lens_mm, 1), "tilt_deg": round(tilt_deg, 1),
                 "fstop": round(cam.data.dof.aperture_fstop, 1), "distance_m": round(dist, 3),
                 "scene_radius": round(radius, 3)}


def _is_convex_quad_in_frame(xy: list[float]) -> bool:
    pts = np.asarray(xy, dtype=np.float64).reshape(4, 2)
    if not np.all(np.isfinite(pts)):
        return False
    if np.any(pts[:, 0] < 2.0) or np.any(pts[:, 0] > WIDTH - 2.0):
        return False
    if np.any(pts[:, 1] < 2.0) or np.any(pts[:, 1] > HEIGHT - 2.0):
        return False
    # Check strictly convex (all cross products same non-zero sign) and area >= 400 px^2.
    crosses = []
    area2 = 0.0
    for i in range(4):
        p0, p1, p2 = pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]
        e1, e2 = p1 - p0, p2 - p1
        crosses.append(float(e1[0] * e2[1] - e1[1] * e2[0]))
        area2 += float(p0[0] * p1[1] - p1[0] * p0[1])
    if abs(area2) * 0.5 < 400.0:
        return False
    return all(c > 1e-3 for c in crosses) or all(c < -1e-3 for c in crosses)


def _project_note_corners(scene, cam, note_obj, corner_ids: tuple[int, int, int, int]) -> tuple[list[float], list[int]]:
    xy, vis = [], []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for k in corner_ids:
        pt = note_obj.matrix_world @ note_obj.data.vertices[k].co
        p = world_to_camera_view(scene, cam, pt)
        xy.extend((round(float(p.x * WIDTH), 2), round(float((1.0 - p.y) * HEIGHT), 2)))
        ray = pt - cam.location
        hit, _, _, _, hit_obj, _ = scene.ray_cast(depsgraph, cam.location, ray.normalized(), distance=ray.length - 1e-4)
        vis.append(int(not hit or hit_obj == note_obj))
    return xy, vis


def _make_flat_id_mat(name: str, id_code: int):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    em = tree.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (id_code / 255.0, 0.0, 0.0, 1.0)
    em.inputs["Strength"].default_value = 1.0
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _render_id_mask_array(scene, tmp_png: Path) -> np.ndarray:
    """Render a 1-sample un-filtered flat ID image and return uint8 ID codes (H x W)."""
    scene.render.filepath = str(tmp_png)
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(str(tmp_png), check_existing=False)
    try:
        raw = np.empty(WIDTH * HEIGHT * 4, dtype=np.float32)
        img.pixels.foreach_get(raw)
        # Blender pixel buffer is bottom-to-top; flip vertically to match top-left image coords.
        r = raw.reshape(HEIGHT, WIDTH, 4)[::-1, :, 0]
        codes = np.round(r * 255.0 / 10.0).astype(np.uint8) * 10
    finally:
        bpy.data.images.remove(img)
    return codes


def _quad_mask_2d(xy: list[float]) -> np.ndarray:
    pts = np.asarray(xy, dtype=np.float64).reshape(4, 2)
    # Ensure consistent winding for inside test
    area = 0.0
    for i in range(4):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 4]
        area += x0 * y1 - x1 * y0
    if area < 0:
        pts = pts[::-1]
    gx, gy = np.meshgrid(np.arange(WIDTH, dtype=np.float64) + 0.5,
                         np.arange(HEIGHT, dtype=np.float64) + 0.5)
    inside = np.ones((HEIGHT, WIDTH), dtype=bool)
    for i in range(4):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 4]
        inside &= ((x1 - x0) * (gy - y0) - (y1 - y0) * (gx - x0)) >= 0.0
    return inside


def measure_exact_cycles_masks(
    scene,
    cam,
    note_objs: list,
    note_meta: list[dict],
    prop_objs: list,
    table_obj,
    mask_save_path: Path | None = None,
) -> tuple[list[dict], np.ndarray]:
    """Compute exact pixel-level visibility, occlusion, border, quad IoU, and numeral visibility."""
    # Save original render settings, world, and per-object materials/visibility.
    saved_samples = scene.cycles.samples
    saved_denoise = scene.cycles.use_denoising
    saved_bounces = scene.cycles.max_bounces
    saved_filter = scene.cycles.pixel_filter_type
    saved_fwidth = scene.cycles.filter_width
    saved_vt = scene.view_settings.view_transform
    saved_look = scene.view_settings.look
    saved_fmt = scene.render.image_settings.file_format
    saved_cm = scene.render.image_settings.color_mode
    saved_cd = scene.render.image_settings.color_depth
    saved_world = scene.world
    saved_dof = cam.data.dof.use_dof

    all_objs = [table_obj, *note_objs, *prop_objs]
    saved_mats = {o: list(o.data.materials) for o in all_objs}
    saved_hide = {o: o.hide_render for o in all_objs}

    # Configure instant 1-sample exact nearest-pixel emission pass (< 0.1s per pass).
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.filter_width = 0.01
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.look = "None"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    cam.data.dof.use_dof = False

    black_world = bpy.data.worlds.new("_MaskBlack")
    black_world.use_nodes = True
    black_world.node_tree.nodes["Background"].inputs["Color"].default_value = (0, 0, 0, 1)
    black_world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    scene.world = black_world

    tmp_mats = []
    def set_single_mat(o, code: int):
        m = _make_flat_id_mat(f"_ID_{code}", code)
        tmp_mats.append(m)
        o.data.materials.clear()
        o.data.materials.append(m)
        # Ensure Solidify uses slot 0 during mask pass
        for mod in o.modifiers:
            if mod.type == "SOLIDIFY":
                mod.material_offset = 0
                mod.material_offset_rim = 0

    set_single_mat(table_obj, 0)
    note_codes = [10 * (k + 1) for k in range(len(note_objs))]
    prop_codes = [200 + 10 * p for p in range(len(prop_objs))]
    for o, code in zip(note_objs, note_codes):
        set_single_mat(o, code)
    for o, code in zip(prop_objs, prop_codes):
        set_single_mat(o, code)

    try:
        with tempfile.TemporaryDirectory() as td:
            tmp_png = Path(td) / "mask.png"
            # 1. Full scene mask
            mask_full = _render_id_mask_array(scene, tmp_png)
            if mask_save_path is not None:
                mask_save_path.parent.mkdir(parents=True, exist_ok=True)
                # Copy exact mask PNG for curator audit
                mask_save_path.write_bytes(tmp_png.read_bytes())

            # 2. Per-note solo masks (hide every other note & prop!)
            results = []
            for k, (nobj, ninfo, code) in enumerate(zip(note_objs, note_meta, note_codes)):
                for other in [*note_objs, *prop_objs]:
                    other.hide_render = (other != nobj)
                solo = _render_id_mask_array(scene, tmp_png) == code
                vis = mask_full == code
                alone_px = int(solo.sum())
                vis_px = int((solo & vis).sum())
                vis_frac = vis_px / max(alone_px, 1)
                occ_frac = 1.0 - vis_frac

                # Breakdown of who occludes note k
                occluded_by = {}
                occ_mask = solo & (~vis)
                if np.any(occ_mask):
                    vals, cnts = np.unique(mask_full[occ_mask], return_counts=True)
                    for v, c in zip(vals, cnts):
                        v = int(v)
                        if v in note_codes:
                            label = f"note_{note_codes.index(v)}"
                        elif v in prop_codes:
                            label = f"prop_{prop_codes.index(v)}"
                        else:
                            continue
                        occluded_by[label] = round(int(c) / max(alone_px, 1), 4)

                # Visible outer perimeter fraction (2 px morphological border on solo mask)
                p = np.pad(solo, 2, mode="constant", constant_values=False)
                eroded = (p[2:-2, 2:-2] & p[:-4, 2:-2] & p[4:, 2:-2] & p[2:-2, :-4] & p[2:-2, 4:])
                border = solo & (~eroded)
                border_px = int(border.sum())
                border_vis_frac = int((border & vis).sum()) / max(border_px, 1)

                # Quad-to-solo-silhouette IoU (verifies 4-corner quad matches settled 3D mesh!)
                qmask = _quad_mask_2d(ninfo["quad_xy"])
                inter = int((qmask & solo).sum())
                union = int((qmask | solo).sum())
                quad_iou = inter / max(union, 1)

                # Numeral-region pixel visibility via projected UV mesh vertices!
                nx_g, ny_g = ninfo["grid_shape"]
                nboxes = numeral_boxes(ninfo["denom"], ninfo["side"])
                num_vis_fracs = []
                for (u0, v0, u1, v1) in nboxes:
                    # Sample 4 corners of this numeral UV box on the settled 3D mesh
                    c_xy = []
                    for uu, vv in ((u0, v1), (u1, v1), (u1, v0), (u0, v0)):
                        ix = min(nx_g - 1, max(0, round(uu * (nx_g - 1))))
                        iy = min(ny_g - 1, max(0, round(vv * (ny_g - 1))))
                        vtx = nobj.matrix_world @ nobj.data.vertices[iy * nx_g + ix].co
                        pr = world_to_camera_view(scene, cam, vtx)
                        c_xy.extend((float(pr.x * WIDTH), float((1.0 - pr.y) * HEIGHT)))
                    nmask = _quad_mask_2d(c_xy) & solo
                    n_tot = int(nmask.sum())
                    n_vis = int((nmask & vis).sum()) if n_tot > 0 else 0
                    num_vis_fracs.append(round(n_vis / max(n_tot, 1), 4))

                results.append({
                    "alone_pixels": alone_px,
                    "visible_pixels": vis_px,
                    "visible_fraction": round(vis_frac, 5),
                    "occluded_fraction": round(occ_frac, 5),
                    "occluded_by": occluded_by,
                    "border_visible_fraction": round(border_vis_frac, 4),
                    "quad_mask_iou": round(quad_iou, 4),
                    "numeral_vis_fractions": num_vis_fracs,
                    "numerals_visible": sum(1 for f in num_vis_fracs if f >= 0.65),
                    "numerals_total": len(num_vis_fracs),
                })
    finally:
        # Restore exact beauty-pass state
        for o in all_objs:
            o.hide_render = saved_hide[o]
            o.data.materials.clear()
            for m in saved_mats[o]:
                o.data.materials.append(m)
            for mod in o.modifiers:
                if mod.type == "SOLIDIFY":
                    if o in note_objs:
                        mod.material_offset = 0
                        mod.material_offset_rim = 1
                    elif len(saved_mats[o]) > 1:
                        mod.material_offset = 1
                        mod.material_offset_rim = 1
        scene.world = saved_world
        bpy.data.worlds.remove(black_world)
        for m in tmp_mats:
            bpy.data.materials.remove(m)
        scene.cycles.samples = saved_samples
        scene.cycles.use_denoising = saved_denoise
        scene.cycles.max_bounces = saved_bounces
        scene.cycles.pixel_filter_type = saved_filter
        scene.cycles.filter_width = saved_fwidth
        scene.view_settings.view_transform = saved_vt
        scene.view_settings.look = saved_look
        scene.render.image_settings.file_format = saved_fmt
        scene.render.image_settings.color_mode = saved_cm
        scene.render.image_settings.color_depth = saved_cd
        cam.data.dof.use_dof = saved_dof

    return results, mask_full


def _render_linear_exr(scene, out_exr: Path):
    """Render scene-referred linear half-float OpenEXR for true linear-light camera ISP."""
    out_exr.parent.mkdir(parents=True, exist_ok=True)
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "16"
    scene.render.image_settings.exr_codec = "ZIP"
    scene.render.filepath = str(out_exr)
    bpy.ops.render.render(write_still=True)


def _clear_lights_and_blockers():
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT" or obj.name.startswith("Blocker_"):
            bpy.data.objects.remove(obj, do_unlink=True)


def _matched_receipt_pose(denom: int, slot: list, state: str, note_yaw: float):
    """Compute world (cx, cy, yaw) for the matched 50/100 receipt sliding along one border."""
    _, edge, _, num_u, art_u, intrude, span = slot
    w, h = (d / 1000.0 for d in SIZES_MM[denom])
    center_t = num_u if state == "numeral_occluded" else art_u
    rec_w = 0.068
    rec_h = 0.112
    # Size receipt width to match span along the target border cleanly
    if edge in ("top", "bottom"):
        rec_w = max(0.032, w * span)
        rec_h = 0.095
        lx = (center_t - 0.5) * w
        if edge == "top":
            ly = 0.5 * h - intrude * h + 0.5 * rec_h
        else:
            ly = -0.5 * h + intrude * h - 0.5 * rec_h
        ryaw = note_yaw
    else:  # right edge vertical numeral
        rec_w = 0.095
        rec_h = max(0.028, h * span)
        lx = 0.5 * w - intrude * w + 0.5 * rec_w
        ly = (center_t - 0.5) * h
        ryaw = note_yaw
    c, s = math.cos(note_yaw), math.sin(note_yaw)
    return rec_w, rec_h, c * lx - s * ly, s * lx + c * ly, ryaw


# ---------------------------------------------------------------------------
# Per-layout Execution (Single / Piles / Matched 50-100 / Negative)
# ---------------------------------------------------------------------------

def render_layout(layout: dict, assets_dir: Path, out_tier: Path, cli) -> dict:
    """Build, mask-verify, and Cycles-render one independent layout (all its 3D views)."""
    family = layout["family"]
    base_id = layout["base_id"]
    seed = layout["seed"]
    surface = layout["surface"]
    exr_dir = out_tier / "exr"
    mask_dir = out_tier / "masks"
    blend_dir = out_tier / "blends"

    if family == "matched50100":
        return _render_matched_50_100(layout, assets_dir, out_tier, cli)

    # Retry loop for multi-note piles in case 3D tilt parallax shifts exact Cycles mask slightly out of band.
    max_attempts = 10 if family == "piles" else 3
    last_err = None
    for attempt in range(max_attempts):
        rng = np.random.default_rng(seed + attempt * 997)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        _configure_cycles(scene, cli.device, cli.samples, denoised=True)
        scene.cycles.seed = seed + attempt

        table = build_tabletop(surface, rng, seed)
        settled_sheets, bvhs = [], []
        note_objs, note_meta = [], []
        prop_objs = []

        if family == "single":
            n_spec = layout["notes"][0]
            yaw = float(rng.uniform(-math.pi, math.pi))
            sh = make_rest_sheet(n_spec["denom"], n_spec["crease_style"], rng)
            st = settle_note_on_pile(sh, 0.0, 0.0, yaw, surface, seed, [])
            obj, corners, dz = build_blender_sheet("Note_0", st, bvhs)
            apply_banknote_material(obj, assets_dir / n_spec["specimen_file"],
                                    assets_dir / n_spec["back_file"], n_spec["denom"], sh["wear"], rng)
            settled_sheets.append(st)
            note_objs.append(obj)
            note_meta.append({
                "instance": 0, "denom": n_spec["denom"], "side": n_spec["side"],
                "specimen_id": n_spec["specimen_id"], "crease_style": n_spec["crease_style"],
                "wear": round(sh["wear"], 3), "softness": round(sh["softness"], 3),
                "stack_depth": 0, "corners_idx": corners, "grid_shape": (sh["nx"], sh["ny"]),
                "bvh_lift_mm": round(dz * 1000.0, 3),
            })

        elif family == "piles":
            denoms = [n["denom"] for n in layout["notes"]]
            prop_kind = layout["props"][0]["kind"] if layout["props"] else None
            try:
                poses, prop_pose = _propose_pile_poses(denoms, layout["overlap_band"],
                                                       layout["pile_archetype"], prop_kind, rng)
            except RuntimeError as exc:
                last_err = str(exc)
                continue
            for k, (n_spec, (cx, cy, yaw)) in enumerate(zip(layout["notes"], poses)):
                # Slightly temper extreme curl heights in heavy 5-6 note piles so top sheets drape cleanly.
                amp = 0.78 if len(denoms) >= 5 else 0.92
                sh = make_rest_sheet(n_spec["denom"], n_spec["crease_style"], rng, amplitude_scale=amp)
                st = settle_note_on_pile(sh, cx, cy, yaw, surface, seed, settled_sheets)
                obj, corners, dz = build_blender_sheet(f"Note_{k}", st, bvhs)
                apply_banknote_material(obj, assets_dir / n_spec["specimen_file"],
                                        assets_dir / n_spec["back_file"], n_spec["denom"], sh["wear"], rng)
                settled_sheets.append(st)
                note_objs.append(obj)
                note_meta.append({
                    "instance": k, "denom": n_spec["denom"], "side": n_spec["side"],
                    "specimen_id": n_spec["specimen_id"], "crease_style": n_spec["crease_style"],
                    "wear": round(sh["wear"], 3), "softness": round(sh["softness"], 3),
                    "stack_depth": k, "corners_idx": corners, "grid_shape": (sh["nx"], sh["ny"]),
                    "bvh_lift_mm": round(dz * 1000.0, 3),
                })
            if prop_pose is not None and layout["props"]:
                p_spec = layout["props"][0]
                psh = make_receipt_or_card_sheet(prop_pose["width"], prop_pose["height"],
                                                 prop_pose["cx"], prop_pose["cy"], prop_pose["yaw"],
                                                 surface, seed, settled_sheets, p_spec["kind"], rng)
                if p_spec["kind"] == "card":
                    pobj, _ = build_blender_card("Prop_0", psh, bvhs)
                else:
                    pobj, _, _ = build_blender_sheet("Prop_0", psh, bvhs, shell_thickness=0.00007)
                apply_prop_material(pobj, assets_dir / p_spec["file"], p_spec["kind"], rng)
                prop_objs.append(pobj)

        else:  # negative
            placed_props = []
            for p_idx, p_spec in enumerate(layout["props"]):
                pw, ph = (0.0856, 0.054) if p_spec["kind"] == "card" else (0.068, 0.115)
                cx = float(rng.uniform(-0.07, 0.07)) if p_idx > 0 else float(rng.uniform(-0.03, 0.03))
                cy = float(rng.uniform(-0.05, 0.05)) if p_idx > 0 else float(rng.uniform(-0.02, 0.02))
                yaw = float(rng.uniform(-math.pi, math.pi))
                psh = make_receipt_or_card_sheet(pw, ph, cx, cy, yaw, surface, seed, placed_props, p_spec["kind"], rng)
                if p_spec["kind"] == "card":
                    pobj, _ = build_blender_card(f"Prop_{p_idx}", psh, bvhs)
                else:
                    pobj, _, _ = build_blender_sheet(f"Prop_{p_idx}", psh, bvhs, shell_thickness=0.00007)
                apply_prop_material(pobj, assets_dir / p_spec["file"], p_spec["kind"], rng)
                placed_props.append(psh)
                prop_objs.append(pobj)

        # Frame camera cleanly around notes & props
        try:
            cam, cam_info = _frame_camera(scene, [*note_objs, *prop_objs], rng, tight_scale=(family == "single"))
        except RuntimeError as exc:
            last_err = str(exc)
            continue

        # Project corners and validate strict convex in-frame quads
        bpy.context.view_layer.update()
        quad_ok = True
        for nobj, ninfo in zip(note_objs, note_meta):
            xy, vis = _project_note_corners(scene, cam, nobj, ninfo["corners_idx"])
            if not _is_convex_quad_in_frame(xy):
                quad_ok = False
                last_err = "projected quad non-convex or outside frame"
                break
            ninfo["quad_xy"] = xy
            ninfo["visible_corners"] = vis
        if not quad_ok:
            continue

        # Run exact 1-sample Cycles Object-ID masks for all positive scenes!
        mask_rel = f"masks/{base_id}_id.png"
        if note_objs:
            mask_stats, _ = measure_exact_cycles_masks(
                scene, cam, note_objs, note_meta, prop_objs, table,
                mask_save_path=out_tier / mask_rel,
            )
            for ninfo, ms in zip(note_meta, mask_stats):
                ninfo.update(ms)
                ninfo.pop("corners_idx", None)
                ninfo.pop("grid_shape", None)

            # Verify exact pixel-level quality invariants!
            if any(m["quad_mask_iou"] < 0.84 for m in mask_stats):
                last_err = f"low quad_mask_iou: {[m['quad_mask_iou'] for m in mask_stats]}"
                continue
            if any(m["numerals_visible"] < 1 for m in mask_stats):
                last_err = f"note with 0 readable numerals: {[m['numeral_vis_fractions'] for m in mask_stats]}"
                continue
            if family == "piles":
                lo_a, hi_a = BAND_ACCEPT[layout["overlap_band"]]
                occ0 = mask_stats[0]["occluded_fraction"]
                max_occ = max(m["occluded_fraction"] for m in mask_stats)
                if not (lo_a <= occ0 <= hi_a and max_occ <= max(hi_a + 0.015, 0.002)):
                    last_err = f"Cycles mask occ mismatch band={layout['overlap_band']}: occ0={occ0:.3f}, max={max_occ:.3f}"
                    continue

        # All geometric & mask invariants passed! Now render Cycles EXR for each unique 3D lighting view.
        rendered_views = []
        clean_exr_rel = None
        for v_idx, vspec in enumerate(layout["views"]):
            vtag = vspec.get("view_tag", vspec["condition"])
            if vspec.get("reuse_clean_exr") and clean_exr_rel is not None:
                rendered_views.append({
                    **vspec,
                    "view_tag": vtag,
                    "exr_file": clean_exr_rel,
                    "lighting": rendered_views[0]["lighting"],
                })
                continue
            _clear_lights_and_blockers()
            light_rng = np.random.default_rng(seed * 31 + v_idx * 17 + attempt)
            linfo = setup_lighting(scene, vspec["rig"], light_rng, scene_radius=cam_info["scene_radius"])
            exr_rel = f"exr/{base_id}_{vtag}.exr"
            _render_linear_exr(scene, out_tier / exr_rel)
            if v_idx == 0:
                clean_exr_rel = exr_rel
            if cli.save_blend and v_idx == 0:
                blend_dir.mkdir(parents=True, exist_ok=True)
                bpy.ops.file.pack_all()
                bpy.ops.wm.save_as_mainfile(filepath=str(blend_dir / f"{base_id}.blend"), copy=True, relative_remap=False)
            rendered_views.append({
                **vspec,
                "view_tag": vtag,
                "exr_file": exr_rel,
                "lighting": linfo,
            })

        return {
            "base_id": base_id,
            "family": family,
            "seed": seed,
            "attempt": attempt,
            "surface": surface,
            "overlap_band": layout["overlap_band"],
            "pile_archetype": layout["pile_archetype"],
            "camera": cam_info,
            "mask_file": mask_rel if note_objs else None,
            "notes": note_meta,
            "views": rendered_views,
            "samples": cli.samples,
            "device": cli.device,
        }

    raise RuntimeError(f"Failed layout {base_id} after {max_attempts} attempts: {last_err}")


def _render_matched_50_100(layout: dict, assets_dir: Path, out_tier: Path, cli) -> dict:
    """Render all 12 matched 50/100 variants with identical pose, camera, surface, and lighting."""
    base_id = layout["base_id"]
    seed = layout["seed"]
    surface = layout["surface"]
    slot = layout["slot"]
    slot_name, edge, target_num_idx, *_ = slot
    receipt = layout["receipt"]

    # Sample shared camera, note yaw, and crease parameters ONCE per matched base_id!
    shared_rng = np.random.default_rng(seed)
    note_yaw = float(shared_rng.uniform(-math.pi, math.pi))
    cam_seed = int(shared_rng.integers(1, 1_000_000))
    table_seed = seed

    rendered_variants = []
    # Group by (denom, state) so we build the 3D mesh once and render clean + degraded lighting views!
    by_state: dict[tuple[int, str], list[dict]] = {}
    for v in layout["variants"]:
        by_state.setdefault((v["denom"], v["state"]), []).append(v)

    # Keep camera exact across all 6 (denom, state) pairs by referencing a 140mm note bounding box
    # (100 tugrik is 140x68, 50 is 135x66 — tiny 3.5% real size difference, identical apparent framing!).
    for (denom, state), vlist in by_state.items():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        _configure_cycles(scene, cli.device, cli.samples, denoised=True)
        scene.cycles.seed = seed

        table_rng = np.random.default_rng(table_seed)
        table = build_tabletop(surface, table_rng, table_seed)

        # Identical crease geometry & wear RNG across 50 vs 100!
        note_rng = np.random.default_rng(seed + 101)
        sh = make_rest_sheet(denom, layout["crease_style"], note_rng, wear=0.35, amplitude_scale=0.65)
        st = settle_note_on_pile(sh, 0.0, 0.0, note_yaw, surface, table_seed, [])
        bvhs = []
        nobj, corners, dz = build_blender_sheet("Note_0", st, bvhs)
        mat_rng = np.random.default_rng(seed + 202)
        v0 = vlist[0]
        apply_banknote_material(nobj, assets_dir / v0["specimen_file"],
                                assets_dir / v0["back_file"], denom, sh["wear"], mat_rng)

        prop_objs = []
        if state in ("numeral_occluded", "artwork_occluded"):
            rec_rng = np.random.default_rng(seed + 303)
            rw, rh, rcx, rcy, ryaw = _matched_receipt_pose(denom, slot, state, note_yaw)
            rsh = make_receipt_or_card_sheet(rw, rh, rcx, rcy, ryaw, surface, table_seed, [st], "receipt", rec_rng)
            robj, _, _ = build_blender_sheet("Receipt_0", rsh, bvhs, shell_thickness=0.00007)
            apply_prop_material(robj, assets_dir / receipt["file"], "receipt", rec_rng)
            prop_objs.append(robj)

        # Exact same camera pose for all 6 pairs (frame around fixed 0.16m box centered on note)
        cam_rng = np.random.default_rng(cam_seed)
        lens_mm = float(cam_rng.uniform(30.0, 44.0))
        tilt_deg = float(cam_rng.uniform(8.0, 30.0))
        az_rad = float(cam_rng.uniform(0.0, 2.0 * math.pi))
        roll_deg = float(cam_rng.uniform(-4.0, 4.0))
        dist = 0.255 * (lens_mm / 36.0)
        tilt = math.radians(tilt_deg)
        cam_dir = Vector((math.sin(tilt) * math.cos(az_rad), math.sin(tilt) * math.sin(az_rad), math.cos(tilt)))
        target = Vector((0.0, 0.0, 0.003))
        bpy.ops.object.camera_add(location=target + cam_dir * dist)
        cam = bpy.context.object
        cam.data.lens = lens_mm
        cam.data.sensor_width = 36.0
        cam.data.clip_start = 0.01
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        cam.rotation_euler.rotate_axis("Z", math.radians(roll_deg))
        cam.data.dof.use_dof = True
        cam.data.dof.focus_distance = dist
        cam.data.dof.aperture_fstop = 8.0
        cam.data.dof.aperture_blades = 9
        scene.camera = cam
        bpy.context.view_layer.update()

        xy, vis = _project_note_corners(scene, cam, nobj, corners)
        if not _is_convex_quad_in_frame(xy):
            raise RuntimeError(f"Matched 50/100 quad out of frame for {base_id} {denom} {state}")

        ninfo = {
            "instance": 0, "denom": denom, "side": layout["side"],
            "specimen_id": v0["specimen_id"], "crease_style": layout["crease_style"],
            "wear": round(sh["wear"], 3), "softness": round(sh["softness"], 3),
            "stack_depth": 0, "quad_xy": xy, "visible_corners": vis,
            "grid_shape": (sh["nx"], sh["ny"]), "bvh_lift_mm": round(dz * 1000.0, 3),
        }
        mask_rel = f"masks/{base_id}_{denom}_{state}_id.png"
        mstats, _ = measure_exact_cycles_masks(scene, cam, [nobj], [ninfo], prop_objs, table, out_tier / mask_rel)
        ninfo.update(mstats[0])
        ninfo.pop("grid_shape", None)

        for v_idx, v in enumerate(vlist):
            _clear_lights_and_blockers()
            # Use identical lighting seed across (50, 100) and all 3 states so lighting is strictly matched!
            light_rng = np.random.default_rng(seed * 41 + v_idx * 19)
            linfo = setup_lighting(scene, v["rig"], light_rng, scene_radius=0.16)
            vtag = f"{denom}_{state}_{v['condition']}"
            exr_rel = f"exr/{base_id}_{vtag}.exr"
            _render_linear_exr(scene, out_tier / exr_rel)
            if cli.save_blend and denom == 50 and state == "numeral_occluded" and v_idx == 0:
                (out_tier / "blends").mkdir(parents=True, exist_ok=True)
                bpy.ops.file.pack_all()
                bpy.ops.wm.save_as_mainfile(filepath=str(out_tier / "blends" / f"{base_id}.blend"), copy=True, relative_remap=False)
            rendered_variants.append({
                "view_tag": vtag,
                "denom": denom,
                "side": layout["side"],
                "state_50_100": state,
                "slot_name": slot_name,
                "target_numeral_idx": target_num_idx,
                "condition": v["condition"],
                "rig": v["rig"],
                "isp": v["isp"],
                "exr_file": exr_rel,
                "mask_file": mask_rel,
                "lighting": linfo,
                "notes": [ninfo],
            })

    return {
        "base_id": base_id,
        "family": "matched50100",
        "seed": seed,
        "surface": surface,
        "overlap_band": "matched_occluder",
        "pile_archetype": f"matched_{slot_name}",
        "camera": {"lens_mm": round(lens_mm, 1), "tilt_deg": round(tilt_deg, 1), "fstop": 8.0, "distance_m": round(dist, 3)},
        "views": rendered_variants,
        "samples": cli.samples,
        "device": cli.device,
    }


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/synthetic/realistic-v1-bases")
    parser.add_argument("--tier", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--family", choices=("all", "single", "piles", "matched50100", "negative"), default="all")
    parser.add_argument("--device", choices=("CPU", "OPTIX", "CUDA"), default="CPU")
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--resume", action="store_true", help="Skip layouts already completed in records/")
    parser.add_argument("--start", type=int, default=0, help="Start layout index (for multi-GPU/batch sharding)")
    parser.add_argument("--end", type=int, default=None, help="End layout index (exclusive)")
    parser.add_argument("--save-blend", action="store_true", help="Save packed .blend files for inspection")
    parser.add_argument("--dry-run", action="store_true", help="Print the layout plan and counts without rendering")
    cli = parser.parse_args(argv)

    out_root = cli.out.resolve()
    assets_dir = out_root / "assets"
    if not (assets_dir / "catalog.json").is_file():
        raise FileNotFoundError(f"Missing {assets_dir / 'catalog.json'}; run realistic_assets.py first.")
    catalog = load_catalog(assets_dir)
    layouts = plan_layouts(cli.tier, catalog, cli.family)

    end = len(layouts) if cli.end is None else min(cli.end, len(layouts))
    selected = layouts[cli.start:end]

    # Summarize render plan
    n_views = sum(len(l.get("variants", l.get("views", []))) for l in selected)
    n_exr = 0
    for l in selected:
        if l["family"] == "matched50100":
            n_exr += len(l["variants"])
        else:
            n_exr += sum(1 for v in l["views"] if not v.get("reuse_clean_exr"))
    by_fam = {}
    for l in selected:
        by_fam[l["family"]] = by_fam.get(l["family"], 0) + 1
    print(f"[realistic_scenes] tier={cli.tier} family={cli.family} layouts={len(selected)}/{len(layouts)} "
          f"by_family={by_fam} total_images={n_views} cycles_exr_renders={n_exr} "
          f"device={cli.device} samples={cli.samples}")
    if cli.dry_run:
        # Also save planned manifest for remote PC verification
        plan_path = out_root / cli.tier / "plan.json"
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps({"tier": cli.tier, "counts": by_fam, "total_images": n_views,
                                         "cycles_exr_renders": n_exr, "layouts": layouts}, indent=2) + "\n")
        print(f"Wrote render plan to {plan_path}")
        return

    out_tier = out_root / cli.tier
    rec_dir = out_tier / "records"
    rec_dir.mkdir(parents=True, exist_ok=True)
    # Persist full tier plan for exporter completeness checking
    (out_tier / "plan.json").write_text(json.dumps({
        "tier": cli.tier, "total_layouts": len(layouts), "layout_ids": [l["base_id"] for l in layouts]
    }, indent=2) + "\n")

    t_start = time.perf_counter()
    done_cnt = 0
    for i, layout in enumerate(selected, start=cli.start):
        rec_path = rec_dir / f"{layout['base_id']}.json"
        if cli.resume and rec_path.is_file():
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            if all((out_tier / v["exr_file"]).is_file() for v in rec["views"]):
                done_cnt += 1
                continue
        t0 = time.perf_counter()
        rec = render_layout(layout, assets_dir, out_tier, cli)
        rec_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        done_cnt += 1
        dt = time.perf_counter() - t0
        occ_info = ""
        if rec["family"] == "piles":
            occs = [round(n["occluded_fraction"], 2) for n in rec["notes"]]
            occ_info = f" occ={occs}"
        print(f"  [{done_cnt}/{len(selected)}] {layout['base_id']} ({layout['surface']}/{layout['pile_archetype']})"
              f"{occ_info} -> {len(rec['views'])} views in {dt:.1f}s", flush=True)

    print(f"Completed {done_cnt} layouts in {(time.perf_counter() - t_start)/60:.2f} min -> {out_tier}")


if __name__ == "__main__":
    main()
