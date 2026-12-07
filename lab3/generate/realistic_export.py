"""Stage 2: Linear-light smartphone camera ISP, judge-compatible export & audit.

Run with the project virtualenv from ``lab3/``:
  .venv/bin/python generate/realistic_export.py \
    --bases data/synthetic/realistic-v1-bases \
    --out data/synthetic/realistic-v1 --tier pilot
"""
from __future__ import annotations

import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from realistic_assets import DENOMS, load_catalog


# ---------------------------------------------------------------------------
# Linear-light Smartphone Camera ISP
# ---------------------------------------------------------------------------

def _read_exr_linear_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] < 3:
        raise RuntimeError(f"Could not read OpenEXR image: {path}")
    rgb = bgr[:, :, :3][:, :, ::-1].astype(np.float32)
    return np.maximum(rgb, 0.0)


def _motion_kernel(length: float, angle_rad: float) -> np.ndarray:
    """Continuous-angle anti-aliased linear camera-shake PSF kernel."""
    r = max(1, int(math.ceil(length / 2.0)) + 1)
    k = 2 * r + 1
    ker = np.zeros((k, k), dtype=np.float32)
    n_steps = max(17, int(round(length * 8)))
    ts = np.linspace(-0.5 * length, 0.5 * length, n_steps)
    cx, cy = float(r), float(r)
    dx, dy = math.cos(angle_rad), math.sin(angle_rad)
    for t in ts:
        x = cx + t * dx
        y = cy + t * dy
        ix, iy = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - ix, y - iy
        for ox, wx in ((0, 1.0 - fx), (1, fx)):
            for oy, wy in ((0, 1.0 - fy), (1, fy)):
                if 0 <= ix + ox < k and 0 <= iy + oy < k:
                    ker[iy + oy, ix + ox] += wx * wy
    s = float(ker.sum())
    return ker / max(s, 1e-6)


def _disk_bokeh_kernel(radius: float) -> np.ndarray:
    """Anti-aliased circular optical defocus disk PSF."""
    r = max(1, int(math.ceil(radius)) + 1)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    dist = np.hypot(xx, yy)
    # Soft 0.7 px anti-aliased disk edge
    ker = np.clip((radius + 0.35 - dist) / 0.7, 0.0, 1.0)
    return ker / max(float(ker.sum()), 1e-6)


def _apply_lateral_ca(rgb: np.ndarray, strength_px: float) -> np.ndarray:
    """Subtle smartphone lens lateral chromatic aberration (radial R/B edge shift)."""
    if strength_px <= 1e-4:
        return rgb
    h, w = rgb.shape[:2]
    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    scale_r = 1.0 + strength_px / max(cx, cy)
    scale_b = 1.0 - strength_px / max(cx, cy)
    out = rgb.copy()
    out[:, :, 0] = cv2.remap(rgb[:, :, 0], (xx - cx) * scale_r + cx, (yy - cy) * scale_r + cy,
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out[:, :, 2] = cv2.remap(rgb[:, :, 2], (xx - cx) * scale_b + cx, (yy - cy) * scale_b + cy,
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


def _filmic_phone_tonemap(lin: np.ndarray) -> np.ndarray:
    """Photographic filmic/AgX-style highlight rolloff + exact sRGB OETF.

    Avoids harsh white clipping while preserving crisp printed ink contrast
    and natural midtone saturation matching real smartphone photos.
    """
    # Gentle cross-channel desaturation only on bright specular highlights (> 0.85 linear)
    lum = (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2])[..., None]
    hi_t = np.clip((lum - 0.85) / 2.2, 0.0, 0.42)
    x = np.maximum(lin * (1.0 - hi_t) + lum * hi_t, 0.0)
    # Filmic S-curve with clean shadow anchor and crisp midtone punch
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    mapped = np.clip(mapped, 0.0, 1.0)
    # Slight midtone contrast shaping (matches AgX Medium High Contrast look)
    mapped = np.clip((mapped ** 1.06), 0.0, 1.0)
    # Exact sRGB OETF
    srgb = np.where(mapped <= 0.0031308, mapped * 12.92, 1.055 * (mapped ** (1.0 / 2.4)) - 0.055)
    return np.clip(srgb, 0.0, 1.0)


def compute_meter_gain(clean_lin: np.ndarray) -> float:
    """Center-weighted auto-exposure metering gain from a scene's clean linear EXR."""
    h, w = clean_lin.shape[:2]
    # Weight center 75% higher (like a phone camera metering on the cash pile)
    crop = clean_lin[h // 8: 7 * h // 8, w // 8: 7 * w // 8]
    lum = 0.2126 * crop[..., 0] + 0.7152 * crop[..., 1] + 0.0722 * crop[..., 2]
    p94 = float(np.percentile(lum, 94.0))
    p50 = float(np.percentile(lum, 50.0))
    # Calibrated so unprinted cotton paper sits naturally around sRGB 205-225 without washing out ink
    ref = max(p94, p50 * 2.1, 0.14)
    return float(np.clip(0.70 / ref, 0.30, 3.2))


def smartphone_isp(
    lin_rgb: np.ndarray,
    meter_gain: float,
    isp_mode: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    """Run calibrated linear-light smartphone camera ISP on a scene-referred EXR."""
    params: dict = {"isp_mode": isp_mode, "jpeg_quality": int(rng.integers(89, 95))}

    # 1. Exposure metering + optional intentional underexposure in linear light.
    # Note: 'low_light' already uses a physically dim 3D Cycles EXR (dim_evening),
    # whereas 'dim_motion' reuses the bright clean EXR and needs full EV drop here.
    ev = float(rng.uniform(-0.14, 0.14))
    if isp_mode == "low_light":
        ev = float(rng.uniform(-0.35, 0.25))
    elif isp_mode == "dim_motion":
        ev = float(rng.uniform(-1.35, -0.75))
    gain = meter_gain * (2.0 ** ev)
    a = lin_rgb * gain
    params["ev_offset"] = round(ev, 3)

    # 2. Linear-light residual white-balance gain (mild natural scatter, stronger for white_balance)
    if isp_mode == "white_balance":
        shift = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.06, 0.15))
        wb = np.array([1.0 + shift, 1.0, 1.0 - shift], dtype=np.float32)
        params["wb_shift_linear"] = round(shift, 4)
    else:
        shift = float(rng.uniform(-0.022, 0.022))
        wb = np.array([1.0 + shift, 1.0, 1.0 - shift], dtype=np.float32)
    a = a * wb[None, None, :]

    # 3. Linear-light optical PSF (motion shake or circular bokeh defocus)
    if isp_mode in ("motion", "dim_motion"):
        length = float(rng.uniform(3.5, 8.2))
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        ker = _motion_kernel(length, angle)
        a = cv2.filter2D(a, -1, ker, borderType=cv2.BORDER_REPLICATE)
        params.update(motion_length_px=round(length, 2), motion_angle_deg=round(math.degrees(angle), 1))
    elif isp_mode == "defocus":
        radius = float(rng.uniform(1.15, 2.45))
        ker = _disk_bokeh_kernel(radius)
        a = cv2.filter2D(a, -1, ker, borderType=cv2.BORDER_REPLICATE)
        params["defocus_radius_px"] = round(radius, 2)

    # 4. Subtle real phone-lens vignetting & micro lateral CA in linear light
    h, w = a.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    r2 = ((xx / (w - 1) - 0.5) * 2.0) ** 2 + ((yy / (h - 1) - 0.5) * 2.0) ** 2
    vig_k = float(rng.uniform(0.04, 0.11))
    a = a * np.maximum(0.65, 1.0 - vig_k * r2)[..., None]
    ca_px = float(rng.uniform(0.15, 0.38))
    a = _apply_lateral_ca(a, ca_px)
    params.update(vignette_k=round(vig_k, 3), lateral_ca_px=round(ca_px, 2))

    # 5. Physical CMOS photon shot noise + read noise in linear light
    if isp_mode in ("low_light", "dim_motion"):
        shot_k = float(rng.uniform(0.0014, 0.0032))
        read_sig = float(rng.uniform(0.008, 0.017))
    else:
        shot_k = float(rng.uniform(0.00014, 0.00038))
        read_sig = float(rng.uniform(0.0018, 0.0040))
    sigma = np.sqrt(np.maximum(a, 0.0) * shot_k + read_sig * read_sig)
    a = np.maximum(a + rng.normal(0.0, 1.0, a.shape).astype(np.float32) * sigma, 0.0)
    params.update(shot_noise_k=round(shot_k, 5), read_noise_sigma=round(read_sig, 4))

    # 6. Photographic filmic tone curve + exact sRGB OETF
    srgb = _filmic_phone_tonemap(a)

    # 7. Subtle smartphone ISP micro-sharpening on non-blurred shots
    if isp_mode not in ("motion", "dim_motion", "defocus"):
        blur = cv2.GaussianBlur(srgb, (0, 0), 0.85)
        srgb = np.clip(srgb + 0.18 * (srgb - blur), 0.0, 1.0)

    if isp_mode == "compression":
        params["jpeg_quality"] = int(rng.integers(16, 36))

    u8 = np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)
    return u8, params


# ---------------------------------------------------------------------------
# Overlay Sheets & Dataset Audit
# ---------------------------------------------------------------------------

def _draw_overlay(rgb: np.ndarray, notes: list[dict], title: str) -> Image.Image:
    im = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(im)
    colors = [(40, 235, 90), (60, 190, 255), (255, 210, 45), (255, 95, 195), (170, 120, 255), (255, 130, 50)]
    for n in notes:
        idx = int(n["instance"])
        col = colors[idx % len(colors)]
        pts = [(float(n[f"x{i}"]), float(n[f"y{i}"])) for i in range(1, 5)]
        for i in range(4):
            draw.line([pts[i], pts[(i + 1) % 4]], fill=col, width=2)
        for i, (px, py) in enumerate(pts):
            vis_c = int(n[f"visible{i+1}"])
            r = 4 if vis_c else 3
            draw.ellipse([px - r, py - r, px + r, py + r], fill=col if vis_c else (235, 50, 50))
        cx = sum(p[0] for p in pts) / 4.0
        cy = sum(p[1] for p in pts) / 4.0
        vf = n.get("visible_fraction")
        tag = f"#{idx} {n['denom']}{n['side'][0]}" + (f" {round(vf*100)}%" if vf is not None else "")
        draw.rectangle([cx - 38, cy - 8, cx + 44, cy + 8], fill=(15, 15, 15))
        draw.text((cx - 35, cy - 6), tag, fill=col)
    draw.rectangle([0, 0, 640, 18], fill=(15, 15, 15))
    draw.text((6, 3), title, fill=(240, 240, 240))
    return im


def _make_contact_sheet(tiles: list[Image.Image], cols: int, out_path: Path, tile_w: int = 320, tile_h: int = 240):
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (24, 24, 24))
    for i, im in enumerate(tiles):
        thumb = im.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        sheet.paste(thumb, ((i % cols) * tile_w, (i // cols) * tile_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=90)


def _git_revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def export_tier(bases_root: Path, out_root: Path, tier: str, allow_partial: bool = False):
    src_tier = bases_root / tier
    rec_dir = src_tier / "records"
    assets_dir = bases_root / "assets"
    catalog = load_catalog(assets_dir)
    spec_lookup = {s["specimen_id"]: s for s in catalog["specimens"]}

    plan_path = src_tier / "plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(f"Missing {plan_path}; run realistic_scenes.py first.")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    expected_ids = plan["layout_ids"] if "layout_ids" in plan else [l["base_id"] for l in plan["layouts"]]

    records = []
    missing = []
    for bid in expected_ids:
        rp = rec_dir / f"{bid}.json"
        if rp.is_file():
            records.append(json.loads(rp.read_text(encoding="utf-8")))
        else:
            missing.append(bid)
    if missing and not allow_partial:
        raise RuntimeError(f"Incomplete {tier} renders: missing {len(missing)}/{len(expected_ids)} layouts (first: {missing[:3]}). Pass --allow-partial to preview.")
    if not records:
        raise RuntimeError(f"No rendered layout records found in {rec_dir}")

    dest = out_root / tier
    img_dir = dest / "images"
    ov_dir = dest / "overlays"
    img_dir.mkdir(parents=True, exist_ok=True)
    ov_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale images if regenerating cleanly
    for old in img_dir.glob("*.jpg"):
        old.unlink()

    cond_rows = []
    label_rows = []
    meta_rows = []

    sheet_buckets: dict[str, list[Image.Image]] = defaultdict(list)
    clean_pile_tiles: list[Image.Image] = []

    for rec in records:
        base_id = rec["base_id"]
        family = rec["family"]
        seed = int(rec["seed"])

        # Compute one consistent auto-exposure metering gain per base_id from its clean view!
        clean_exr = rec["views"][0]["exr_file"]
        clean_lin = _read_exr_linear_rgb(src_tier / clean_exr)
        meter_gain = compute_meter_gain(clean_lin)
        exr_cache = {clean_exr: clean_lin}

        for v_idx, view in enumerate(rec["views"]):
            exr_rel = view["exr_file"]
            if exr_rel not in exr_cache:
                exr_cache[exr_rel] = _read_exr_linear_rgb(src_tier / exr_rel)
            lin = exr_cache[exr_rel]

            vtag = view["view_tag"]
            condition = view["condition"]
            isp_mode = view["isp"]
            eff_seed = seed * 37 + v_idx * 13 + 7
            rng = np.random.default_rng(eff_seed)
            rgb, isp_params = smartphone_isp(lin, meter_gain, isp_mode, rng)

            fname = f"{base_id}_{vtag}.jpg"
            Image.fromarray(rgb).save(img_dir / fname, format="JPEG", quality=isp_params["jpeg_quality"])

            params_full = {
                **isp_params,
                "surface": rec["surface"],
                "lighting": view.get("lighting", {}),
                "camera": rec.get("camera", {}),
                "samples": rec.get("samples"),
            }
            cond_rows.append({
                "file": fname,
                "base_id": base_id,
                "condition": condition,
                "family": family,
                "surface": rec["surface"],
                "overlap_band": rec["overlap_band"],
                "pile_archetype": rec["pile_archetype"],
                "effect_seed": eff_seed,
                "parameters": json.dumps(params_full, sort_keys=True),
            })

            notes = view["notes"] if family == "matched50100" else rec.get("notes", [])
            overlay_notes = []
            for n in notes:
                q = n["quad_xy"]
                vc = n["visible_corners"]
                lrow = {
                    "file": fname,
                    "base_id": base_id,
                    "condition": condition,
                    "instance": n["instance"],
                    "denom": n["denom"],
                    "side": n["side"],
                    "x1": q[0], "y1": q[1], "x2": q[2], "y2": q[3],
                    "x3": q[4], "y3": q[5], "x4": q[6], "y4": q[7],
                    "visible1": vc[0], "visible2": vc[1], "visible3": vc[2], "visible4": vc[3],
                }
                label_rows.append(lrow)
                overlay_notes.append({**lrow, "visible_fraction": n.get("visible_fraction")})

                sp = spec_lookup.get(n["specimen_id"], {})
                meta_rows.append({
                    "file": fname,
                    "base_id": base_id,
                    "condition": condition,
                    "family": family,
                    "instance": n["instance"],
                    "denom": n["denom"],
                    "side": n["side"],
                    "specimen_id": n["specimen_id"],
                    "is_reference_template": int(bool(sp.get("is_reference_template", True))),
                    "specimen_source": sp.get("source_rel", ""),
                    "stack_depth": n["stack_depth"],
                    "visible_fraction": n["visible_fraction"],
                    "occluded_fraction": n["occluded_fraction"],
                    "occluded_by": json.dumps(n["occluded_by"], sort_keys=True),
                    "border_visible_fraction": n["border_visible_fraction"],
                    "quad_mask_iou": n["quad_mask_iou"],
                    "numerals_visible": n["numerals_visible"],
                    "numerals_total": n["numerals_total"],
                    "numeral_vis_fractions": json.dumps(n["numeral_vis_fractions"]),
                    "crease_style": n["crease_style"],
                    "wear": n["wear"],
                    "surface": rec["surface"],
                    "lighting_rig": view.get("rig", ""),
                    "overlap_band": rec["overlap_band"],
                    "pile_archetype": rec["pile_archetype"],
                    "state_50_100": view.get("state_50_100", ""),
                    "slot_name": view.get("slot_name", ""),
                    "target_numeral_idx": view.get("target_numeral_idx", ""),
                })

            # Collect representative tiles for visual verification contact sheets
            if family == "piles" and v_idx == 0:
                title = f"{base_id} | {rec['pile_archetype']} ({rec['surface']})"
                sheet_buckets["piles_overlay"].append(_draw_overlay(rgb, overlay_notes, title))
                clean_pile_tiles.append(Image.fromarray(rgb))
            elif family == "piles" and v_idx == 1:
                title = f"{base_id} [{condition}] | {rec['pile_archetype']}"
                sheet_buckets["piles_degraded"].append(Image.fromarray(rgb))
            elif family == "single" and v_idx == 0 and len(sheet_buckets["single_overlay"]) < 24:
                sheet_buckets["single_overlay"].append(_draw_overlay(rgb, overlay_notes, f"{base_id} | {rec['surface']}"))
            elif family == "matched50100" and len(sheet_buckets["matched50100_overlay"]) < 24:
                title = f"{base_id} | {view['denom']} {view['state_50_100']} [{condition}]"
                sheet_buckets["matched50100_overlay"].append(_draw_overlay(rgb, overlay_notes, title))
            elif family == "negative" and len(sheet_buckets["negative_clean"]) < 24:
                sheet_buckets["negative_clean"].append(_draw_overlay(rgb, [], f"{base_id} [{vtag}] | {rec['surface']}"))

    # Write CSV files cleanly
    cond_fields = ["file", "base_id", "condition", "family", "surface", "overlap_band", "pile_archetype", "effect_seed", "parameters"]
    label_fields = ["file", "base_id", "condition", "instance", "denom", "side",
                    "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4",
                    "visible1", "visible2", "visible3", "visible4"]
    meta_fields = [
        "file", "base_id", "condition", "family", "instance", "denom", "side",
        "specimen_id", "is_reference_template", "specimen_source", "stack_depth",
        "visible_fraction", "occluded_fraction", "occluded_by", "border_visible_fraction",
        "quad_mask_iou", "numerals_visible", "numerals_total", "numeral_vis_fractions",
        "crease_style", "wear", "surface", "lighting_rig", "overlap_band", "pile_archetype",
        "state_50_100", "slot_name", "target_numeral_idx",
    ]
    for path, fields, rows in (
        (dest / "conditions.csv", cond_fields, cond_rows),
        (dest / "labels.csv", label_fields, label_rows),
        (dest / "metadata.csv", meta_fields, meta_rows),
    ):
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    # Save visual contact sheets
    _make_contact_sheet(clean_pile_tiles[:24], cols=4, out_path=ov_dir / "piles_clean_realism.jpg")
    _make_contact_sheet(sheet_buckets["piles_overlay"][:24], cols=4, out_path=ov_dir / "piles_quad_overlays.jpg")
    _make_contact_sheet(sheet_buckets["piles_degraded"][:24], cols=4, out_path=ov_dir / "piles_degraded_realism.jpg")
    _make_contact_sheet(sheet_buckets["single_overlay"][:24], cols=4, out_path=ov_dir / "single_overlays.jpg")
    _make_contact_sheet(sheet_buckets["matched50100_overlay"][:24], cols=4, out_path=ov_dir / "matched50100_overlays.jpg")
    _make_contact_sheet(sheet_buckets["negative_clean"][:24], cols=4, out_path=ov_dir / "negative_scenes.jpg")

    # Automated strict audit using the official research.corpus.load_export() judge loader!
    from research.corpus import load_export
    cases = load_export(dest)
    pix_hashes = set()
    dup_pixels = 0
    for c in cases:
        h = hashlib.sha256(c.pixels()).digest()
        if h in pix_hashes:
            dup_pixels += 1
        pix_hashes.add(h)

    # Summary statistics & provenance manifest
    by_family_groups = Counter(r["family"] for r in records)
    by_band_groups = Counter(r["overlap_band"] for r in records if r["family"] == "piles")
    by_arch_groups = Counter(r["pile_archetype"] for r in records if r["family"] == "piles")
    by_cond_images = Counter(r["condition"] for r in cond_rows)
    by_denom_notes = Counter(r["denom"] for r in label_rows)
    alt_frac = (sum(1 for r in meta_rows if r["is_reference_template"] == 0) / max(len(meta_rows), 1))
    min_quad_iou = min((r["quad_mask_iou"] for r in meta_rows), default=1.0)
    min_numerals = min((r["numerals_visible"] for r in meta_rows), default=0)

    # Check matched 50/100 occluded-area balance between numeral_occluded vs artwork_occluded
    m_occ = defaultdict(list)
    for r in meta_rows:
        if r["family"] == "matched50100" and r["condition"] == "clean":
            m_occ[r["state_50_100"]].append(r["occluded_fraction"])
    matched_balance = {k: round(float(np.mean(v)), 4) for k, v in m_occ.items()}

    report = {
        "tier": tier,
        "git_revision": _git_revision(),
        "complete": len(missing) == 0,
        "layouts": len(records),
        "images": len(cases),
        "notes": len(label_rows),
        "duplicate_pixel_images": dup_pixels,
        "judge_load_export_passed": True,
        "by_family_layouts": dict(by_family_groups),
        "piles_by_band_layouts": dict(by_band_groups),
        "piles_by_archetype_layouts": dict(by_arch_groups),
        "images_by_condition": dict(by_cond_images),
        "notes_by_denom": {str(d): by_denom_notes[d] for d in DENOMS},
        "alternate_specimen_note_fraction": round(alt_frac, 4),
        "min_quad_mask_iou": round(min_quad_iou, 4),
        "min_readable_numerals_per_note": int(min_numerals),
        "matched_50_100_mean_occlusion_by_state": matched_balance,
    }
    (dest / "verify_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Full manifest with provenance & licenses
    used_specs = sorted({r["specimen_id"] for r in meta_rows})
    manifest = {
        "dataset": f"realistic-v1/{tier}",
        "summary": report,
        "specimens_used": [spec_lookup[sid] for sid in used_specs if sid in spec_lookup],
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bases", type=Path, default=ROOT / "data/synthetic/realistic-v1-bases")
    parser.add_argument("--out", type=Path, default=ROOT / "data/synthetic/realistic-v1")
    parser.add_argument("--tier", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    export_tier(args.bases.resolve(), args.out.resolve(), args.tier, allow_partial=args.allow_partial)


if __name__ == "__main__":
    main()
