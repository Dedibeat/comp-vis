"""Asset preparation, specimen calibration, procedural props, and numeral maps.

Top-level constants and catalog loaders use only stdlib so Blender's bundled
Python can import them directly. Running this module with the project ``.venv``
prepares calibrated specimen textures, thermal receipts, and plastic cards under
``<out>/assets/``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DENOMS = (1, 5, 10, 20, 50, 100, 500, 1000, 5000, 10000, 20000)

# Real physical cotton banknote paper reflectance target in linear sRGB (p97 luminance).
TARGET_PAPER_LINEAR = 0.78

# Scans in data/real/images/ that have visible scanner artifacts or non-flat borders.
EXCLUDED_ALT_SCANS = {
    "1_front_scan_1.jpg",   # dark scanner corner at bottom right
}

# Verified normalized UV bounding boxes (u0, v0, u1, v1) with u left->right,
# v bottom->top, covering the three primary printed numeral regions per side.
NUMERAL_UV_BOXES: dict[tuple[int | None, str], list[tuple[float, float, float, float]]] = {
    (None, "front"): [
        (0.11, 0.77, 0.27, 0.92),  # top-left Arabic numeral
        (0.14, 0.07, 0.30, 0.25),  # bottom-left Mongolian numeral
        (0.74, 0.75, 0.94, 0.92),  # top-right Mongolian numeral
    ],
    (None, "back"): [
        (0.05, 0.72, 0.23, 0.89),  # top-left Mongolian numeral
        (0.05, 0.07, 0.22, 0.26),  # bottom-left Arabic numeral
        (0.87, 0.54, 0.97, 0.91),  # right-edge vertical Arabic numeral
    ],
    (1, "front"): [
        (0.13, 0.76, 0.24, 0.91),
        (0.73, 0.08, 0.87, 0.25),
        (0.84, 0.66, 0.96, 0.81),
    ],
    (1, "back"): [
        (0.02, 0.72, 0.16, 0.93),
        (0.04, 0.08, 0.16, 0.28),
        (0.88, 0.74, 0.97, 0.92),
    ],
    (20000, "back"): [
        (0.05, 0.70, 0.24, 0.88),
        (0.05, 0.06, 0.23, 0.26),
        (0.87, 0.44, 0.97, 0.90),
    ],
}

# Matched 50/100 occluder pairs: each slot slides the exact same receipt edge
# laterally along the SAME long border (never hiding a corner) so both states
# match occluded area and perimeter intrusion while isolating numeral vs artwork.
# Tuple fields: (slot_name, edge, numeral_idx, numeral_center_u, artwork_center_u, intrude_v_frac, span_u_frac)
MATCHED_50_100_SLOTS = {
    "front": [
        # Top edge: top-left Arabic numeral (u~0.19) vs shared Soyombo/crown border (u~0.52)
        ("front_top_left", "top", 0, 0.19, 0.52, 0.30, 0.22),
        # Bottom edge: bottom-left Mongolian numeral (u~0.22) vs shared serial/lower-mid (u~0.52)
        ("front_bottom_left", "bottom", 1, 0.22, 0.52, 0.30, 0.22),
        # Top edge: top-right Mongolian numeral (u~0.83) vs shared portrait/top-mid (u~0.48)
        ("front_top_right", "top", 2, 0.83, 0.48, 0.30, 0.24),
    ],
    "back": [
        # Top edge: top-left numeral (u~0.14) vs shared mountain/top border (u~0.55)
        ("back_top_left", "top", 0, 0.14, 0.55, 0.32, 0.23),
        # Bottom edge: bottom-left numeral (u~0.14) vs shared grazing horses (u~0.64)
        ("back_bottom_left", "bottom", 1, 0.14, 0.64, 0.32, 0.23),
        # Right edge (vertical): vertical numeral (v~0.73) vs lower-right horse/border (v~0.25)
        ("back_right_vertical", "right", 2, 0.73, 0.25, 0.17, 0.38),
    ],
}


def numeral_boxes(denom: int, side: str) -> list[tuple[float, float, float, float]]:
    return NUMERAL_UV_BOXES.get((denom, side), NUMERAL_UV_BOXES[(None, side)])


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _srgb_to_linear(x):
    import numpy as np
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(x):
    import numpy as np
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def calibrate_scan_to_cotton(src_path: Path, dst_path: Path, max_width: int = 1400) -> dict:
    """Normalize a flat banknote scan's unprinted paper white point in linear light.

    Fixes dark scans (like 1000_front at p95~170) and clipped scans (p95=255)
    so every specimen has physically consistent cotton paper diffuse albedo
    while preserving its true ink hues, contrast, and handling patina.
    """
    import numpy as np
    from PIL import Image

    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        if rgb.width > max_width:
            new_h = max(1, round(rgb.height * max_width / rgb.width))
            rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0

    lin = _srgb_to_linear(arr)
    # Luminance of bright unprinted paper margins (p97 resists white dust specks).
    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    p97 = float(np.percentile(lum, 97.0))
    scale = TARGET_PAPER_LINEAR / max(p97, 0.15)
    # Clamp gain so dim scans are recovered smoothly without amplifying JPEG noise wildly.
    scale = float(np.clip(scale, 0.72, 1.95))
    lin_cal = lin * scale
    # Soft highlight rolloff above 0.86 linear so printed bright details never clip harshly.
    over = np.maximum(lin_cal - 0.86, 0.0)
    lin_cal = np.where(lin_cal > 0.86, 0.86 + 0.13 * (1.0 - np.exp(-over / 0.13)), lin_cal)

    srgb_out = np.clip(np.round(_linear_to_srgb(lin_cal) * 255.0), 0, 255).astype(np.uint8)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(srgb_out).save(dst_path, quality=95, subsampling=0)
    return {
        "width": int(srgb_out.shape[1]),
        "height": int(srgb_out.shape[0]),
        "raw_p97_linear": round(p97, 4),
        "white_scale": round(scale, 4),
    }


def _load_font(size: int, mono: bool = False, bold: bool = False):
    from PIL import ImageFont

    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        ]
        if mono
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        ]
    )
    for p in candidates:
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def generate_receipt_textures(out_dir: Path, count: int = 10) -> list[dict]:
    """Generate crisp, authentic-looking Mongolian thermal paper receipt textures."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    out_dir.mkdir(parents=True, exist_ok=True)
    stores = [
        ("NOMIN SUPERMARKET", "SUKHBAATAR DIST. BRANCH #14", "TIN: 5012847"),
        ("CU MONGOLIA", "PEACE AVENUE #208, UB", "TIN: 6182934"),
        ("GS25 ULAANBAATAR", "BAYANGOL DIST. KHOROO 4", "TIN: 6294102"),
        ("EMART CHINGGIS", "KHAN-UUL DIST. #03", "TIN: 5839104"),
        ("ORGIL MARKET", "ZAMYN-UUD PLAZA #07", "TIN: 5421098"),
        ("TOM N TOMS COFFEE", "CENTRAL TOWER 1F", "TIN: 5912340"),
        ("MINII DELGUUR", "CHINGELTEI DIST. #19", "TIN: 5190821"),
        ("GOOD PRICE MARKET", "SHANGRI-LA MALL B1", "TIN: 6048192"),
        ("MONOS PHARMACY", "ENKHTAIVAN AVE #41", "TIN: 5349810"),
        ("SANSAR SUPERMARKET", "BAYANZURKH DIST. #11", "TIN: 5271894"),
    ]
    item_pool = [
        ("MILK 1L", 4500), ("BREAD WHITE", 2800), ("WATER 500ML", 1500),
        ("COFFEE AMERICANO", 6500), ("GREEN TEA", 3200), ("YOGURT 200G", 2500),
        ("BAG FEE", 100), ("PLASTIC BAG", 50), ("GUM PACK", 1000),
        ("CHOCOLATE BAR", 5000), ("NOODLE CUP", 3500), ("JUICE 1L", 5500),
        ("BUTTER 200G", 10000), ("CHEESE SLICE", 8500), ("EGGS 10PC", 7500),
        ("APPLE 1KG", 9000), ("BANANA 500G", 4000), ("SNACK CHIPS", 4500),
        ("SOAP BAR", 2000), ("NAPKIN PACK", 3000), ("CAKE SLICE", 12000),
        ("DISCOUNT COUPON", -500), ("MINERAL WATER", 1000), ("CANDY 50G", 500),
    ]
    records = []
    for idx in range(count):
        rng = np.random.default_rng(4200 + idx)
        W, H = 560, 920
        base_tone = rng.uniform(222, 236)
        tint = np.array([base_tone, base_tone - rng.uniform(1, 5), base_tone - rng.uniform(4, 11)])
        paper = np.broadcast_to(tint, (H, W, 3)).astype(np.float32).copy()
        # Subtle thermal paper grain and slight aged roll shading.
        paper += rng.normal(0, 2.2, (H, W, 3))
        yy = np.linspace(0, 1, H)[:, None, None]
        paper -= 6.0 * np.sin(yy * math.pi * rng.uniform(2, 4))
        img = Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(img)

        f_title = _load_font(28, mono=True, bold=True)
        f_med = _load_font(20, mono=True, bold=False)
        f_bold = _load_font(22, mono=True, bold=True)
        f_small = _load_font(16, mono=True, bold=False)
        ink_lvl = int(rng.integers(32, 68))
        ink = (ink_lvl, ink_lvl + 2, ink_lvl + 6)
        ink_soft = (ink_lvl + 35, ink_lvl + 37, ink_lvl + 40)

        store, addr, tin = stores[idx % len(stores)]
        y = 32
        draw.text((W // 2, y), store, fill=ink, font=f_title, anchor="ma")
        y += 38
        draw.text((W // 2, y), addr, fill=ink_soft, font=f_small, anchor="ma")
        y += 24
        draw.text((W // 2, y), tin, fill=ink_soft, font=f_small, anchor="ma")
        y += 28
        draw.text((28, y), f"DATE: 2026-11-{10 + idx:02d}  {9 + idx:02d}:{12 + 3*idx:02d}", fill=ink_soft, font=f_small)
        draw.text((W - 28, y), f"POS #{1 + idx % 5}", fill=ink_soft, font=f_small, anchor="ra")
        y += 24
        draw.text((28, y), "-" * 42, fill=ink_soft, font=f_med)
        y += 26

        n_items = int(rng.integers(5, 9))
        chosen = rng.choice(len(item_pool), size=n_items, replace=False)
        total = 0
        for ci in chosen:
            label, price = item_pool[int(ci)]
            qty = int(rng.integers(1, 3)) if price > 0 else 1
            sub = price * qty
            total += sub
            draw.text((28, y), f"{label[:20]:<20s} x{qty}", fill=ink, font=f_med)
            draw.text((W - 28, y), f"{sub:,}", fill=ink, font=f_med, anchor="ra")
            y += 28

        # Intentionally include prominent price numbers (50, 100, 500, 1000, 5000, 10000, 20000)
        # so thermal receipts act as genuine hard distractors for numeral/OCR detectors.
        total = max(total, 1000)
        cash_opts = [5000, 10000, 20000, 50000]
        cash = next((c for c in cash_opts if c >= total), ((total // 5000) + 1) * 5000)
        change = cash - total
        vat = round(total / 11)

        y += 6
        draw.text((28, y), "=" * 42, fill=ink, font=f_med)
        y += 28
        draw.text((28, y), "TOTAL MNT", fill=ink, font=f_bold)
        draw.text((W - 28, y), f"{total:,}", fill=ink, font=f_bold, anchor="ra")
        y += 32
        draw.text((28, y), "VAT 10%", fill=ink_soft, font=f_med)
        draw.text((W - 28, y), f"{vat:,}", fill=ink_soft, font=f_med, anchor="ra")
        y += 26
        draw.text((28, y), "CASH TENDERED", fill=ink, font=f_med)
        draw.text((W - 28, y), f"{cash:,}", fill=ink, font=f_med, anchor="ra")
        y += 26
        draw.text((28, y), "CHANGE", fill=ink, font=f_med)
        draw.text((W - 28, y), f"{change:,}", fill=ink, font=f_med, anchor="ra")
        y += 32
        draw.text((28, y), "-" * 42, fill=ink_soft, font=f_med)
        y += 24

        # Authentic eBarimt-style QR code + lottery number block
        draw.text((28, y), "eBarimt LOTTERY:", fill=ink_soft, font=f_small)
        draw.text((28, y + 22), f"AB {rng.integers(10000000, 99999999)}", fill=ink, font=f_bold)
        draw.text((28, y + 52), f"DDTD: {rng.integers(100000000, 999999999)}", fill=ink_soft, font=f_small)
        draw.text((28, y + 76), "REF: 50 / 100 / 500", fill=ink_soft, font=f_small)
        qr_n = 21
        cell = 6
        qx0, qy0 = W - 28 - qr_n * cell, y
        qr = rng.random((qr_n, qr_n)) < 0.48
        # Finder squares in three corners
        for fy, fx in ((0, 0), (0, qr_n - 7), (qr_n - 7, 0)):
            qr[fy:fy + 7, fx:fx + 7] = True
            qr[fy + 1:fy + 6, fx + 1:fx + 6] = False
            qr[fy + 2:fy + 5, fx + 2:fx + 5] = True
        for r in range(qr_n):
            for c in range(qr_n):
                if qr[r, c]:
                    draw.rectangle([qx0 + c * cell, qy0 + r * cell,
                                    qx0 + (c + 1) * cell - 1, qy0 + (r + 1) * cell - 1], fill=ink)

        # 1D barcode near bottom
        by = H - 125
        bx = 55
        while bx < W - 55:
            bw = int(rng.integers(2, 7))
            if rng.random() < 0.55:
                draw.rectangle([bx, by, min(bx + bw, W - 55), by + 58], fill=ink)
            bx += bw + int(rng.integers(2, 5))
        draw.text((W // 2, H - 52), "THANK YOU / BAYARLALAA", fill=ink_soft, font=f_small, anchor="ma")

        # Slight thermal print head softness
        img = img.filter(ImageFilter.GaussianBlur(radius=0.35))
        fname = f"receipt_{idx:02d}.jpg"
        path = out_dir / fname
        img.save(path, quality=94)
        records.append({"id": f"receipt_{idx:02d}", "file": f"props/{fname}", "store": store})
    return records


def generate_card_textures(out_dir: Path, count: int = 8) -> list[dict]:
    """Generate realistic plastic bank, transit, and loyalty card textures."""
    import numpy as np
    from PIL import Image, ImageDraw

    out_dir.mkdir(parents=True, exist_ok=True)
    palettes = [
        ("U-MONEY", "SMART TRANSIT", (38, 118, 92), (18, 68, 56), (225, 240, 232)),      # green (like 10/500)
        ("STEPPE BANK", "DEBIT", (34, 66, 128), (18, 34, 76), (232, 238, 248)),          # blue (like 1000)
        ("NOMAD PAY", "CLASSIC", (118, 56, 116), (62, 26, 68), (242, 230, 244)),         # purple (like 100/5000)
        ("ALTAI GOLD", "REWARDS", (168, 128, 54), (108, 76, 28), (248, 240, 218)),       # gold/brown (like 50/10000)
        ("MONGOL CARD", "MEMBER", (148, 56, 52), (88, 28, 30), (246, 232, 228)),         # reddish (like 5/20)
        ("METRO PASS", "PREPAID", (112, 138, 62), (76, 54, 108), (240, 244, 224)),       # lime+purple (like 20000)
        ("UB LIBRARY", "ACCESS ID", (215, 212, 204), (186, 182, 174), (42, 46, 52)),     # light paper-like card
        ("KHURD CLUB", "PLATINUM", (46, 48, 54), (24, 26, 30), (220, 216, 206)),         # dark matte charcoal
    ]
    records = []
    W, H = 856, 540
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    u, v = xx / W, yy / H

    for idx in range(count):
        rng = np.random.default_rng(5300 + idx)
        brand, sub, c1, c2, fg = palettes[idx % len(palettes)]
        c1a, c2a = np.array(c1, np.float32), np.array(c2, np.float32)
        t = np.clip(0.55 * u + 0.45 * v + 0.12 * np.sin(6.0 * u - 4.0 * v), 0, 1)
        bg = c1a * (1 - t[..., None]) + c2a * t[..., None]
        # Subtle guilloche security wave lines
        wave = 0.5 + 0.5 * np.sin(42 * u + 14 * np.sin(9 * v + idx)) * np.cos(28 * v + 7 * u)
        bg += (wave[..., None] - 0.5) * 14.0
        bg += rng.normal(0, 1.5, bg.shape)
        img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(img)

        f_brand = _load_font(40, mono=False, bold=True)
        f_sub = _load_font(20, mono=False, bold=False)
        f_num = _load_font(34, mono=True, bold=True)
        f_sm = _load_font(18, mono=True, bold=False)

        draw.text((48, 42), brand, fill=fg, font=f_brand)
        draw.text((48, 92), sub, fill=fg, font=f_sub)

        # EMV metallic chip rectangle
        cx0, cy0, cx1, cy1 = 56, 175, 162, 256
        chip_col = (212, 186, 118) if idx % 2 == 0 else (196, 200, 206)
        draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=12, fill=chip_col, outline=(120, 104, 72), width=3)
        for lx in (cx0 + 34, cx1 - 34):
            draw.line([lx, cy0 + 8, lx, cy1 - 8], fill=(120, 104, 72), width=2)
        for ly in (cy0 + 27, cy1 - 27):
            draw.line([cx0 + 8, ly, cx1 - 8, ly], fill=(120, 104, 72), width=2)

        # Embossed card number (includes 50/100/5000 patterns to challenge OCR)
        groups = [
            f"{rng.integers(4000, 5999)}",
            f"{rng.choice([5010, 1000, 5000, 2000, 1050])}",
            f"{rng.integers(1000, 9999)}",
            f"{rng.integers(1000, 9999)}",
        ]
        draw.text((52, 305), "  ".join(groups), fill=fg, font=f_num)
        draw.text((54, 378), f"VALID THRU  0{1 + idx % 9}/29", fill=fg, font=f_sm)
        draw.text((54, 430), rng.choice(["B. BATBAYAR", "T. ENKHTUYA", "G. DORJ", "S. NARANTUYA"]), fill=fg, font=f_sub)

        # Overlapping circle emblem at bottom right
        draw.ellipse([W - 175, H - 125, W - 95, H - 45], fill=(210, 68, 54))
        draw.ellipse([W - 125, H - 125, W - 45, H - 45], fill=(230, 168, 48))

        fname = f"card_{idx:02d}.jpg"
        path = out_dir / fname
        img.save(path, quality=94)
        records.append({"id": f"card_{idx:02d}", "file": f"props/{fname}", "brand": brand})
    return records


def prepare_assets(out_root: Path, include_alt_specimens: bool = True) -> dict:
    """Build calibrated specimen textures, procedural props, and catalog.json."""
    assets_dir = out_root / "assets"
    spec_dir = assets_dir / "specimens"
    prop_dir = assets_dir / "props"
    spec_dir.mkdir(parents=True, exist_ok=True)
    prop_dir.mkdir(parents=True, exist_ok=True)

    specimens: list[dict] = []

    # 1. All 22 reference scans from data/templates/
    tpl_sources = {}
    with (ROOT / "data/templates/sources.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tpl_sources[row["file"]] = row

    for denom in DENOMS:
        for side in ("front", "back"):
            fname = f"{denom}_{side}.jpg"
            src = ROOT / "data/templates" / fname
            out_name = f"ref_{denom}_{side}.jpg"
            dst = spec_dir / out_name
            cal = calibrate_scan_to_cotton(src, dst)
            prov = tpl_sources.get(fname, {})
            specimens.append({
                "specimen_id": f"ref_{denom}_{side}",
                "denom": denom,
                "side": side,
                "is_reference_template": True,
                "file": f"specimens/{out_name}",
                "source_rel": f"data/templates/{fname}",
                "source_sha256": _sha256_file(src),
                "license": prov.get("license", ""),
                "author": prov.get("author", ""),
                "source_page": prov.get("source_page", ""),
                **cal,
            })

    # 2. Clean alternate physical specimen scans from data/real/images/ (different
    # serial numbers, wear, and print issues) — never exposed to detector.prepare().
    real_labels = ROOT / "data/real/labels.csv"
    real_dir = ROOT / "data/real/images"
    if include_alt_specimens and real_labels.is_file() and real_dir.is_dir():
        with real_labels.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["kind"] != "scan":
                    continue
                fname = row["file"]
                if fname in EXCLUDED_ALT_SCANS:
                    continue
                src = real_dir / fname
                if not src.is_file():
                    continue
                denom = int(row["denom"])
                side = row["side"]
                stem = Path(fname).stem
                out_name = f"alt_{stem}.jpg"
                dst = spec_dir / out_name
                cal = calibrate_scan_to_cotton(src, dst)
                specimens.append({
                    "specimen_id": f"alt_{stem}",
                    "denom": denom,
                    "side": side,
                    "is_reference_template": False,
                    "file": f"specimens/{out_name}",
                    "source_rel": f"data/real/images/{fname}",
                    "source_sha256": _sha256_file(src),
                    "license": row.get("license", ""),
                    "author": row.get("author", ""),
                    "source_page": row.get("source_page", ""),
                    **cal,
                })

    receipts = generate_receipt_textures(prop_dir, count=10)
    cards = generate_card_textures(prop_dir, count=8)

    # Index by (denom, side) for quick lookup
    by_key: dict[str, list[str]] = {}
    for s in specimens:
        key = f"{s['denom']}_{s['side']}"
        by_key.setdefault(key, []).append(s["specimen_id"])

    catalog = {
        "target_paper_linear": TARGET_PAPER_LINEAR,
        "include_alt_specimens": include_alt_specimens,
        "specimens": specimens,
        "by_denom_side": by_key,
        "receipts": receipts,
        "cards": cards,
    }
    (assets_dir / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    return catalog


def load_catalog(assets_dir: Path) -> dict:
    return json.loads((assets_dir / "catalog.json").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description="Prepare calibrated realistic benchmark assets.")
    parser.add_argument("--out", type=Path, default=ROOT / "data/synthetic/realistic-v1-bases",
                        help="Base directory where assets/ will be created")
    parser.add_argument("--templates-only", action="store_true",
                        help="Use only the 22 tracked reference scans (skip data/real/images)")
    args = parser.parse_args()
    cat = prepare_assets(args.out.resolve(), include_alt_specimens=not args.templates_only)
    n_ref = sum(1 for s in cat["specimens"] if s["is_reference_template"])
    n_alt = len(cat["specimens"]) - n_ref
    print(f"Prepared assets in {args.out / 'assets'}: "
          f"{n_ref} reference scans, {n_alt} alternate physical specimens, "
          f"{len(cat['receipts'])} receipts, {len(cat['cards'])} plastic cards.")


if __name__ == "__main__":
    main()
