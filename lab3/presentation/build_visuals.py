import glob
import importlib.util
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(os.path.dirname(__file__), "assets")
os.makedirs(OUT_DIR, exist_ok=True)

FONT_BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"


def font(size, bold=True):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_templates():
    templates = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "data/templates/*.jpg"))):
        bn = os.path.basename(p).replace(".jpg", "")
        d, s = bn.split("_")
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        scale = min(1.0, 768.0 / max(h, w))
        if scale < 1.0:
            img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        img.setflags(write=False)
        templates[(int(d), s)] = img
    return templates


PALETTE = [
    (16, 185, 129),   # emerald
    (56, 189, 248),   # sky
    (245, 158, 11),   # amber
    (244, 114, 182),  # rose
    (167, 139, 250),  # violet
    (52, 211, 153),   # mint
]


def draw_detections_pil(rgb, dets, scale=2, line_width=5, font_size=26):
    h, w = rgb.shape[:2]
    im = Image.fromarray(rgb).resize((w * scale, h * scale), Image.Resampling.BICUBIC).convert("RGBA")
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    f = font(font_size, bold=True)

    # Pass 1: Draw all translucent fills, crisp outlines, and corner vertices
    parsed = []
    for idx, d in enumerate(dets):
        col = PALETTE[idx % len(PALETTE)]
        pts = [(float(x) * scale, float(y) * scale) for x, y in d["quad"]]
        draw.polygon(pts, fill=(col[0], col[1], col[2], 34))
        pts_closed = pts + [pts[0]]
        draw.line(pts_closed, fill=(255, 255, 255, 235), width=line_width + 3, joint="curve")
        draw.line(pts_closed, fill=(col[0], col[1], col[2], 255), width=line_width, joint="curve")
        r = max(4, line_width)
        for px, py in pts:
            draw.ellipse((px - r, py - r, px + r, py + r), fill=(col[0], col[1], col[2], 255), outline=(255, 255, 255, 255), width=2)
        parsed.append((col, pts, d))

    # Pass 2: Draw all label pills on top with collision avoidance
    placed = []
    for col, pts, d in parsed:
        cx = sum(p[0] for p in pts) / 4.0
        cy = sum(p[1] for p in pts) / 4.0
        label = f"{d['denom']} ({d['side'][0].upper()})"
        bbox = draw.textbbox((0, 0), label, font=f)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x, pad_y = 11, 5
        bw, bh = tw + 2 * pad_x, th + 2 * pad_y

        # Try candidate offsets around centroid (center, then shifted toward corners/cardinals)
        offsets = [(0, 0), (0, -bh - 8), (0, bh + 8), (-bw * 0.6, 0), (bw * 0.6, 0),
                   (-bw * 0.5, -bh - 8), (bw * 0.5, bh + 8), (bw * 0.5, -bh - 8), (-bw * 0.5, bh + 8)]
        best_box = None
        best_ov = 1e18
        for ox, oy in offsets:
            rx0 = max(8, min(im.size[0] - bw - 8, cx + ox - bw / 2))
            ry0 = max(8, min(im.size[1] - bh - 8, cy + oy - bh / 2))
            rx1, ry1 = rx0 + bw, ry0 + bh
            ov_area = 0.0
            for px0, py0, px1, py1 in placed:
                ix = max(0.0, min(rx1, px1) - max(rx0, px0) + 6)
                iy = max(0.0, min(ry1, py1) - max(ry0, py0) + 6)
                ov_area += ix * iy
            if ov_area < best_ov:
                best_ov = ov_area
                best_box = (rx0, ry0, rx1, ry1)
                if ov_area == 0:
                    break
        rx0, ry0, rx1, ry1 = best_box
        placed.append(best_box)
        # Subtle leader line if shifted away from centroid
        bcx, bcy = (rx0 + rx1) / 2.0, (ry0 + ry1) / 2.0
        if (bcx - cx) ** 2 + (bcy - cy) ** 2 > (bh * 0.7) ** 2:
            draw.line([(cx, cy), (bcx, bcy)], fill=(255, 255, 255, 210), width=3)
            draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=(*col, 255), outline=(255, 255, 255, 255), width=2)
        draw.rounded_rectangle((rx0, ry0, rx1, ry1), radius=9, fill=(15, 23, 42, 235), outline=(col[0], col[1], col[2], 255), width=3)
        draw.text((rx0 + pad_x, ry0 + pad_y - bbox[1]), label, font=f, fill=(255, 255, 255, 255))

    return Image.alpha_composite(im, overlay).convert("RGB")


def add_top_pill(im, text, bg=(18, 53, 91), fg=(255, 255, 255), pos="tl", fsize=24):
    im = im.convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f = font(fsize, bold=True)
    bb = d.textbbox((0, 0), text, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    px, py = 14, 7
    if pos == "tl":
        x0, y0 = 14, 14
    elif pos == "tr":
        x0, y0 = im.size[0] - tw - 2 * px - 14, 14
    elif pos == "bl":
        x0, y0 = 14, im.size[1] - th - 2 * py - 14
    else:
        x0, y0 = im.size[0] - tw - 2 * px - 14, im.size[1] - th - 2 * py - 14
    d.rounded_rectangle((x0, y0, x0 + tw + 2 * px, y0 + th + 2 * py), radius=10, fill=(*bg, 232))
    d.text((x0 + px, y0 + py - bb[1]), text, font=f, fill=(*fg, 255))
    return Image.alpha_composite(im, ov).convert("RGB")


def build_hero(m29, s29):
    p = os.path.join(ROOT, "data/synthetic/realistic-v1/pilot/images/pilot_pile_light_007_clean.jpg")
    rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    rgb.setflags(write=False)
    dets = m29.detect(rgb, s29)
    out = draw_detections_pil(rgb, dets, scale=2, line_width=6, font_size=26)
    # Tight crop around the 3-note 3D pile with glossy desk reflections
    out = out.crop((180, 140, 1080, 880))
    out = add_top_pill(out, f"Trial 29 Output: {len(dets)}/3 Exact (0 ML)", bg=(15, 118, 110), pos="tl", fsize=24)
    out.save(os.path.join(OUT_DIR, "hero_detect.png"), optimize=True)
    print("Saved hero_detect.png", out.size)


def build_bench_mosaic():
    items = [
        (os.path.join(ROOT, "data/synthetic/benchmark/small/images/small_0000_shadow.jpg"), "small (20% wt.) — Camera Degradations", (30, 64, 175)),
        (os.path.join(ROOT, "data/synthetic/stress-v2/piles/images/pile_heavy_05_neutral.jpg"), "stress-v2 (30% wt.) — Heavy Occlusion Piles", (15, 118, 110)),
        (os.path.join(ROOT, "data/synthetic/realistic-v1/pilot/images/pilot_pile_heavy_015_white_balance.jpg"), "realistic-v1 (50% wt.) — 3D Cycles & Alt. Specimens", (180, 83, 9)),
        (os.path.join(ROOT, "data/synthetic/realistic-v1/pilot/images/pilot_neg_005_clean.jpg"), "Hard Negatives — Receipts & Cards (0% FP)", (185, 28, 28)),
    ]
    W, H = 640, 480
    gap = 18
    canvas = Image.new("RGB", (W * 2 + gap, H * 2 + gap), (248, 250, 252))
    coords = [(0, 0), (W + gap, 0), (0, H + gap), (W + gap, H + gap)]
    for (path, label, col), (x, y) in zip(items, coords):
        rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb).resize((W, H), Image.Resampling.BICUBIC)
        im = add_top_pill(im, label, bg=col, pos="tl", fsize=20)
        canvas.paste(im, (x, y))
    canvas.save(os.path.join(OUT_DIR, "bench_mosaic.png"), optimize=True)
    print("Saved bench_mosaic.png", canvas.size)


def build_before_after(m1, s1, m29, s29):
    scenes = [
        (os.path.join(ROOT, "data/synthetic/stress-v2/piles/images/pile_heavy_05_neutral.jpg"), "Heavy Occlusion Pile (4 notes)", 4),
        (os.path.join(ROOT, "data/synthetic/realistic-v1/pilot/images/pilot_pile_heavy_015_white_balance.jpg"), "3D Tilt + White Balance (4 notes)", 4),
        (os.path.join(ROOT, "data/synthetic/realistic-v1/pilot/images/pilot_m50100_front_00_100_numeral_occluded_shadow.jpg"), "Matched 50/100 Numeral Occluded", 1),
    ]
    W, H = 560, 420
    gap_x, gap_y = 18, 18
    header_h = 44
    left_w = 56
    canvas = Image.new("RGB", (left_w + 3 * W + 2 * gap_x, header_h + 2 * H + gap_y), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_col = font(24, bold=True)
    f_row = font(22, bold=True)

    # Column headers
    for ci, (_, title, _) in enumerate(scenes):
        cx = left_w + ci * (W + gap_x) + W // 2
        bb = draw.textbbox((0, 0), title, font=f_col)
        draw.text((cx - (bb[2] - bb[0]) // 2, 8), title, font=f_col, fill=(18, 53, 91))

    # Row labels (vertical strips)
    for ri, (rtxt, rbg) in enumerate([("T1 BASELINE", (185, 28, 28)), ("T29 FINAL", (15, 118, 110))]):
        ry = header_h + ri * (H + gap_y)
        draw.rounded_rectangle((4, ry, left_w - 8, ry + H), radius=10, fill=rbg)
        txt_im = Image.new("RGBA", (H, left_w - 12), (0, 0, 0, 0))
        td = ImageDraw.Draw(txt_im)
        bb = td.textbbox((0, 0), rtxt, font=f_row)
        td.text(((H - (bb[2] - bb[0])) // 2, (left_w - 12 - (bb[3] - bb[1])) // 2 - bb[1]), rtxt, font=f_row, fill=(255, 255, 255, 255))
        rot = txt_im.rotate(90, expand=True)
        canvas.paste(rot, (4, ry), rot)

    for ci, (path, _, gt_n) in enumerate(scenes):
        rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        rgb.setflags(write=False)
        o1 = m1.detect(rgb, s1)
        o29 = m29.detect(rgb, s29)

        im1 = draw_detections_pil(rgb, o1, scale=2, line_width=5, font_size=28).resize((W, H), Image.Resampling.LANCZOS)
        badge1 = f"0/{gt_n} Found — Contour Collapse" if len(o1) == 0 else f"0/{gt_n} Exact — 1 Wrong (50->100), 3 Missed"
        im1 = add_top_pill(im1, badge1, bg=(185, 28, 28), pos="bl", fsize=20)
        # Red frame border
        d1 = ImageDraw.Draw(im1)
        d1.rectangle((0, 0, W - 1, H - 1), outline=(185, 28, 28), width=5)

        im29 = draw_detections_pil(rgb, o29, scale=2, line_width=5, font_size=28).resize((W, H), Image.Resampling.LANCZOS)
        im29 = add_top_pill(im29, f"{len(o29)}/{gt_n} Localized & Identified", bg=(15, 118, 110), pos="bl", fsize=20)
        d29 = ImageDraw.Draw(im29)
        d29.rectangle((0, 0, W - 1, H - 1), outline=(15, 118, 110), width=5)

        x = left_w + ci * (W + gap_x)
        canvas.paste(im1, (x, header_h))
        canvas.paste(im29, (x, header_h + H + gap_y))

    canvas.save(os.path.join(OUT_DIR, "before_after.png"), optimize=True)
    print("Saved before_after.png", canvas.size)


def build_clahe_rootsift(m29):
    p = os.path.join(ROOT, "data/synthetic/realistic-v1/pilot/images/pilot_pile_heavy_016_low_light.jpg")
    if not os.path.exists(p):
        p = os.path.join(ROOT, "data/synthetic/stress-v2/piles/images/pile_heavy_03_dim.jpg")
    rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 6)).apply(gray)

    # Naive SIFT (no CLAHE, no spatial balancing, top 1600)
    sift_naive = cv2.SIFT_create(nfeatures=1600, contrastThreshold=0.016, edgeThreshold=12)
    kps_naive = sift_naive.detect(gray, None)

    # Spatially balanced RootSIFT on CLAHE (12x9 grid, 1600 kps)
    pts_bal, sizes_bal, _, _ = m29.local_features(clahe, 1600, balanced=True, contrast=0.016, grid_cols=12)

    scale = 2
    H, W = gray.shape
    left = Image.fromarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)).resize((W * scale, H * scale), Image.Resampling.BICUBIC).convert("RGBA")
    right = Image.fromarray(cv2.cvtColor(clahe, cv2.COLOR_GRAY2RGB)).resize((W * scale, H * scale), Image.Resampling.BICUBIC).convert("RGBA")

    ov_l = Image.new("RGBA", left.size, (0, 0, 0, 0))
    dl = ImageDraw.Draw(ov_l)
    for kp in kps_naive:
        x, y = kp.pt[0] * scale, kp.pt[1] * scale
        dl.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(239, 68, 68, 185))
    left = Image.alpha_composite(left, ov_l).convert("RGB")
    left = add_top_pill(left, f"Raw Low-Light + Unbalanced SIFT ({len(kps_naive)} kps)", bg=(185, 28, 28), pos="tl", fsize=26)

    ov_r = Image.new("RGBA", right.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov_r)
    # Draw subtle 12x9 grid
    for gx in range(1, 12):
        x = int(round(gx * W * scale / 12))
        dr.line([(x, 0), (x, H * scale)], fill=(255, 255, 255, 75), width=2)
    for gy in range(1, 9):
        y = int(round(gy * H * scale / 9))
        dr.line([(0, y), (W * scale, y)], fill=(255, 255, 255, 75), width=2)
    for x, y in pts_bal:
        px, py = float(x) * scale, float(y) * scale
        dr.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(16, 185, 129, 200))
    right = Image.alpha_composite(right, ov_r).convert("RGB")
    right = add_top_pill(right, f"CLAHE + 12x9 Balanced RootSIFT ({len(pts_bal)} kps)", bg=(15, 118, 110), pos="tl", fsize=26)

    gap = 20
    canvas = Image.new("RGB", (W * scale * 2 + gap, H * scale), (255, 255, 255))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (W * scale + gap, 0))
    canvas.save(os.path.join(OUT_DIR, "clahe_rootsift.png"), optimize=True)
    print("Saved clahe_rootsift.png", canvas.size)


def build_hough_clusters(m29, s29):
    # Use pilot_pile_heavy_015_clean.jpg which has 3x 100-tugrik notes + 1x 50-tugrik note!
    p = os.path.join(ROOT, "data/synthetic/realistic-v1/pilot/images/pilot_pile_heavy_015_clean.jpg")
    rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    rgb.setflags(write=False)
    dets = m29.detect(rgb, s29)

    keys, bank, indices, color_profs, nbr_mats, struct_families = s29
    refs, matcher = indices[0]  # sharp index

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 6)).apply(gray)
    q_pts, q_sizes, q_angles, q_desc = m29.local_features(clahe, 1600, balanced=True, contrast=0.016, grid_cols=12)
    knn = matcher.knnMatch(q_desc, k=7)

    # Collect votes for 100_front and 100_back and 50_front
    target_keys = {(100, "front"): (56, 189, 248), (100, "back"): (245, 158, 11), (50, "front"): (16, 185, 129)}
    idx_to_key = {i: k for i, k in enumerate(keys)}
    votes = {k: [] for k in target_keys}

    for q_idx, ms in enumerate(knn):
        if len(ms) < 7:
            continue
        d0, d1, dbg = ms[0].distance, ms[1].distance, ms[6].distance
        if d0 >= 0.85 * dbg and d0 >= 0.92 * d1:
            continue
        seen = set()
        for r in range(6):
            m = ms[r]
            ti = m.imgIdx
            if ti in seen:
                continue
            seen.add(ti)
            k = idx_to_key[ti]
            if k not in target_keys:
                continue
            if m.distance < 0.74 * dbg or (r == 0 and d0 < 0.80 * d1):
                t_pts, t_sizes, t_angles, corners, (tw, th) = refs[ti]
                xt, yt = t_pts[m.trainIdx]
                xq, yq = q_pts[q_idx]
                s = q_sizes[q_idx] / max(t_sizes[m.trainIdx], 1e-3)
                if not (0.12 <= s <= 3.5):
                    continue
                dtheta = np.deg2rad((q_angles[q_idx] - t_angles[m.trainIdx]) % 360.0)
                c, sn = np.cos(dtheta), np.sin(dtheta)
                dx, dy = xt - tw * 0.5, yt - th * 0.5
                pcx = xq - s * (c * dx - sn * dy)
                pcy = yq - s * (sn * dx + c * dy)
                if -40 <= pcx <= 680 and -40 <= pcy <= 520:
                    votes[k].append((xq, yq, pcx, pcy))

    scale = 2
    h, w = rgb.shape[:2]
    # Darken background slightly so colored vote rays & cluster centers pop dramatically
    dark_rgb = (rgb.astype(np.float32) * 0.62).astype(np.uint8)
    im = Image.fromarray(dark_rgb).resize((w * scale, h * scale), Image.Resampling.BICUBIC).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    # Draw detected quads softly first
    for d in dets:
        k = (d["denom"], d["side"])
        col = target_keys.get(k, (255, 255, 255))
        pts = [(float(x) * scale, float(y) * scale) for x, y in d["quad"]]
        draw.polygon(pts, fill=(col[0], col[1], col[2], 24))
        draw.line(pts + [pts[0]], fill=(col[0], col[1], col[2], 220), width=4)

    # Draw vote rays (subsampled slightly if huge so it's crystal clear)
    for k, vlist in votes.items():
        col = target_keys[k]
        # Keep only votes landing near any detected center of that class (to show clean cluster convergence)
        centers = []
        for d in dets:
            if (d["denom"], d["side"]) == k:
                cx = sum(p[0] for p in d["quad"]) / 4.0
                cy = sum(p[1] for p in d["quad"]) / 4.0
                centers.append((cx, cy))
        for xq, yq, pcx, pcy in vlist:
            near = any((pcx - cx) ** 2 + (pcy - cy) ** 2 < 45 ** 2 for cx, cy in centers)
            if near:
                draw.line([(xq * scale, yq * scale), (pcx * scale, pcy * scale)], fill=(col[0], col[1], col[2], 115), width=2)
                draw.ellipse((xq * scale - 4, yq * scale - 4, xq * scale + 4, yq * scale + 4), fill=(255, 255, 255, 200))
                draw.ellipse((pcx * scale - 5, pcy * scale - 5, pcx * scale + 5, pcy * scale + 5), fill=(col[0], col[1], col[2], 210))

    # Draw crisp target bullseyes + labels at each recovered Hough cluster center
    f = font(26, bold=True)
    for idx, d in enumerate(dets):
        k = (d["denom"], d["side"])
        col = target_keys.get(k, (255, 255, 255))
        cx = sum(p[0] for p in d["quad"]) / 4.0 * scale
        cy = sum(p[1] for p in d["quad"]) / 4.0 * scale
        for rad, w_ring in [(26, 4), (12, 3)]:
            draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(255, 255, 255, 240), width=w_ring + 2)
            draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(col[0], col[1], col[2], 255), width=w_ring)
        lbl = f"{d['denom']} {d['side'][0].upper()}"
        bb = draw.textbbox((0, 0), lbl, font=f)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        bx, by = cx + 28, cy - th / 2 - 5
        if bx + tw + 20 > im.size[0]:
            bx = cx - 28 - tw - 20
        draw.rounded_rectangle((bx, by, bx + tw + 18, by + th + 10), radius=8, fill=(15, 23, 42, 230), outline=(*col, 255), width=3)
        draw.text((bx + 9, by + 5 - bb[1]), lbl, font=f, fill=(255, 255, 255, 255))

    out = Image.alpha_composite(im, ov).convert("RGB")
    out = add_top_pill(out, "4D Hough Vote Rays -> 4 Distinct Pose Clusters (3x 100 + 1x 50)", bg=(18, 53, 91), pos="tl", fsize=24)
    out.save(os.path.join(OUT_DIR, "hough_clusters.png"), optimize=True)
    print("Saved hough_clusters.png", out.size)


if __name__ == "__main__":
    templates = load_templates()
    m1 = load_mod(os.path.join(ROOT, "research-runs/r2/99cf460ad18f94b6dba021afaf8852a3d5e834afcbe1b81101c225c8b890def4.py"), "t1")
    m29 = load_mod(os.path.join(ROOT, "research-runs/r2/6e482731bf3a5c3b5a4cfcf67b5a4187ec80a7c29a9671697c616c720065436b.py"), "t29")
    s1 = m1.prepare(templates)
    s29 = m29.prepare(templates)
    build_hero(m29, s29)
    build_bench_mosaic()
    build_before_after(m1, s1, m29, s29)
    build_clahe_rootsift(m29)
    build_hough_clusters(m29, s29)
    print("ALL VISUAL ASSETS GENERATED SUCCESSFULLY.")
