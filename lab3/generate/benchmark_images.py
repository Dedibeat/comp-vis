"""Expand Blender base scenes into labeled, paired camera-condition tests."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from benchmark_presets import surface

COMMON = ("clean", "low_light", "motion", "shadow")
EXTRA = ("white_balance", "defocus", "compression", "dim_motion")
BASE_COUNT = {"small": 50, "medium": 125}


def camera(image, mode, rng):
    params = {"jpeg_quality": 95}
    a = np.asarray(image, dtype=np.float32) / 255
    if mode in ("low_light", "dim_motion"):
        ev = rng.uniform(-2.3, -0.8)
        sigma = rng.uniform(0.004, 0.016)
        a = a * 2 ** (ev / 2.2) + rng.normal(0, sigma, a.shape)
        params.update(ev=ev, noise_sigma=sigma)
    if mode in ("motion", "dim_motion"):
        length = int(rng.choice([3, 5, 7, 9]))
        dx, dy = ((1, 0), (0, 1), (1, 1), (1, -1))[int(rng.integers(4))]
        r = length // 2
        h, w = a.shape[:2]
        pad = np.pad(a, ((r, r), (r, r), (0, 0)), mode="edge")
        a = sum(pad[r+k*dy:r+k*dy+h, r+k*dx:r+k*dx+w] for k in range(-r, r+1)) / length
        params.update(kernel_samples=length, direction=[dx, dy])
    if mode == "shadow":
        y, x = np.ogrid[:a.shape[0], :a.shape[1]]
        angle = rng.uniform(0, 2*np.pi)
        offset = rng.uniform(-0.15, 0.15)
        depth = rng.uniform(0.35, 0.65)
        edge = ((x/image.width - 0.5)*np.cos(angle) + (y/image.height - 0.5)*np.sin(angle) - offset)
        a = a * (1 - depth*np.clip(edge/0.07 + 0.5, 0, 1))[..., None]
        params.update(angle_rad=angle, offset=offset, depth=depth)
    if mode == "white_balance":
        shift = rng.choice([-1, 1]) * rng.uniform(0.08, 0.23)
        a = a * [1+shift, 1, 1-shift]
        params["red_blue_shift"] = shift
    result = Image.fromarray(np.uint8(np.clip(a*255 + 0.5, 0, 255)))
    if mode == "defocus":
        params["radius_px"] = rng.uniform(0.9, 2.8)
        result = result.filter(ImageFilter.GaussianBlur(params["radius_px"]))
    if mode == "compression":
        params["jpeg_quality"] = int(rng.integers(12, 41))
    return result, params


def export(source, dest, tier, limit, extend=False):
    groups = defaultdict(list)
    with (source / tier / "labels.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        for row in reader:
            groups[int(row["index"])].append(row)
    ids = list(range(25 if extend else 0, limit or BASE_COUNT[tier]))
    if not set(ids).issubset(groups):
        raise ValueError(f"Incomplete {tier} base scenes; finish Blender stage first")
    target = dest / tier
    label_fields = [*fields, "base_id", "condition"]
    meta_fields = ["file", "base_id", "source_file", "condition", "effect_seed", "parameters"]
    if extend:
        expected = {f"small_{i:04d}_{mode}.jpg" for i in range(25) for mode in COMMON}
        for filename, schema in (("conditions.csv", meta_fields), ("labels.csv", label_fields)):
            with (target / filename).open(newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != schema or {r["file"] for r in reader} != expected:
                    raise ValueError(f"Expected the original 100-image benchmark in {target}")
        if {p.name for p in (target / "images").glob("*.jpg")} != expected:
            raise ValueError("Existing images do not match the original benchmark")
    else:
        target.mkdir(parents=True, exist_ok=False)
        (target / "images").mkdir()
    access = "a" if extend else "x"
    with (target / "labels.csv").open(access, newline="") as labels, (target / "conditions.csv").open(access, newline="") as meta:
        writer = csv.DictWriter(labels, fieldnames=label_fields)
        manifest = csv.writer(meta)
        if not extend:
            writer.writeheader()
            manifest.writerow(meta_fields)
        for i in ids:
            rows = groups[i]
            source_file = rows[0]["file"]
            with Image.open(source / tier / "images" / source_file) as im:
                rgb = im.convert("RGB")
            base = f"{tier}_{i:04d}"
            modes = COMMON + (EXTRA if tier == "medium" else ())
            material = surface(tier, i)
            if material:
                pool = EXTRA + COMMON[1:]
                modes = ("clean", *(pool[(i-25+j) % len(pool)] for j in (0, 2, 4)))
            for j, mode in enumerate(modes):
                seed = int(rows[0]["seed"])*16 + j
                image, params = camera(rgb, mode, np.random.default_rng(seed))
                if material:
                    params["surface"] = material
                name = f"{base}_{mode}.jpg"
                image.save(target / "images" / name, quality=params["jpeg_quality"])
                manifest.writerow([name, base, source_file, mode, seed, json.dumps(params)])
                writer.writerows(dict(r, file=name, base_id=base, condition=mode) for r in rows)


def append_soft_paper(source, dest):
    root = dest / "small"
    def read(name):
        with (root/name).open(newline="") as f:
            reader = csv.DictReader(f)
            return reader.fieldnames, list(reader)
    fields, existing = read("labels.csv")
    meta_fields, meta = read("conditions.csv")
    names = {r["file"] for r in meta}
    if len(meta) != 200 or names != {r["file"] for r in existing} or names != {p.name for p in (root/"images").glob("*.jpg")}:
        raise ValueError("Expected the original 200-image small benchmark")
    records = json.loads((source/"soft030"/"labels.json").read_text())
    pairs = {(int(r["denom"]), r["side"]) for r in existing}
    if len(records) != 22 or {(r["denom"], r["side"]) for r in records} != pairs:
        raise ValueError("Expected exactly one source render per denomination and side")
    note_rows, condition_rows, images = [], [], []
    for i, record in enumerate(records, start=1+max(int(r["index"]) for r in existing)):
        r = record.copy()
        denom, side, source_file = r.pop("denom"), r.pop("side"), r.pop("file")
        corners, visible = r.pop("corners_xy"), r.pop("visible")
        base = f"small_{i:04d}"
        mode = "soft_paper_030"
        name = f"{base}_{mode}.jpg"
        if (r["softness"] != 0.30 or r["renderer"] != "CYCLES" or len(corners) != 8
                or len(visible) != 4 or (root/"images"/name).exists()):
            raise ValueError(f"Invalid or existing variant: {name}")
        with Image.open(source/"soft030"/source_file) as im:
            if im.size != (640,480):
                raise ValueError(f"Unexpected resolution: {source_file}")
            images.append((name, im.convert("RGB")))
        row = dict(file=name, base_id=base, condition=mode, index=i, instance=0,
                   seed=r["seed"], denom=denom, side=side, rotation_deg=0)
        for k in range(4):
            row[f"x{k+1}"], row[f"y{k+1}"] = corners[2*k:2*k+2]
            row[f"visible{k+1}"] = visible[k]
        note_rows.append(row)
        params = dict(r, surface="rumpled_linen", jpeg_quality=95, lens_model="thin_lens")
        condition_rows.append(dict(file=name, base_id=base, source_file=source_file, condition=mode,
                                   effect_seed="", parameters=json.dumps(params)))
    for name, im in images:
        with (root/"images"/name).open("xb") as f:
            im.save(f, format="JPEG", quality=95)
    for name, keys, rows in (("labels.csv", fields, note_rows), ("conditions.csv", meta_fields, condition_rows)):
        with (root/name).open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=keys).writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--tier", choices=("both", *BASE_COUNT), default="both")
    parser.add_argument("--limit", type=int, help="Export only the first N bases for a preview")
    parser.add_argument("--extend-small", action="store_true", help="Append to an original 100-image small export")
    parser.add_argument("--append-soft-paper", action="store_true", help="Add 22 softness-0.30 renders to the 200-image small export")
    args = parser.parse_args()
    if args.extend_small and (args.tier != "small" or args.limit is not None):
        parser.error("--extend-small requires --tier small and no --limit")
    if args.append_soft_paper:
        if args.tier != "small" or args.limit is not None or args.extend_small:
            parser.error("--append-soft-paper requires --tier small without --limit or --extend-small")
        append_soft_paper(args.source, args.dest)
    for tier in ([] if args.append_soft_paper else BASE_COUNT if args.tier == "both" else [args.tier]):
        if args.limit is not None and not 1 <= args.limit <= BASE_COUNT[tier]:
            parser.error(f"--limit out of range for {tier}")
        export(args.source, args.dest, tier, args.limit, args.extend_small)
