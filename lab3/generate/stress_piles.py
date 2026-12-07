"""Build the separate multi-note portion of stress-v2. Run from lab3/."""
import csv
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path("data")
DEST = ROOT / "synthetic/stress-v2/piles"
SIZE = (640, 480)
BANDS = {"separated": (0, 0), "light": (.05, .15), "medium": (.15, .35),
         "heavy": (.35, .55)}
# Normalized portrait coordinates of clear tabletop, after EXIF orientation.
PATCHES = [("IMG_3134.JPG", (0, .80, .34, .98)),
           ("IMG_3143.JPG", (0, .01, .40, .25))]


@lru_cache(None)
def patch(index):
    name, box = PATCHES[index]
    with Image.open(ROOT / "camera" / name) as src:
        im = ImageOps.exif_transpose(src)
        crop = im.crop(tuple(round(v * im.size[i % 2]) for i, v in enumerate(box)))
        return np.array(crop.convert("RGB"))


@lru_cache(None)
def scan(path):
    with Image.open(path) as src:
        im = src.convert("RGB")
        im.thumbnail((800, 800), Image.Resampling.LANCZOS)
        return np.array(im)


def pose(rng, aspect):
    w = rng.uniform(158, 255)
    corners = np.float32([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    corners += rng.uniform(-.045, .045, corners.shape)
    angle = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(angle), np.sin(angle)
    q = corners * [w, w / aspect] @ np.array([[c, s], [-s, c]])
    q += rng.uniform(7 - q.min(0), np.array(SIZE) - 8 - q.max(0))
    return q.astype(np.float32)


def layout(rng, scans, band):
    low, high = BANDS[band]
    for _ in range(20000):
        quads = [pose(rng, im.shape[1] / im.shape[0]) for im in scans]
        masks = [cv2.fillConvexPoly(np.zeros(SIZE[::-1], np.uint8),
                                    q.round().astype(np.int32), 1) for q in quads]
        covered = np.zeros_like(masks[0])
        fractions = []
        for mask in reversed(masks):
            fractions.append(np.count_nonzero(mask & covered) / mask.sum())
            covered |= mask
        if low <= fractions[-1] <= high and max(fractions) <= high:
            return quads, fractions[::-1]
    raise RuntimeError("Could not place pile in requested occlusion band")


def render(rng, scans, quads, surface):
    bg = patch(surface)
    h, w = bg.shape[:2]
    x, y = rng.integers(0, [w // 6, h // 6])
    scene = cv2.resize(bg[y:y + 5*h//6, x:x + 5*w//6], SIZE,
                       interpolation=cv2.INTER_AREA).astype(np.float32)
    for im, q in zip(scans, quads):
        h, w = im.shape[:2]
        # Shallow ridge and broad uneven illumination in paper coordinates.
        yy, xx = np.mgrid[:h, :w] / np.array([h, w])[:, None, None]
        d = xx - rng.uniform(.25, .75) + rng.uniform(-.35, .35) * (yy - .5)
        light = (.94 + .09 * yy - .12 * np.exp(-(d/.025)**2)
                 + .07 * np.exp(-((d-.032)/.035)**2))
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w-1, 0],
            [w-1, h-1], [0, h-1]]), q)
        alpha = cv2.warpPerspective(np.ones((h, w), np.float32), H, SIZE)
        shadow = cv2.GaussianBlur(np.roll(alpha, (3, 2), axis=(0, 1)), (11, 11), 2)
        scene *= (1 - .24 * shadow[:, :, None])
        paper = cv2.warpPerspective((im * light[:, :, None]).astype(np.float32),
                                    H, SIZE)
        scene = scene * (1 - alpha[:, :, None]) + paper
    return np.clip(scene, 0, 255).astype(np.uint8)


def generate():
    library = sorted((ROOT / "templates").glob("*.jpg"))
    rows, conditions = [], []
    (DEST / "images").mkdir(parents=True, exist_ok=True)
    for b, band in enumerate(BANDS):
        for j in range(12):
            seed = 71903 + 12*b + j
            rng = np.random.default_rng(seed)
            paths = list(rng.choice(library, 2 + j % 3))
            if j in (0, 1):
                pair = ["50", "100"][::1 if j == 0 else -1]
                paths[:2] = [ROOT / "templates" / f"{v}_front.jpg" for v in pair]
            if j in (4, 8):
                paths[1] = paths[0]
            scans = [scan(p) for p in paths]
            qs, hidden = layout(rng, scans, band)
            surface = (j + b) % 2
            rgb = render(rng, scans, qs, surface)
            base = f"pile_{band}_{j:02}"
            for condition in ("neutral", "dim"):
                frame = rgb
                if condition == "dim":
                    # Approximate linear-light exposure and residual warm balance.
                    gain = np.array([.79, .71, .64]) ** (1/2.2)
                    frame = cv2.GaussianBlur(rgb, (3, 3), .75) * gain
                    frame += rng.normal(0, 1.8, frame.shape)
                    frame = np.clip(frame, 0, 255).astype(np.uint8)
                name = f"{base}_{condition}.jpg"
                Image.fromarray(frame).save(DEST / "images" / name, quality=91)
                conditions.append([name, base, condition, band, seed, PATCHES[surface][0]])
                for i, (p, q, f) in enumerate(zip(paths, qs, hidden)):
                    rows.append([name, *p.stem.split("_"), *q.flatten().round(2),
                                 i, round(1-f, 5), base, condition])
    for name, header, data in [
        ("labels", ["file", "denom", "side", *[f"{a}{i}" for i in range(1, 5)
                    for a in "xy"], "instance", "visible_fraction", "base_id", "condition"], rows),
        ("conditions", ["file", "base_id", "condition", "band", "seed", "surface_source"], conditions)
    ]:
        with (DEST / f"{name}.csv").open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(header)
            writer.writerows(data)


if __name__ == "__main__":
    generate()
