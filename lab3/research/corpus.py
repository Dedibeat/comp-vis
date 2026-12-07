"""Load synthetic and private exports; keep camera variants grouped by benchmark and base_id."""
import csv
from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from .scoring import DENOMS, HEIGHT, STRESS, WIDTH, slices, validate


ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "data/templates"
SMALL = ROOT / "data/synthetic/benchmark/small"
STRESS_V2 = ROOT / "data/synthetic/stress-v2/piles"
REALISTIC_PILOT = ROOT / "data/synthetic/realistic-v1/pilot"
REALISTIC_FULL = ROOT / "data/synthetic/realistic-v1/full"
CONDITIONS = {"clean", "shadow", "white_balance", "low_light", "dim_motion", "motion",
              "defocus", "compression", "soft_paper_030", "neutral", "dim", "negative", "other"}
SUITES = ("smoke", "dev", "dev-full", "dev-r1", "stress-v2", "realistic-pilot", "realistic-full", "holdout")
SUITE_STRESS = {"stress-v2": ("overlap", "heavy_overlap", "dim")}


@dataclass
class Case:
    group: str
    condition: str
    image: bytes
    truth: list
    benchmark: str = "default"
    family: str = ""
    band: str = ""
    archetype: str = ""
    instance_meta: list = field(default_factory=list)

    @property
    def tags(self):
        return slices(self.condition, self.truth, band=self.band, instance_meta=self.instance_meta)

    def pixels(self):
        # imdecode ignores filenames; strip EXIF, JPEG layout and all other metadata.
        bgr = cv2.imdecode(np.frombuffer(self.image, np.uint8),
                           cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None or bgr.shape != (HEIGHT, WIDTH, 3):
            raise ValueError("expected an annotated 640x480 image (unrotated stored pixels)")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _instance_meta(label_row, meta_row):
    out = {}
    if meta_row:
        if meta_row.get("visible_fraction") not in (None, ""):
            out["visible_fraction"] = float(meta_row["visible_fraction"])
        if meta_row.get("occluded_fraction") not in (None, ""):
            out["occluded_fraction"] = float(meta_row["occluded_fraction"])
        if meta_row.get("is_reference_template") not in (None, ""):
            out["is_reference_template"] = int(meta_row["is_reference_template"])
        if meta_row.get("stack_depth") not in (None, ""):
            out["stack_depth"] = int(meta_row["stack_depth"])
        if meta_row.get("border_visible_fraction") not in (None, ""):
            out["border_visible_fraction"] = float(meta_row["border_visible_fraction"])
        if meta_row.get("numerals_visible") not in (None, ""):
            out["numerals_visible"] = int(meta_row["numerals_visible"])
        if meta_row.get("numerals_total") not in (None, ""):
            out["numerals_total"] = int(meta_row["numerals_total"])
        if meta_row.get("state_50_100"):
            out["state_50_100"] = meta_row["state_50_100"]
    elif label_row.get("visible_fraction") not in (None, ""):
        vf = float(label_row["visible_fraction"])
        out["visible_fraction"] = vf
        out["occluded_fraction"] = round(max(0.0, 1.0 - vf), 5)
    return out


def load_export(root, benchmark="default"):
    root = Path(root)
    if not (root / "conditions.csv").is_file() or not (root / "labels.csv").is_file() or not (root / "images").is_dir():
        raise ValueError(f"missing export files under {root}; see README.md")
    meta = read_rows(root / "conditions.csv")
    names = {r["file"] for r in meta}
    if not meta or len(names) != len(meta) or any(Path(n).name != n for n in names):
        raise ValueError("empty, duplicate or non-local image name in conditions.csv")
    if names != {p.name for p in (root / "images").iterdir()}:
        raise ValueError("manifest does not match images/ exactly")

    sidecar = {}
    meta_path = root / "metadata.csv"
    if meta_path.is_file():
        for r in read_rows(meta_path):
            key = r["file"], r["instance"]
            if key in sidecar:
                raise ValueError(f"duplicate metadata row for {key}")
            sidecar[key] = r

    labels = defaultdict(list)
    instances = set()
    for r in read_rows(root / "labels.csv"):
        key = r["file"], r["instance"]
        if key in instances or not r["instance"] or r["file"] not in names:
            raise ValueError("unknown image or invalid/duplicate instance in labels.csv")
        instances.add(key)
        note = {"denom": int(r["denom"]), "side": r["side"],
                "quad": [[float(r[f"x{i}"]), float(r[f"y{i}"])] for i in range(1, 5)]}
        labels[r["file"]].append((r, note, _instance_meta(r, sidecar.get(key))))
    if meta_path.is_file() and set(sidecar) != instances:
        raise ValueError("metadata.csv does not match labels.csv instances exactly")

    cases = []
    for m in meta:
        name, group, condition = m["file"], m["base_id"], m["condition"]
        rows = labels[name]
        if any(r["base_id"] != group or r["condition"] != condition for r, _, _ in rows):
            raise ValueError(f"label/condition disagreement for {name}")
        if not group or condition not in CONDITIONS or (condition == "negative") != (not rows):
            raise ValueError(f"bad group, condition or missing annotations for {name}")
        inst_meta = [im for _, _, im in rows]
        cases.append(Case(
            group=group,
            condition=condition,
            image=(root / "images" / name).read_bytes(),
            truth=validate([note for _, note, _ in rows]),
            benchmark=benchmark,
            family=m.get("family", ""),
            band=m.get("overlap_band") or m.get("band") or "",
            archetype=m.get("pile_archetype", ""),
            instance_meta=inst_meta if any(inst_meta) else [],
        ))
    return cases


def jpeg(bgr):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("could not encode fixture")
    return buf.tobytes()


def controls(benchmark="small"):
    # Reproducible empty desks and rectangular distractions, not blank note crops.
    rng = np.random.default_rng(193)
    for i in range(12):
        texture = rng.integers(45, 180, size=(15, 20, 3), dtype=np.uint8)
        bg = cv2.resize(texture, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
        for _ in range(i % 4):
            x, y = rng.integers(10, 320), rng.integers(20, 300)
            cv2.rectangle(bg, (x, y), (x + 180, y + 87), (215, 220, 210), -1)
            for j, text in enumerate(("MARKET", "RECEIPT", "TOTAL  5000")):
                cv2.putText(bg, text, (x + 10, y + 22 + j * 23),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 65, 60), 1, cv2.LINE_AA)
        yield Case(f"control-{i}", "negative", jpeg(bg), [], benchmark=benchmark, family="negative")


def smoke():
    # Small plumbing test that needs only the committed reference scans.
    for i, denom in enumerate(DENOMS):
        bg = np.full((HEIGHT, WIDTH, 3), (64, 54, 70), np.uint8)
        truth = []
        notes = [(denom, 60, 110)]
        if i % 3 == 2:
            notes.append((DENOMS[i - 1], 288, 204))
        for d, x, y in notes:
            side = ("front", "back")[i % 2]
            src = cv2.imread(str(TEMPLATES / f"{d}_{side}.jpg"), cv2.IMREAD_REDUCED_COLOR_4)
            bg[y:y + 140, x:x + 280] = cv2.resize(src, (280, 140))
            truth.append({"denom": d, "side": side, "quad": [
                [x, y], [x + 279, y], [x + 279, y + 139], [x, y + 139]]})
        condition = ("clean", "shadow", "white_balance")[i % 3]
        if condition == "shadow":
            bg[:, :210] //= 2
        if condition == "white_balance":
            bg[:, :, 0] = bg[:, :, 0] * 0.7
        yield Case(f"smoke-{i}", condition, jpeg(bg), truth, benchmark="smoke")


def _load_small():
    cases = load_export(SMALL, benchmark="small")
    if (len(cases), len({c.group for c in cases}), sum(len(c.truth) for c in cases)) != (222, 72, 262):
        raise ValueError("small requires the complete small export including soft paper; see README.md")
    cases.extend(controls(benchmark="small"))
    return cases


def _load_stress_v2():
    cases = load_export(STRESS_V2, benchmark="stress-v2")
    if (len(cases), len({c.group for c in cases}), sum(len(c.truth) for c in cases)) != (96, 48, 288):
        raise ValueError("stress-v2 requires the complete 96-image piles export; run generate/stress_piles.py")
    return cases


def _load_realistic(tier):
    root = REALISTIC_PILOT if tier == "pilot" else REALISTIC_FULL
    cases = load_export(root, benchmark="realistic-v1")
    report_path = root / "verify_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not report.get("complete"):
            raise ValueError(f"realistic-v1/{tier} export is incomplete; finish rendering before scoring")
    if tier == "pilot":
        if (len(cases), len({c.group for c in cases}), sum(len(c.truth) for c in cases)) != (98, 39, 166):
            raise ValueError("realistic-v1/pilot requires the complete 98-image pilot export; see README.md")
    else:
        if (len(cases), len({c.group for c in cases})) != (500, 170):
            raise ValueError("realistic-v1/full requires the complete 500-image full export; see README.md")
    return cases


def public_cases():
    cases = [*smoke(), *_load_small()]
    if (STRESS_V2 / "conditions.csv").is_file():
        cases.extend(_load_stress_v2())
    if (REALISTIC_PILOT / "conditions.csv").is_file():
        cases.extend(_load_realistic("pilot"))
    if (REALISTIC_FULL / "conditions.csv").is_file():
        cases.extend(_load_realistic("full"))
    return cases


def corpus(suite, root=None):
    if suite == "smoke":
        return [*smoke(), *controls(benchmark="smoke")]
    if suite == "dev":
        cases = [*_load_small(), *_load_stress_v2(), *_load_realistic("pilot")]
    elif suite == "dev-full":
        cases = [*_load_small(), *_load_stress_v2(), *_load_realistic("full")]
    elif suite == "dev-r1":
        cases = _load_small()
    elif suite == "stress-v2":
        cases = [*_load_stress_v2(), *controls(benchmark="stress-v2")]
    elif suite == "realistic-pilot":
        cases = _load_realistic("pilot")
    elif suite == "realistic-full":
        cases = _load_realistic("full")
    elif suite == "holdout":
        cases = load_export(root, benchmark="holdout")
        # Catch literal reuse under new filenames/metadata across all public sets.
        public = public_cases()
        used = {sha256(c.pixels()).digest() for c in public}
        if {c.group for c in public} & {c.group for c in cases}:
            raise ValueError("public base_id reused in holdout")
        for c in cases:
            key = sha256(c.pixels()).digest()
            if key in used:
                raise ValueError("duplicate pixels in public/private or private/private cases")
            used.add(key)
    else:
        raise ValueError(f"unknown suite: {suite}")

    required_stress = SUITE_STRESS.get(suite, STRESS)
    groups = defaultdict(set)
    for c in cases:
        if c.family == "matched50100":
            continue
        gkey = (c.benchmark, c.group)
        for key in {*c.tags, *(n["denom"] for n in c.truth)}:
            groups[key].add(gkey)
    for key in (*DENOMS, *required_stress, "negative"):
        minimum = (10 if key == "negative" else 3) if suite == "holdout" else 1
        if len(groups[key]) < minimum:
            raise ValueError(f"not enough independent base groups for {key} (need {minimum})")
    return cases


def fingerprint(cases):
    h = sha256()
    for c in cases:
        h.update(sha256(c.image).digest())
        meta = [c.benchmark, c.group, c.condition, c.family, c.band, c.archetype, c.truth, c.instance_meta]
        h.update(json.dumps(meta, sort_keys=True).encode())
    return h.hexdigest()
