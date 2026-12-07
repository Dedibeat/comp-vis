# Reproduce the tugrik recognition benchmark

Run from `lab3/` in a fresh checkout. The 22 input scans are included under
`data/templates/`, so no downloads or Blender MCP setup are needed to render.
Source pages, authors and licenses for each scan are in `data/templates/sources.csv`
([CC BY](https://creativecommons.org/licenses/by/4.0/),
[CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/),
[CC0](https://creativecommons.org/publicdomain/zero/1.0/)).
The images are used as textures; rendered examples change their geometry,
lighting and camera response. Retain the applicable credits and licenses when
redistributing the images.

Tested with the official **Blender 5.3.0** distribution (including its bundled
studio lights and NumPy), and **Python 3.12** for the JPEG/CSV export:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run an agent research round

From `lab3/`, on Linux with Python 3.12:

```sh
.venv/bin/python -m pip install -r research/requirements.txt
.venv/bin/python -m unittest discover -s research/tests -v
.venv/bin/python -m research.run --suite smoke
.venv/bin/python -m research.run --hypothesis "Baseline: contour quads and normalized scan correlation"
.venv/bin/python -m research.report
```

Smoke runs from a fresh checkout using only the included scans. The default
`--suite dev` (Round 2, ledger under `research-runs/r2/`) scores **428 images**
across three benchmarks: `benchmark/small` + 12 controls (20% weight),
`stress-v2/piles` (30% weight), and `realistic-v1/pilot` (50% weight, keeping
its matched 50/100 challenge separate from the broad-set score). Use
`--suite dev-full` once `realistic-v1/full` is rendered, or `--suite dev-r1`
for the original Round 1 small-only suite. If any required export is missing,
follow the generator instructions below; the judge will not silently score a
preview. The first run in a new ledger must use the shipped `detector.py`.
Later runs compare one change against the last kept source and write the
decision, metrics, deltas, hypothesis and source snapshot under
`research-runs/r2/`. Use `.venv/bin/python -m research.report` (`--last`,
`--compare A B`, `--nominate`) to inspect progress, error decompositions,
denomination confusions, and release-floor readiness.

Give a research agent **[AGENTS.md](AGENTS.md)**. The [judge protocol](research/PROTOCOL.md)
defines the composite score, guards, timing boundary and private real-photo
acceptance test. Public scores describe these synthetic scenes, not performance
on circulating notes.

Round 2 starting point on one i5-1235U core (`detector.py`): **29.59/100**
composite macro F1 (`small` 58.08, `stress-v2` 24.44, `realistic-v1` 21.29),
**24.2 ms** p95 at 640x480, 157 matched notes, 22 false positives (21 localized
with wrong denomination, 0 on negatives) and 535 misses (514 unlocalized).
Guarded stress F1s: `shadow` 0.622, `white_balance` 0.200, `overlap` 0.069,
`heavy_overlap` 0.051, `low_light` 0.585, `blur` 0.340; alternate-specimen
recall on `realistic-v1` is 8.7% (vs 43.8% on reference scans). Recovering
occluded notes and separating shared-portrait denominations on alternate
physical specimens are much larger wins than tuning contour thresholds.

## Small: 222 images

```sh
blender -b --factory-startup --python-exit-code 1 -P generate/benchmark_scenes.py -- \
  data/synthetic/benchmark-bases --tier small --device CPU
.venv/bin/python generate/benchmark_images.py data/synthetic/benchmark-bases data/synthetic/benchmark --tier small
blender -b --factory-startup --python-exit-code 1 -P generate/paper_study.py -- \
  --out data/synthetic/benchmark-bases/soft030 --benchmark --samples 64
.venv/bin/python generate/benchmark_images.py data/synthetic/benchmark-bases data/synthetic/benchmark \
  --tier small --append-soft-paper
```

Expected in `data/synthetic/benchmark/small/`: 222 JPEGs at 640x480,
222 rows in `conditions.csv`, and 262 note instances in `labels.csv` (excluding
headers). The first 200 images are four camera conditions per base scene; the
last 22 are matte, path-traced softness-0.30 views of every denomination/side.

## Medium: 1,000 images

Run the first two commands with `--tier medium` instead of `--tier small`.
Do not append the soft-paper supplement to medium. On an RTX machine with an
OptiX-capable driver, `--device OPTIX` can replace `--device CPU` for the base
scenes. Seeds fix the layouts and image effects; pixel-level differences
between render backends or software versions are possible.

See `details.md` for the camera conditions, fold and material models, label
conventions and resume options. Generated datasets, `.blend` prototypes and
raw download caches are deliberately not tracked.

For the proposed next dataset, see the [synthetic expansion strategy](generate/EXPANSION.md):
a phone-calibrated pilot, measured overlap severity and a matched 50/100
challenge. It is separate from the current scored exports.

## Realistic Cycles benchmark (`realistic-v1`)

Replaces the flat 2D `stress-v2/piles` composite with physically settled 3D
Cycles scenes (`generate/realistic_*.py`): multi-note Kirchhoff plate gravity
draping, linear cotton-paper albedo calibration across the 22 reference scans
and 42 alternate physical scans (`data/real/images/`), six photorealistic
surfaces (walnut desk, light oak, glossy quartz countertop, rumpled linen,
matte desk mat, honed concrete), bundled HDRIs + physical 3D shadow blockers
and mixed-temperature lighting, exact 1-sample Cycles object-ID mask checks,
and a linear-light smartphone ISP export (`AgX`/filmic tone curve, CMOS
shot+read noise, linear motion/bokeh PSF).

- **Pilot (39 layouts, 98 images, 79 Cycles EXRs)** — already rendered and
  verified locally in `data/synthetic/realistic-v1/pilot/` (including visual
  contact sheets under `overlays/`).
- **Full (170 layouts, 500 images, 416 Cycles EXRs)** — render-ready for a
  remote RTX PC (`66` single-note, `64` multi-note & overlapping piles across
  `separated` / `light` / `medium` / `heavy` bands and 2–6 notes, `16` matched
  50/100 numeral-vs-artwork layouts, and `24` hard no-cash negatives).

From `lab3/` (copy `generate/`, `data/templates/`, and `data/real/` to the
remote PC, or pass `--templates-only` on `realistic_assets.py`):

```sh
.venv/bin/python generate/realistic_assets.py --out data/synthetic/realistic-v1-bases
blender -b --factory-startup --python-exit-code 1 -P generate/realistic_scenes.py -- \
  --out data/synthetic/realistic-v1-bases --tier full --device OPTIX --samples 64 --resume
.venv/bin/python generate/realistic_export.py \
  --bases data/synthetic/realistic-v1-bases --out data/synthetic/realistic-v1 --tier full
.venv/bin/python generate/evaluate_realistic.py \
  --data data/synthetic/realistic-v1/full --candidate detector.py
```

Use `--device CUDA` or `--device CPU` if OptiX is unavailable, `--start N --end M`
to shard across machines, and `--tier pilot` to reproduce the 98-image pilot.
