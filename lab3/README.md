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
