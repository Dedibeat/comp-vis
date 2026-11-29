"""Download Mongolian banknote images from Wikimedia Commons and sort them into
templates (clean high-res scans, one per denomination/side) and a labeled test set.

Usage:  python generate/fetch_data.py            # download + curate
        python generate/fetch_data.py --curate   # curate only (raw already downloaded)

Layout produced:
  data/raw/commons/            all files of Category:Banknotes_of_Mongolia + manifest.csv
  data/templates/<denom>_<side>.<ext>   + sources.csv
  data/real/images/<denom>_<side>_<kind>_<n>.<ext>  + labels.csv
"""
import csv
import json
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "data"
RAW = ROOT / "raw" / "commons"
UA = "comp-vis-lab3/1.0 (student project)"
API = ("https://commons.wikimedia.org/w/api.php?action=query&generator=categorymembers"
       "&gcmtitle=Category:Banknotes_of_Mongolia&gcmtype=file&gcmlimit=500"
       "&prop=imageinfo&iiprop=url|size|extmetadata"
       "&iiextmetadatafilter=LicenseShortName|Artist&format=json")

# Clean, high-res scans of the current (1993+) series -> templates.
TEMPLATES = {
    (1, "front"):     "1 Tögrög front.jpg",
    (1, "back"):      "1 Tögrög back.jpg",
    (5, "front"):     "5 Tögrög front.jpg",
    (5, "back"):      "5 Tögrög back.jpg",
    (10, "front"):    "10TugrikObverse.jpg",
    (10, "back"):     "10TugrikReverse.jpg",
    (20, "front"):    "20 Tögrög front.jpg",
    (20, "back"):     "20 Tögrög back.jpg",
    (50, "front"):    "50 Tögrög front.jpg",
    (50, "back"):     "50 Tögrög back.jpg",
    (100, "front"):   "100 Tögrög front.jpg",
    (100, "back"):    "100 Tögrög back.jpg",
    (500, "front"):   "Mongolian tugrik banknote obverse..jpg",
    (500, "back"):    "Mongolian 500 tugrik banknote reverse.jpg",
    (1000, "front"):  "The front side of the banknote 1000 tugrik Mongolia 2020.jpg",
    (1000, "back"):   "The reverse banknote 1000 tugrik Mongolia 2020.jpg",
    (5000, "front"):  "Mongolian 5000 tugrik banknote obverse.jpg",
    (5000, "back"):   "Mongolian 5000 tugrik banknote obverse..jpg",  # mislabeled on Commons: it is the reverse
    (10000, "front"): "Арван мянган төгрөг нүүрэн тал.jpg",
    (10000, "back"):  "Арван мянган төгрөг ар тал.jpg",
    (20000, "front"): "Хорин мянган төгрөг нүүрэн тал.jpg",
    (20000, "back"):  "Хорин мянган төгрөг ар тал.jpg",
}

# Everything else from the current series -> test set.
# kind: photo (camera, perspective/lighting), scan (flat, other print version / worn),
#       specimen (SPECIMEN overprint), variant (security upgrade / commemorative issue)
TEST = [
    ("العمله 38.jpg", 5, "back", "photo"),
    ("العمله 39.jpg", 5, "front", "photo"),
    ("العمله 40.jpg", 1, "back", "photo"),
    ("العمله 41.jpg", 1, "front", "photo"),
    ("العمله 42.jpg", 50, "back", "photo"),
    ("العمله 43.jpg", 50, "front", "photo"),
    ("العمله 44.jpg", 10, "back", "photo"),
    ("العمله 45.jpg", 10, "front", "photo"),
    ("العمله 46.jpg", 100, "back", "photo"),
    ("العمله 47.jpg", 100, "front", "photo"),
    ("العمله 48.jpg", 20, "back", "photo"),
    ("العمله 49.jpg", 20, "front", "photo"),
    ("10 tugrik.jpg", 10, "front", "photo"),
    ("500 tugrik.jpg", 500, "front", "photo"),
    ("20tfront.png", 20, "front", "photo"),
    ("20tback.png", 20, "back", "photo"),
    ("10 Tögrög Front.jpg", 10, "front", "scan"),
    ("10 Tögrög back.jpg", 10, "back", "scan"),
    ("Mongolia 1 Tugrik.jpg", 1, "front", "scan"),
    ("Mongolia 1 Tugrik Reverse.jpg", 1, "back", "scan"),
    ("Mongolia1.jpg", 10, "back", "scan"),
    ("20 Tugriks - Verso.jpg", 20, "back", "scan"),
    ("50 Tugriks - Recto.jpg", 50, "front", "scan"),
    ("50 Tugriks - Verso.jpg", 50, "back", "scan"),
    ("100 Tugriks - Recto.jpg", 100, "front", "scan"),
    ("100 Tugriks - Verso.jpg", 100, "back", "scan"),
    ("1000 Tugriks - Recto.jpg", 1000, "front", "scan"),
    ("1000 Tugriks - Verso.jpg", 1000, "back", "scan"),
    ("5000 Tugriks - Recto.jpg", 5000, "front", "scan"),
    ("5000 Tugriks - Verso.jpg", 5000, "back", "scan"),
    ("10000 Tugriks - Recto.jpg", 10000, "front", "scan"),
    ("10000 Tugriks - Verso.jpg", 10000, "back", "scan"),
    ("Mongolian 20 tugrik banknote.jpg", 20, "front", "scan"),
    ("Mongolian 20 tugrik banknote reverse.jpg", 20, "back", "scan"),
    ("Mongolian 50 tugrik banknote obverse.jpg", 50, "front", "scan"),
    ("Mongolian 50 tugrik banknote reverse.jpg", 50, "back", "scan"),
    ("Mongolian 100 tugrik banknote obverse.jpg", 100, "front", "scan"),
    ("Mongolian 100 tugrik banknote reverse.jpg", 100, "back", "scan"),
    ("Mongolian 1000 tugrik banknote.jpg", 1000, "front", "scan"),
    ("Mongolian 1000 tugrik banknote reverse.jpg", 1000, "back", "scan"),
    ("Нэг төгрөг нүүрэн тал.JPG", 1, "front", "scan"),
    ("Нэг төгрөг ар тал.JPG", 1, "back", "scan"),
    ("Таван төгрөг нүүрэн тал.JPG", 5, "front", "scan"),
    ("Таван төгрөг ар тал.JPG", 5, "back", "scan"),
    ("Арван төгрөг нүүрэн тал.jpg", 10, "front", "scan"),
    ("Арван төгрөг ар тал.jpg", 10, "back", "scan"),
    ("Хорин төгрөг нүүрэн тал.jpg", 20, "front", "scan"),
    ("Хорин төгрөг ар тал.jpg", 20, "back", "scan"),
    ("Тавин төгрөг нүүрэн тал.jpg", 50, "front", "scan"),
    ("Тавин төгрөг ар тал.jpg", 50, "back", "scan"),
    ("Зуун төгрөг нүүрэн тал.jpg", 100, "front", "scan"),
    ("Зуун төгрөг ар тал.jpg", 100, "back", "scan"),
    ("Таван зуун төгрөг нүүрэн тал.jpg", 500, "front", "scan"),
    ("Таван зуун төгрөг ар тал.jpg", 500, "back", "scan"),
    ("Мянган төгрөг нүүрэн тал.JPG", 1000, "front", "scan"),
    ("Мянган төгрөг ар тал.JPG", 1000, "back", "scan"),
    ("Таван мянган төгрөг нүүрэн тал.jpg", 5000, "front", "scan"),
    ("Таван мянган төгрөг ар тал.jpg", 5000, "back", "scan"),
    ("20000 Togrog.jpg", 20000, "front", "scan"),
    ("1 Тугрик.jpg", 1, "front", "specimen"),
    ("5 тугрик.jpg", 5, "front", "specimen"),
    ("10 тугрик.jpg", 10, "front", "specimen"),
    ("500 тугрик.jpg", 500, "front", "specimen"),
    ("20000 тугрик.jpg", 20000, "front", "specimen"),
    ("MONGOLIA BANKNOTE MON0071A2o.jpg", 20000, "front", "variant"),   # 2019 upgrade
    ("MONGOLIA BANKNOTE MONW0079o.jpg", 10000, "front", "variant"),   # 2021 commemorative
    ("MONGOLIA BANKNOTE MONW0079r.jpg", 10000, "back", "variant"),
    ("MONGOLIA BANKNOTE MONW0080o.jpg", 5000, "front", "variant"),    # 2024 commemorative
    ("MONGOLIA BANKNOTE MONW0080r.jpg", 5000, "back", "variant"),
]


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    pages = json.loads(get(API))["query"]["pages"].values()
    strip = lambda s: re.sub(r"<[^>]+>", "", s).strip()
    rows = []
    for p in sorted(pages, key=lambda p: p["title"]):
        ii = p["imageinfo"][0]
        meta = ii.get("extmetadata", {})
        name = p["title"][len("File:"):]
        rows.append([name, ii["width"], ii["height"],
                     meta.get("LicenseShortName", {}).get("value", ""),
                     strip(meta.get("Artist", {}).get("value", "")),
                     ii["descriptionurl"], ii["url"]])
        dst = RAW / name
        if not dst.exists() or dst.stat().st_size == 0:
            dst.write_bytes(get(ii["url"]))
            time.sleep(0.3)
    with open(RAW / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "width", "height", "license", "author", "source_page", "url"])
        w.writerows(rows)
    print(f"downloaded {len(rows)} files -> {RAW}")


def curate():
    manifest = {r["file"]: r for r in csv.DictReader(open(RAW / "manifest.csv"))}
    src_cols = ["source_file", "license", "author", "source_page"]
    src_info = lambda name: [name] + [manifest[name][k] for k in ("license", "author", "source_page")]

    tdir = ROOT / "templates"
    tdir.mkdir(parents=True, exist_ok=True)
    with open(tdir / "sources.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "denom", "side"] + src_cols)
        for (denom, side), name in TEMPLATES.items():
            out = f"{denom}_{side}{Path(name).suffix.lower()}"
            shutil.copy2(RAW / name, tdir / out)
            w.writerow([out, denom, side] + src_info(name))
    print(f"{len(TEMPLATES)} templates -> {tdir}")

    rdir = ROOT / "real" / "images"
    rdir.mkdir(parents=True, exist_ok=True)
    counter = {}
    with open(ROOT / "real" / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "denom", "side", "kind"] + src_cols)
        for name, denom, side, kind in TEST:
            key = (denom, side, kind)
            counter[key] = counter.get(key, 0) + 1
            out = f"{denom}_{side}_{kind}_{counter[key]}{Path(name).suffix.lower()}"
            shutil.copy2(RAW / name, rdir / out)
            w.writerow([out, denom, side, kind] + src_info(name))
    print(f"{len(TEST)} test images -> {rdir}")


if __name__ == "__main__":
    if "--curate" not in sys.argv:
        download()
    curate()
