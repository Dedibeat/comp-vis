"""Blender stage: generate independent labeled scenes for the paired benchmarks."""
import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_render import CORNERS, SIZES_MM, render_case
from benchmark_presets import surface


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Intermediate base-scene directory")
    parser.add_argument("--tier", choices=("small", "medium", "both"), default="both")
    parser.add_argument("--resume", action="store_true", help="Skip verified, already labeled base scenes")
    parser.add_argument("--device", choices=("CPU", "OPTIX"), default="CPU")
    cli = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    cli.root.mkdir(parents=True, exist_ok=True)
    header = ["file", "denom", "side", *CORNERS, "seed", "index", "lift_mm", "rotation_deg",
              "fold_deg", "wallet_deg", "double_fold", "visible1", "visible2", "visible3",
              "visible4", "fold_axes", "instance", "fold_strength"]
    for tier, total, seed in (("small", 50, 417), ("medium", 125, 9517)):
        if cli.tier not in ("both", tier):
            continue
        dest = cli.root / tier
        exists = dest.exists()
        done = defaultdict(list)
        if exists:
            if not cli.resume:
                parser.error(f"{dest} exists; use --resume or a new root")
            with (dest / "labels.csv").open(newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != header:
                    parser.error(f"Incompatible label schema: {dest}")
                for row in reader:
                    done[int(row["index"])].append(row)
        else:
            (dest / "images").mkdir(parents=True)
        chooser = random.Random(seed)
        deck = []
        with (dest / "labels.csv").open("a" if exists else "x", newline="") as f:
            writer = csv.writer(f)
            if not exists:
                writer.writerow(header)
            for i in range(total):
                multi = i % 5 == 4 or (tier == "medium" and i % 5 == 2)
                n = chooser.randint(2, 4 if tier == "medium" else 2) if multi else 1
                cases = []
                for _ in range(n):
                    if not deck:
                        deck = [(d, s) for d in SIZES_MM for s in ("front", "back")]
                        chooser.shuffle(deck)
                    cases.append(deck.pop())
                if i in done:
                    rows = done[i]
                    path = dest / "images" / rows[0]["file"]
                    if ([(int(r["denom"]), r["side"]) for r in rows] != cases
                            or not path.is_file() or not path.stat().st_size):
                        raise ValueError(f"Incomplete or inconsistent scene {tier}/{i}")
                    continue
                released = i % 3 != 0
                args = SimpleNamespace(seed=seed+i, samples=12, width=640, device=cli.device,
                                       fold_deg=0, wallet_deg=0, stacked_fold="parallel" if released else None,
                                       stack=False, light_stack=multi and i % 2 == 0, save_scene=False,
                                       strength=(0.2, 1.3) if tier == "small" else (0.05, 2.5))
                args.surface = surface(tier, i)
                if args.surface:
                    args.strength = (0.05, 2.0)
                    args.samples = 24
                    if not released and i % 2:
                        args.wallet_deg = random.Random(args.seed).uniform(50, 110)
                writer.writerows(render_case(args, cases, i, random.Random(args.seed), dest.resolve()))
                f.flush()


if __name__ == "__main__":
    main()
