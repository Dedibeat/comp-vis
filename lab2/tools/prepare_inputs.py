#!/usr/bin/env python3
"""Convert selected DIP3e TIFF files to Octave-compatible PNG files."""

from pathlib import Path
import sys

from PIL import Image


ROOT = Path(sys.argv[1]).resolve()
SELECTED = ROOT / "input" / "selected"

FILES = {
    "ex01_resolution.png": "ch02/DIP3E_Original_Images_CH02/Fig0221(a)(ctskull-256).tif",
    "ex02_interpolation.png": "ch02/DIP3E_Original_Images_CH02/Fig0219(rose1024).tif",
    "ex03_contrast_stretching.png": "ch03/DIP3E_Original_Images_CH03/Fig0310(b)(washed_out_pollen_image).tif",
    "ex04_gray_level_slicing.png": "ch03/DIP3E_Original_Images_CH03/Fig0312(a)(kidney).tif",
    "ex05_bit_plane_slicing.png": "ch03/DIP3E_Original_Images_CH03/Fig0314(a)(100-dollars).tif",
    "ex06_histogram_dark.png": "ch03/DIP3E_Original_Images_CH03/Fig0316(1)(top_left).tif",
    "ex06_histogram_light.png": "ch03/DIP3E_Original_Images_CH03/Fig0316(2)(2nd_from_top).tif",
    "ex06_histogram_low_contrast.png": "ch03/DIP3E_Original_Images_CH03/Fig0316(3)(third_from_top).tif",
    "ex06_histogram_high_contrast.png": "ch03/DIP3E_Original_Images_CH03/Fig0316(4)(bottom_left).tif",
    "ex07_local_enhancement.png": "ch03/DIP3E_Original_Images_CH03/Fig0326(a)(embedded_square_noisy_512).tif",
    "ex08_arithmetic_logic.png": "ch03/DIP3E_Original_Images_CH03/Fig0327(a)(tungsten_original).tif",
    "ex09_smoothing_sizes.png": "ch03/DIP3E_Original_Images_CH03/Fig0333(a)(test_pattern_blurring_orig).tif",
    "ex10_averaging.png": "ch03/DIP3E_Original_Images_CH03/Fig0334(a)(hubble-original).tif",
    "ex11_median.png": "ch03/DIP3E_Original_Images_CH03/Fig0335(a)(ckt_board_saltpep_prob_pt05).tif",
    "ex12_laplacian.png": "ch03/DIP3E_Original_Images_CH03/Fig0338(a)(blurry_moon).tif",
    "ex13_unsharp_highboost.png": "ch03/DIP3E_Original_Images_CH03/Fig0340(a)(dipxe_text).tif",
    "ex14_combined_enhancement.png": "ch03/DIP3E_Original_Images_CH03/Fig0343(a)(skeleton_orig).tif",
    "ex15_notch_filter.png": "ch04/DIP3E_Original_Images_CH04/Fig0464(a)(car_75DPI_Moire).tif",
}


def main() -> None:
    SELECTED.mkdir(parents=True, exist_ok=True)
    for output_name, source_relative in FILES.items():
        source = ROOT / "input" / "dip3e" / source_relative
        output = SELECTED / output_name
        if not source.is_file():
            raise FileNotFoundError(source)
        if output.is_symlink():
            output.unlink()
        with Image.open(source) as image:
            image.load()
            image.save(output, format="PNG", optimize=True)


if __name__ == "__main__":
    main()
