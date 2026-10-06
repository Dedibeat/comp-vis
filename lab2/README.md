# Computer Vision - Lab 2

This workspace is prepared for the 15 image-processing exercises listed in
`instruction.txt`. The exercises themselves are intentionally left for the
student.

## Start here

```bash
./setup_lab.sh
octave-cli --quiet --eval "verify_environment"
```

Then open `lab2_workbook.m` and work through its `%%` sections. Each section
already points to a suitable input image and a stable output folder.

The detailed English guide is generated from `report/lab2_guide.tex`:

```bash
./compile_guide.sh
```

The final handout is `output/pdf/lab2_exercise_guide.pdf`.

## Layout

- `input/dip3e/`: original DIP 3/e Chapter 2, 3, and 4 images.
- `input/selected/`: clean PNG copies with short names for the images used by this lab.
- `output/results/ex01` ... `ex15`: save experimental results here.
- `lab_config.m`: paths and expected output locations.
- `verify_environment.m`: checks Octave, the Image package, and every input.
- `lab2_workbook.m`: non-solution starter workbook with one section per task.
- `report/`: LaTeX source for the lab guide.

The downloaded book images are provided by the authors for personal educational
or research use. Keep their original `0_README.txt` files with the data and do
not redistribute the image packs.
