from pathlib import Path

from PIL import Image

folder = Path(__file__).resolve().parent
image = Image.open(folder / "images.png")
pixels = image.convert("L").load()
width, height = image.size
left = None
number = 0

for x in range(width + 1):
    has_ink = False
    if x < width:
        for y in range(height):
            if pixels[x, y] < 128:
                if left is None:
                    left, top, bottom = x, y, y
                top = min(top, y)
                bottom = max(bottom, y)
                has_ink = True

    if not has_ink and left is not None:
        number += 1
        image.crop((left, top, x, bottom + 1)).save(folder / f"char_{number}.png")
        left = None
