import csv
import hashlib
import random
from pathlib import Path
from itertools import combinations

from PIL import Image, ImageEnhance, ImageOps

DATA = Path(__file__).resolve().parent / "data"
IMAGES = DATA / "images/train"
LABELS = DATA / "labels/train"


def choose(rows, rng):
    """Подбирает 40 исходных кадров так, чтобы число рамок после аугментации было одинаковым для классов."""
    target = 0 if rows[0]["class"] == "background" else 46
    rng.shuffle(rows)
    total = sum(int(r["n_boxes"]) for r in rows)
    for skip in combinations(rows, 4):
        if total - sum(int(r["n_boxes"]) for r in skip) == target:
            return [r for r in rows if r not in skip]
    raise ValueError("Проверь состав исходной выборки.")


def transform(row, flip, brightness, contrast):
    """Создаёт дополнительный снимок и его YOLO-разметку. При отражении пересчитывает координату центра рамки."""
    source = row["id"]
    name = "aug_" + source
    with Image.open(IMAGES / (source + ".jpg")) as f:
        image = f.convert("RGB")
    if flip:
        image = ImageOps.mirror(image)
    image = ImageEnhance.Brightness(image).enhance(brightness)
    image = ImageEnhance.Contrast(image).enhance(contrast)
    dest = IMAGES / (name + ".jpg")
    image.save(dest, quality=95)

    labels = []
    for line in (LABELS / (source + ".txt")).read_text().splitlines():
        c, x, y, w, h = line.split()
        if flip:
            x = f"{1 - float(x):.8f}"
        labels.append(f"{c} {x} {y} {w} {h}\n")
    (LABELS / (name + ".txt")).write_text("".join(labels), encoding="utf-8")
    return dict(row, id=name, parent=source, flip=int(flip), brightness=brightness,
                contrast=contrast, sha256=hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    rng = random.Random(42)
    with (DATA / "originals.csv").open(encoding="utf-8-sig") as file:
        originals = list(csv.DictReader(file))
    rows = originals.copy()
    for category in ("joint_rust", "surface_rust", "coating_damage", "background"):
        group = [r for r in originals if r["split"] == "train" and r["class"] == category]
        selected = choose(group, rng)
        # Одинаковый набор преобразований для каждого класса и фона.
        for i, row in enumerate(selected):
            gain = [0.80, 0.92, 1.15, 1.30, 1.35][i % 5]
            contrast = round(rng.uniform(0.90, 1.15), 3)
            rows.append(transform(row, i % 2 == 0, gain, contrast))

    with (DATA / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
    print("Сохранено производных изображений:", len(rows) - len(originals))
