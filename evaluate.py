from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance
from torchvision.ops import box_iou, box_convert
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
IMAGES = DATA / "images/test"


def variants(image, background):
    """Возвращает исходный кадр и пять вариантов для проверки устойчивости."""
    yield "original", image
    yield "dark", ImageEnhance.Brightness(image).enhance(0.55)
    yield "bright", ImageEnhance.Brightness(image).enhance(1.35)
    yield "rotate", image.rotate(12, expand=True, fillcolor="gray")
    for name, canvas in [("gray", Image.new("RGB", image.size, "gray")),
                         ("photo", background.copy())]:
        canvas.paste(image.resize((480, 480)), (80, 80))
        yield name, canvas


def compare(image, truth, result, folder, filename):
    """Сопоставляет истинные и предсказанные рамки одного класса по IoU без повторного использования предсказаний."""
    boxes = box_convert(truth[:, 1:] * 640, "cxcywh", "xyxy")
    pred = result.boxes.cpu()
    scores = box_iou(boxes, pred.xyxy)
    scores[truth[:, :1] != pred.cls[None, :]] = 0
    overlaps = []
    for row in scores:
        best = row.max().item() if row.numel() else 0
        overlaps.append(best)
        if best > 0:
            scores[:, row.argmax()] = 0

    hits = sum(value >= 0.5 for value in overlaps)
    if hits < len(boxes) or hits < len(pred):
        pair = Image.new("RGB", (1280, 640))
        pair.paste(image)
        pair.paste(Image.fromarray(result.plot()[:, :, ::-1]), (640, 0))
        draw = ImageDraw.Draw(pair)
        for label, box in zip(truth, boxes.tolist()):
            draw.rectangle(box, outline="lime", width=4)
            draw.text(box[:2], result.names[int(label[0])], fill="lime", stroke_width=2, stroke_fill="black", font_size=20)
        pair.save(folder / filename, quality=93)
    return overlaps


if __name__ == "__main__":
    if not (ROOT / "best.pt").exists():
        raise SystemExit("Сначала нужно обучить модель")
    model = YOLO(ROOT / "best.pt")
    metrics = model.val(data=str(DATA / "data.yaml"), split="test", imgsz=512,
                        batch=4, workers=0, project=str(ROOT / "runs"), name="test")
    folder = Path(metrics.save_dir) / "errors"
    folder.mkdir(exist_ok=True)
    background = Image.open(IMAGES / "img253.jpg").convert("RGB")
    counts = {}
    overlaps = []
    for path in sorted(IMAGES.glob("*.jpg")):
        image = Image.open(path).convert("RGB")
        lines = (DATA / "labels/test" / (path.stem + ".txt")).read_text().splitlines()
        truth = torch.tensor([list(map(float, s.split())) for s in lines], dtype=torch.float32).reshape(-1, 5)
        actual = set(truth[:, 0].tolist())
        for mode, photo in variants(image, background):
            result = model.predict(photo, imgsz=512, conf=0.25, verbose=False)[0]
            found = set(result.boxes.cls.tolist())
            stats = counts.setdefault(mode, np.zeros((3, 3), dtype=int))
            for c in range(3):
                stats[c, 0] += c in actual and c in found       # TP
                stats[c, 1] += c not in actual and c in found   # FP
                stats[c, 2] += c in actual and c not in found   # FN
            if mode == "original":
                overlaps.extend(compare(image, truth, result, folder, path.name))

    report = [f"mAP50 = {metrics.box.map50:.4f}", f"mAP50-95 = {metrics.box.map:.4f}",
              f"Mean IoU = {np.mean(overlaps):.4f}"]
    for mode, stats in counts.items():
        tp, fp, fn = stats.T
        f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        report.append(f"Macro-F1 ({mode}) = {f1.mean():.4f}")
    print(*report, sep="\n")
    (folder.parent / "metrics.txt").write_text("\n".join(report), encoding="utf-8")
    print("Результаты:", folder.parent)
