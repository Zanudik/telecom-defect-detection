"""Обучение детектора на своих трёх классах."""
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


if __name__ == "__main__":
    device = 0 if torch.cuda.is_available() else "cpu"
    print("Устройство:", torch.cuda.get_device_name(0) if device == 0 else "CPU")
    model = YOLO(ROOT / "yolo11n.pt")
    model.train(
        data=str(ROOT / "data/data.yaml"),
        epochs=100, patience=0, imgsz=512, batch=4,
        device=device, workers=0, seed=42, amp=False,
        # Небольшие повороты, отражения и изменение яркости во время обучения.
        degrees=10, fliplr=0.5, hsv_v=0.3, scale=0.2, mosaic=0.3,
        project=str(ROOT / "runs"), name="train",
    )
    # Лучшие веса по валидации. Их же читают evaluate.py и app.py.
    shutil.copyfile(model.trainer.best, ROOT / "best.pt")
    print("Готово:", ROOT / "best.pt")
