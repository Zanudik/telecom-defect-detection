"""Выбор фотографии и просмотр предсказаний в обычном окне Windows."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

from PIL import Image, ImageOps, ImageTk
from ultralytics import YOLO

# Правило для учебной демонстрации. Модель предсказывает только тип дефекта.
CLASSES = [
    ("Коррозия соединения", "высокая"),
    ("Поверхностная коррозия", "средняя"),
    ("Повреждение покрытия", "требует осмотра"),
]


def open_photo():
    """Открывает выбранное фото, запускает детектор и выводит рамки и список найденных дефектов. Если пользователь отменил выбор, окно не меняется."""
    path = filedialog.askopenfilename(filetypes=[("Фотографии", "*.jpg *.jpeg *.png *.webp")])
    if not path:
        return
    try:
        with Image.open(path) as source:
            photo = ImageOps.exif_transpose(source).convert("RGB")
        result = model.predict(photo, imgsz=512, conf=0.25, verbose=False)[0]
        # plot() возвращает массив BGR, а Pillow ожидает RGB.
        picture = Image.fromarray(result.plot()[:, :, ::-1])
        picture.thumbnail((850, 530))
        view.image = ImageTk.PhotoImage(picture)
        view.config(image=view.image)
        report.delete(1.0, tk.END)
        for box in result.boxes:
            name, severity = CLASSES[int(box.cls.item())]
            report.insert(tk.END, f"{name}   |   {box.conf.item():.1%}   |   критичность {severity}\n")
        if not len(result.boxes):
            report.insert(tk.END, "При пороге 0.25 целевых дефектов не найдено.")
    except Exception as error:
        messagebox.showerror("Не удалось обработать фото", str(error))


if __name__ == "__main__":
    weights = Path(__file__).with_name("best.pt")
    if not weights.exists():
        raise SystemExit("Сначала запусти train.py и дождись появления best.pt.")
    model = YOLO(weights)
    window = tk.Tk()
    window.title("Осмотр металлоконструкций")
    tk.Button(window, text="Открыть фотографию", command=open_photo).pack(pady=8)
    view = tk.Label(window)
    view.pack()
    report = tk.Text(window, width=76, height=6, font=("Segoe UI", 11))
    report.pack(padx=12, pady=8)
    tk.Label(window, text="Критичность условная. Она задана по классу дефекта.").pack(pady=5)
    window.mainloop()
