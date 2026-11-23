"""Скрипт для экспорта обученной YOLO-модели из PyTorch (.pt) в ONNX (.onnx)."""

from ultralytics import YOLO
import os

if __name__ == "__main__":
    pt_path = "models/weights/best.pt"

    if not os.path.exists(pt_path):
        print(f"Ошибка: Файл {pt_path} не найден!")
        print("Проверь, что обучение завершилось и файл best.pt лежит в models/weights/carla_baseline/weights/")

    else:
        print(f"Загружаем модель: {pt_path}")
        
        model = YOLO(pt_path)
        
        print("Экспортируем в ONNX (это может занять 10-20 секунд)...")
        model.export(format="onnx", imgsz=320)        
        print("Готово! Файл .onnx должен появиться рядом с .pt")