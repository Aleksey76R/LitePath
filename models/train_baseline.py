"""Скрипт для fine-tune YOLOv8-nano на датасете CARLA."""

from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")

    results = model.train(
        data="data/yolo_dataset/dataset.yaml",
        epochs=10,
        imgsz=640,
        batch=8,
        device="cpu",
        project="models/weights",
        name="carla_baseline",
        exist_ok=True
    )
    
    print("Обучение завершено!")

if __name__ == "__main__":
    main()