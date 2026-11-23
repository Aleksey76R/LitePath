"""Скрипт для валидации ONNX-модели на отложенной выборке (val)."""

import os
import json
from ultralytics import YOLO

ONNX_MODEL = "models/weights/best.onnx"
DATA_YAML = "data/yolo_dataset/dataset.yaml"
RESULTS_DIR = "benchmarks/results"

def main():
    model = YOLO(ONNX_MODEL)

    metrics = model.val(data=DATA_YAML, imgsz=320, device='cpu')

    mAP50 = metrics.box.map50
    mAP50_95 = metrics.box.map
    precision = metrics.box.mp
    recall = metrics.box.mr

    print("-" * 50)
    print(f"mAP@0.5:      {mAP50:.4f}")
    print(f"mAP@0.5:0.95: {mAP50_95:.4f}")
    print(f"Precision:    {precision:.4f}")
    print(f"Recall:       {recall:.4f}")
    print("-" * 50)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    result_data = {
        "model": "ONNX 320x320",
        "mAP50": float(mAP50),
        "mAP50_95": float(mAP50_95),
        "precision": float(precision),
        "recall": float(recall)
    }
    
    with open(f"{RESULTS_DIR}/onnx_metrics.json", "w") as f:
        json.dump(result_data, f, indent=4)
        
    print(f"Результаты сохранены в {RESULTS_DIR}/onnx_metrics.json")

if __name__ == "__main__":
    main()