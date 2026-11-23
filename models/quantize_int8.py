"""Скрипт для INT8-квантования модели YOLO в формате ONNX."""

import os
import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader

# Пути
FP32_MODEL = "models/weights/best.onnx"
INT8_MODEL = "models/weights/best_int8.onnx"
CALIB_DIR = "data/yolo_dataset/images/train"

class YoloCalibrationReader(CalibrationDataReader):
    def __init__(self, calib_dir, input_name, num_samples=100):
        self.input_name = input_name
        self.samples = []
        
        # Берем первые 100 картинок для калибровки
        files = sorted(os.listdir(calib_dir))[:num_samples]
        print(f"Найдено {len(files)} картинок для калибровки.")
        
        for file_name in files:
            img_path = os.path.join(calib_dir, file_name)
            
            # 1. Читаем картинку через OpenCV (как это делает YOLO)
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            # 2. Ресайз до 640x640 (размер входа модели)
            img = cv2.resize(img, (640, 640))
            
            # 3. Перевод BGR -> RGB (YOLO ожидает RGB)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # 4. Нормализация (делим на 255) и перевод в нужный формат [1, 3, 640, 640]
            img = img.transpose(2, 0, 1) # HWC -> CHW
            img = img.astype(np.float32) / 255.0
            img = np.expand_dims(img, axis=0) # Добавляем батч
            
            self.samples.append({self.input_name: img})
            
    def get_next(self):
        if not self.samples:
            return None
        return self.samples.pop(0)

if __name__ == "__main__":
    print("Загрузка FP32 модели...")
    session = ort.InferenceSession(FP32_MODEL)
    input_name = session.get_inputs()[0].name
    
    print("Настройка калибровочного ридера...")
    calib_reader = YoloCalibrationReader(CALIB_DIR, input_name, num_samples=100)
    
    print("Запуск INT8 квантования (это может занять 1-2 минуты)...")
    quantize_static(
        model_input=FP32_MODEL,
        model_output=INT8_MODEL,
        calibration_data_reader=calib_reader,
        quant_format=ort.quantization.QuantFormat.QDQ, # ВОЗВРАЩАЕМ QDQ
        per_channel=True,
        reduce_range=True
    )
    print(f"Готово! INT8 модель сохранена как {INT8_MODEL}")