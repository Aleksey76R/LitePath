"""Сквозной пайплайн: чтение данных -> синхронизация -> препроцессинг -> детекция -> планирование."""

import os
import time
import numpy as np
import onnxruntime as ort
import cv2

from cv_utils.sync import match_frames_to_lidar
from lidar_utils.preprocess import preprocess_lidar

def load_yolo_model(model_path):
    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    return session, input_name

def preprocess_image(img, target_size=320):
    img_resized = cv2.resize(img, (target_size, target_size))
    img_rgd = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_tensor = img_rgd.transpose(2, 0, 1)
    img_tensor = img_tensor.astype(np.float32) / 255.0
    img_tensor = np.expand_dims(img_tensor, axis=0) # Добавляем батч
    return img_tensor

def generate_dummy_lidar(num_points=10000):
    points = np.random.uniform(-10, 10, size=(num_points, 3))
    points[:, 2] = np.random.uniform(-2, 5, size=num_points)
    return points

def planner_stub(detections, lidar_points):
    return {"speed_mps": 2.0, "steer_angle_deg": 0.0, "status": "OK"}

def run_pipeline(image_dir, onnex_model_path, num_frames=10):
    session, input_name = load_yolo_model(onnex_model_path)

    image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.png') or f.endswith('.jpg')])
    if not image_files:
        print("Картинки не найдены!")
        return
        
    print(f"Найдено {len(image_files)} картинок. Обрабатываем первые {num_frames}...")
    
    cam_ts = [i * 0.033 for i in range(num_frames)]
    lidar_ts = [i * 0.1 for i in range(num_frames)]
    
    sync_matches = match_frames_to_lidar(cam_ts, lidar_ts, max_dt=0.05)
    
    total_time = 0.0
    
    for i, match in enumerate(sync_matches):
        if i >= num_frames:
            break
            
        img_path = os.path.join(image_dir, image_files[i])
        img = cv2.imread(img_path)
        
        lidar_points = generate_dummy_lidar()
        
        clean_lidar = preprocess_lidar(lidar_points, voxel_size=0.15)
        
        img_tensor = preprocess_image(img, target_size=320)
        
        t0 = time.perf_counter()
        outputs = session.run(None, {input_name: img_tensor})
        t1 = time.perf_counter()
        
        inference_time = (t1 - t0) * 1000.0
        total_time += inference_time
        
        detections = [] 
        
        control = planner_stub(detections, clean_lidar)
        
        # Вывод статуса
        print(f"Кадр {i+1}: детекций={len(detections)}, "
              f"лидар={len(clean_lidar)} точек, "
              f"YOLO={inference_time:.1f} мс, "
              f"команда: {control['speed_mps']} м/с, {control['steer_angle_deg']} град")

    print("-" * 50)
    print(f"Среднее время инференса YOLO: {total_time / min(num_frames, len(sync_matches)):.2f} мс")

if __name__ == "__main__":
    IMAGE_DIR = "data/yolo_dataset/images/val"
    ONNX_MODEL = "models/weights/best.onnx"
    run_pipeline(IMAGE_DIR, ONNX_MODEL, num_frames=10)