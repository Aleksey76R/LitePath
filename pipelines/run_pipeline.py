"""Сквозной пайплайн: камера + лидар -> детекция -> планирование."""

import os
import time
import cv2
import numpy as np
import onnxruntime as ort

from cv_utils.sync import match_frames_to_lidar
from lidar_utils.preprocess import preprocess_lidar
from pipelines.planner import PlannerFSM


def preprocess_image(img, target_size=320):
    img_resized = cv2.resize(img, (target_size, target_size))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_tensor = img_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(img_tensor, axis=0)


def numpy_nms(boxes, scores, iou_threshold=0.45):
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


def generate_dummy_lidar(num_points=10000):
    points = np.random.uniform(-10, 10, size=(num_points, 3))
    points[:, 2] = np.random.uniform(-2, 5, size=num_points)
    return points


def draw_boxes(img, boxes, class_names):
    for box in boxes:
        x1, y1, x2, y2, conf, cls_id = box
        cls_id = int(cls_id)
        x1 = int(x1 * img.shape[1] / 320)
        y1 = int(y1 * img.shape[0] / 320)
        x2 = int(x2 * img.shape[1] / 320)
        y2 = int(y2 * img.shape[0] / 320)
        color = (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{class_names[cls_id]} {conf:.2f}"
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return img


def main():
    ONNX_MODEL = "models/weights/best.onnx"
    IMAGE_DIR = "data/yolo_dataset/images/val"
    OUTPUT_VIDEO = "benchmarks/results/demo_pipeline.mp4"
    class_names = ["automobile", "bike", "motorbike", "traffic_light", "traffic_sign"]
    
    session = ort.InferenceSession(ONNX_MODEL)
    input_name = session.get_inputs()[0].name
    planner = PlannerFSM()
    
    image_files = sorted([f for f in os.listdir(IMAGE_DIR) if f.endswith(('.png', '.jpg'))])
    if not image_files:
        print("Картинки не найдены!")
        return

    sample_img = cv2.imread(os.path.join(IMAGE_DIR, image_files[0]))
    h, w = sample_img.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, 10.0, (w, h))
    
    cam_ts = [i * 0.033 for i in range(len(image_files))]
    lidar_ts = [i * 0.1 for i in range(len(image_files))]
    sync_matches = match_frames_to_lidar(cam_ts, lidar_ts, max_dt=0.05)
    
    print(f"Обработка {len(image_files)} кадров...")
    
    for i, file_name in enumerate(image_files):
        if i >= len(sync_matches):
            break
            
        img_path = os.path.join(IMAGE_DIR, file_name)
        img = cv2.imread(img_path)
        
        lidar_points = generate_dummy_lidar()
        clean_lidar = preprocess_lidar(lidar_points, voxel_size=0.15)
        
        img_tensor = preprocess_image(img, target_size=320)
        outputs = session.run(None, {input_name: img_tensor})
        preds = np.transpose(outputs[0][0], (1, 0))
        
        boxes = []
        scores = []
        class_ids = []
        
        for pred in preds:
            class_scores = pred[4:]
            class_id = np.argmax(class_scores)
            conf = class_scores[class_id]
            if conf > 0.25:
                boxes.append(pred[:4])
                scores.append(conf)
                class_ids.append(class_id)
        
        final_boxes = []
        control = {"speed_mps": 0.0, "steer_angle_deg": 0.0, "status": "NoDetections"}
        
        if boxes:
            boxes = np.array(boxes)
            scores = np.array(scores)
            class_ids = np.array(class_ids)
            
            boxes_xyxy = np.zeros_like(boxes)
            boxes_xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
            boxes_xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
            boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
            boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
            
            keep_indices = numpy_nms(boxes_xyxy, scores, iou_threshold=0.45)
            
            for idx in keep_indices:
                final_boxes.append([
                    boxes_xyxy[idx][0], boxes_xyxy[idx][1], 
                    boxes_xyxy[idx][2], boxes_xyxy[idx][3], 
                    scores[idx], class_ids[idx]
                ])
            
            detections_for_planner = []
            for b in final_boxes:
                detections_for_planner.append({
                    "bbox": (b[0], b[1], b[2], b[3]),
                    "class_name": class_names[int(b[5])],
                    "confidence": b[4]
                })
            
            control = planner.update(detections_for_planner, img_height=img.shape[0])
            img = draw_boxes(img, np.array(final_boxes), class_names)
        
        status_text = f"Speed: {control['speed_mps']:.1f} m/s | Status: {control['status']}"
        cv2.putText(img, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        out.write(img)
        
        if (i + 1) % 50 == 0:
            print(f"Обработано {i + 1} / {len(image_files)} кадров")

    out.release()
    print(f"Готово! Видео сохранено как {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()