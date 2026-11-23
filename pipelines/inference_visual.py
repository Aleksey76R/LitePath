"""Скрипт для инференса YOLO с постобработкой (NMS) и визуализацией (сохранение в видео)."""

import os
import cv2
import numpy as np
import onnxruntime as ort


def preprocess_image(img, target_size=320):
    """Ресайз и нормализация картинки для YOLO."""
    img_resized = cv2.resize(img, (target_size, target_size))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_tensor = img_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(img_tensor, axis=0)


def numpy_nms(boxes, scores, iou_threshold=0.45):
    """Простая реализация NMS на NumPy."""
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


def draw_boxes(img, boxes, class_names):
    """Рисует рамки. Ожидает координаты [x1, y1, x2, y2, conf, cls_id]."""
    for box in boxes:
        x1, y1, x2, y2, conf, cls_id = box
        cls_id = int(cls_id)
        
        # Масштабируем из 320x320 в реальный размер картинки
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
    OUTPUT_VIDEO = "benchmarks/results/demo_output.mp4"
    class_names = ["automobile", "bike", "motorbike", "traffic_light", "traffic_sign"]
    
    session = ort.InferenceSession(ONNX_MODEL)
    input_name = session.get_inputs()[0].name
    
    image_files = sorted([f for f in os.listdir(IMAGE_DIR) if f.endswith(('.png', '.jpg'))])
    if not image_files:
        print("Картинки не найдены!")
        return

    sample_img = cv2.imread(os.path.join(IMAGE_DIR, image_files[0]))
    h, w = sample_img.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, 10.0, (w, h))
    
    print(f"Обработка {len(image_files)} кадров...")
    
    for i, file_name in enumerate(image_files):
        img_path = os.path.join(IMAGE_DIR, file_name)
        img = cv2.imread(img_path)
        
        img_tensor = preprocess_image(img, target_size=320)
        outputs = session.run(None, {input_name: img_tensor})
        
        # outputs[0] имеет размер [1, 84, 8400]. Транспонируем в [8400, 84]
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
        
        if boxes:
            boxes = np.array(boxes)
            scores = np.array(scores)
            class_ids = np.array(class_ids)
            
            # КОНВЕРТАЦИЯ ИЗ ЦЕНТРОВ В УГЛЫ (для правильного NMS и рисования)
            boxes_xyxy = np.zeros_like(boxes)
            boxes_xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2  # x1
            boxes_xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2  # y1
            boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2  # x2
            boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2  # y2
            
            keep_indices = numpy_nms(boxes_xyxy, scores, iou_threshold=0.45)
            
            final_boxes = []
            for idx in keep_indices:
                final_boxes.append([
                    boxes_xyxy[idx][0], boxes_xyxy[idx][1], 
                    boxes_xyxy[idx][2], boxes_xyxy[idx][3], 
                    scores[idx], class_ids[idx]
                ])
            
            img = draw_boxes(img, np.array(final_boxes), class_names)
        
        out.write(img)
        
        if (i + 1) % 50 == 0:
            print(f"Обработано {i + 1} / {len(image_files)} кадров")

    out.release()
    print(f"Готово! Видео сохранено как {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()