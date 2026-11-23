"""Конвертация датасета CARLA из COCO в формат YOLO."""

import json
import os
import shutil

# Пути
BASE_DIR = "data/dataset_carla"
OUT_DIR = "data/yolo_dataset"

def convert_split(split_name, json_file):
    print(f"Конвертация {split_name}...")
    
    # 1. Загружаем JSON
    with open(os.path.join(BASE_DIR, "annotations", json_file), 'r') as f:
        coco = json.load(f)

    # 2. Создаем папки
    os.makedirs(f"{OUT_DIR}/images/{split_name}", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/labels/{split_name}", exist_ok=True)

    # 3. Словарь: ID картинки -> её имя и размеры
    img_info = {img['id']: img for img in coco['images']}
    
    # 4. Словарь классов (перенумеровываем ID классов с 1..N в 0..N-1 для YOLO)
    cat_info = {cat['id']: i for i, cat in enumerate(coco['categories'])}

    # 5. Собираем все аннотации по картинкам
    annotations_by_img = {}
    for ann in coco['annotations']:
        img_id = ann['image_id']
        if img_id not in annotations_by_img:
            annotations_by_img[img_id] = []
        annotations_by_img[img_id].append(ann)

    # 6. Проходимся по всем картинкам
    for img_id, img in img_info.items():
        file_name = img['file_name']
        w = img['width']
        h = img['height']
        
        # Копируем картинку в папку YOLO
        src_img = os.path.join(BASE_DIR, "images", file_name)
        dst_img = os.path.join(OUT_DIR, "images", split_name, file_name)
        if os.path.exists(src_img):
            shutil.copy(src_img, dst_img)
        
        # Создаем txt файл с разметкой
        base_name = os.path.splitext(file_name)[0]
        label_file = os.path.join(OUT_DIR, "labels", split_name, f"{base_name}.txt")
        
        with open(label_file, 'w') as f:
            if img_id in annotations_by_img:
                for ann in annotations_by_img[img_id]:
                    cat_id = ann['category_id']
                    # Координаты COCO: [x_min, y_min, width, height]
                    x_min, y_min, bbox_w, bbox_h = ann['bbox']
                    
                    # Перевод в YOLO
                    x_center = (x_min + bbox_w / 2) / w
                    y_center = (y_min + bbox_h / 2) / h
                    norm_w = bbox_w / w
                    norm_h = bbox_h / h
                    
                    f.write(f"{cat_info[cat_id]} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}\n")

    print(f"Готово: {split_name}")

if __name__ == "__main__":
    # Конвертируем train и test (используем test как val для обучения)
    convert_split("train", "train.json")
    convert_split("val", "test.json")
    
    # Создаем dataset.yaml
    with open(f"{OUT_DIR}/dataset.yaml", 'w') as f:
        f.write(f"path: {os.path.abspath(OUT_DIR)}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n\n")
        f.write("names:\n")
        
        # Читаем классы из train.json
        with open(os.path.join(BASE_DIR, "annotations", "train.json"), 'r') as jf:
            coco = json.load(jf)
            for i, cat in enumerate(coco['categories']):
                # Заменяем пробелы на подчеркивания для совместимости
                clean_name = cat['name'].replace(' ', '_')
                f.write(f"  {i}: {clean_name}\n")
                
    print(f"Создан {OUT_DIR}/dataset.yaml")