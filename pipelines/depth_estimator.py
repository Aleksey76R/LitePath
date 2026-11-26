"""Модуль для эвристической оценки расстояния до объектов (Projection)."""

def estimate_distance(bbox_height_px, img_height_px, real_object_height_m=1.5):
    if bbox_height_px <= 1.0:
        return 999.9

    focal_length = float(img_height_px)
    distance = (real_object_height_m * focal_length) / bbox_height_px

    return float(distance)