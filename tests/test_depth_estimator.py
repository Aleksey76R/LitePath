"""Тесты для эвристической оценки расстояния (Projection)."""
import pytest
from pipelines.depth_estimator import estimate_distance


def test_distance_decreases_with_size():
    img_h = 320
    dist_small = estimate_distance(bbox_height_px=20, img_height_px=img_h)
    dist_big = estimate_distance(bbox_height_px=200, img_height_px=img_h)
    
    assert dist_big < dist_small
    assert dist_big < 5.0


def test_distance_too_small_object():
    dist = estimate_distance(bbox_height_px=0.5, img_height_px=320)
    assert dist == 999.9


def test_distance_returns_float():
    dist = estimate_distance(bbox_height_px=100, img_height_px=320)
    assert isinstance(dist, float)