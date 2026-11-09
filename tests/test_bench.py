"""Тесты для скриптов бенчмарка."""
import numpy as np
from benchmarks.run_bench import bench
from benchmarks.profile_pipeline import profile_lidar_pipeline
from lidar_utils.preprocess import filter_by_height


def test_bench_returns_dict():
    points = np.random.uniform(-1, 1, size=(100, 3))
    res = bench(filter_by_height, points, n_runs=2)
    
    assert "mean_ms" in res
    assert "median_ms" in res
    assert "p95_ms" in res
    assert "output_size" in res


def test_profile_returns_percentages():
    points = np.random.uniform(-1, 1, size=(100, 3))
    res = profile_lidar_pipeline(points)
    
    total_pct = res["height_pct"] + res["outliers_pct"] + res["voxel_pct"]
    assert abs(total_pct - 100.0) < 0.01  # Допуск на округление float