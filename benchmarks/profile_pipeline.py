"""Профилировщик пайплайна препроцессинга лидара.

Замеряет время каждого этапа последовательно (высота -> выбросы -> воксели)
и показывает долю каждого этапа в общем времени.
"""

import numpy as np
import time 
from lidar_utils.preprocess import filter_by_height, remove_outliers, voxel_downsample

def profile_lidar_pipeline(points, voxel_size=0.15, z_min=-1.0, z_max=3.0):
    # 1. Фильтр по высоте
    t0 = time.perf_counter()
    p1 = filter_by_height(points, z_min, z_max)
    t1 = time.perf_counter()
    t_height = (t1 - t0) * 1000.0

    # 2. Удаление выбросов
    t2 = time.perf_counter()
    p2 = remove_outliers(p1)
    t3 = time.perf_counter()
    t_outliers = (t3 - t2) * 1000.0

    # 3. Вокселизация
    t4 = time.perf_counter()
    p3 = voxel_downsample(p2, voxel_size)
    t5 = time.perf_counter()
    t_voxel = (t5 - t4) * 1000.0

    t_total = t_height + t_outliers + t_voxel

    return {
        "total_ms": t_total,
        "height_ms": t_height,
        "outliers_ms": t_outliers,
        "voxel_ms": t_voxel,
        "height_pct": (t_height / t_total) * 100 if t_total > 0 else 0,
        "outliers_pct": (t_outliers / t_total) * 100 if t_total > 0 else 0,
        "voxel_pct": (t_voxel / t_total) * 100 if t_total > 0 else 0,
        "points_in": len(points),
        "points_out": len(p3),
    }

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    points = rng.uniform(-10, 10, size=(10000, 3))
    points[:, 2] = rng.uniform(-2, 5, size=10000)

    results = []
    for _ in range(10):
        results.append(profile_lidar_pipeline(points))

    avg = {k: np.mean([r[k] for r in results]) for k in results[0]}

    print(f"Исходное облако: {avg['points_in']} точек")
    print(f"После пайплайна: {avg['points_out']:.0f} точек\n")
    print("Профиль времени (среднее за 10 прогонов):")
    print("-" * 50)
    print(f"1. filter_by_height: {avg['height_ms']:.2f} ms ({avg['height_pct']:.1f}%)")
    print(f"2. remove_outliers:  {avg['outliers_ms']:.2f} ms ({avg['outliers_pct']:.1f}%)")
    print(f"3. voxel_downsample: {avg['voxel_ms']:.2f} ms ({avg['voxel_pct']:.1f}%)")
    print("-" * 50)
    print(f"ИТОГО:               {avg['total_ms']:.2f} ms")