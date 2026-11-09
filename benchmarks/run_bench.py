"""Бенчмарк для замера производительности функций препроцессинга лидара.

Замеряет mean, median и p95 (95-й перцентиль) времени выполнения.
Использует time.perf_counter() для точных замеров.
"""

import time
import numpy as np
from lidar_utils.preprocess import filter_by_height, remove_outliers, voxel_downsample

def bench(func, points, n_runs=10, **kwargs):
    times = []
    result = None

    result = func(points, **kwargs)

    for _ in range(n_runs):
        t0 = time.perf_counter()
        result = func(points, **kwargs)
        t1 = time.perf_counter()
        times.append((t1-t0) * 1000.0)

    times = np.array(times)
    return {
        "mean_ms": float(times.mean()),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "output_size": len(result),
    }

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    points = rng.uniform(-10, 10, size=(10000, 3))
    points[:, 2] = rng.uniform(-2, 5, size=10000)

    print(f"Исходное облако: {len(points)} точек\n")
    print("Замер производительности (10 прогонов):")
    print("-" * 60)

    res_filter = bench(filter_by_height, points, n_runs=10, z_min=-1.0, z_max=3.0)
    print(f"filter_by_height:  mean={res_filter['mean_ms']:.2f} ms | "
          f"median={res_filter['median_ms']:.2f} ms | p95={res_filter['p95_ms']:.2f} ms | "
          f"осталось точек: {res_filter['output_size']}")

    res_outliers = bench(remove_outliers, points, n_runs=10, k=10)
    print(f"remove_outliers:   mean={res_outliers['mean_ms']:.2f} ms | "
          f"median={res_outliers['median_ms']:.2f} ms | p95={res_outliers['p95_ms']:.2f} ms | "
          f"осталось точек: {res_outliers['output_size']}")

    res_voxel = bench(voxel_downsample, points, n_runs=10, voxel_size=0.15)
    print(f"voxel_downsample:  mean={res_voxel['mean_ms']:.2f} ms | "
          f"median={res_voxel['median_ms']:.2f} ms | p95={res_voxel['p95_ms']:.2f} ms | "
          f"осталось точек: {res_voxel['output_size']}")
    print("-" * 60)