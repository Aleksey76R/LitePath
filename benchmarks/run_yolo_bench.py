"""Бенчмарк для замера скорости инференса YOLO в формате ONNX на CPU."""

import time
import numpy as np
import onnxruntime as ort

def bench_yolo(onnx_path, n_runs=20):
    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name

    dummy_input = np.random.randn(1, 3, 320, 320).astype(np.float32)

    session.run(None, {input_name: dummy_input})

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: dummy_input})
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)

    times = np.array(times)
    mean_ms = times.mean()
    median_ms = np.median(times)
    p95_ms = np.percentile(times, 95)

    print("-" * 50)
    print(f"Среднее (mean):   {mean_ms:.2f} мс")
    print(f"Медиана (median): {median_ms:.2f} мс")
    print(f"P95 (худший):     {p95_ms:.2f} мс")
    print("-" * 50)
    
if __name__ == "__main__":
    model_path = "models/weights/best.onnx"
    bench_yolo(model_path, n_runs=20)