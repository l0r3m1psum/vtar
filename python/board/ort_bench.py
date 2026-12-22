"""Runs on the board (in ~/ort-venv): the latency of ONNX models in
onnxruntime on the CPU, one JSON line per model with the median and the
standard deviation in ms.

    ~/ort-venv/bin/python ort_bench.py [--threads N] model1.onnx model2.onnx ...

--threads sets the threads of onnxruntime (default: one per core).
"""
import json
import sys
import time

import numpy
import onnxruntime

paths = sys.argv[1:]
options = onnxruntime.SessionOptions()
if paths[0] == "--threads":
    options.intra_op_num_threads = int(paths[1])
    paths = paths[2:]

for path in paths:
    session = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in inp.shape] # Batch 1.
    feed = {inp.name: numpy.random.default_rng(0).random(shape, numpy.float32)}
    for _ in range(5):
        session.run(None, feed)
    times = []
    for _ in range(50):
        start = time.perf_counter()
        session.run(None, feed)
        times.append((time.perf_counter() - start) * 1e3)
    print(json.dumps({"model": path, "median_ms": float(numpy.median(times)), "std_ms": float(numpy.std(times))}), flush=True)
