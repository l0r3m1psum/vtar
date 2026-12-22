"""End-to-end latency (batch 1) on the ZCU104 of the fp32 models of
eval_imagenet_board.py and of their per-tensor and per-axis int8
quantizations:
  * in onnxruntime on the board's CPU (4 Cortex-A53), the fp32 models and the
    quantized ones (floating point scales), timed by board/ort_bench.py in
    ~/ort-venv on the board;
  * compiled for VTA, integer arithmetic only, timed by the time_evaluator of
    the Relax VM on the board (VTA plus the operators left on the CPU), with
    the input already in the device memory.

Usage (from the repository root, with the board's RPC server running and the
models quantized and compiled by eval_imagenet_board.bat):
    python python/latency_board.py
"""
import argparse
import gc
import json
import subprocess

import numpy
import tvm
from tvm import relax, rpc

import run_vta_board
from eval_imagenet_board import LIBS, MODELS, NORMALIZE, QUANTIZATIONS, board_models, ort_models

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--models", nargs="+", default=list(NORMALIZE), choices=list(NORMALIZE))
parser.add_argument("--cores", type=int, default=0,
    help="Use only this many CPU cores, 0 for all: onnxruntime is pinned with taskset and gets one"
    " thread per core, the thread pool of the CPU kernels of the VTA models is configured the same way.")
parser.add_argument("--no-vta", action="store_true", help="Only time onnxruntime.")
parser.add_argument("--host", default="192.168.2.99")
parser.add_argument("--port", type=int, default=9091)
parser.add_argument("--user", default="xilinx")
parser.add_argument("--board-dir", default="/home/xilinx/vtar023")
args = parser.parse_args()

# onnxruntime on the board's CPU.
remote_dir = "%s/latency" % args.board_dir
run_vta_board.ssh(args, "mkdir -p %s" % remote_dir)
files = ["python/board/ort_bench.py"] + [str(MODELS / ("%s.onnx" % m)) for m in ort_models(args.models)]
subprocess.run(["scp", "-q", *files, "%s@%s:%s/" % (args.user, args.host, remote_dir)], check=True)
limit = ("taskset -c 0-%d " % (args.cores - 1), "--threads %d " % args.cores) if args.cores else ("", "")
proc = run_vta_board.ssh(args, "cd %s && %s~/ort-venv/bin/python ort_bench.py %s%s" % (
    remote_dir, limit[0], limit[1], " ".join("%s.onnx" % m for m in ort_models(args.models))), capture_output=True, text=True)
ort = {}
for line in proc.stdout.splitlines():
    r = json.loads(line)
    ort[r["model"][:-len(".onnx")]] = (r["median_ms"], r["std_ms"])
    print("ORT  %-40s %8.2f +- %6.2f ms" % (r["model"], r["median_ms"], r["std_ms"]), flush=True)

# VTA, one RPC session per model (see run_zoo_board.py).
vta = {}
if not args.no_vta:
    run_vta_board.program_fpga(args)
for m in [] if args.no_vta else board_models(args.models):
    remote = rpc.connect(args.host, args.port, session_timeout=0)
    if args.cores:
        # The thread pool of the CPU kernels: N threads (kBig, the cores are
        # all the same; a list of cores can't be passed over RPC).
        remote.get_function("runtime.config_threadpool")(1, args.cores)
    lib = "%s_vt2.tar" % m
    remote.upload(str(LIBS / lib))
    dev, cpu = remote.ext_dev(0), remote.cpu()
    vm = relax.VirtualMachine(remote.load_module(lib), [dev, cpu])
    x = numpy.random.default_rng(0).random((1, 3, 224, 224), numpy.float32)
    vm.set_input("main", tvm.runtime.tensor(x, dev))
    # One warm-up run is done by time_evaluator.
    t = numpy.array(vm.time_evaluator("invoke_stateful", dev, number=1, repeat=20)("main").results) * 1e3
    del vm, dev, cpu, remote
    gc.collect()
    vta[m] = (numpy.median(t), t.std())
    print("VTA  %-40s %8.2f +- %6.2f ms" % (m, *vta[m]), flush=True)

def cell(r):
    return "%.2f +- %.2f" % r if r else "-"

print("\nEnd-to-end latency per image (ms, median +- std)\n")
print("| Model | fp32 ORT | " + " | ".join("int8 per-%s ORT" % q for q in QUANTIZATIONS) + " | "
    + " | ".join("IAO per-%s VTA" % q for q in QUANTIZATIONS) + " |")
print("|---" * (1 + 1 + 2 * len(QUANTIZATIONS)) + "|")
for b in args.models:
    q = ["%s-int8-%s" % (b, x) for x in QUANTIZATIONS]
    print("| %s | %s | %s | %s |" % (b, cell(ort.get(b)),
        " | ".join(cell(ort.get(m)) for m in q), " | ".join(cell(vta.get(m)) for m in q)))
