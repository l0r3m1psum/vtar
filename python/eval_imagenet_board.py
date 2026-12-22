"""Top-1/top-5 accuracy on the ImageNet validation set of the fp32 models of the
ONNX zoo and of their per-tensor and per-axis int8 quantizations
(quantize_model.py, <model>-int8-tensor and <model>-int8-axis). The quantized
models run compiled for VTA on the ZCU104 board (integer arithmetic only) and,
like the fp32 models, in onnxruntime on the host (floating point scales). Both
get the same inputs, so their agreement shows what the VTA compilation changes.

The board time dominates (~1.5 s per image for four models), so by default
only the first --per-class images of each class are evaluated (10 per class:
top-1 within ~0.5%). The images
are decoded and preprocessed on the host, ahead of the board (the A53 cores of
the board also run the operators that are not offloaded to VTA), once for all
the models: resize of the short side to 256, center crop 224, then the
normalization of each model (checked with onnxruntime: GoogLeNet from the zoo
wants Caffe style BGR inputs minus the mean, the others torchvision's). Each
normalized input is uploaded once and shared by the models that use it, and the
same arrays are given to onnxruntime.

Each image's top-5 predictions are appended to --output (CSV), and a rerun
skips the images already there, so a long run can be interrupted and resumed.
The images are taken in a fixed random order, so the summary of an
interrupted run is already an estimate over all the classes.
A board call that fails (e.g. a device allocation, once after ~800 images) is
retried in a new RPC session, up to --retries times. Before each session the
board's page cache is dropped (see reclaim_cma).
A board call that takes more than --timeout seconds (a hung RPC session) ends
the process: rerun to resume.

Usage (from the repository root, with the board's RPC server running and the
models quantized and compiled by eval_imagenet_board.bat):
    python python/eval_imagenet_board.py --dataset D:/ILSVRC2012_img_val
"""
import argparse
import collections
import concurrent.futures
import csv
import gc
import os
import pathlib
import random
import sys
import threading
import time

import numpy
import onnxruntime
from PIL import Image
import tvm
from tvm import relax, rpc

import run_vta_board

MODELS = pathlib.Path("build/models")
LIBS = MODELS / "zcu104"
TORCH_MEAN = numpy.array([0.485, 0.456, 0.406], dtype=numpy.float32)
TORCH_STD = numpy.array([0.229, 0.224, 0.225], dtype=numpy.float32)
CAFFE_BGR_MEAN = numpy.array([103.939, 116.779, 123.68], dtype=numpy.float32)
# The fp32 models of the ONNX zoo and the normalization of their inputs.
NORMALIZE = {
    "gluon_resnet18_v1b_Opset18": "torch",
    "shufflenet-v2-12": "torch",
    "mobilenetv2-12": "torch",
    "resnet50-v1-12": "torch",
    "googlenet-12": "caffe_bgr",
}
QUANTIZATIONS = ("tensor", "axis")

def kind(model: str) -> str:
    """The normalization of a model or of one of its quantizations."""
    return NORMALIZE[model.split("-int8-")[0]]

def board_models(bases: list) -> list:
    return ["%s-int8-%s" % (b, q) for b in bases for q in QUANTIZATIONS]

def ort_models(bases: list) -> list:
    return [m for b in bases for m in [b] + board_models([b])]

def load_image(path: str) -> numpy.ndarray:
    """Resize (short side 256) and center crop 224, as uint8 HWC RGB."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = 256 / min(w, h)
    img = img.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BILINEAR)
    w, h = img.size
    l, t = (w - 224) // 2, (h - 224) // 2
    return numpy.asarray(img.crop((l, t, l + 224, t + 224)))

def normalize(img: numpy.ndarray, kind: str) -> numpy.ndarray:
    x = img.astype(numpy.float32)
    if kind == "torch":
        x = (x / 255 - TORCH_MEAN) / TORCH_STD
    else:
        x = x[..., ::-1] - CAFFE_BGR_MEAN
    return numpy.ascontiguousarray(x.transpose(2, 0, 1)[None])

def reclaim_cma(args) -> None:
    """Frees the board's page cache and compacts its memory. The kernel lends
    the idle CMA pages (the pool of the device buffers) to the page cache, and
    after days of uptime it can fail to move them back: a device allocation then
    fails even in a new session (e.g. only 78 MB of the 512 MB allocatable, 351
    MB after this)."""
    run_vta_board.ssh(args, "sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null;"
        " echo 1 | sudo tee /proc/sys/vm/compact_memory >/dev/null")

class Board:
    """An RPC session with the models loaded. The board's RPC server serves one
    session at a time and releases all its device memory when it ends, so
    close() must drop every remote object before connecting again."""

    def __init__(self, args):
        reclaim_cma(args)
        self.remote = rpc.connect(args.host, args.port, session_timeout=0)
        self.dev, cpu = self.remote.ext_dev(0), self.remote.cpu()
        self.vms = {}
        for m in board_models(args.models):
            lib = "%s_vt2.tar" % m
            self.remote.upload(str(LIBS / lib))
            self.vms[m] = relax.VirtualMachine(self.remote.load_module(lib), [self.dev, cpu])

    def run(self, inputs: dict, deadline: list, timeout: float) -> dict:
        """Top-5 of each model, from the normalized inputs (by kind)."""
        board = {}
        deadline[0] = time.monotonic() + timeout
        # The models take their input in the VTA memory.
        inputs_dev = {kind: tvm.runtime.tensor(x, self.dev) for kind, x in inputs.items()}
        for m, vm in self.vms.items():
            deadline[0] = time.monotonic() + timeout
            board[m] = top5(vm["main"](inputs_dev[kind(m)]).numpy())
        deadline[0] = None
        return board

    def close(self) -> None:
        del self.vms, self.dev, self.remote
        gc.collect()

def top5(scores: numpy.ndarray) -> list:
    return [int(i) for i in numpy.argsort(scores.reshape(-1))[::-1][:5]]

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="ImageNet validation set, one folder per class.")
    parser.add_argument("--per-class", type=int, default=10, help="Images per class, 0 for all.")
    parser.add_argument("--max-images", type=int, default=0, help="Stop after this many images (a quick check), 0 for no limit.")
    parser.add_argument("--models", nargs="+", default=list(NORMALIZE), choices=list(NORMALIZE),
        help="The fp32 models, each evaluated with its quantizations.")
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("build/imagenet_board_quant.csv"))
    parser.add_argument("--timeout", type=float, default=60, help="Seconds before a board call is considered hung.")
    parser.add_argument("--retries", type=int, default=3, help="New sessions tried for an image whose board call fails.")
    parser.add_argument("--no-ort", action="store_true", help="Skip the onnxruntime reference.")
    parser.add_argument("--host", default="192.168.2.99")
    parser.add_argument("--port", type=int, default=9091)
    parser.add_argument("--user", default="xilinx")
    parser.add_argument("--board-dir", default="/home/xilinx/vtar023")
    args = parser.parse_args()

    # The classes in sorted order are the 1000 outputs of the models.
    classes = sorted(d.name for d in os.scandir(args.dataset) if d.is_dir())
    assert len(classes) == 1000, len(classes)
    items = []
    for label, c in enumerate(classes):
        files = sorted(os.listdir(os.path.join(args.dataset, c)))
        if args.per_class:
            files = files[:args.per_class]
        items += [(f, label, os.path.join(args.dataset, c, f)) for f in files]
    # In a fixed random order, so that the images done when a run is stopped
    # are a sample of all the classes (and a rerun continues the same order).
    random.Random(0).shuffle(items)

    columns = ["image", "label"] + [
        "%s_%s" % (m, where) for m in ort_models(args.models) for where in ("board", "ort")]
    done = set()
    if args.output.exists():
        with open(args.output, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != columns:
                sys.exit("%s has other columns (other --models?): use another --output" % args.output)
            done = {row["image"] for row in reader}
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="") as f:
            csv.writer(f).writerow(columns)
    todo = [it for it in items if it[0] not in done]
    print("%d images, %d already done" % (len(items), len(items) - len(todo)), flush=True)
    if args.max_images:
        todo = todo[:max(0, args.max_images - len(done))]

    if todo:
        run_vta_board.program_fpga(args)
        board_session = Board(args)
        # Without spinning: the busy threads of onnxruntime slow the RPC calls
        # down (2.55 instead of 1.58 s per image), the models take ~15 ms.
        options = onnxruntime.SessionOptions()
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        ort_sessions = {} if args.no_ort else {
            m: onnxruntime.InferenceSession(str(MODELS / ("%s.onnx" % m)), options, providers=["CPUExecutionProvider"])
            for m in ort_models(args.models)}

        # Kills the process if a board call hangs (resume by running again).
        deadline = [None]
        def watchdog():
            while True:
                time.sleep(1)
                if deadline[0] is not None and time.monotonic() > deadline[0]:
                    print("A board call took more than %g s, exiting: rerun to resume" % args.timeout, flush=True)
                    os._exit(2)
        threading.Thread(target=watchdog, daemon=True).start()

        def prepare(item):
            img = load_image(item[2])
            return {k: normalize(img, k) for k in {kind(m) for m in args.models}}

        def run_ort(inputs):
            return {m: top5(s.run(None, {s.get_inputs()[0].name: inputs[kind(m)]})[0])
                    for m, s in ort_sessions.items()}

        # Decoding runs ahead of the board in a thread pool, a bounded number
        # of images at a time; onnxruntime runs next to the board.
        pool = concurrent.futures.ThreadPoolExecutor(6)
        pending = collections.deque()
        next_item = iter(todo)
        def fill():
            while len(pending) < 16:
                item = next(next_item, None)
                if item is None:
                    return
                pending.append((item, pool.submit(prepare, item)))
        fill()
        start = time.monotonic()
        with open(args.output, "a", newline="") as f:
            writer = csv.writer(f)
            held = []
            n = 0
            while pending:
                item, fut = pending.popleft()
                fill()
                inputs = fut.result()
                ort_fut = pool.submit(run_ort, inputs) if ort_sessions else None
                # A failed call (e.g. a device allocation that failed after
                # ~800 images in a session, not reproducible) is retried in a
                # new session, which starts with all the device memory free.
                for attempt in range(1, args.retries + 2):
                    try:
                        board = board_session.run(inputs, deadline, args.timeout)
                        failure = None
                    except tvm.error.RPCError as e:
                        failure = str(e).strip().splitlines()[-1][:200]
                    if failure is None:
                        break
                    # Outside the except block, whose traceback references the
                    # remote objects.
                    deadline[0] = None
                    print("%s: board call failed (%s), new session (attempt %d)" % (item[0], failure, attempt), flush=True)
                    board_session.close()
                    if attempt > args.retries:
                        sys.exit("Giving up after %d attempts: rerun to resume" % attempt)
                    time.sleep(5)
                    board_session = Board(args)
                ort = ort_fut.result() if ort_fut else {}
                row = [item[0], item[1]]
                for m in ort_models(args.models):
                    row += [" ".join(map(str, board.get(m, []))), " ".join(map(str, ort.get(m, [])))]
                # A board that went bad (after ~380 images and 3 days of uptime
                # it returned garbage for every model, and then failed CMA
                # allocations) disagrees with onnxruntime on every model. Such
                # rows are held back, and the run stops after 3 in a row
                # without writing them.
                if ort and all(board[m][:1] != ort[m][:1] for m in board):
                    held.append(row)
                    if len(held) == 3:
                        sys.exit("The board disagrees with onnxruntime on every model for 3 images in a row:"
                            " reboot the board (see zcu104 notes) and rerun to resume")
                    continue
                writer.writerows(held + [row])
                held.clear()
                f.flush()
                n += 1
                if n % 100 == 0 or not pending:
                    elapsed = time.monotonic() - start
                    print("%d/%d images, %.2f s per image, %.1f min left" % (
                        n, len(todo), elapsed / n, elapsed / n * (len(todo) - n) / 60), flush=True)

    # Summary of everything in the CSV.
    with open(args.output, newline="") as f:
        rows = list(csv.DictReader(f))
    def top1(column):
        preds = [r[column].split() for r in rows]
        if not rows or not all(preds):
            return "-"
        return "%.2f%%" % (100 * numpy.mean([int(r["label"]) == int(p[0]) for r, p in zip(rows, preds)]))
    print("\nTop-1 accuracy on %d images\n" % len(rows))
    print("| Model | fp32 ORT | " + " | ".join("int8 per-%s ORT" % q for q in QUANTIZATIONS) + " | "
        + " | ".join("IAO per-%s VTA" % q for q in QUANTIZATIONS) + " |")
    print("|---" * (2 + 2 * len(QUANTIZATIONS)) + "|")
    for b in args.models:
        q = board_models([b])
        print("| %s | %s | %s | %s |" % (b, top1("%s_ort" % b),
            " | ".join(top1("%s_ort" % m) for m in q), " | ".join(top1("%s_board" % m) for m in q)))

if __name__ == "__main__":
    main()
