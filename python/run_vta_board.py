"""Runs VTA workloads on the ZCU104 through the board's RPC server.

The board must run the TVM C++ RPC server with the VTA runtime as root
(`sudo sh vtar/start_rpc.sh` in the board copy of the repository, built with
build_runtime.sh). The FPGA programming and the power recording are done over
ssh with python/vtar/exec/pynq_tools.py (PYNQ only works with the Python 3.8 of
the board, TVM needs >= 3.9).

Examples (from the repository root):
    # Table 1 of the article: the ResNet-18 convolutions C1..C10.
    python python/run_vta_board.py convs
    # End-to-end quantized ResNet-18, compared with onnxruntime.
    python python/run_vta_board.py model -m resnet18_int8_per_channel -d <image folder>
"""
import onnxruntime  # noqa: F401 must be imported before tvm (DLL clash on Windows)

import argparse
import csv
import io
import os
import pathlib
import subprocess
import time

import numpy
import tvm
from tvm import relax, rpc

BITSTREAM = "1x16_i8w8a32_15_15_18_17"
BITSTREAM_DIR = pathlib.Path(os.environ.get("installdir", "D:") + "/Programs/bitstreams/zcu104/0_0_1")
BUILD = pathlib.Path("build")

def ssh(args, command: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "%s@%s" % (args.user, args.host), command],
        check=True, **kwargs)

def pynq_command(args, command: str) -> str:
    """Runs vtar/exec/pynq_tools.py on the board as root with the Python of PYNQ."""
    return ("sudo sh -c '. /etc/profile.d/xrt_setup.sh 2>/dev/null;"
        " exec /usr/local/share/pynq-venv/bin/python %s/vtar/pynq_tools.py %s'" % (args.board_dir, command))

def program_fpga(args) -> None:
    ssh(args, "mkdir -p %s/bitstreams" % args.board_dir)
    for ext in (".bit", ".hwh"):
        subprocess.run(["scp", "-q", str(BITSTREAM_DIR / (BITSTREAM + ext)),
            "%s@%s:%s/bitstreams/" % (args.user, args.host, args.board_dir)], check=True)
    ssh(args, pynq_command(args, "program %s/bitstreams/%s.bit" % (args.board_dir, BITSTREAM)))

class PowerRecorder:
    """Records the power rails of the board while in a with block (pynq.DataRecorder
    through pynq_tools.py). numpy() gives [time (s), mark, 12V, 1V2, INT] (W)."""
    CSV = "/tmp/vta_power.csv"

    def __init__(self, args, interval: float):
        self.args = args
        self.interval = interval
        self.data = numpy.zeros((0, 5))

    def __enter__(self):
        self.proc = subprocess.Popen(
            ["ssh", "-o", "BatchMode=yes", "%s@%s" % (self.args.user, self.args.host),
             pynq_command(self.args, "record %s %f" % (self.CSV, self.interval))],
            stdout=subprocess.PIPE, text=True)
        # Wait for the recording to start.
        for line in self.proc.stdout:
            if line.startswith("Recording"):
                break
        return self

    def __exit__(self, *exc):
        # The [d] keeps pkill from matching (and killing) its own ssh command.
        ssh(self.args, "sudo pkill -INT -f 'pynq_tools.py recor[d]'")
        self.proc.communicate()
        text = ssh(self.args, "cat %s" % self.CSV, capture_output=True, text=True).stdout
        data = numpy.loadtxt(io.StringIO(text), delimiter=",", skiprows=1, ndmin=2)
        self.data = data if data.size else numpy.zeros((0, 5))
        return False

    def numpy(self) -> numpy.ndarray:
        return self.data

def connect(args) -> rpc.RPCSession:
    program_fpga(args)
    return rpc.connect(args.host, args.port, session_timeout=0)

def random_args(csv_path: pathlib.Path, dev, rng) -> list:
    res = []
    with open(csv_path, newline="") as f:
        rows = list(csv.reader(f))
    for i, row in enumerate(rows):
        shape, dtype = tuple(int(d) for d in row[:-1]), row[-1]
        if i == len(rows) - 1: # output
            res.append(tvm.runtime.empty(shape, dtype, dev))
        elif dtype == "int8":
            res.append(tvm.runtime.tensor(rng.integers(-128, 128, shape, dtype=dtype), dev))
        elif len(rows) == 5 and i == 3: # per-axis shifts, right shift by 6..10
            res.append(tvm.runtime.tensor(rng.integers(6, 11, shape, dtype=dtype), dev))
        else: # bias
            res.append(tvm.runtime.tensor(rng.integers(-2**12, 2**12, shape, dtype=dtype), dev))
    return res

def run_convs(args) -> None:
    remote = connect(args)
    dev = remote.ext_dev(0)
    rng = numpy.random.default_rng(0)
    rows = []
    for idx in range(1, 11):
        row = ["C%d" % idx]
        for kind in ("per_axis", "per_tensor"):
            name = "resnet_conv_%d_%s%s" % (idx, kind, args.suffix)
            remote.upload(str(BUILD / (name + ".tar")))
            mod = remote.load_module(name + ".tar")
            fargs = random_args(BUILD / (name + ".csv"), dev, rng)
            mod["main"](*fargs) # warm up
            time_f = mod.time_evaluator("main", dev, number=args.number, repeat=args.repeat)
            with PowerRecorder(args, args.interval) as recorder:
                t = time_f(*fargs)
            power = recorder.numpy()
            # Columns of pynq.DataRecorder: [timestamp, mark, 12V, 1V2, INT]
            # (the 12V rail powers the whole board).
            p12 = power[:, 2] if power.size else numpy.array([numpy.nan])
            times = numpy.array(t.results) * 1e3 # ms
            energy = p12.mean() * times # W * ms = mJ
            # The power samples cover all the runs, so the spread of the
            # energy is the one of the power times the mean time.
            energy_std = p12.std() * times.mean()
            row += [times.mean(), times.std(), energy.mean(), energy_std]
            print("%-24s time %8.3f +- %.3f ms  energy %8.3f +- %.3f mJ  (%d power samples)" % (
                name, times.mean(), times.std(), energy.mean(), energy_std, len(p12)), flush=True)
        rows.append(row)
    out = BUILD / ("vta_convs_zcu104%s.csv" % args.suffix)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["conv", "time_axis_ms", "time_axis_std", "energy_axis_mJ", "energy_axis_std",
                    "time_tensor_ms", "time_tensor_std", "energy_tensor_mJ", "energy_tensor_std"])
        w.writerows(rows)
    print("Wrote", out)

def preprocess(folder: pathlib.Path, count: int) -> numpy.ndarray:
    import torch, torchvision
    t = torchvision.transforms
    tf = t.Compose([t.Resize(256), t.CenterCrop(224), t.ToTensor(),
                    t.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    ds = torchvision.datasets.ImageFolder(str(folder), transform=tf)
    return torch.stack([ds[i][0] for i in range(min(count, len(ds)))]).numpy()

def run_model(args) -> None:
    xs = preprocess(args.dataset, args.count)
    fp32 = onnxruntime.InferenceSession(str(BUILD / "gluon_resnet18_v1b_Opset18.onnx"))
    ref = fp32.run(None, {"x": xs})[0]
    q = onnxruntime.InferenceSession(str(BUILD / (args.model + ".onnx")))
    q_out = q.run(None, {"x": xs})[0]

    remote = connect(args)
    dev, cpu = remote.ext_dev(0), remote.cpu()
    lib_name = args.model + args.suffix + "_vta.tar"
    remote.upload(str(BUILD / lib_name))
    vm = relax.VirtualMachine(remote.load_module(lib_name), [dev, cpu])
    outs = []
    t0 = time.time()
    for i in range(len(xs)):
        # vm["main"](x) does not work over RPC in this TVM version.
        vm.set_input("main", tvm.runtime.tensor(xs[i:i+1], dev))
        vm.invoke_stateful("main")
        outs.append(vm.get_outputs("main").numpy())
    elapsed = time.time() - t0
    out = numpy.concatenate(outs)
    print("%s on VTA: %d images in %.1f s (including RPC transfers)" % (args.model, len(xs), elapsed))
    print("  top-1 agreement with onnxruntime int8: %.3f" % (out.argmax(1) == q_out.argmax(1)).mean())
    print("  top-1 agreement with fp32:             %.3f (onnxruntime int8: %.3f)" % (
        (out.argmax(1) == ref.argmax(1)).mean(), (q_out.argmax(1) == ref.argmax(1)).mean()))
    print("  max |logit - onnxruntime int8|:        %.3f" % numpy.abs(out - q_out).max())
    time_f = vm.time_evaluator("invoke_stateful", dev, number=1, repeat=args.repeat)
    t = time_f("main")
    print("  latency (on board, per image): %.2f +- %.2f ms" % (
        numpy.mean(t.results) * 1e3, numpy.std(t.results) * 1e3))

def run_yolo(args) -> None:
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from prepare_yolo_vta import letterbox
    ort_model = onnxruntime.InferenceSession(str(BUILD / (args.model + ".onnx")))

    def detections(boxes, scores, indices):
        # The outputs of the model (NonMaxSuppression included): boxes
        # (1, N, 4), scores (1, 80, N) and the selected [batch, class, box].
        return [(int(c), float(scores[b, c, i]), boxes[b, i].round().astype(int).tolist())
            for b, c, i in indices]

    remote = connect(args)
    dev, cpu = remote.ext_dev(0), remote.cpu()
    lib_name = args.model + args.suffix + "_vta.tar"
    remote.upload(str(BUILD / lib_name))
    vm = relax.VirtualMachine(remote.load_module(lib_name), [dev, cpu])
    for path in args.images:
        x, shape = letterbox(path)
        vm.set_input("main", tvm.runtime.tensor(x, dev), tvm.runtime.tensor(shape, dev))
        vm.invoke_stateful("main")
        outputs = [o.numpy() for o in vm.get_outputs("main")]
        ref = ort_model.run(None, {"input_1": x, "image_shape": shape})
        print(path)
        print("  VTA:        ", [(c, round(s, 2), b) for c, s, b in detections(*outputs)])
        print("  onnxruntime:", [(c, round(s, 2), b) for c, s, b in detections(*ref)])
    time_f = vm.time_evaluator("invoke_stateful", dev, number=1, repeat=args.repeat)
    t = time_f("main")
    print("latency (on board, per image, NMS included): %.1f +- %.1f ms" % (
        numpy.mean(t.results) * 1e3, numpy.std(t.results) * 1e3))

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="192.168.2.99", help="The board (PYNQ's default address).")
    parser.add_argument("--port", type=int, default=9091)
    parser.add_argument("--user", default="xilinx", help="ssh user on the board.")
    parser.add_argument("--board-dir", default="/home/xilinx/vtar023",
        help="The copy of the repository on the board (see build_runtime.sh).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("convs", help="Time and energy of the ResNet-18 convolutions.")
    p.add_argument("--number", type=int, default=10)
    p.add_argument("--repeat", type=int, default=10)
    p.add_argument("--interval", type=float, default=0.01, help="Power sampling interval (s).")
    p.add_argument("--v-threads", type=int, default=1,
        help="Use the modules compiled by compile_workloads.py --v-threads N.")
    p.set_defaults(func=run_convs)
    p = sub.add_parser("model", help="End-to-end quantized network.")
    p.add_argument("-m", "--model", default="resnet18_int8_per_channel")
    p.add_argument("-d", "--dataset", type=pathlib.Path, required=True)
    p.add_argument("-n", "--count", type=int, default=16)
    p.add_argument("--v-threads", type=int, default=1,
        help="Use the library compiled by compile_model_vta.py --v-threads N "
        "(named <model>_vtN_vta.tar).")
    p.add_argument("--repeat", type=int, default=10)
    p.set_defaults(func=run_model)
    p = sub.add_parser("yolo", help="YOLOv3 (prepare_yolo_vta.py), NMS included.")
    p.add_argument("-m", "--model", default="yolov3_int8")
    p.add_argument("images", nargs="+", type=pathlib.Path)
    p.add_argument("--v-threads", type=int, default=1)
    p.add_argument("--repeat", type=int, default=5)
    p.set_defaults(func=run_yolo)
    args = parser.parse_args()
    args.suffix = "_vt%d" % args.v_threads if getattr(args, "v_threads", 1) > 1 else ""
    args.func(args)

if __name__ == "__main__":
    main()
