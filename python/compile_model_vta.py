"""Compiles a quantized ONNX model for VTA on the ZCU104 board.

Same pipeline as compile.py, but vtar is configured for the zcu104 target and
the result is exported as a .tar of aarch64 objects that the board's RPC
server links at load time (against libtvm_runtime.so and libvta.so).

Usage (from the repository root):
    python python/compile_model_vta.py -m build/resnet18_int8_per_channel.onnx \
        -o build/resnet18_int8_per_channel_vta.tar
"""
import argparse
import os
import pathlib
import shutil

import onnx
import tvm
from tvm import ir, relax

CONFIG_DIR = pathlib.Path("submodules/tvm-vta/config")

def import_vtar_for(target: str):
    # vtar reads vta_config.json once, at import time.
    config = CONFIG_DIR / "vta_config.json"
    backup = config.read_bytes()
    shutil.copy(CONFIG_DIR / ("%s_sample.json" % target), config)
    try:
        import vtar
        import vtar.relax.frontend.onnx
    finally:
        config.write_bytes(backup)
    return vtar

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-m", "--model", required=True, type=pathlib.Path)
    parser.add_argument("-o", "--output", required=True, type=pathlib.Path)
    parser.add_argument("--target", choices=("zcu104", "fsim"), default="zcu104",
        help="zcu104 exports a .tar for the board, fsim a library linked "
        "against the Windows fast simulator (vta_fsim) for local testing.")
    parser.add_argument("--v-threads", type=int, default=1,
        help="Virtual threads for latency hiding in the VTA convolutions.")
    parser.add_argument("--rescale", action="store_true",
        help="Integer-only residual additions (bit-shifts) with re-scale.")
    parser.add_argument("--show", action="store_true", help="Print the IR.")
    parser.add_argument("--dump", type=pathlib.Path,
        help="Write the IR before and after VTA fusion to DUMP.pre.py and DUMP.post.py.")
    args = parser.parse_args()

    vtar = import_vtar_for(args.target)
    env = vtar.get_env()
    target = tvm.target.Target(env.target, host=env.target_host)

    mod = vtar.relax.frontend.onnx.from_onnx(onnx.load(args.model))
    # quantize_model.py makes the batch dimension symbolic, VTA needs static
    # shapes.
    symbolic = {str(v) for p in mod["main"].params for v in relax.analysis.tir_vars_in_struct_info(p.struct_info)}
    if "N" in symbolic:
        mod = relax.transform.BindSymbolicVars({"N": 1})(mod)

    seq = tvm.transform.Sequential([
        # Frontend: remove Q(DQ) artifacts and lower the QNN ops to
        # integer-arithmetic-only (same as compile_model.py -f requantize).
        vtar.relax.transform.RewriteQDQPatterns(),
        # Re-scale makes the multipliers of the additions powers of two (by
        # changing the scales of the convolutions around them), it must come
        # before ReQuantize. The additions are then lowered with shifts
        # instead of float multiplications (by LowerQNNOps otherwise).
        *([vtar.relax.transform.ReScale()] if args.rescale else []),
        vtar.relax.transform.ReQuantize(),
        vtar.relax.transform.LowerQNNOps(),
        relax.transform.FoldConstant(),
        # Remove the DQ -> relu/max_pool/reshape -> Q wrappers (with the same
        # scales) left by the exporter, twice since removing a wrapper can
        # expose the next one (e.g. relu followed by max_pool).
        vtar.relax.transform.RemoveUnnecessaryDequantizeQuantizeWrapping(),
        vtar.relax.transform.RemoveUnnecessaryDequantizeQuantizeWrapping(),
        # Backend preparation (from compile.py).
        vtar.relax.transform.SimplifyRing(),
        relax.transform.FoldConstant(),
        vtar.relax.transform.GraphPack(),
        relax.transform.FoldConstant(),
        vtar.relax.transform.AddChainSimplify(),
        relax.transform.CanonicalizeBindings(),
        vtar.relax.transform.RemoveRelu(),
    ])

    mod = seq(mod)
    if args.dump:
        pathlib.Path(str(args.dump) + ".pre.py").write_text(mod.script())
    mod = vtar.relax.vtar_actual_pipeline()(mod)
    if args.dump:
        pathlib.Path(str(args.dump) + ".post.py").write_text(mod.script())
    if args.show:
        mod.show()

    ex = tvm.compile(
        mod,
        target=target,
        relax_pipeline=None,
        tir_pipeline=vtar.tir.get_actual_pipeline(args.v_threads),
    )
    if args.target == "zcu104":
        ex.export_library(str(args.output))
    else:
        # TVM_LIBRARY_PATH is where the TVM Python package looks for tvm.dll
        # (and where build_tvm.bat installs vta_fsim).
        tvm_lib = pathlib.Path(os.environ.get("TVM_LIBRARY_PATH",
            pathlib.Path(os.environ.get("installdir", "D:")) / "Programs/TVM/lib"))
        ex.export_library(str(args.output), options=(
            "-L", str(tvm_lib), "-l", "vta_fsim", "-l", "tvm_runtime",
        ))
    print("Wrote", args.output)

if __name__ == "__main__":
    main()
