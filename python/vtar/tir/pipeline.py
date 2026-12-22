import tvm
from . import transform
from .. import dlight

def get_vtar_tir_transform() -> tvm.ir.transform.Pass:
    # Some documentation for old transformations is still available here
    # https://mlc.ai/docs/reference/api/tir/transform.html
    return tvm.transform.Sequential([
        tvm.tir.transform.LowerInitBlock(), # Needed for TVM functions that won't go on VTA
        # Taken from tvm.tir.get_default_tir_pipeline in pipeline.py ###########
        tvm.tir.transform.PlanAndUpdateBufferAllocationLocation(),
        tvm.tir.transform.ConvertBlocksToOpaque(),
        tvm.tir.transform.CompactBufferAllocation(),
        tvm.tir.transform.LowerMatchBuffer(),
        tvm.tir.transform.Simplify(),
        tvm.tir.transform.LowerOpaqueBlock(), # This together with ConvertBlocksToOpaque removes Block and BlockRealize nodes.
        tvm.tir.transform.FlattenBuffer(),
        transform.BindVirtualThreads,
        ########################################################################
        # transform.InjectConv2DTransposeSkip(), # TODO
        transform.InjectDMAIntrin2(),
        # transform.InjectSkipCopy(), # TODO: Just for debug, requires adding remove nop transform tvm.tir.transform.RemoveNoOp(),
        transform.AnnotateALUCoProcScope(),
        transform.LiftAttrScope("coproc_uop_scope"),
        # transform.LiftAllocToScopeBegin(), # NOTE: this "messes up" the allocated nodes and StorageRewrite fails because it can't find them
        transform.LiftAttrScope("coproc_scope"),
        transform.LiftAttrScope("extern_scope"),
        # transform.InjectCoProcSync(), # NOTE: this was probably just used for development
        transform.ReplaceVTAVar(),
        transform.CoProcSync(), # This inserts the coproc_(dep_push|dep_pop|sync|read_barrier|write_barrier)
        # Must run before InjectVirtualThread: in the single thread view the
        # ALU operations can be made in-place (required by VTA), after the
        # injection the buffer of the other thread is still alive.
        transform.SimplifyBidiShift,
        # The vectorized loops of dlight.CPUInjective (StorageRewrite wants
        # them lowered).
        tvm.tir.transform.VectorizeLoop(),
        tvm.tir.transform.StorageRewrite(),
        # Virtual threads are injected after the coproc scopes and their
        # dependency tokens have been created (like in the old TVM, where
        # InjectVirtualThread was a phase 2 pass) so that every thread gets
        # its own load/compute/store blocks, each with its own tokens, which
        # lets the modules work on different threads in parallel.
        tvm.tir.transform.InjectVirtualThread(),
        transform.UnrollVirtualThreadLoops,
        tvm.tir.transform.ConvertSSA(), # The unrolled copies reuse the loop variables.
        tvm.tir.transform.Simplify(),
        transform.LoopFission(),
        transform.InjectDebug(),
        transform.InjectALUIntrin(),
        tvm.tir.transform.LowerDeviceStorageAccessInfo(),
        transform.FoldUopLoop(),
        transform.CPUAccessRewrite(),
        tvm.tir.transform.AnnotateEntryFunc(),
        tvm.ir.transform.PrintIR(),
        tvm.tir.transform.MakePackedAPI(),
    ])

@tvm.tir.transform.prim_func_pass(opt_level=0, name="vtar.ForceNarrowIndexToInt32")
def _force_narrow_index_to_int32(func, mod, ctx):
    """ForceNarrowIndexToInt32 except for the functions with int64 buffers
    (that it refuses), e.g. the int64 indices of NonMaxSuppression (CPU only)."""
    if any(buf.dtype == "int64" for buf in func.buffer_map.values()):
        return func
    narrowed = tvm.tir.transform.ForceNarrowIndexToInt32()(tvm.IRModule({"main": func}))
    return narrowed["main"]

def get_actual_pipeline(v_threads: int = 1):
    """v_threads > 1 enables virtual threading for latency hiding."""
    return tvm.transform.Sequential([
        _force_narrow_index_to_int32,
        tvm.dlight.ApplyDefaultSchedule(
            dlight.Conv2DPrime(v_threads),
            # The functions left to the CPU.
            dlight.CPUDepthwise(),
            dlight.CPUInjective(),
            dlight.CPUParallel(),
        ),
        transform.FixSelectCondition,
        get_vtar_tir_transform(),
    ])
