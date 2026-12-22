"""Dlight stands for Dynamic shape aware Light weight scheduler
https://discuss.tvm.apache.org/t/dlight-enabling-fast-and-efficient-kernel-generation-by-hardware-information/16273/4?u=l0r3m
"""
from typing import Callable, List, Union
import warnings

import tvm
from tvm import dlight as dl
from tvm import tir
from tvm import topi
from tvm import ir

import vtar.tir.util


class VTAScheduleRule(dl.ScheduleRule):

    def is_target_available(self, target: tvm.target.Target) -> bool:
        # TODO: implement this correctly
        breakpoint()
        return super().is_target_available(target) and "vta" == target.kind.name

# NOTE: those checks are best effort, some better idiom recognition strategy is needed
# https://www.emmtrix.com/wiki/Idiom_Recognizer
# https://dl.acm.org/doi/10.1145/224538.224655
# https://ieeexplore.ieee.org/document/5372793

def is_alu_and_load(sch: tir.Schedule, block_info: dl.BlockInfo) -> bool:
    block = sch.get(block_info.block_rv)
    read_num_condition = 1 <= len(block.reads) <= 2
    write_num_condition = len(block.writes) == 1
    iter_dom_condition = block_info.is_injective()
    iter_num_cond = 2 <= len(block_info.iters) <= 4 # This condition might be too restrictive
    is_buffer_store = isinstance(block.body, tir.BufferStore)
    if not (read_num_condition and write_num_condition and iter_dom_condition
        and iter_num_cond and is_buffer_store):
        return False
    value = block.body.value
    alu_opcode, lhs, rhs, error = vtar.tir.util.get_alu_op(vtar.get_env(), tvm.arith.Analyzer(), value)
    if error: return False
    return True

def is_store(sch: tir.Schedule, block_info: dl.BlockInfo) -> bool:
    block = sch.get(block_info.block_rv)
    read_num_condition = len(block.reads) == 1
    write_num_condition = len(block.writes) == 1
    iter_dom_condition = block_info.is_injective()
    iter_num_cond = 2 <= len(block_info.iters) <= 4 # This condition might be too restrictive
    is_buffer_store = isinstance(block.body, tir.BufferStore)
    if not (read_num_condition and write_num_condition and iter_dom_condition
        and iter_num_cond and is_buffer_store):
        return False
    value = block.body.value
    if not isinstance(value, tir.Cast):
        return False
    return True

class ALU(VTAScheduleRule):
    def apply(
        self,
        func: tir.PrimFunc,
        target: tvm.target.Target,
        tunable: bool,
    ) -> Union[None, tir.Schedule, List[tir.Schedule]]:
        """Apply the ScheduleRule to the given PrimFunc.

        Parameters
        ----------
        func : tir.PrimFunc
            The PrimFunc to apply the ScheduleRule to.
        target : Target
            The compilation target the schedule is supposed to be built for.
        tunable : bool
            Whether the schedule is allowed to contain tunable instructions.

        Returns
        -------
        results : Union[None, tir.Schedule, List[tir.Schedule]]
            Either a Schedule, a list of Schedules, or None, where None means that the rule
            is not applicable to the given PrimFunc.
        """
        # For now we only support a function with 2 input and one output.
        if len(func.params) != 2 + 1:
            return None

        sch = tir.Schedule(func)
        block_infos = dl.normalize_prim_func(sch)

        # TODO: add type checking...

        # TODO: check that only the first block loads from global memory...

        if not all(([is_alu_and_load(sch, block_info) for block_info in block_infos[:-1]])):
            return None

        if not is_store(sch, block_infos[-1]):
            return None

        if len(block_infos) < 2:
            return None

        alu_and_load_block = block_infos[0].block_rv
        cast_block = block_infos[-1].block_rv
        env = vtar.get_env()
        lhs_cache = sch.cache_read(alu_and_load_block, 0, env.acc_scope)
        rhs_cache = sch.cache_read(alu_and_load_block, 1, env.acc_scope)
        sch.set_scope(alu_and_load_block, 0, env.acc_scope)
        sch.annotate(sch.get_loops(lhs_cache)[0], env.dma_copy, True)
        sch.annotate(sch.get_loops(rhs_cache)[0], env.dma_copy, True)
        sch.annotate(sch.get_loops(alu_and_load_block)[0], env.alu, True)
        sch.annotate(sch.get_loops(cast_block)[0], env.dma_copy, True)

        for block_info in block_infos[1:-1]:
            intermediate_alu_block = block_info.block_rv
            sch.set_scope(intermediate_alu_block, 0, env.acc_scope)
            sch.annotate(sch.get_loops(intermediate_alu_block)[0], env.alu, True)

        return sch

def is_conv2d(sch: tir.Schedule, block_info: dl.BlockInfo) -> bool:
    block = sch.get(block_info.block_rv)
    read_num_condition = len(block.reads) == 2 # must read data and weight
    write_num_condition = len(block.writes) == 1
    iter_dom_condition = not block_info.is_injective() # must have reductions
    iter_num_cond = 2 <= len(block_info.iters) <= 4 # This condition might be too restrictive
    is_buffer_store = isinstance(block.body, tir.BufferStore)
    if not (read_num_condition and write_num_condition and iter_dom_condition
        and iter_num_cond and is_buffer_store):
        return False
    value = block.body.value
    alu_opcode, lhs, rhs, error = vtar.tir.util.get_alu_op(vtar.get_env(), tvm.arith.Analyzer(), value)
    if error: return False
    return True

# Taken from tvm.dlight.analysis.common_analysis
def _iter_kind(i: tir.IterVar) -> str:
    return {
        tir.IterVar.DataPar: "S",
        tir.IterVar.CommReduce: "R",
    }.get(i.iter_type, "O") # O as in Other I guess.

class Conv2D(VTAScheduleRule):
    def apply(
        self,
        func: tir.PrimFunc,
        target: tvm.target.Target,
        tunable: bool,
    ) -> Union[None, tir.Schedule, List[tir.Schedule]]:

        # data, weight, bias + output
        if len(func.params) != 3 + 1:
            return None

        if any(len(param.shape) != 6 for param in func.struct_info.params):
            return None

        sch = tir.Schedule(func)
        # For some reason normalization removes loops with extent 1, so for us
        # is not usable...
        # block_infos = dl.normalize_prim_func(sch)
        blocks: List[tir.schedule.BlockRV] = sch.get_child_blocks(sch.get_block("root"))

        # Then initial padding is optional
        block0_iter_kinds = [_iter_kind(iter_var) for iter_var in sch.get(blocks[0]).iter_vars]
        block0_is_injective = all(iter_kind == "S" for iter_kind in block0_iter_kinds)
        if not block0_is_injective:
            # For the moment we skip it
            return None

        if len(blocks) != 7:
            return None

        env = vtar.get_env()

        data_cache = blocks[0] # Load
        res_conv_block = blocks[1] # GEMM
        kernel_cache = sch.cache_read(res_conv_block, 1, env.wgt_scope) # Load
        res_bias_block = blocks[2] # ALU
        bias_cache = sch.cache_read(res_bias_block, 1, env.acc_scope) # Load
        res_shr_block = blocks[3] # ALU
        # res_add_block = blocks[4] # ALU
        res_min_block = blocks[4] # ALU
        res_max_block = blocks[5] # ALU
        res_block = blocks[6] # Store

        b_block = 1 // env.BATCH
        oc_block = 128 // env.BLOCK_OUT
        ic_block = 16 // env.BLOCK_IN
        h_block = 7
        w_block = 14

        # We skip kernels that can't be spited by this hard-coded numbers...
        N, C, H, W, n, c = topi.utils.get_const_tuple(func.struct_info.params[0].shape)
        if C % ic_block != 0:
            return None

        N, C, H, W, n, c = topi.utils.get_const_tuple(func.struct_info.params[-1].shape)
        if N % b_block != 0 or C % oc_block != 0 or H % h_block != 0 or W % w_block != 0:
            return None

        b, oc, y, x, b_tns, oc_tns = sch.get_loops(res_block)
        b_out, b_inn = sch.split(b, (None, b_block))
        oc_out, oc_inn = sch.split(oc, (None, oc_block))
        y_out, y_inn = sch.split(y, (None, h_block))
        x_out, x_inn = sch.split(x, (None, w_block))
        sch.reorder(b_out, oc_out, y_out, x_out, b_inn, oc_inn, y_inn, x_inn, b_tns, oc_tns)

        sch.compute_at(res_max_block, x_out, preserve_unit_loops=True)
        sch.compute_at(res_min_block, x_out, preserve_unit_loops=True)
        # sch.compute_at(res_add_block, x_out, preserve_unit_loops=True)
        sch.compute_at(res_shr_block, x_out, preserve_unit_loops=True)
        sch.compute_at(res_bias_block, x_out, preserve_unit_loops=True)
        sch.compute_at(res_conv_block, x_out, preserve_unit_loops=True)

        # sch.mod["main"].show()

        # oc = output_channel (spatial axis)
        # ic = input_channel (reduce axis)
        (
            b_out, oc_out, y_out, x_out, # outer
            b_inn, oc_inn, y_inn, x_inn, # inner
            b_tns, oc_tns, ic, dy, dx, ic_tns # bi, ci, ic, dy, dx, ic_tns
        ) = sch.get_loops(res_conv_block)
        ic_out, ic_inn = sch.split(ic, (None, ic_block))
        sch.reorder(
            ic_out, b_inn, oc_inn, # RSS
            y_inn, ic_inn, dy, dx, x_inn, # SRRRS
            b_tns, oc_tns, ic_tns # SSR
        )

        v_threads = 2
        # If it is not divisible T.where is generated which is then lowered to
        # an "if" which we can't compile!
        if sch.get(oc_out).extent % v_threads != 0:
            return None
        _, tx = sch.split(oc_out, (None, v_threads))
        sch.reorder(tx, b_out)
        if False:
            sch.bind(tx, "vthread.x")

        conv_init = sch.decompose_reduction(res_conv_block, ic_out)

        # sch.mod["main"].show()

        sch.compute_at(data_cache, ic_out)
        sch.compute_at(kernel_cache, ic_out)
        sch.compute_at(bias_cache, x_out) # NOTE: not sure this is correct...

        sch.set_scope(data_cache, 0, env.inp_scope)
        sch.set_scope(res_conv_block, 0, env.acc_scope)
        sch.set_scope(res_bias_block, 0, env.acc_scope)
        sch.set_scope(res_shr_block, 0, env.acc_scope)
        # sch.set_scope(res_add_block, 0, env.acc_scope)
        sch.set_scope(res_min_block, 0, env.acc_scope)
        sch.set_scope(res_max_block, 0, env.acc_scope)

        sch.annotate(sch.get_loops(data_cache)[-3], env.dma_copy, 0)
        sch.annotate(sch.get_loops(kernel_cache)[-5], env.dma_copy, 0)
        sch.annotate(sch.get_loops(bias_cache)[-2], env.dma_copy, 0) # NOTE: not sure this is correct...
        sch.annotate(sch.get_loops(res_block)[-4], env.dma_copy, 0)
        sch.annotate(sch.get_loops(res_bias_block)[-5], env.alu, 0)
        sch.annotate(sch.get_loops(res_shr_block)[-6], env.alu, 0)
        # sch.annotate(sch.get_loops(res_add_block)[-6], env.alu, 0)
        sch.annotate(sch.get_loops(res_min_block)[-6], env.alu, 0)
        sch.annotate(sch.get_loops(res_max_block)[-6], env.alu, 0)

        # sch.mod["main"].show()

        init_loops = sch.get_loops(conv_init)
        ij_init = sch.fuse(init_loops[-2], init_loops[-1])
        sch.tensorize(ij_init, "vta_init_intrin1")
        conv_loops = sch.get_loops(res_conv_block)
        ij_conv = sch.fuse(conv_loops[-3], conv_loops[-2])
        sch.tensorize(ij_conv, "vta_gemm_intrin1")

        # sch.mod["main"].show()

        return sch

def is_reduction(sch: tir.Schedule, block_rv: tir.schedule.BlockRV) -> bool:
    block = sch.get(block_rv)
    res = any(
        iter_var.iter_type == tir.IterVar.CommReduce
        for iter_var in block.iter_vars
    )
    return res

def is_injective(sch: tir.Schedule, block_rv: tir.schedule.BlockRV) -> bool:
    block = sch.get(block_rv)
    res = all(
        iter_var.iter_type == tir.IterVar.DataPar
        for iter_var in block.iter_vars
    )
    return res

def is_conv2d(sch: tir.Schedule, block_rv: tir.schedule.BlockRV) -> bool:
    block = sch.get(block_rv)
    res = block.name_hint.startswith("conv2d_NCHWnc")
    return res

def normalize_bidi_shift(sch: tir.Schedule, child_rvs: List[tir.schedule.BlockRV]) -> None:
    # We look if there is a bidi shift operation and in case we inline it.
    where_rvs = [
        child_rv for child_rv in child_rvs
        if isinstance(sch.get(child_rv).body.value, tir.Select)
    ]
    for where_rv in where_rvs:
        where_producer_rvs = sch.get_producers(where_rv)
        less_equal_rv, shift_right_rv, shift_left_rv = where_producer_rvs
        less_equal = sch.get(less_equal_rv)
        shift_right = sch.get(shift_right_rv)
        shift_left = sch.get(shift_left_rv)
        negate_prod = sch.get_producers(shift_left_rv)
        is_ok = True
        if len(negate_prod) == 2:
            negate = sch.get(negate_prod[1])
        else:
            is_ok = False
        # Tries to match for tir.Select(0 <= s, x >> s, x << -s)
        is_ok = (
            is_ok
            # First Level Checks ###############################################
            and isinstance(less_equal.body.value, tir.LE)
            and isinstance(shift_right.body.value, tir.Call)
            and isinstance(shift_left.body.value, tir.Call)
            # Second Level Checks ##############################################
            and less_equal.body.value.a == 0
            and shift_right.body.value.op.name == "tir.shift_right"
            and shift_left.body.value.op.name == "tir.shift_left"
            # Here we compare just the buffers assuming all indices are "correct"
            # since one buffer is usually broadcasted.
            and less_equal.body.value.b.buffer.same_as(shift_right.body.value.args[1].buffer)
            and ir.structural_equal(shift_right.body.value.args[0], shift_left.body.value.args[0], True)
            # Third Level Checks ###############################################
            and isinstance(negate.body.value, tir.Mul)
            and negate.body.value.b == -1
            # Here we compare just the buffers assuming all indices are "correct"
            # since one buffer is usually broadcasted.
            and shift_right.body.value.args[1].buffer.same_as(negate.body.value.a.buffer)
        )
        if is_ok:
            sch.compute_inline(negate_prod[1])
            sch.compute_inline(shift_left_rv)
            sch.compute_inline(shift_right_rv)
            sch.compute_inline(less_equal_rv)

def not_in(sch, block_rv: tir.schedule.BlockRV, rvs: List[tir.schedule.BlockRV]) -> bool:
    """BlockRV works differently then SBlockRV..."""
    block = sch.get(block_rv)
    res = all(not block.same_as(sch.get(rv)) for rv in rvs)
    return res

def _divisors(n: int) -> list:
    return [d for d in range(1, n + 1) if n % d == 0]

def choose_conv2d_tiles(
    env, c_o_ext: int, i_ext: int, j_ext: int, kh: int, kw: int,
    stride_h: int, stride_w: int, n_alu: int, v_threads: int,
    max_hw: int = 196,
) -> tuple:
    """Tiles (in blocks of output channels, rows and columns) that divide the
    loops and fit in the SRAM, maximizing the work per tile (h*w*oc, i.e. the
    reuse of the loaded weights and inputs).

    Sizes are counted in VTA vectors/matrices (BATCH=1):
      acc: h*w*oc (+ oc per argument cache of the ALU ops) <= ACC depth
      inp: ((h-1)*s+kh)*((w-1)*s+kw) per input channel block <= INP depth
      wgt: oc*kh*kw per input channel block <= WGT depth
    With virtual threads the input tile is replicated per thread, and the
    output channels are split between the threads.
    """
    acc_depth = env.ACC_BUFF_SIZE // (env.BATCH * env.BLOCK_OUT * env.ACC_WIDTH // 8)
    inp_depth = env.INP_BUFF_SIZE // (env.BATCH * env.BLOCK_IN * env.INP_WIDTH // 8)
    wgt_depth = env.WGT_BUFF_SIZE // (env.BLOCK_OUT * env.BLOCK_IN * env.WGT_WIDTH // 8)
    best = None
    for oc in _divisors(c_o_ext):
        if v_threads > 1 and oc % v_threads != 0:
            continue
        if oc * kh * kw > wgt_depth:
            continue
        for h in _divisors(i_ext):
            for w in _divisors(j_ext):
                if h * w > max_hw:
                    continue
                # The GEMM uops iterate the tile columns innermost, inside the
                # kernel loops: with fewer than 3 columns consecutive uops
                # accumulate in the same entry, which the GEMM pipeline does
                # not allow (the runtime's VerifyDep check fails). E.g.
                # ZFNet's 7x7 109x109 convolution, whose only fitting tile with
                # 2 virtual threads is 1x1 (109 is prime).
                if kh * kw > 1 and w < 3:
                    continue
                if h * w * oc + n_alu * oc > acc_depth:
                    continue
                inp = ((h - 1) * stride_h + kh) * ((w - 1) * stride_w + kw)
                if inp * v_threads > inp_depth:
                    continue
                # Prefer more work per tile, then wider rows (longer DMA
                # bursts). With equal work a kh x kw > 1 kernel prefers bigger
                # spatial tiles (less of the input halo is loaded twice), a 1x1
                # kernel has no halo and prefers more output channels (more
                # reuse of the input tile). Measured on the ZCU104 with the
                # ResNet-18 convolutions.
                if kh * kw > 1:
                    key = (h * w * oc, h * w, w, oc)
                else:
                    key = (h * w * oc, oc, h * w, w)
                if best is None or key > best[0]:
                    best = (key, (oc // v_threads if v_threads > 1 else oc, h, w))
    if best is None:
        raise ValueError("No tiling of the conv2d fits in the SRAM")
    return best[1]

def choose_ic_block(
    env, k_o_ext: int, oc: int, h: int, w: int, kh: int, kw: int,
    stride_h: int, stride_w: int, v_threads: int,
) -> int:
    """The largest number of input channel blocks (a divisor of k_o_ext)
    whose input and weight tiles fit in the SRAM, for the tiles chosen by
    choose_conv2d_tiles (oc are the output blocks of all the threads)."""
    inp_depth = env.INP_BUFF_SIZE // (env.BATCH * env.BLOCK_IN * env.INP_WIDTH // 8)
    wgt_depth = env.WGT_BUFF_SIZE // (env.BLOCK_OUT * env.BLOCK_IN * env.WGT_WIDTH // 8)
    inp = ((h - 1) * stride_h + kh) * ((w - 1) * stride_w + kw)
    return max(ic for ic in _divisors(k_o_ext)
        if inp * ic * v_threads <= inp_depth and oc * kh * kw * ic <= wgt_depth)

# Modeled after https://github.com/apache/tvm/blob/v0.23.0/python/tvm/dlight/adreno/convolution.py
class Conv2DPrime(VTAScheduleRule):
    def __init__(self, v_threads: int = 1) -> None:
        """v_threads > 1 splits the outer output channel loop in virtual threads
        so that the load, compute and store modules of VTA can work in parallel
        (latency hiding), synchronized with the dependency queues."""
        super().__init__()
        self.v_threads = v_threads

    def apply(
        self,
        func: tir.PrimFunc,
        target: tvm.target.Target,
        tunable: bool,
    ) -> Union[None, tir.Schedule, List[tir.Schedule]]:
        env = vtar.get_env()
        # Functions that are not made of blocks (e.g. NonMaxSuppression, written
        # with the IR builder) are not for VTA.
        if not (isinstance(func.body, tir.BlockRealize) and func.body.block.name_hint == "root"):
            return None
        sch = tir.Schedule(func)

        root_rv = dl.analysis.get_root_block(sch)
        child_rvs = sch.get_child_blocks(root_rv)
        # If there is only one child block the function can't be compiled to
        # VTA because you need at least one GEMM/ALU operation and a store one.
        # For some reasons the code code throws an exception if there is only
        # one convolution block... The code should just handle it no problem
        # but this is a fine workaround for the above reason.
        if len(child_rvs) == 1:
            return None
        # normalize_bidi_shift(sch, child_rvs)
        # child_rvs = sch.get_child_blocks(root_rv)

        reduction_block_rvs = [
            child_rv for child_rv in child_rvs if is_reduction(sch, child_rv)
        ]

        # Right now only one convolution is supported even though in the future
        # it might be necessary to support two for asymmetric weight quantization.
        if len(reduction_block_rvs) != 1 or not is_conv2d(sch, reduction_block_rvs[0]):
            return None

        conv2d_rv = reduction_block_rvs[0]
        sch.set_scope(conv2d_rv, 0, env.acc_scope)
        conv2d_prod_rvs = sch.get_producers(conv2d_rv)
        if conv2d_prod_rvs:
            data_cache_rv = conv2d_prod_rvs[0]
            sch.set_scope(data_cache_rv, 0, env.inp_scope)
        else:
            data_cache_rv = sch.cache_read(conv2d_rv, 0, env.inp_scope)
        kernel_cache_rv = sch.cache_read(conv2d_rv, 1, env.wgt_scope)
        input_rvs = (data_cache_rv, kernel_cache_rv)

        output_rvs = sch.get_output_blocks(root_rv)

        remaining_block_rvs = [
            child_rv for child_rv in child_rvs if (
                not_in(sch, child_rv, reduction_block_rvs)
                and not_in(sch, child_rv, input_rvs)
                and not_in(sch, child_rv, output_rvs)
            )
        ]

        from .tir.util import get_alu_op
        from tvm import arith
        analyzer = arith.Analyzer()
        for remaining_block_rv in remaining_block_rvs:
            if not is_injective(sch, remaining_block_rv):
                return None
            _, _, _, err = get_alu_op(env, analyzer, sch.get(remaining_block_rv).body.value)
            if err:
                return None

        # data:   NCHWnc
        # kernel: OIRSoi
        # output: NOĤŴno
        (
            b_o, c_o, i, j, b_i, c_i, # NOĤŴno (all S)
            k_o, d_i, d_j, k_i        # IRSi   (all R)
        ) = sch.get_loops(conv2d_rv)
        c_o_ext = int(sch.get(c_o).extent)
        j_ext = int(sch.get(j).extent)
        i_ext = int(sch.get(i).extent)
        b_block = 1 // env.BATCH
        # The tiles are chosen to divide the loops (otherwise T.where can't be
        # tensorized) and to fit in the SRAM.
        kh, kw = int(sch.get(d_i).extent), int(sch.get(d_j).extent)
        # The shape of the (padded) input that the convolution reads: the
        # cache can be the padding itself, reading the unpadded input.
        data_shape = sch.get(data_cache_rv).writes[0].buffer.shape
        in_h, in_w = int(data_shape[2]), int(data_shape[3])
        stride_h = (in_h - kh) // (i_ext - 1) if i_ext > 1 else 1
        stride_w = (in_w - kw) // (j_ext - 1) if j_ext > 1 else 1
        v_threads = self.v_threads
        try:
            oc_block, h_block, w_block = choose_conv2d_tiles(
                env, c_o_ext, i_ext, j_ext, kh, kw, stride_h, stride_w,
                len(remaining_block_rvs), v_threads)
        except ValueError:
            if v_threads == 1:
                raise
            # No tiling splits the output channels between the threads, e.g.
            # an odd number of channel blocks (the 1000 classes of DenseNet's
            # last 1x1 convolution, padded to 63 blocks), or the input tile of
            # each thread does not fit (ZFNet's first convolution): no virtual
            # threads for this convolution.
            v_threads = 1
            oc_block, h_block, w_block = choose_conv2d_tiles(
                env, c_o_ext, i_ext, j_ext, kh, kw, stride_h, stride_w,
                len(remaining_block_rvs), v_threads)
        # As many input channel blocks per step of the reduction as fit in
        # the SRAM left by the tiles: fewer and longer loads (the weights of a
        # tile are contiguous along the input channels), e.g. a 1x1
        # convolution with 80 input blocks loads its weights in 5 steps of 16
        # matrices per output block instead of 80 steps of 1.
        ic_block = choose_ic_block(
            env, int(sch.get(k_o).extent), oc_block * v_threads, h_block, w_block,
            kh, kw, stride_h, stride_w, v_threads)
        b_out, b_inn = sch.split(b_o, (None, b_block))
        oc_out, oc_inn = sch.split(c_o, (None, oc_block))
        y_out, y_inn = sch.split(i, (None, h_block))
        x_out, x_inn = sch.split(j, (None, w_block))
        ic_out, ic_inn = sch.split(k_o, (None, ic_block))
        sch.reorder(
            b_out, oc_out, y_out, x_out,
            ic_out, b_inn, oc_inn, # RSS
            y_inn, ic_inn, d_i, d_j, x_inn, # SRRRS
            b_i, c_i, k_i # SSR

        )

        # Virtual threading (latency hiding): the outer output channel loop is
        # turned into vthread.x, InjectVirtualThread then interleaves the
        # threads and CoProcSync synchronizes load/compute/store with the
        # dependency queues, so that the modules can work on different threads
        # in parallel. The loop is only annotated here and converted to a
        # thread binding by vtar.tir.transform.BindVirtualThreads after the
        # scheduling: sch.bind before compute_at makes TensorIR relax the
        # regions over the thread (every thread would compute all channels)
        # and sch.bind after it fails the compact dataflow check.
        # If it is not divisible T.where is generated which is then lowered to
        # an "if" which we can't compile!
        if v_threads > 1 and sch.get(oc_out).extent % v_threads == 0:
            tx, oc_out = sch.split(oc_out, (v_threads, None))
            sch.reorder(tx, b_out)
            sch.annotate(tx, "vtar.vthread", 1)

        conv2d_init_rv = sch.decompose_reduction(conv2d_rv, ic_out)
        sch.compute_at(data_cache_rv, ic_out, preserve_unit_loops=False)
        # The copy is the loops of the cache below ic_out: usually 3 (H, W and
        # the channel block) but the unit ones are removed, e.g. a tile one row
        # high (a 19x19 1x1 convolution in SSD) leaves 2 and [-3] would be
        # ic_out itself.
        data_loops = sch.get_loops(data_cache_rv)
        ic_out_pos = [sch.get(l).same_as(sch.get(ic_out)) for l in data_loops].index(True)
        # With more input channel blocks the copy (blocks, H, W) is not 2D:
        # one DMA per block.
        sch.annotate(data_loops[ic_out_pos + (2 if ic_block > 1 else 1)], env.dma_copy, 0)
        sch.compute_at(kernel_cache_rv, ic_out, preserve_unit_loops=True)
        sch.annotate(sch.get_loops(kernel_cache_rv)[-5], env.dma_copy, 0)

        arg_buffers = set(func.buffer_map.values())
        # Hopefully topologically sorted.
        for remaining_block_rv in remaining_block_rvs:
            block = sch.get(remaining_block_rv)
            _, lhs, rhs, _ = get_alu_op(env, analyzer, sch.get(remaining_block_rv).body.value)
            # tir.IntImm, tir.BufferLoad
            lhs_idx, rhs_idx = 0, 1
            if isinstance(block.body.value, tir.Select):
                lhs_idx, rhs_idx = rhs_idx, lhs_idx

            sch.set_scope(remaining_block_rv, 0, env.acc_scope)
            sch.reverse_compute_at(remaining_block_rv, x_out, preserve_unit_loops=True)
            sch.annotate(sch.get_loops(remaining_block_rv)[-5], env.alu, 0)

            # The cache read of a function argument (e.g. bias or per-axis
            # shifts) is created after its consumer has been placed in the tile
            # so that it loads only the region that the consumer needs. If it
            # is placed first with reverse_compute_at, having no producer, it
            # covers all the output channels and so does the consumer, which
            # breaks the tiling of the output channels used by virtual threads.
            remaining_block_cache_rv = None
            if isinstance(lhs, tir.BufferLoad):
                if lhs.buffer in arg_buffers:
                    remaining_block_cache_rv = sch.cache_read(remaining_block_rv, lhs_idx, env.acc_scope)
            if isinstance(rhs, tir.BufferLoad):
                if rhs.buffer in arg_buffers:
                    remaining_block_cache_rv = sch.cache_read(remaining_block_rv, rhs_idx, env.acc_scope)
            if remaining_block_cache_rv:
                # In the tile, so that it shares the allocation of the
                # accumulator with the ALU operations (StorageRewrite) as the
                # ALU intrinsics require.
                sch.compute_at(remaining_block_cache_rv, x_out, preserve_unit_loops=True)
                sch.annotate(sch.get_loops(remaining_block_cache_rv)[-5], env.dma_copy, 0)

        for output_rv in output_rvs:
            # No need to set_scope
            sch.reverse_compute_at(output_rv, x_out, preserve_unit_loops=True)
            sch.annotate(sch.get_loops(output_rv)[-4], env.dma_copy, 0)

        init_loops = sch.get_loops(conv2d_init_rv)
        ij_init = sch.fuse(init_loops[-2], init_loops[-1])
        sch.tensorize(ij_init, "vta_init_intrin1")
        conv_loops = sch.get_loops(conv2d_rv)
        ij_conv = sch.fuse(conv_loops[-3], conv_loops[-2])
        sch.tensorize(ij_conv, "vta_gemm_intrin1")

        return sch

        # Schedule conv2d to use all the SRAM in inp e wgt
        # Schedule ALU blocks (can optionally load to acc if arg is not scalar.)

        # From the output there should be one produces until the inputs...
        producer_rvs = [output_rv]
        while True:
            if len(producer_rvs) == 0:
                break
            if len(producer_rvs) > 1:
                # Only "directed path" operation are supported.
                print("bad")
                return None
            producer_rv = producer_rvs[0]
            producer = sch.get(producer_rv)
            if not all(iter_var.iter_type == tir.IterVar.DataPar for iter_var in producer.iter_vars):
                if not sch.get(producer_rv).same_as(sch.get(conv2d_rv)):
                    # There must be only one reduction block and it must be the
                    # convolution
                    return None
            producer_rvs = sch.get_producers(producer_rvs[0])

        return sch


def _is_elementwise_or_broadcast(block: tir.Block) -> bool:
    """Every buffer is accessed at the iteration point of the block, or
    broadcast along some axes (e.g. per channel scales): the loops can be fused
    and vectorized with contiguous accesses. Not a padding or a layout
    transformation, which become gathers and conditional loads (slower than
    the unscheduled code)."""
    iters = [iv.var for iv in block.iter_vars]
    for region in list(block.reads) + list(block.writes):
        # Each index is an iteration variable, in the order of the block
        # (contiguous along the innermost one), or a constant (a broadcast or a
        # scalar). Not an expression like i - 3 (padding) or i * 16 + j
        # (layout transformation).
        used = []
        for dom in region.region:
            if not (isinstance(dom.extent, tir.IntImm) and dom.extent.value == 1):
                return False
            if isinstance(dom.min, tir.Var):
                used.append(next((k for k, v in enumerate(iters) if v.same_as(dom.min)), -1))
            elif not isinstance(dom.min, tir.IntImm):
                return False
        if -1 in used or used != sorted(used):
            return False
    return True

def _vector_width(n: int) -> int:
    """The widest vector (up to 16) that divides n exactly, 1 if none does:
    a split with a predicate would prevent the vectorization."""
    return next((v for v in (16, 8, 4) if n % v == 0), 1)

class CPUDepthwise(dl.ScheduleRule):
    """A simple schedule for the depthwise convolutions, which VTA does not
    run (MobileNetV2, ShuffleNet), in NCHW or in the packed layout. The padding
    copy is inlined in the convolution and the requantization in the last
    block; the channels (or the rows of the channel blocks) are run in parallel
    and each output row of the convolution is computed right before it is
    requantized, with the reduction loops outside the vectorized loop (along
    the row or the channels of a block). Must come after Conv2DPrime and before CPUInjective."""

    def apply(
        self,
        func: tir.PrimFunc,
        target: tvm.target.Target,
        tunable: bool,
    ) -> Union[None, tir.Schedule, List[tir.Schedule]]:
        if not (isinstance(func.body, tir.BlockRealize) and func.body.block.name_hint == "root"):
            return None
        sch = tir.Schedule(func)
        blocks = dl.analysis.normalize_prim_func(sch)
        if not blocks:
            return None
        reductions = [i for i, b in enumerate(blocks) if b.is_reduction()]
        if len(reductions) != 1:
            return None
        k = reductions[0]
        conv = blocks[k].block_rv
        block = sch.get(conv)
        # After normalize_prim_func, which drops the loops of extent 1 (the
        # batch, the input channel):
        #   NCHW (topi's grouped convolution with one input channel per
        #   group): spatial f, y, x and reduction ry, rx;
        #   NCHW1n16c (vtar.relax.pipeline, packed by GraphPack): spatial
        #   f (blocks), y, x, f (in the block) and reduction ry, rx.
        if not block.name_hint.startswith(("group_conv2d_nchw", "depthwise_conv2d_nchw")):
            return None
        packed = blocks[k].dom_kind() == "SSSSRR"
        if not packed and blocks[k].dom_kind() != "SSSRR":
            return None
        epilogue = blocks[k + 1:]
        if not epilogue or not all(b.is_injective() and _is_elementwise_or_broadcast(sch.get(b.block_rv)) for b in epilogue):
            return None
        try:
            for b in blocks[:k]:
                sch.compute_inline(b.block_rv)
            for b in epilogue[:-1]:
                sch.compute_inline(b.block_rv)
        except tvm.tir.ScheduleError:
            return None
        last = epilogue[-1].block_rv
        loops = sch.get_loops(last)
        if len(loops) != (4 if packed else 3):
            return None
        if packed:
            # Each row of a block of channels in parallel, the 16 channels
            # innermost (contiguous in the input, the weights and the output).
            c, y, x, f = loops
            row = sch.fuse(c, y)
            sch.parallel(row)
            sch.compute_at(conv, row)
            xx, ff, ry, rx = sch.get_loops(conv)[-4:]
            sch.reorder(ry, rx, xx, ff)
            init = sch.decompose_reduction(conv, ry)
            # The update is left to LLVM (see below), its innermost loop is
            # the 16 channels.
            for loop in (sch.get_loops(init)[-1], f):
                sch.vectorize(loop)
            return sch
        c, y, x = loops
        sch.parallel(c)
        sch.compute_at(conv, y)
        # The loops of the convolution in the row: x, ry, rx.
        xx, ry, rx = sch.get_loops(conv)[-3:]
        sch.reorder(ry, rx, xx)
        init = sch.decompose_reduction(conv, ry)
        # The update can't be vectorized by the schedule (its block has
        # reduction variables): its loop along the row is left innermost, for
        # LLVM to vectorize.
        v = _vector_width(int(sch.get(xx).extent))
        if v > 1:
            for loop in (sch.get_loops(init)[-1], x):
                _, inner = sch.split(loop, [None, v])
                sch.vectorize(inner)
        return sch

class CPUParallel(dl.ScheduleRule):
    """The injective functions that CPUInjective leaves (layout transforms,
    concatenations, channel shuffles, slices, pads: gathers and conditional
    loads, slower vectorized): the blocks are inlined in the outputs (when
    they can be), whose outer loops are fused until there are enough
    iterations for the cores and run in parallel. Must come after
    CPUInjective."""

    CHUNKS = 8

    def apply(
        self,
        func: tir.PrimFunc,
        target: tvm.target.Target,
        tunable: bool,
    ) -> Union[None, tir.Schedule, List[tir.Schedule]]:
        if not (isinstance(func.body, tir.BlockRealize) and func.body.block.name_hint == "root"):
            return None
        sch = tir.Schedule(func)
        blocks = dl.analysis.normalize_prim_func(sch)
        if not blocks or not all(b.is_injective() for b in blocks):
            return None
        # Every block that is not an output is inlined if it can be (e.g. not
        # the two outputs of a split), the others are run in parallel.
        root = dl.analysis.get_root_block(sch)
        outputs = sch.get_output_blocks(root)
        for b in reversed(blocks):
            if not any(sch.get(b.block_rv).same_as(sch.get(o)) for o in outputs):
                try:
                    sch.compute_inline(b.block_rv)
                except tvm.tir.ScheduleError:
                    pass
        for block_rv in sch.get_child_blocks(root):
            loops = sch.get_loops(block_rv)
            if not loops or not all(isinstance(sch.get(l).extent, tir.IntImm) for l in loops):
                return None
            # The outer loops whose iterations are at least CHUNKS (e.g. the
            # batch, of extent 1, is fused with the channels).
            n, extent = 1, int(sch.get(loops[0]).extent)
            while n < len(loops) and extent < self.CHUNKS:
                extent *= int(sch.get(loops[n]).extent)
                n += 1
            sch.parallel(sch.fuse(*loops[:n]) if n > 1 else loops[0])
        return sch

class CPUInjective(dl.ScheduleRule):
    """A simple schedule for the element-wise functions left to the CPU (e.g.
    the residual additions requantized with floating point multipliers, which
    took half of the time of ResNet50 unscheduled): the blocks are inlined in
    the last one, whose loops are fused, run in parallel on the cores in chunks
    and vectorized inside a chunk. Must come after Conv2DPrime (the functions
    for VTA are its convolutions only)."""

    VECTOR = 16

    def apply(
        self,
        func: tir.PrimFunc,
        target: tvm.target.Target,
        tunable: bool,
    ) -> Union[None, tir.Schedule, List[tir.Schedule]]:
        if not (isinstance(func.body, tir.BlockRealize) and func.body.block.name_hint == "root"):
            return None
        sch = tir.Schedule(func)
        blocks = dl.analysis.normalize_prim_func(sch)
        if not blocks or not all(b.is_injective() and _is_elementwise_or_broadcast(sch.get(b.block_rv)) for b in blocks):
            return None
        for b in reversed(blocks[:-1]):
            try:
                sch.compute_inline(b.block_rv)
            except tvm.tir.ScheduleError:
                return None
        last = blocks[-1].block_rv
        loops = sch.get_loops(last)
        if not loops:
            return None
        fused = sch.fuse(*loops) if len(loops) > 1 else loops[0]
        extent = sch.get(fused).extent
        if not isinstance(extent, tir.IntImm):
            return None
        n = int(extent)
        # Exact splits only: a predicate would prevent the vectorization.
        vector = self.VECTOR if n % self.VECTOR == 0 else 1
        if vector > 1:
            fused, inner = sch.split(fused, [n // vector, vector])
            sch.vectorize(inner)
        sch.parallel(fused)
        return sch
