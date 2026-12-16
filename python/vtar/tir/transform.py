# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""Additional Transformation Passes. for VTA"""
# pylint: disable=len-as-condition, no-else-return, unused-argument, invalid-name
import tvm
from tvm import te, tir, ir, arith
from tvm.topi import utils
from tvm.script import tir as T # TODO: remove
from . import coproc

from typing import List, Tuple

from ..environment import get_env
from .util import get_strides, get_alu_op

def _match_pragma(stmt, key):
    """Internal helper to match stmt to pragma stmt.

    Parameters
    ----------
    stmt : Stmt
        The AttrStmt

    key : str
        The pragma key
    """
    return key in stmt.annotations
    return (stmt.attr_key == "pragma_" + key) or (
        stmt.attr_key == "pragma_scope" and stmt.value.value == key
    )

"""
NOTE: this may be wrong...
Let a[I][J][K][L] be an array
BaseAddress + ( (i * I * J * K) +
                (j * J * K) +
                (k * K) +
                (l * 1) )
            * ElementSize
\\sum_i index_i * \\prod_{j=i}^{4-1} dim_j
"""

def _check_compact(buf: tir.Buffer):
    """By compact they mean that the strides are exactly the cumprod of the
    shape dimensions. If the strides were greater the cumprod than the buffer
    is a slice of a bigger (in number of elements) contiguous (or compact) memory
    allocation. According to the documentation in buffer.h if buf.strides is
    empty the buffer is contiguous."""
    ndim = len(buf.shape)
    size = tir.const(1, buf.shape[0].dtype)
    strides = get_strides(buf)
    for i in reversed(range(ndim)):
        if not utils.equal_const_int(size - strides[i], 0):
            raise RuntimeError(
                "Cannot prove compact: shape=%s, strides=%s" % (buf.shape, strides)
            )
        size = size * buf.shape[i]

def _fold_buffer_dim(buf: tir.Buffer, scope: str, elem_block: int) -> Tuple[List[int], List[int]]:
    """
    Given a buffer and an elem_block it "folds" the contiguous dimensions (i.e.)
    the ones without "jumps" in the strides. Below there is an example of how we
    can have jumps in the strides

    array = numpy.empty((2, 3, 16), dtype='int8')[:, :2, :]
    (array.shape, array.strides) == ((2, 2, 16), (48, 16, 1))
    48 == 16*3
    numpy.empty((2, 2, 16), dtype='int8').strides == (32, 16, 1)

    The first fold is for elem_block which is one of the VTA words sizes
    (INP, WGT, ACC) so that we can reason in terms of it e.g. say that the
    buffer has (1, 4, 4) as its last dimensions with strides (16, 4, 1) and
    elem_block is 16 then the algorithm folds all of them in a single
    dimension.

    numpy.empty((1, 4, 4), dtype='int8').strides == (16, 4, 1)

    After the first fold the other folds are done until a discontinuity is found
    and than the process stops and starts again "logging" the amount of folding
    in the shape and strides lists.

    scope: only used for error reporting
    """
    ndim = len(buf.shape)
    buf_strides = get_strides(buf)
    x_size = 1
    base = 0
    # NOTE(Diego): this loops does the same thing as _check_compact and also
    # finds the "base" of the buffer based on the elem_block. The error message
    # makes no sense. The "base" is where the strides have accumulated enough
    # size to make an elem_block i.e. the inp matrix has size 1x16 hence if the
    # input buffer has shape (1, 16, 1, 16) with stride (256,  16,  16,   1) its
    # base is 2; the wgt matrix has size 16x16 hence if the input buffer has
    # shape (16, 16, 16, 16) with stride (4096, 256, 16, 1) its base is 3.
    # Consides also the buffer with shape (1, 16, 1, 4, 4), strides
    # (256, 16, 16, 4, 1) and elem_block 16, its base is 3.
    # strides[-base] == elem_block
    for i in range(1, ndim + 1):
        if not utils.equal_const_int(buf_strides[ndim - i] - x_size, 0):
            raise RuntimeError("scope %s needs to have block=%d" % (scope, elem_block))
        x_size = x_size * buf.shape[ndim - i]
        if utils.equal_const_int(x_size - elem_block, 0):
            base = i + 1
            break
    if base == 0:
        raise RuntimeError(
            "scope %s need to have block=%d, shape=%s" % (scope, elem_block, buf.shape)
        )
    shape = [elem_block]
    strides = [1]

    # Considering that base i used to index backwards in the strides array
    # (strides[-base]), if it is less than ndim+1 it means that the base is not
    # at the beginning of the strides array.
    # Then it checks if there is any jumps in the strides.
    if base < ndim + 1 and \
        not utils.equal_const_int(buf_strides[ndim - base], elem_block):
        shape.append(1)
        strides.append(elem_block)

    analyzer = tvm.arith.Analyzer()
    while base < ndim + 1:
        x_size = 1
        x_stride = buf_strides[ndim - base]
        next_base = base
        if not utils.equal_const_int(tir.indexmod(x_stride, elem_block), 0):
            raise RuntimeError(
                "scope %s need to have block=%d, shape=%s, strides=%s"
                % (scope, elem_block, buf.shape, buf_strides)
            )
        for i in range(base, ndim + 1):
            k = ndim - i
            if not utils.equal_const_int(x_size * x_stride - buf_strides[k], 0):
                break
            x_size = x_size * buf.shape[k]
            next_base = i + 1
        shape.append(analyzer.simplify(x_size))
        strides.append(x_stride)
        assert next_base != base
        base = next_base

    strides = list(reversed(strides))
    shape = list(reversed(shape))
    return shape, strides

def _get_2d_pattern(buf: tir.Buffer, elem_width: int, elem_bytes: int, dtype: str, scope: str, allow_fold: bool) -> Tuple[int, int, int, int]:
    """
    elem_width: use only to calculate elem_block = (OUT|ACC|INP|WGT)_WIDTH i.e. int8 or int32
    elem_bytes: use only to calculate elem_block = (OUT|ACC|INP|WGT)_ELEM_BYTES i.e. number of bytes in the matrix (OUT|ACC|INP|WGT)
    dtype: can be ignored
    scope: is used just for error reporting
    allow_fold: is false only when performing a load with padding
    """
    elem_bits = elem_bytes * 8
    elem_block = elem_bits // elem_width # number of element in a matrix (OUT|ACC|INP|WGT)
    shape, strides = buf.shape, get_strides(buf)

    if not utils.equal_const_int(tir.indexmod(buf.elem_offset, elem_block), 0):
        raise RuntimeError("scope %s need to have block=%d" % (scope, elem_block))

    if allow_fold:
        shape, strides = _fold_buffer_dim(buf, scope, elem_block)
    else:
        shape = list(x for x in shape)
        strides = list(x for x in strides)

    def raise_error():
        raise RuntimeError(
            (
                "Scope[%s]: cannot detect 2d pattern with elem_block=%d:"
                + " shape=%s, strides=%s"
            )
            % (scope, elem_block, buf.shape, buf.strides)
        )

    ndim = len(shape)

    # Check if the inner-tensor is already flat
    flat = utils.equal_const_int(shape[-1], elem_block)

    if flat:
        if not utils.equal_const_int(strides[-1], 1):
            raise_error()

        if ndim == 1:
            x_size = 1
            x_stride = 1
            y_size = 1
            return x_size, y_size, x_stride, tir.indexdiv(buf.elem_offset, elem_block)

        if not utils.equal_const_int(strides[-2] - elem_block, 0):
            raise_error()

        if ndim == 2:
            x_size = shape[-2]
            x_stride = shape[-2]
            y_size = 1
            return x_size, y_size, x_stride, tir.indexdiv(buf.elem_offset, elem_block)

        if not utils.equal_const_int(tir.indexmod(strides[-3], elem_block), 0):
            raise_error()

        if ndim == 3:
            x_size = shape[-2]
            x_stride = tir.indexdiv(strides[-3], elem_block)
            y_size = shape[-3]
            return x_size, y_size, x_stride, tir.indexdiv(buf.elem_offset, elem_block)
    else:
        if not utils.equal_const_int(strides[-1], 1):
            raise_error()
        if not utils.equal_const_int(strides[-2] - shape[-1], 0):
            raise_error()
        if not utils.equal_const_int(shape[-1] * shape[-2], elem_block):
            raise_error()

        if ndim == 2:
            x_size = 1
            x_stride = 1
            y_size = 1
            return x_size, y_size, x_stride, tir.indexdiv(buf.elem_offset, elem_block)

        if not utils.equal_const_int(strides[-3], elem_block):
            raise_error()

        if ndim == 3:
            x_size = shape[-3]
            x_stride = shape[-3]
            y_size = 1
            return x_size, y_size, x_stride, tir.indexdiv(buf.elem_offset, elem_block)

        if not utils.equal_const_int(tir.indexmod(strides[-4], elem_block), 0):
            raise_error()

        if ndim == 4:
            x_size = shape[-3]
            x_stride = tir.indexdiv(strides[-4], elem_block)
            y_size = shape[-4]
            return x_size, y_size, x_stride, tir.indexdiv(buf.elem_offset, elem_block)

    raise_error()

def do_inject_dma_intin_transform(stmt: tir.Stmt) -> tir.Stmt | None:
    """
    This function tries to match for a computation like this

    for i0, i1, i2, i3 in T.grid(o, m, BATCH, BLOCK_OUT):
        with T.block("D"):
            v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
            T.reads(D_buf[v_i0, v_i1, v_i2, v_i3])
            T.writes(D[v_i0, v_i1, v_i2, v_i3])
            D[v_i0, v_i1, v_i2, v_i3] = T.Cast("int8", D_buf[v_i0, v_i1, v_i2, v_i3])

    T.call_extern("int32", "VTALoadBuffer2D",
    src_dram_addr=A_2, src_offset=0, x_size=m, y_size=o, x_stride=m, pad=(0, 0, 0, 0), dst_sram_index=0, 3)

    An if expression with a condition based on an index is padding in TIR

    for i in range(140):
        with T.block("block"):
            vi = T.axis.remap("S", [i])
            y[vi] = T.if_then_else(vi >= 6 and vi < 134, x[vi - 6], 0, dtype="int32")
    """
    env = get_env()

    if _match_pragma(stmt, "dma_copy"):
        innermost_loop_body = stmt
        # This two list should be the ones in `for indices in T.grid(*extents)`
        indices: List[tir.IntImm] = []
        extents: List[tir.Var] = []
        while isinstance(innermost_loop_body, tvm.tir.For):
            indices.append(innermost_loop_body.loop_var)
            extents.append(innermost_loop_body.extent)
            innermost_loop_body = innermost_loop_body.body

        if not isinstance(innermost_loop_body, tir.BlockRealize):
            raise ValueError("This pass expects to be executed before LowerOpaqueBlock")

        reads = innermost_loop_body.block.reads
        writes = innermost_loop_body.block.writes
        if len(reads) != 1:
            raise ValueError("Can only load from one buffer at the time not %s" % reads)
        if len(writes) != 1:
            raise ValueError("Can only write to one buffer at the time not %s" % writes)

        store: tir.BufferStore = innermost_loop_body.block.body

        if not isinstance(store, tir.BufferStore):
            raise ValueError("the body is not a BufferStore")

        dst: tir.Buffer = store.buffer
        expr = store.value

        if  isinstance(expr, tir.IfThenElse):
            raise ValueError("Padding not yet supported by the compiler")
        else:
            pad_before = []
            pad_after = []
            pad_value = 0

        load: tir.BufferStore
        if isinstance(expr, tir.Cast):
            load = expr.value
        elif isinstance(expr, tir.BufferLoad):
            load = expr
        else:
            raise ValueError()
        src: tir.Buffer = load.buffer

        store_flat_index = sum(i*s for i, s in zip(store.indices, get_strides(store.buffer)))
        load_flat_index = sum(i*s for i, s in zip(load.indices, get_strides(load.buffer)))
        store_strides = tvm.arith.detect_linear_equation(store_flat_index, indices)
        load_strides = tvm.arith.detect_linear_equation(load_flat_index, indices)
        loop_var_size = len(indices)
        print(store_strides, loop_var_size)
        dst.elem_offset = store_strides[loop_var_size]
        src.elem_offset = load_strides[loop_var_size]
        # if len(dst.shape) != len(indices): raise ValueError("%s %s" % (dst.shape, indices))
        # if list(dst.shape) != extents: raise ValueError("%s %s" % (dst.shape, extents))

        innermost_loop_body.iter_values

        ########################################################################

        if dst.scope() == "global": # Store
            if pad_before or pad_after:
                raise RuntimeError("Do not support copy into DRAM with pad")
            if src.scope() == env.acc_scope:
                elem_width = env.OUT_WIDTH
                elem_bytes = env.OUT_ELEM_BYTES
                mem_type = env.dev.MEM_ID_OUT
                data_type = "int%d" % env.OUT_WIDTH
                task_qid = env.dev.QID_STORE_OUT
            else:
                raise RuntimeError("Do not support copy %s->dram" % (src.scope()))
            _check_compact(src)
            x_size, y_size, x_stride, offset = _get_2d_pattern(
                dst, elem_width, elem_bytes, data_type, src.scope(), allow_fold=True
            )
            irb = tvm.tir.ir_builder.create()
            irb.scope_attr(env.dev.vta_axis, "coproc_scope", env.dev.get_task_qid(task_qid))
            irb.emit(
                tvm.tir.call_extern(
                    "int32",
                    "VTAStoreBuffer2D",
                    env.dev.command_handle,
                    src.access_ptr("r", "int32"), mem_type,
                    dst.data, offset, x_size, y_size, x_stride,
                )
            )
            return irb.get()
        elif src.scope() == "global": # Load
            if dst.scope() == env.acc_scope:
                elem_width = env.ACC_WIDTH
                elem_bytes = env.ACC_ELEM_BYTES
                mem_type = env.dev.MEM_ID_ACC
                data_type = "int%d" % env.ACC_WIDTH
                task_qid = env.dev.QID_LOAD_OUT
            elif dst.scope() == env.inp_scope:
                elem_width = env.INP_WIDTH
                elem_bytes = env.INP_ELEM_BYTES
                mem_type = env.dev.MEM_ID_INP
                data_type = "int%d" % env.INP_WIDTH
                task_qid = env.dev.QID_LOAD_INP
            elif dst.scope() == env.wgt_scope:
                elem_width = env.WGT_WIDTH
                elem_bytes = env.WGT_ELEM_BYTES
                mem_type = env.dev.MEM_ID_WGT
                data_type = "int%d" % env.WGT_WIDTH
                task_qid = env.dev.QID_LOAD_WGT
            else:
                raise RuntimeError("Do not support copy dram->%s" % (dst.scope()))
            # collect pad statistics
            if pad_before:
                assert pad_after
                ndim = len(pad_before)
                if ndim <= 2 or ndim > 5:
                    raise ValueError("Limitation of 2D pad load forbid ndim=%d" % ndim)
                if ndim == 5:
                    # This case occurs when batch size N > 1
                    y_pad_before = pad_before[1]
                    x_pad_before = pad_before[2]
                    y_pad_after = pad_after[1]
                    x_pad_after = pad_after[2]
                    for dim in range(3, ndim):
                        if not utils.equal_const_int(pad_before[dim], 0):
                            raise ValueError("Do not support pad on the innermost block")
                        if not utils.equal_const_int(pad_after[dim], 0):
                            raise ValueError("Do not support pad on the innermost block")
                else:
                    y_pad_before = pad_before[0]
                    x_pad_before = pad_before[1]
                    y_pad_after = pad_after[0]
                    x_pad_after = pad_after[1]
                    for dim in range(2, ndim):
                        if not utils.equal_const_int(pad_before[dim], 0):
                            raise ValueError("Do not support pad on the innermost block")
                        if not utils.equal_const_int(pad_after[dim], 0):
                            raise ValueError("Do not support pad on the innermost block")
                allow_fold = False
            else:
                x_pad_before = 0
                y_pad_before = 0
                x_pad_after = 0
                y_pad_after = 0
                allow_fold = True

            _check_compact(dst)
            x_size, y_size, x_stride, offset = _get_2d_pattern(
                src, elem_width, elem_bytes, data_type, dst.scope(), allow_fold=allow_fold
            )

            if data_type != src.dtype:
                if not (data_type == "int%d" % env.ACC_WIDTH and src.dtype == "int%d" % env.INP_WIDTH):
                    raise ValueError("Bad data types for load")
                mem_type = env.dev.MEM_ID_ACC_8BIT

            irb = tvm.tir.ir_builder.create()
            irb.scope_attr(env.dev.vta_axis, "coproc_scope", env.dev.get_task_qid(task_qid))
            # This is needed because otherwise the InplaceOpVerifier of the
            # StorageRewtire transform wrongly determines that the load
            # operation can be performed in-place i.e. the second load
            # overwrites the first.
            irb.scope_attr(env.dev.vta_axis, "extern_scope", True)

            irb.emit(
                tvm.tir.call_extern(
                    "int32", "VTALoadBuffer2D",
                    env.dev.command_handle,
                    src.data, offset, x_size, y_size, x_stride,
                    x_pad_before, y_pad_before, x_pad_after, y_pad_after,
                    dst.access_ptr("w", "int32"), mem_type,
                )
            )
            return irb.get()

        else:
            raise RuntimeError("Do not support copy %s->%s" % (src.scope(), dst.scope()))
    return None

# The original code used this function which searched for the dma_copy pragma.
# https://mlc.ai/docs/reference/api/tir/transform.html#tvm.tir.transform.InjectCopyIntrin

def inject_dma_intin_transform(func: tir.PrimFunc, mod: ir.IRModule, ctx: ir.transform.PassContext) -> tir.PrimFunc:
    return func.with_body(
        tvm.tir.stmt_functor.ir_transform(func.body, None, do_inject_dma_intin_transform, ["tir.For"])
    )

# TODO: implement this using tir.PyStmtExprMutator
def InjectDMAIntrin() -> tir.transform.PrimFuncPass:
    return tir.transform.prim_func_pass(
        inject_dma_intin_transform, opt_level=0, name="tir.vta.InjectDMAIntrin"
    )

def InjectDMAIntrin2(inject_copy_intrin=coproc.InjectCopyIntrin):
    """Pass to inject DMA copy intrinsics.

    Returns
    -------
    fpass : tvm.transform.Pass
        The pass
    """
    idxd = tvm.tir.indexdiv
    idxm = tvm.tir.indexmod

    def _check_compact(buf):
        return True
        ndim = len(buf.shape)
        size = tvm.tir.const(1, buf.shape[0].dtype)
        for i in reversed(range(ndim)):
            if not utils.equal_const_int(size - buf.strides[i], 0):
                raise RuntimeError(
                    "Cannot prove compact: shape=%s, strides=%s" % (buf.shape, buf.strides)
                )
            size = size * buf.shape[i]

    def _fold_buffer_dim(buf, scope, elem_block):
        ndim = len(buf.shape)
        x_size = 1
        base = 0
        for i in range(1, ndim + 1):
            if not utils.equal_const_int(buf.strides[ndim - i] - x_size, 0):
                raise RuntimeError("scope %s needs to have block=%d" % (scope, elem_block))
            x_size = x_size * buf.shape[ndim - i]
            if utils.equal_const_int(x_size - elem_block, 0):
                base = i + 1
                break
        if base == 0:
            raise RuntimeError(
                "scope %s need to have block=%d, shape=%s" % (scope, elem_block, buf.shape)
            )
        shape = [elem_block]
        strides = [1]

        if base < ndim + 1 and not utils.equal_const_int(buf.strides[ndim - base], elem_block):
            shape.append(1)
            strides.append(elem_block)

        analyzer = tvm.arith.Analyzer()
        while base < ndim + 1:
            x_size = 1
            x_stride = buf.strides[ndim - base]
            next_base = base
            if not utils.equal_const_int(idxm(x_stride, elem_block), 0):
                raise RuntimeError(
                    "scope %s need to have block=%d, shape=%s, strides=%s"
                    % (scope, elem_block, buf.shape, buf.strides)
                )
            for i in range(base, ndim + 1):
                k = ndim - i
                if not utils.equal_const_int(x_size * x_stride - buf.strides[k], 0):
                    break
                x_size = x_size * buf.shape[k]
                next_base = i + 1
            shape.append(analyzer.simplify(x_size))
            strides.append(x_stride)
            assert next_base != base
            base = next_base

        strides = list(reversed(strides))
        shape = list(reversed(shape))
        return shape, strides

    def _get_2d_pattern(buf, elem_width, elem_bytes, dtype, scope, allow_fold):
        elem_block = elem_bytes * 8 // elem_width
        shape, strides = buf.shape, buf.strides
        if not utils.equal_const_int(idxm(buf.elem_offset, elem_block), 0):
            raise RuntimeError("scope %s need to have block=%d" % (scope, elem_block))
        if allow_fold:
            shape, strides = _fold_buffer_dim(buf, scope, elem_block)
        else:
            shape = list(x for x in shape)
            strides = list(x for x in strides)

        def raise_error():
            """Internal function to raise error"""
            raise RuntimeError(
                (
                    "Scope[%s]: cannot detect 2d pattern with elem_block=%d:"
                     " shape=%s, strides=%s"
                )
                % (scope, elem_block, buf.shape, buf.strides)
            )

        ndim = len(shape)

        # Check if the inner-tensor is already flat
        flat = utils.equal_const_int(shape[-1], elem_block)

        if flat:
            if not utils.equal_const_int(strides[-1], 1):
                raise_error()

            if ndim == 1:
                x_size = 1
                x_stride = 1
                y_size = 1
                return x_size, y_size, x_stride, idxd(buf.elem_offset, elem_block)
            if not utils.equal_const_int(strides[-2] - elem_block, 0):
                raise_error()

            if ndim == 2:
                x_size = shape[-2]
                x_stride = shape[-2]
                y_size = 1
                return x_size, y_size, x_stride, idxd(buf.elem_offset, elem_block)
            if not utils.equal_const_int(idxm(strides[-3], elem_block), 0):
                raise_error()

            if ndim == 3:
                x_size = shape[-2]
                x_stride = idxd(strides[-3], elem_block)
                y_size = shape[-3]
                return x_size, y_size, x_stride, idxd(buf.elem_offset, elem_block)

        else:
            if not utils.equal_const_int(strides[-1], 1):
                raise_error()
            if not utils.equal_const_int(strides[-2] - shape[-1], 0):
                raise_error()
            if not utils.equal_const_int(shape[-1] * shape[-2], elem_block):
                raise_error()

            if ndim == 2:
                x_size = 1
                x_stride = 1
                y_size = 1
                return x_size, y_size, x_stride, idxd(buf.elem_offset, elem_block)
            if not utils.equal_const_int(strides[-3], elem_block):
                raise_error()

            if ndim == 3:
                x_size = shape[-3]
                x_stride = shape[-3]
                y_size = 1
                return x_size, y_size, x_stride, idxd(buf.elem_offset, elem_block)
            if not utils.equal_const_int(idxm(strides[-4], elem_block), 0):
                raise_error()

            if ndim == 4:
                x_size = shape[-3]
                x_stride = idxd(strides[-4], elem_block)
                y_size = shape[-4]
                return x_size, y_size, x_stride, idxd(buf.elem_offset, elem_block)

        raise_error()

    def _inject_copy(src, dst, pad_before, pad_after, pad_value):
        # FIXME: pad_value is ignored...
        env = get_env()
        _ = pad_value
        if dst.scope() == "global":
            # Store
            if pad_before or pad_after:
                raise RuntimeError("Do not support copy into DRAM with pad")
            if src.scope() == env.acc_scope:
                elem_width = env.OUT_WIDTH
                elem_bytes = env.OUT_ELEM_BYTES
                mem_type = env.dev.MEM_ID_OUT
                data_type = "int%d" % env.OUT_WIDTH
                task_qid = env.dev.QID_STORE_OUT
            else:
                raise RuntimeError("Do not support copy %s->dram" % (src.scope()))
            _check_compact(src)
            x_size, y_size, x_stride, offset = _get_2d_pattern(
                dst, elem_width, elem_bytes, data_type, src.scope(), allow_fold=True
            )
            irb = tvm.tir.ir_builder.create()
            irb.scope_attr(env.dev.vta_axis, "coproc_scope", env.dev.get_task_qid(task_qid))
            irb.emit(
                tvm.tir.call_extern(
                    "int32",
                    "VTAStoreBuffer2D",
                    env.dev.command_handle,
                    src.access_ptr("r", "int32"),
                    mem_type,
                    dst.data,
                    offset,
                    x_size,
                    y_size,
                    x_stride,
                )
            )
            return irb.get()
        elif src.scope() == "global":
            if dst.scope() == env.acc_scope:
                elem_width = env.ACC_WIDTH
                elem_bytes = env.ACC_ELEM_BYTES
                mem_type = env.dev.MEM_ID_ACC
                data_type = "int%d" % env.ACC_WIDTH
                task_qid = env.dev.QID_LOAD_OUT
            elif dst.scope() == env.inp_scope:
                elem_width = env.INP_WIDTH
                elem_bytes = env.INP_ELEM_BYTES
                mem_type = env.dev.MEM_ID_INP
                data_type = "int%d" % env.INP_WIDTH
                task_qid = env.dev.QID_LOAD_INP
            elif dst.scope() == env.wgt_scope:
                elem_width = env.WGT_WIDTH
                elem_bytes = env.WGT_ELEM_BYTES
                mem_type = env.dev.MEM_ID_WGT
                data_type = "int%d" % env.WGT_WIDTH
                task_qid = env.dev.QID_LOAD_WGT
            else:
                raise RuntimeError("Do not support copy dram->%s" % (dst.scope()))
            # collect pad statistics
            if pad_before:
                assert pad_after
                ndim = len(pad_before)
                if ndim <= 2 or ndim > 5:
                    raise ValueError("Limitation of 2D pad load forbid ndim=%d" % ndim)
                if ndim == 5:
                    # This case occurs when batch size N > 1
                    y_pad_before = pad_before[1]
                    x_pad_before = pad_before[2]
                    y_pad_after = pad_after[1]
                    x_pad_after = pad_after[2]
                    for dim in range(3, ndim):
                        if not utils.equal_const_int(pad_before[dim], 0):
                            raise ValueError("Do not support pad on the innermost block")
                        if not utils.equal_const_int(pad_after[dim], 0):
                            raise ValueError("Do not support pad on the innermost block")
                else:
                    y_pad_before = pad_before[0]
                    x_pad_before = pad_before[1]
                    y_pad_after = pad_after[0]
                    x_pad_after = pad_after[1]
                    for dim in range(2, ndim):
                        if not utils.equal_const_int(pad_before[dim], 0):
                            raise ValueError("Do not support pad on the innermost block")
                        if not utils.equal_const_int(pad_after[dim], 0):
                            raise ValueError("Do not support pad on the innermost block")
                allow_fold = False
            else:
                x_pad_before = 0
                y_pad_before = 0
                x_pad_after = 0
                y_pad_after = 0
                allow_fold = True

            _check_compact(dst)
            x_size, y_size, x_stride, offset = _get_2d_pattern(
                src, elem_width, elem_bytes, data_type, dst.scope(), allow_fold=allow_fold
            )

            if data_type != src.dtype:
                assert data_type == "int%d" % env.ACC_WIDTH and src.dtype == "int%d" % env.INP_WIDTH
                mem_type = env.dev.MEM_ID_ACC_8BIT

            irb = tvm.tir.ir_builder.create()
            irb.scope_attr(env.dev.vta_axis, "coproc_scope", env.dev.get_task_qid(task_qid))

            irb.emit(
                tvm.tir.call_extern(
                    "int32",
                    "VTALoadBuffer2D",
                    env.dev.command_handle,
                    src.data,
                    offset,
                    x_size,
                    y_size,
                    x_stride,
                    x_pad_before,
                    y_pad_before,
                    x_pad_after,
                    y_pad_after,
                    dst.access_ptr("w", "int32"),
                    mem_type,
                )
            )
            return irb.get()

        else:
            raise RuntimeError("Do not support copy %s->%s" % (src.scope(), dst.scope()))

    return inject_copy_intrin("dma_copy", _inject_copy)

def my_get_2d_pattern(
    sram_buf, dram_buf, dram_buf_indices, loop_indices, loop_extents
) -> Tuple[tir.PrimExpr, tir.PrimExpr, tir.PrimExpr, tir.PrimExpr]:
    # loop_indices = [ax0, ax1, ax2, ax3]
    # dram_buf_indices = [bo_0 * 4 + ax0, co_0 * 4 + ax1, ax2, ax3]

    if len(loop_indices) > 4:
        # We have to perform fusion...
        pass

    # dram_buf_indices = [0, ax6_0, i_0 * 7 + ax0 - 1, ax1 - 1, 0, ax2]
    dram_buf_indices_offse = dram_buf_indices[:-4]
    dram_buf_indices = dram_buf_indices[-4:]

    # The number of loop indices can vary based on the kind of copy that it is
    # being performed. For the DMA we only care about the indices in the first
    # two dimensions of the DRAM buffer, since the first two either are used for
    # VTA's input word (BATCH x BLOCK_IN), weight word (BLOCK_IN x BLOCK_OUT)
    # or accumulator word (BATCH x BLOCK_OUT). Hence the last two indices must
    # be contiguous i.e. no stride and can't be have an offset.
    len_loop_indices = len(loop_indices)
    v0, v1, v2, v3 = dram_buf_indices
    # The last index must always be used to load/store a word... This is not strictly
    # necessary since if we permute the loop order we always load/store the same data
    # but this transformation expects the data to be produced by a known
    # schedule.
    if not loop_indices[-1].same_as(v3):
        raise ValueError()
    # If there is one loop index we must be copying a single VTA word kind and
    # the indexing must be dram_buf[0, 0, 0, ax0] (either input or
    # accumulator with BATCH == 1)
    assert get_env().BATCH == 1
    if len_loop_indices == 1:
        loop_indices = []
    # When we have two indices we can either load/store a single VTA word of a certain
    # kind or N words of a certain kind. Indexing must be either
    # dram_buf[0, 0, ax1, ax0], dram_buf[0, ax1, 0, ax0] or
    # dram_buf[ax1, 0, 0, ax0]
    elif len_loop_indices == 2:
        if loop_indices[0].same_as(v2):
            loop_indices = []
        else:
            loop_indices = loop_indices[0:1]
    # When we have three indices we can either load/store N VTA words of a
    # certain kind or NxM words of a certain kind.
    elif len_loop_indices == 3:
        if loop_indices[1].same_as(v2):
            loop_indices = loop_indices[0:1]
        else:
            loop_indices = loop_indices[0:2]
    elif len_loop_indices == 4:
        loop_indices = loop_indices[0:2]
    else:
        raise ValueError()
    assert len(loop_indices) <= 2

    if dram_buf_indices[0] != 0:
        batch_outer_coeff = arith.detect_linear_equation(dram_buf_indices[0], loop_indices)
        batch_outer_stride = batch_outer_coeff[0]
        batch_outer_offset = batch_outer_coeff[-1]
    else:
        batch_outer_stride = 1
        batch_outer_offset = 0

    if dram_buf_indices[1] != 0:
        chann_outer_coeff = arith.detect_linear_equation(dram_buf_indices[1], loop_indices)
        assert len(chann_outer_coeff) == len(loop_indices) + 1
        # Here we use index -2 because index -1 is always the bias of the
        # "linear" equation (hence the offset) and if loop_indices has length
        # either 1 or 2 we always care about the stride of the last variable.
        chann_outer_stride = chann_outer_coeff[-2] if len(chann_outer_coeff) > 1 else 0
        chann_outer_offset = chann_outer_coeff[-1]
    else:
        chann_outer_stride = 1
        chann_outer_offset = 0

    if chann_outer_stride != 1 and chann_outer_stride != 0:
        raise ValueError()

    y_size = sram_buf.shape[0] # rows
    x_size = sram_buf.shape[1] # cols
    x_stride = dram_buf.shape[1] * batch_outer_stride
    offset = dram_buf.shape[1] * batch_outer_offset + chann_outer_offset

    return x_size, y_size, x_stride, offset

# The visit is done in post-order i.e. bottom up
# returning None leaves the state unchanged
def do_inject_dma_intin3(stmt: tir.Stmt) -> tir.Stmt | None:
    if "dma_copy" not in stmt.annotations:
        return None

    innermost_loop_body = stmt
    # This two list should be the ones in `for indices in T.grid(*extents)`
    loop_indices: List[tir.IntImm] = []
    loop_extents: List[tir.Var] = []
    while isinstance(innermost_loop_body, tir.For):
        loop_indices.append(innermost_loop_body.loop_var)
        loop_extents.append(innermost_loop_body.extent)
        innermost_loop_body = innermost_loop_body.body
    loop_depth = len(loop_indices)

    if not isinstance(innermost_loop_body, tir.BlockRealize):
        raise ValueError("This pass expects to be executed before LowerOpaqueBlock")

    block = innermost_loop_body.block
    # if "dma_copy" not in block.annotations: return None
    store: tir.BufferStore = block.body
    dst = store.buffer

    value: tir.PrimExpr = store.value
    load: tir.BufferLoad
    zero = tir.const(0, 'int32')
    pad_before = (zero,)*len(dst.shape)
    pad_after = (zero,)*len(dst.shape)
    pad_value = zero
    if isinstance(value, tir.BufferLoad):
        load = value
    elif isinstance(value, tir.Cast):
        load = value.value
        assert dst.dtype == value.dtype, "Ill-typed cast, type-checking has not been performed?"
    elif isinstance(value, tir.Call) and value.op.name == "tir.if_then_else":
        sel_cond, sel_true_val, sel_false_val = value.args
        clip_bound = arith.detect_clip_bound(sel_cond, loop_indices)
        pad_value = sel_false_val
        load = sel_true_val
        src = load.buffer
        assert len(loop_indices)*2 == len(clip_bound)
        # TODO: assert that src.shape has the same length as loop_indices except
        # dimensions of size 1
        pad_before = []
        pad_after = []
        analyzer = arith.Analyzer()
        for i in range(len(loop_indices)):
            min_value = clip_bound[2*i]
            max_value = clip_bound[2*i + 1]
            t = loop_indices[i].dtype
            zero = tir.const(0, t)
            if min_value is not None: # nullptr is used to signal no padding on that axis
                # TODO: understand what is this calculation
                pbefore = analyzer.simplify(tir.Max(min_value, zero)) # ???
                pad_before.append(pbefore)
            else:
                pad_before.append(zero)
            if max_value is not None:
                pafter = analyzer.simplify(tir.Max(loop_extents[i] - max_value - 1, zero))
                pad_after.append(pafter)
            else:
                pad_after.append(zero)
        # raise ValueError("Padding is not supported")
    else:
        raise ValueError("Unsupported operation for DMA %s" % value)
    src = load.buffer

    # Up to this point is what tir.transform.InjectCopyIntrin used to do

    # We support up to 5 indices for the convolution
    if not (1 <= loop_depth <= 5): # or len(dst.shape) != 4 or len(src.shape) != 4:
        return None

    import vtar
    env = vtar.get_env()

    if dst.scope() == "global": # Store
        if any(pad_before) or any(pad_after):
            raise RuntimeError("Do not support copy into DRAM with pad")
        if src.scope() == env.acc_scope:
            elem_width = env.OUT_WIDTH
            elem_bytes = env.OUT_ELEM_BYTES
            mem_type = env.dev.MEM_ID_OUT
            data_type = "int%d" % env.OUT_WIDTH
            task_qid = env.dev.QID_STORE_OUT
        else:
            raise RuntimeError("Do not support copy %s->dram" % (src.scope()))

        x_size, y_size, x_stride, offset = my_get_2d_pattern(load.buffer, store.buffer, store.indices, loop_indices, loop_extents)

        irb = tir.ir_builder.create()
        irb.scope_attr(env.dev.vta_axis, "coproc_scope", env.dev.get_task_qid(task_qid))
        irb.emit(
            tir.call_extern(
                "int32",
                "VTAStoreBuffer2D",
                env.dev.command_handle,
                src.access_ptr("r", "int32"), mem_type,
                dst.data, offset, x_size, y_size, x_stride,
            )
        )
        return irb.get()
    elif src.scope() == "global": # Load
        if dst.scope() == env.acc_scope:
            elem_width = env.ACC_WIDTH
            elem_bytes = env.ACC_ELEM_BYTES
            mem_type = env.dev.MEM_ID_ACC
            data_type = "int%d" % env.ACC_WIDTH
            task_qid = env.dev.QID_LOAD_OUT
        elif dst.scope() == env.inp_scope:
            elem_width = env.INP_WIDTH
            elem_bytes = env.INP_ELEM_BYTES
            mem_type = env.dev.MEM_ID_INP
            data_type = "int%d" % env.INP_WIDTH
            task_qid = env.dev.QID_LOAD_INP
        elif dst.scope() == env.wgt_scope:
            elem_width = env.WGT_WIDTH
            elem_bytes = env.WGT_ELEM_BYTES
            mem_type = env.dev.MEM_ID_WGT
            data_type = "int%d" % env.WGT_WIDTH
            task_qid = env.dev.QID_LOAD_WGT
        else:
            raise RuntimeError("Do not support copy dram->%s" % (dst.scope()))
        # collect pad statistics
        from tvm import topi
        if any(topi.nn.equal_const_int(pad, 0) for pad in pad_before):
            assert pad_after
            ndim = len(pad_before)
            if ndim <= 2 or ndim > 5:
                # breakpoint()
                pass
                # raise ValueError("Limitation of 2D pad load forbid ndim=%d" % ndim)
            if ndim == 5:
                # This case occurs when batch size N > 1
                y_pad_before = pad_before[1]
                x_pad_before = pad_before[2]
                y_pad_after = pad_after[1]
                x_pad_after = pad_after[2]
                for dim in range(3, ndim):
                    if not utils.equal_const_int(pad_before[dim], 0):
                        raise ValueError("Do not support pad on the innermost block")
                    if not utils.equal_const_int(pad_after[dim], 0):
                        raise ValueError("Do not support pad on the innermost block")
            else:
                y_pad_before = pad_before[0]
                x_pad_before = pad_before[1]
                y_pad_after = pad_after[0]
                x_pad_after = pad_after[1]
                for dim in range(2, ndim):
                    if not utils.equal_const_int(pad_before[dim], 0):
                        raise ValueError("Do not support pad on the innermost block")
                    if not utils.equal_const_int(pad_after[dim], 0):
                        raise ValueError("Do not support pad on the innermost block")
            allow_fold = False
        else:
            x_pad_before = 0
            y_pad_before = 0
            x_pad_after = 0
            y_pad_after = 0
            allow_fold = True

        x_size, y_size, x_stride, offset = my_get_2d_pattern(store.buffer, load.buffer, load.indices, loop_indices, loop_extents)

        if data_type != src.dtype:
            if not (data_type == "int%d" % env.ACC_WIDTH and src.dtype == "int%d" % env.INP_WIDTH):
                raise ValueError("Bad data types for load")
            mem_type = env.dev.MEM_ID_ACC_8BIT

        irb = tir.ir_builder.create()
        irb.scope_attr(env.dev.vta_axis, "coproc_scope", env.dev.get_task_qid(task_qid))
        # This is needed because otherwise the InplaceOpVerifier of the
        # StorageRewtire transform wrongly determines that the load
        # operation can be performed in-place i.e. the second load
        # overwrites the first.
        irb.scope_attr(env.dev.vta_axis, "extern_scope", True)

        irb.emit(
            tir.call_extern(
                "int32", "VTALoadBuffer2D",
                env.dev.command_handle,
                src.data, offset, x_size, y_size, x_stride,
                x_pad_before, y_pad_before, x_pad_after, y_pad_after,
                dst.access_ptr("w", "int32"), mem_type,
            )
        )
        return irb.get()
    else:
        raise RuntimeError("Do not support copy %s->%s" % (src.scope(), dst.scope()))

    breakpoint()
    print(loop_indices, loop_extents, dst, src)

    return stmt

def inject_dma_intin3(func: tir.PrimFunc, mod: ir.IRModule, ctx: ir.transform.PassContext) -> tir.PrimFunc:
    return func.with_body(
        tir.stmt_functor.ir_transform(func.body, None, do_inject_dma_intin3, ["tir.For"])
    )

# TODO: implement this using tir.PyStmtExprMutator
def InjectDMAIntrin3() -> tir.transform.PrimFuncPass:
    return tir.transform.prim_func_pass(
        inject_dma_intin3, opt_level=0, name="tir.vta.InjectDMAIntrin3"
    )

def _flatten_loop(
        analyzer: tvm.arith.Analyzer,
        src_coeff: List[tir.IntImm],
        dst_coeff: List[tir.IntImm],
        extents: List[tir.IntImm]
    ) -> Tuple[List[tir.IntImm], List[tir.IntImm], List[tir.IntImm]]:

    rev_src_coeff = [src_coeff.pop()]
    rev_dst_coeff = [dst_coeff.pop()]
    rev_extents = []

    vsrc = src_coeff.pop()
    vdst = dst_coeff.pop()
    vext = extents.pop()
    while src_coeff:
        next_src = src_coeff.pop()
        next_dst = dst_coeff.pop()
        next_ext = extents.pop()

        if analyzer.can_prove_equal(next_src, vsrc * vext) \
            and analyzer.can_prove_equal(next_dst, vdst * vext):
            vext = analyzer.simplify(vext * next_ext)
        else:
            rev_src_coeff.append(vsrc)
            rev_dst_coeff.append(vdst)
            rev_extents.append(vext)
            vsrc = next_src
            vdst = next_dst
            vext = next_ext
    rev_src_coeff.append(vsrc)
    rev_dst_coeff.append(vdst)
    rev_extents.append(vext)
    rev_src_coeff.reverse()
    rev_dst_coeff.reverse()
    rev_extents.reverse()

    return rev_src_coeff, rev_dst_coeff, rev_extents

def do_inject_alu_intin_transform(stmt: tir.Stmt) -> tir.Stmt | None:
    """
    This function tries to match for a computation like this

    for i0, i1, i2, i3 in T.grid(o, m, BATCH, BLOCK_OUT):
        with T.block("C_buf"):
            v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
            T.reads(A_buf[v_i0, v_i1, v_i2, v_i3], B_buf[v_i0, v_i1, v_i2, v_i3])
            T.writes(C_buf[v_i0, v_i1, v_i2, v_i3])
            C_buf[v_i0, v_i1, v_i2, v_i3] = A_buf[v_i0, v_i1, v_i2, v_i3] \
                + B_buf[v_i0, v_i1, v_i2, v_i3]

    where o = O//BATCH and m = M//BLOCK_OUT, and turn it into

    T.call_extern("int32", "VTAUopLoopBegin", extent=o, dst_factor=1, src_factor=1, wgt_factor=0)
    T.call_extern("int32", "VTAUopLoopBegin", extent=m, dst_factor=1, src_factor=1, wgt_factor=0)
    T.tir.vta.uop_push(mode=1, rst_out=0, dst_idx=0, src_idx=m, wgt_idx=0, opcode=2, use_imm=0, imm=0)
    T.call_extern("int32", "VTAUopLoopEnd")
    T.call_extern("int32", "VTAUopLoopEnd")

    If the extents are 1 the VTAUopLoopBegin and respective VTAUopLoopEnd can be
    omitted.
    """
    env = get_env()
    analyzer = tvm.arith.Analyzer()

    res = None
    if _match_pragma(stmt, "alu"):

        innermost_loop_body = stmt
        # This two list should be the ones in `for indices in T.grid(*extents)`
        indices: List[tir.IntImm] = []
        extents: List[tir.Var] = []
        while isinstance(innermost_loop_body, tvm.tir.For):
            indices.append(innermost_loop_body.loop_var)
            extents.append(innermost_loop_body.extent)
            innermost_loop_body = innermost_loop_body.body

        if isinstance(innermost_loop_body, (tir.BlockRealize, tir.Block)):
            raise ValueError("This pass expects to be executed after "
                "tir.transform.LowerOpaqueBlock after all block information has"
                " been removed.")

        if len(innermost_loop_body.indices) != 1:
            raise ValueError("This pass expects to be executed after "
                "tir.transform.FlattenBuffer after all indices have been to a "
                "single affine one.")

        dst_var: tir.Var = innermost_loop_body.buffer.data
        dst_idx: ir.PrimExpr = innermost_loop_body.indices[0]
        value = innermost_loop_body.value

        alu_opcode, lhs, rhs, error = get_alu_op(env, analyzer, value)
        if error: raise error

        # Derive array index coefficients
        dst_coeff = tvm.arith.detect_linear_equation(dst_idx, indices)
        assert len(dst_coeff) == len(indices) + 1
        # dst_idx = i1 * 16 + i3
        # indices = [i0, i1, i3]
        # dst_coeff = [0, 16, 1, 0] (the last zero is the "bias" of the affine transformation)
        # i0*0 + i1*16 + 1*i3 + 0

        # Check if lhs/rhs is immediate
        use_imm = False
        imm_val = None
        # Assert checks that the computation is being done in place i.e.
        # A = A + 1
        # because VTA has only one big buffer. Something like
        # A[v_i0, v_i1, v_i2, v_i3] = A[v_i0, v_i1, v_i2, v_i3] + B[v_i0, v_i1, v_i2, v_i3]
        # after tir.transform.StorageRewrite becomes
        # B[1024 + (i1 * 16 + i3)] = B[1024 + (i1 * 16 + i3)] + B[i1 * 16 + i3]
        # where everything has been unified one big B buffer. Indices are sill
        # used to distinguish between where the different buffers are now stored
        # in the big unified one.
        # The lowering expects the TIR to have the form
        #   B[dst] = B[dst] op B[src]
        #   B[dst] = B[dst] op imm
        # since the ALU computes dst = dst op src. When dst (or the immediate)
        # is on the other side of op the code below swaps the operands, which
        # is only correct for the commutative operations: for the shift (SHR)
        # it raises an error instead.
        if isinstance(rhs, tvm.tir.IntImm):
            if not lhs.buffer.data.same_as(dst_var):
                raise ValueError("All operations mus be done inplace from the VTA SRAM")
            src_coeff = tvm.arith.detect_linear_equation(lhs.indices[0], indices)
            use_imm = True
            imm_val = rhs
        if isinstance(lhs, tvm.tir.IntImm):
            if not rhs.buffer.data.same_as(dst_var):
                raise ValueError("All operations mus be done inplace from the VTA SRAM")
            if alu_opcode == env.dev.ALU_OPCODE_SHR:
                raise ValueError("The shift amount is the tensor and the "
                    "immediate is shifted, the ALU only shifts the tensor: %s" % stmt)
            src_coeff = tvm.arith.detect_linear_equation(rhs.indices[0], indices)
            use_imm = True
            imm_val = lhs
        # With an immediate the ALU computes dst = dst op imm and ignores the
        # source, so the tensor operand must be the destination itself (same
        # index, not just the same unified buffer). Otherwise, e.g.
        #   B[2048] = B[1024] << 16
        # (StorageRewrite cannot compute in place a value that is still used
        # later) would silently become B[2048] = B[2048] << 16.
        if use_imm and not (len(src_coeff) == len(dst_coeff) and all(
                tvm.ir.structural_equal(s, d) for s, d in zip(src_coeff, dst_coeff))):
            raise ValueError("The ALU operation with an immediate is not in "
                "place (its operand is still used later?): %s" % stmt)
        if imm_val is None:
            imm_val = 0
            if not (lhs.buffer.data.same_as(dst_var) and rhs.buffer.data.same_as(dst_var)):
                raise ValueError("All operations mus be done inplace from the VTA SRAM")
            src_lhs_coeff = tvm.arith.detect_linear_equation(lhs.indices[0], indices)
            src_rhs_coeff = tvm.arith.detect_linear_equation(rhs.indices[0], indices)
            # Determine which side has the same coefficients
            lhs_equal = True
            rhs_equal = True
            for i, coef in enumerate(dst_coeff):
                if not tvm.ir.structural_equal(coef, src_lhs_coeff[i]):
                    lhs_equal = False
                if not tvm.ir.structural_equal(coef, src_rhs_coeff[i]):
                    rhs_equal = False
            # Make sure at least one of the source is identical to the
            # destination (in-place computation)
            if not (lhs_equal or rhs_equal):
                raise ValueError("The ALU operation is not in place (both "
                    "operands are still used later?): %s" % stmt)
            # Assign the source coefficients
            if lhs_equal:
                src_coeff = src_rhs_coeff
            else:
                if alu_opcode == env.dev.ALU_OPCODE_SHR:
                    raise ValueError("The shift is computed in place of its "
                        "amount, the ALU would shift the amount: %s" % stmt)
                src_coeff = src_lhs_coeff

        # Ensure that we have the proper tensor dimensions in the
        # innermost loop (pattern match)
        src_coeff = list(src_coeff)
        dst_coeff = list(dst_coeff)
        extents = list(extents)
        assert len(src_coeff) > 1
        assert len(dst_coeff) > 1
        assert len(extents) != 0
        tvm.ir.assert_structural_equal(
            analyzer.simplify(tir.indexmod(src_coeff[-1], env.BATCH * env.BLOCK_OUT)), T.int32(0)
        )
        tvm.ir.assert_structural_equal(
            analyzer.simplify(tir.indexmod(dst_coeff[-1], env.BATCH * env.BLOCK_OUT)), T.int32(0)
        )
        tvm.ir.assert_structural_equal(src_coeff[-2], T.int32(1))
        tvm.ir.assert_structural_equal(dst_coeff[-2], T.int32(1))
        if env.BATCH > 1:
            assert len(src_coeff) > 2
            assert len(dst_coeff) > 2
            assert len(extents) > 1
            tvm.ir.assert_structural_equal(src_coeff[-3], T.int32(env.BLOCK_OUT))
            tvm.ir.assert_structural_equal(dst_coeff[-3], T.int32(env.BLOCK_OUT))

        # Apply tensorization of the loop coefficients
        src_offset = src_coeff[-1]
        dst_offset = dst_coeff[-1]
        if env.BATCH == 1:
            src_coeff = src_coeff[:-2]
            dst_coeff = dst_coeff[:-2]
            extents = extents[:-1]
        else:
            src_coeff = src_coeff[:-3]
            dst_coeff = dst_coeff[:-3]
            extents = extents[:-2]
        src_coeff.append(src_offset)
        dst_coeff.append(dst_offset)
        src_coeff = [analyzer.simplify(c // (env.BATCH * env.BLOCK_OUT)) for c in src_coeff]
        dst_coeff = [analyzer.simplify(c // (env.BATCH * env.BLOCK_OUT)) for c in dst_coeff]

        # Flatten the outer loops
        if extents:
            src_coeff, dst_coeff, extents = _flatten_loop(analyzer, src_coeff, dst_coeff, extents)

        # Insert ALU micro-ops
        irb = tvm.tir.ir_builder.create()
        for idx, extent in enumerate(extents):
            irb.emit(
                tvm.tir.call_extern("int32", "VTAUopLoopBegin", extent, dst_coeff[idx], src_coeff[idx], 0)
            )
        irb.emit(
            tvm.tir.call_intrin(
                "int32",
                "tir.vta.uop_push",
                1, # alu mode
                0, # do not reset accumulator
                dst_coeff[-1], # dst_index
                src_coeff[-1], # src_index
                0,             # wgt_index
                alu_opcode,
                int(use_imm),
                imm_val,
            )
        )
        for extent in extents:
            irb.emit(tvm.tir.call_extern("int32", "VTAUopLoopEnd"))
        return irb.get()

    # ExceptionGroup("The optimization could not be performed because...", execs)
    return stmt

def inject_alu_intin_transform(func: tir.PrimFunc, mod: ir.IRModule, ctx: ir.transform.PassContext) -> tir.PrimFunc:
    return func.with_body(
        tvm.tir.stmt_functor.ir_transform(func.body, None, do_inject_alu_intin_transform, ["tir.For"])
    )

# TODO: implement this using tir.PyStmtExprMutator
def InjectALUIntrin() -> tir.transform.PrimFuncPass:
    return tir.transform.prim_func_pass(
        inject_alu_intin_transform, opt_level=0, name="tir.vta.InjectALUIntrin"
    )

def inject_debug(func: tir.PrimFunc, mod: ir.IRModule, ctx: ir.transform.PassContext) -> tir.PrimFunc:
    env = get_env()
    debug_flag = 1
    debug = tir.call_extern("int32", "VTASetDebugMode", env.dev.command_handle, debug_flag)

    return func.with_body(tir.stmt_seq(debug, func.body))

def InjectDebug() -> tir.transform.PrimFuncPass:
    return tir.transform.prim_func_pass(
        inject_debug, opt_level=0, name="tir.vta.InjectDebug"
    )

def do_annotate_alu_coproc_scope(stmt: tir.Stmt) -> tir.Stmt | None:
    env = get_env()
    res = None
    if _match_pragma(stmt, "alu"):
        irb = tir.ir_builder.create()
        irb.scope_attr(
            env.dev.vta_axis, "coproc_scope", env.dev.get_task_qid(env.dev.QID_COMPUTE)
        )
        irb.scope_attr(
            env.dev.vta_axis, "coproc_uop_scope", tir.StringImm("VTAPushALUOp")
        )
        irb.emit(stmt)
        res = irb.get()
    if _match_pragma(stmt, "skip_alu"):
        res = tir.Evaluate(0)
    return res

def annotate_alu_coproc_scope(func: tir.PrimFunc, mod: ir.IRModule, ctx: ir.transform.PassContext) -> tir.PrimFunc:
    return func.with_body(
        tvm.tir.stmt_functor.ir_transform(func.body, None, do_annotate_alu_coproc_scope, ["tir.For"])
    )

# TODO: implement this using tir.PyStmtExprMutator
def AnnotateALUCoProcScope() -> tir.transform.PrimFuncPass:
    return tir.transform.prim_func_pass(
        annotate_alu_coproc_scope, opt_level=0, name="tir.vta.AnnotateALUCoProcScope"
    )

def do_inject_coproc_sync(stmt: tir.Stmt) -> tir.Stmt | None:
    # if _match_pragma(stmt, "coproc_sync"):
    if stmt.attr_key == "coproc_sync":
        sync = tir.Call("int32", "tir.vta.coproc_sync", [])
        body = tir.SeqStmt([stmt.body, tir.Evaluate(sync)])
        return body

    if False and _match_pragma(stmt, "trim_loop"):
        op = stmt.body
        if not isinstance(op, tir.For): raise ValueError("Not an instance of tir.For")
        return tvm.tir.For(
            op.loop_var, op.min, 2, op.kind, op.body, op.thread_binding, op.annotations
        )
    return None

def inject_coproc_sync(func: tir.PrimFunc, mod: ir.IRModule, ctx: ir.transform.PassContext) -> tir.PrimFunc:
    return func.with_body(
        tvm.tir.stmt_functor.ir_transform(func.body, None, do_inject_coproc_sync, ["tir.AttrStmt"])
    )

# TODO: implement this using tir.PyStmtExprMutator
def InjectCoProcSync() -> tir.transform.PrimFuncPass:
    return tir.transform.prim_func_pass(
        inject_coproc_sync, opt_level=0, name="tir.vta.InjectCoProcSync"
    )

# Python ports of the C++ passes removed from upstream TVM.
LiftAttrScope = coproc.LiftAttrScope
CoProcSync = coproc.CoProcSync

def lift_alloc_to_scope_begin(func: tir.PrimFunc, mod: ir.IRModule, ctx: ir.transform.PassContext) -> tir.PrimFunc:
    lift_stmt = [[]]

    def _merge_block(slist, body):
        for op in slist:
            if op.body == body:
                body = op
            elif isinstance(op, tvm.tir.Allocate):
                body = tvm.tir.Allocate(op.buffer_var, op.dtype, op.extents, op.condition, body)
            elif isinstance(op, tvm.tir.AttrStmt):
                body = tvm.tir.AttrStmt(op.node, op.attr_key, op.value, body)
            elif isinstance(op, tvm.tir.For):
                body = tvm.tir.For(
                    op.loop_var,
                    op.min,
                    op.extent,
                    op.kind,
                    body,
                    op.thread_binding,
                    op.annotations,
                )
            else:
                raise RuntimeError("unexpected op")
        del slist[:]
        return body

    def do_lift_alloc_to_scope_begin_pre_order(op: tir.Stmt) -> tir.Stmt | None:
        if isinstance(op, tvm.tir.For):
            lift_stmt.append([])
        elif isinstance(op, tvm.tir.AttrStmt):
            if op.attr_key == "virtual_thread":
                lift_stmt.append([])

    def do_lift_alloc_to_scope_begin_post_order(op: tir.Stmt) -> tir.Stmt | None:
        if isinstance(op, tvm.tir.Allocate):
            lift_stmt[-1].append(op)
            return op.body
        if isinstance(op, tvm.tir.AttrStmt):
            if op.attr_key == "storage_scope":
                lift_stmt[-1].append(op)
                return op.body
            if op.attr_key == "virtual_thread":
                return _merge_block(lift_stmt.pop() + [op], op.body)
            return op
        if isinstance(op, tvm.tir.For):
            return _merge_block(lift_stmt.pop() + [op], op.body)
        raise RuntimeError("not reached")

    return func.with_body(
        tvm.tir.stmt_functor.ir_transform(func.body, do_lift_alloc_to_scope_begin_pre_order, do_lift_alloc_to_scope_begin_post_order, ["tir.Allocate", "tir.AttrStmt", "tir.For"])
    )

# TODO: implement this using tir.PyStmtExprMutator
def LiftAllocToScopeBegin() -> tir.transform.PrimFuncPass:
    return tir.transform.prim_func_pass(
        lift_alloc_to_scope_begin, opt_level=0, name="tir.vta.LiftAllocToScopeBegin"
    )

def _fold_outermost_loop(body):
    stmt = body
    if not isinstance(stmt, tvm.tir.For):
        return None, body, None

    loop_var = stmt.loop_var
    gemm_offsets = [None, None, None]
    fail = [False]
    builtin_uop_push = tvm.ir.Op.get("tir.vta.uop_push")

    def _post_order(op):
        assert isinstance(op, tvm.tir.Call)
        # uop_push(mode, reset_out, dst_index, src_index, wgt_index, opcode, use_imm, imm_val)
        base_args = 2
        if op.op.same_as(builtin_uop_push):
            args = []
            args += op.args[:base_args] # Saves mode and reset_out
            for i in range(3): # Checks dst, src and wgt for index calculation
                m = tvm.arith.detect_linear_equation(op.args[i + base_args], [loop_var])
                if not m:
                    fail[0] = True
                    return op
                if gemm_offsets[i] is not None:
                    if not tvm.ir.structural_equal(m[0], gemm_offsets[i]):
                        fail[0] = True
                        return op
                    args.append(m[1])
                else:
                    gemm_offsets[i] = m[0]
                    args.append(m[1])
            args += op.args[base_args + 3 :] # Saves the alu parameters
            return tvm.tir.call_intrin("int32", builtin_uop_push, *args)
        if op.op.name not in ("tir.vta.command_handle", "tir.tvm_thread_context"):
            raise RuntimeError("unexpected op %s" % op)
        return op

    ret = tvm.tir.stmt_functor.ir_transform(stmt.body, _post_order, None, ["tir.Call"])

    if not fail[0] and all(x is not None for x in gemm_offsets):

        def _visit(op):
            if op.same_as(loop_var):
                fail[0] = True

        tvm.tir.stmt_functor.post_order_visit(ret, _visit)
        if not fail[0]:
            begin = tvm.tir.call_extern("int32", "VTAUopLoopBegin", stmt.extent, *gemm_offsets)
            end = tvm.tir.call_extern("int32", "VTAUopLoopEnd")
            return [begin, ret, end]
    raise ValueError("Failed to fold the GEMM instructions..")

def do_fold_uop_loop(stmt: tir.Stmt) -> tir.Stmt | None:
    """
    with T.attr(T.iter_var(vta, None, "ThreadIndex", "vta"), "coproc_uop_scope", "VTAPushGEMMOp"):
        for I, J in T.grid(N, M):
            T.call_extern("int32", "SomethingCompute", C_local_acc_buffer, C_local_acc_buffer, C_local_acc_buffer)

    becomes

    T.call_extern("int32", "VTAUopLoopBegin", extent=o, dst_factor=1, src_factor=1, wgt_factor=0)
    T.call_extern("int32", "VTAUopLoopBegin", extent=m, dst_factor=1, src_factor=1, wgt_factor=0)
    T.tir.vta.uop_push(mode=1, rst_out=0, dst_idx=0, src_idx=m, wgt_idx=0, opcode=2, use_imm=0, imm=0)
    T.call_extern("int32", "VTAUopLoopEnd")
    T.call_extern("int32", "VTAUopLoopEnd")
    """
    env = get_env()
    if (
        stmt.attr_key == "coproc_uop_scope"
        and isinstance(stmt.value, tvm.tir.StringImm)
        and stmt.value.value == env.dev.vta_push_uop.value
    ):
        body = stmt.body
        begins = []
        ends = []
        try:
            for _ in range(2):
                begin, body, end = _fold_outermost_loop(body)
                if begin is not None:
                    begins.append(begin)
                if end is not None:
                    ends.append(end)
        except ValueError:
            pass
        if body == stmt.body:
            return stmt
        ends = list(reversed(ends))
        body = tvm.tir.stmt_seq(*(begins + [body] + ends))
        return tvm.tir.AttrStmt(stmt.node, stmt.attr_key, stmt.value, body)

    return stmt

def fold_uop_loop(func: tir.PrimFunc, mod: ir.IRModule, ctx: ir.transform.PassContext) -> tir.PrimFunc:
    return func.with_body(
        tvm.tir.stmt_functor.ir_transform(func.body, None, do_fold_uop_loop, ["tir.AttrStmt"])
    )

def FoldUopLoop() -> tir.transform.PrimFuncPass:
    return tir.transform.prim_func_pass(
        fold_uop_loop, opt_level=0, name="tir.vta.FoldUopLoop"
    )

"""
BufferStore(tir::Buffer buffer, PrimExpr value, ffi::Array<PrimExpr> indices, ffi::Optional<PrimExpr> predicate) // Leaf
Evaluate(PrimExpr value) // Leaf
LetStmt(tir::Var var, PrimExpr value, tir::Stmt body)
AttrStmt(ffi::Any node, ffi::String attr_key, PrimExpr value, tir::Stmt body)
AssertStmt(PrimExpr condition, PrimExpr message, tir::Stmt body)
BufferRealize(tir::Buffer buffer, ffi::Array<Range> bounds, PrimExpr condition, tir::Stmt body)
Allocate(tir::Var buffer_var, DataType dtype, ffi::Array<PrimExpr> extents, PrimExpr condition, tir::Stmt body, ffi::Map<ffi::String, ffi::Any> annotations)
AllocateConst(tir::Var buffer_var, DataType dtype, ffi::Array<PrimExpr> extents, ObjectRef data_or_idx, tir::Stmt body, ffi::Map<ffi::String, ffi::Any> annotations)
DeclBuffer(tir::Buffer, tir::Stmt body)
SeqStmt(ffi::Array<tir::Stmt> seq)
IfThenElse(PrimExpr condition, tir::Stmt then_case, ffi::Optional<tir::Stmt> else_case)
For(tir::Var loop_var, PrimExpr min, PrimExpr extent, ForKind kind, tir::Stmt body, ffi::Map<ffi::String, ffi::Any>annotations)
While(PrimExpr condition, tir::Stmt body)
Block(
  ffi::Array<IterVar> iter_vars,
  ffi::Array<BufferRegion> reads,
  ffi::Array<BufferRegion> writes,
  ffi::String name_hint,
  tir::Stmt body,
  ffi::Optional<tir::Stmt> init,
  ffi::Array<tir::Buffer> alloc_buffers,
  ffi::Array<MatchBufferRegion> match_buffers,
  ffi::Map<ffi::String, ffi::Any> annotations
)
BlockRealize(ffi::Array<PrimExpr> iter_values, PrimExpr predicate, Block block)

"""
def visit(stmt, pattern: str):
    if isinstance(stmt, tir.Stmt):
        print(pattern + str(type(stmt)), end=' ')
        bodies = []

        if isinstance(stmt, tir.BufferStore):
            pass
        elif isinstance(stmt, tir.Evaluate):
            # print(stmt.value, end='')
            pass
        elif isinstance(stmt, tir.LetStmt):
            bodies.append(stmt.body)
        elif isinstance(stmt, tir.AttrStmt):
            bodies.append(stmt.body)
            print(hash(stmt.node), stmt.node, stmt.attr_key, stmt.value, end='')
        elif isinstance(stmt, tir.AssertStmt):
            bodies.append(stmt.body)
        elif isinstance(stmt, tir.BufferRealize):
            bodies.append(stmt.body)
        elif isinstance(stmt, tir.Allocate):
            bodies.append(stmt.body)
        elif isinstance(stmt, tir.AllocateConst):
            bodies.append(stmt.body)
        elif isinstance(stmt, tir.DeclBuffer):
            bodies.append(stmt.body)
        elif isinstance(stmt, tir.SeqStmt):
            bodies.extend(stmt.seq)
        elif isinstance(stmt, tir.IfThenElse):
            bodies.append(stmt.then_case)
            if stmt.else_case:
                bodies.append(else_case)
        elif isinstance(stmt, tir.For):
            bodies.append(stmt.body)
        elif isinstance(stmt, tir.While):
            bodies.append(stmt.body)
        elif isinstance(stmt, tir.Block):
            bodies.append(stmt.body)
            print(stmt.alloc_buffers, stmt.match_buffers, end='')
        elif isinstance(stmt, tir.BlockRealize):
            bodies.append(stmt.block)
        else:
            assert False

        if isinstance(stmt, tir.SeqStmt):
            pattern += "| "
        else:
            pattern += "  "

        print()
        for body in bodies:
            visit(body, pattern)

def print_debug(func: tir.PrimFunc, mod: ir.IRModule, ctx: ir.transform.PassContext) -> tir.PrimFunc:
    visit(func.body, "")
    return func

def PrintDebug() -> tir.transform.PrimFuncPass:
    return tir.transform.prim_func_pass(
        print_debug, opt_level=0, name="tir.vta.PrintDebug"
    )

# For some reason the one in DevContext.vta_axis is created multiple times,
# hence it hashes to different values and tir.transform.CoProcSync does not like
# it.
vta_axis = tvm.te.thread_axis("vta")

def do_replace_vta_var(stmt: tir.Stmt) -> tir.Stmt | None:
    res = stmt
    node = stmt.node
    if isinstance(node, tir.IterVar) and node.var.name == "vta":
        attr_stmt = tir.AttrStmt(vta_axis, stmt.attr_key, stmt.value, stmt.body)
        res = attr_stmt
    return res

def replace_vta_var(func: tir.PrimFunc, mod: ir.IRModule, ctx: ir.transform.PassContext) -> tir.PrimFunc:
    return func.with_body(
        tvm.tir.stmt_functor.ir_transform(func.body, None, do_replace_vta_var, ["tir.AttrStmt"])
    )

def ReplaceVTAVar() -> tir.transform.PrimFuncPass:
    return tir.transform.prim_func_pass(
        replace_vta_var, opt_level=0, name="tir.vta.ReplaceVtaVar"
    )

# TODO: check what this does...
def CPUAccessRewrite():
    """Detect CPU access to VTA buffer and get address correctly.

    VTA's buffer is an opaque handle that do not
    correspond to address in CPU.
    This pass detect CPU access and rewrite to use pointer
    returned VTABufferCPUPtr for CPU access.

    Returns
    -------
    fpass : tvm.transform.Pass
        The pass
    """

    def _ftransform(f, mod, ctx):
        env = get_env()

        var_remap = {}
        buf_remap = {}

        def find_var_remap(old_var):
            if old_var in var_remap:
                return var_remap[old_var]

            new_var = tvm.tir.Var(old_var.name + "_ptr", dtype=old_var.type_annotation)
            var_remap[old_var] = new_var
            return new_var

        def find_buf_remap(old_buf):
            if old_buf in buf_remap:
                return buf_remap[old_buf]

            new_var = find_var_remap(old_buf.data)
            new_buf = tvm.tir.decl_buffer(
                shape=old_buf.shape,
                dtype=old_buf.dtype,
                data=new_var,
                strides=old_buf.strides,
                elem_offset=old_buf.elem_offset,
                scope=old_buf.scope,
                data_alignment=old_buf.data_alignment,
                offset_factor=old_buf.offset_factor,
                buffer_type="auto_broadcast" if (old_buf.buffer_type == 2) else "",
                axis_separators=old_buf.axis_separators,
            )
            buf_remap[old_buf] = new_buf
            return new_buf

        def _post_order(op):
            if isinstance(op, tvm.tir.Allocate):
                buffer_var = op.buffer_var
                if buffer_var not in var_remap:
                    return None
                new_var = var_remap[buffer_var]
                let_stmt = tvm.tir.LetStmt(
                    new_var,
                    tvm.tir.call_extern(
                        "handle", "VTABufferCPUPtr", env.dev.command_handle, buffer_var
                    ),
                    op.body,
                )
                alloc = tvm.tir.Allocate(buffer_var, op.dtype, op.extents, op.condition, let_stmt)
                del var_remap[buffer_var]
                bufs_to_delete = [
                    old_buf for old_buf in buf_remap if old_buf.data.same_as(buffer_var)
                ]
                for buf in bufs_to_delete:
                    del buf_remap[buf]
                return alloc

            if isinstance(op, tvm.tir.BufferLoad):
                return tvm.tir.BufferLoad(find_buf_remap(op.buffer), op.indices)

            if isinstance(op, tvm.tir.BufferStore):
                return tvm.tir.BufferStore(find_buf_remap(op.buffer), op.value, op.indices)

            raise RuntimeError("not reached")

        stmt_in = f.body
        stmt = tvm.tir.stmt_functor.ir_transform(
            stmt_in, None, _post_order, ["tir.Allocate", "tir.BufferLoad", "tir.BufferStore"]
        )

        for old_var, new_var in var_remap.items():
            stmt = tvm.tir.LetStmt(
                new_var,
                tvm.tir.call_extern("handle", "VTABufferCPUPtr", env.dev.command_handle, old_var),
                stmt,
            )
        return f.with_body(stmt)

    return tvm.tir.transform.prim_func_pass(
        _ftransform, opt_level=0, name="tir.vta.CPUAccessRewrite"
    )

def LoopFission() -> tir.transform.PrimFuncPass:
    """
    Distribute the loops over the sequence items
    Loops(Seq(A_1, ..., A_n))
    Seq(Loops(A_1), ..., Loops(A_n))
    """

    def _ftransform(func: tir.PrimFunc, mod: ir.IRModule, ctx: ir.transform.PassContext) -> tir.PrimFunc:

        def _post_order(stmt: tir.Stmt) -> tir.Stmt | None:
            if _match_pragma(stmt, "dma_copy") or _match_pragma(stmt, "alu"):

                old_loops = [stmt]
                curr_stmt = stmt.body
                while isinstance(curr_stmt, tir.For):
                    old_loops.append(curr_stmt)
                    curr_stmt = curr_stmt.body

                if isinstance(curr_stmt, tir.SeqStmt):
                    new_loops = []
                    for stmt in curr_stmt.seq:
                        new_stmt = stmt
                        for old_loop in reversed(old_loops):
                            new_stmt = tir.For(
                                old_loop.loop_var,
                                old_loop.min,
                                old_loop.extent,
                                old_loop.kind,
                                new_stmt,
                                old_loop.thread_binding,
                                old_loop.annotations,
                            )
                        new_loops.append(new_stmt)
                    return tir.SeqStmt(new_loops)
            return None

        return func.with_body(
            tvm.tir.stmt_functor.ir_transform(func.body, None, _post_order, ["tir.For"])
        )

    return tvm.tir.transform.prim_func_pass(
        _ftransform, opt_level=0, name="tir.vta.CPUAccessRewrite"
    )

@tir.transform.prim_func_pass(opt_level=0)
def FixSelectCondition(func, mod, ctx):
    """
    Simplify Select conditions
    Select(Const(0, Type) < Cast(Type, BoolExpr), ...) -> Select(BoolExpr, ...)
    (Usually generated by schedulings with compute_inline)
    """

    def post_order(op):
        if not isinstance(op, tir.Select):
            return None

        cond = op.condition
        if isinstance(cond, tir.LT):
            if isinstance(cond.a, tir.IntImm) and cond.a.value == 0:
                if isinstance(cond.b, tir.Cast):
                    inner_bool_expr = cond.b.value
                    return tir.Select(inner_bool_expr, op.true_value, op.false_value)

        return None

    pre_order = None
    new_body = tir.stmt_functor.ir_transform(func.body, pre_order, post_order,
        ('tir.Select',)
    )

    return func.with_body(new_body)


@tvm.tir.transform.prim_func_pass(opt_level=0)
def SimplifyBidiShift(func: tir.PrimFunc, mod, ctx) -> tir.PrimFunc:
    """Rewrites the bidirectional shift of the accumulator (vtar.topi.bidi_shift)
    Select(0 <= s, shift_right(x, s), shift_left(x, s * -1)) to
    shift_right(x, s), which is what the VTA SHR does (negative amounts shift
    left), see get_alu_op. It must run before StorageRewrite: the condition
    reads s before x, so when the two buffers have the same size (a one pixel
    output tile) StorageRewrite computes the result in place in the buffer of
    s and the ALU would do s >> x instead of x >> s."""
    env = get_env()

    def postorder(stmt):
        if not isinstance(stmt, tir.BufferStore) or stmt.buffer.scope() != env.acc_scope:
            return None
        value = stmt.value
        if not (isinstance(value, tir.Select) and isinstance(value.condition, tir.LE)
                and isinstance(value.true_value, tir.Call) and value.true_value.op.name == "tir.shift_right"
                and isinstance(value.false_value, tir.Call) and value.false_value.op.name == "tir.shift_left"):
            return None
        x, s = value.true_value.args
        cond = value.condition
        if not (isinstance(cond.a, tir.IntImm) and cond.a.value == 0
                and ir.structural_equal(cond.b, s) and ir.structural_equal(value.false_value.args[0], x)):
            return None
        return tir.BufferStore(stmt.buffer, value.true_value, stmt.indices, stmt.predicate)
    return func.with_body(tir.stmt_functor.ir_transform(func.body, None, postorder, ["tir.BufferStore"]))


@tvm.tir.transform.prim_func_pass(opt_level=0)
def BindVirtualThreads(func: tir.PrimFunc, mod, ctx) -> tir.PrimFunc:
    """Turns the loops annotated with "vtar.vthread" by the VTA schedule (see
    vtar.dlight.Conv2DPrime) into virtual threads with the "cthread" tag, like
    the old VTA stack did. Unlike "vthread", with "cthread" InjectVirtualThread
    does not share the code among threads but replicates whole coproc_scope and
    coproc_uop_scope blocks per thread, which is what lets CoProcSync pipeline
    the load, compute and store modules. It must run after FlattenBuffer (the
    loop is still a serial loop for the block lowering, so that the TensorIR
    regions are computed per thread) and before InjectVirtualThread."""
    def postorder(stmt):
        if isinstance(stmt, tir.For) and "vtar.vthread" in stmt.annotations:
            iter_var = tir.IterVar(
                tvm.ir.Range.from_min_extent(stmt.min, stmt.extent),
                stmt.loop_var, tir.IterVar.ThreadIndex, "cthread")
            return tir.AttrStmt(iter_var, "virtual_thread", stmt.extent, stmt.body)
        return None
    return func.with_body(tir.stmt_functor.ir_transform(func.body, None, postorder, ["tir.For"]))


@tvm.tir.transform.prim_func_pass(opt_level=0)
def UnrollVirtualThreadLoops(func: tir.PrimFunc, mod, ctx) -> tir.PrimFunc:
    """InjectVirtualThread replicates the coproc blocks of a "cthread" with a
    loop over the threads when the blocks contain loops. This pass unrolls
    those loops in a sequence of per thread blocks, so that CoProcSync puts
    dependency tokens between the blocks of different threads, e.g.
    [load t0][load t1][gemm t0][gemm t1], allowing the load of t1 to run in
    parallel with the gemm of t0 (latency hiding)."""
    scope_keys = ("coproc_scope", "coproc_uop_scope")
    def is_vthread_loop(stmt) -> bool:
        if not (isinstance(stmt, tir.For) and isinstance(stmt.extent, tir.IntImm)):
            return False
        body = stmt.body
        return isinstance(body, tir.AttrStmt) and body.attr_key in scope_keys
    def postorder(stmt):
        if is_vthread_loop(stmt):
            n = int(stmt.extent)
            begin = stmt.min
            bodies = [
                tir.stmt_functor.substitute(stmt.body, {stmt.loop_var: begin + i})
                for i in range(n)
            ]
            return tir.SeqStmt(bodies) if n > 1 else bodies[0]
        return None
    return func.with_body(tir.stmt_functor.ir_transform(func.body, None, postorder, ["tir.For"]))
