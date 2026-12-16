"""Jacob et al. requantization (gemmlowp's SaturatingRoundingDoublingHighMul
followed by RoundingDivideByPOT, then zero point and saturation to int8) as a
VTA ALU kernel written with Tensor Expression, run on the fast simulator.

Derivation
==========

1. The real multiplier
----------------------
A quantized layer accumulates x = sum (q_in - z_in) * q_w in int32 and must
output y = z_out + round(S x), with S = s_in s_w / s_out a real number in
(0, 1). Write S = M0 2^-n with M0 in [1/2, 1) and n >= 0, and represent M0 as
the Q31 integer M = round(M0 2^31) in [2^30, 2^31) (if it rounds to 2^31,
take M = 2^30 and n - 1). Then S x ~= x M 2^-31 2^-n.

2. With a 64-bit integer (gemmlowp)
-----------------------------------
SaturatingRoundingDoublingHighMul(x, M) is the high 32 bits of the 64-bit
product 2 x M, rounded to nearest:

    ab = (int64) x * M;
    nudge = ab >= 0 ? 1 << 30 : 1 - (1 << 30);
    c = (int32) ((ab + nudge) / (1LL << 31));    // C division: toward zero

(it saturates only when x = M = INT32_MIN, impossible with M > 0). Both cases
of the nudge give the same floor. For ab + nudge >= 0, truncation is the floor.
Otherwise trunc(v / 2^31) = floor((v + 2^31 - 1) / 2^31), and with
v = ab + 1 - 2^30 this is floor((ab + 2^30) / 2^31). So, for every sign:

    c = floor((x M + 2^30) / 2^31)                                         (*)

RoundingDivideByPOT(c, n) divides by 2^n rounding half away from zero:

    y = floor((c + 2^(n-1) - (c < 0)) / 2^n)

3. With 32-bit integers only
----------------------------
Split both operands in signed 16-bit halves:

    x = xh 2^16 + xl,  xh = (x + 2^15) >> 16,  xl = x - (xh << 16)  in [-2^15, 2^15)
    M = Mh 2^16 + Ml   (same)

    x M = A 2^32 + (b1 + b2) 2^16 + C
    A = xh Mh,  b1 = xh Ml,  b2 = xl Mh,  C = xl Ml

Each product fits in 31 bits, but not their sum. (*) is evaluated without ever
forming the sum, with the exact identity

    floor((a + 2^k b) / 2^k) = floor(a / 2^k) + b    (a, b integers)

used to move the multiples of the divisor out of the floor, one step at a
time. 2^30 = 2^14 2^16 and A 2^32 = 2A 2^31 are multiples, so

    c = 2A + floor((b1 + b2 + floor(C / 2^16) + 2^14) / 2^15)
      = 2A + (b1 >> 15) + (((b1 & 0x7FFF) + b2 + (C >> 16) + 2^14) >> 15)

The last sum is below 2^30 + 2^16 in absolute value. The final additions can
overflow (2A = 2^31 for x = M = 2^31 - 1), but c itself fits in 32 bits. So
they are done modulo 2^32 (in C: as uint32_t), and the result is exact: only
the right shifts need the true value of their operand, and they get it. This
is fixmul32s (a Q16.16 multiplication) turned into the high word of the
product, with the carry from the low words added exactly.

4. On the VTA ALU
-----------------
The VTA ALU computes dst = dst op src (or op imm) on int32 vectors with ADD,
MIN, MAX, SHR by -16..15 (negative: left shift) and, only in the HLS design
with MUL enabled, MUL by an int8. MUL is under #if 0 in
hardware/xilinx/src/vta.cc and missing in the Chisel design. fsim multiplies
by all 32 bits, while the HLS uses only the low 8, so the immediates are kept
in int8 here. Immediates must fit the instruction's 16 signed bits. There is no
AND, no subtraction of tensors and no comparison. So step 3 changes as follows:

  - A 16x16 product is not available. M is a compile-time constant, so it is
    split further into signed base-256 digits, the immediates of the MULs:
        M = m0 + m1 2^8 + m2 2^16 + m3 2^24,   m_j in [-128, 127]
    and xl m_j, xh m_j fit in 23 bits.
  - The halves of x are obtained with shifts only. Sign extension of the low
    half: xl = (x << 16) >> 16 (two right shifts, at most 15 each). The high
    half: xh = floor((x + 2^15) / 2^16) = ((x >> 15) + 1) >> 1, without an
    immediate 2^15, which does not fit. xl is in [-2^15, 2^15) and xh in
    [-2^15, 2^15], and x = xh 2^16 + xl because xl = x mod 2^16 in that range.
  - The products are grouped by weight 2^(8k) in S_k:
        S0 = xl m0, S1 = xl m1, S2 = xl m2 + xh m0, S3 = xl m3 + xh m1 + 64,
        S4 = xh m2, S5 = xh m3
    The +64 is the nudge 2^30 = 64 2^24. The identity of step 3 gives the
    exact carry chain up to the weight 2^31:
        c = (((((S0 >> 8) + S1) >> 8) + S2) >> 8) + S3) >> 7
    and all of these values stay below 2^25 in absolute value. The high weights
    are then added with left shifts, modulo 2^32 as in step 3:
        c = c + (S4 << 1) + (S5 << 9)
  - RoundingDivideByPOT without a comparison: s = min(max(c, -1), 0) is -1
    exactly when c < 0. 2^(n-1) need not fit the immediate, so
        floor((c + s + 2^(n-1)) / 2^n) = (((c + s) >> (n-1)) + 1) >> 1
    by the same identity.
  - Every value is computed in place, so a value used twice (xl, xh, c) is
    first copied, by adding it to a separately loaded tensor of zeros Z.

Every te.compute below but the casts to int8 (the stores) is a chain of ALU
operations: SplitALUExpressions (below, run before the VTA pipeline) emits
one instruction per operation, and splits the shifts bigger than 15.

Usage (from the repository root, after setup_env.bat):
    python python/fixed_point_requant_vta.py [--debug]

With --debug the kernel also outputs the 4 bytes of c, which are checked too:
a wrong c is rarely visible in the final output.
"""

import ctypes
import sys
from typing import List

import numpy
import tvm
from tvm import te, tir

import vtar

vta_fsim = ctypes.CDLL("vta_fsim")
env = vtar.get_env()
target = tvm.target.Target(env.target, host=env.target_host)
dev = tvm.device(str(env.target))
rng = numpy.random.default_rng(42)
DEBUG = "--debug" in sys.argv

# The splitting of the TE expressions in ALU instructions ######################

_ALU_BINARY = (tir.Add, tir.Sub, tir.Mul, tir.Min, tir.Max)
_ALU_COMMUTATIVE = (tir.Add, tir.Mul, tir.Min, tir.Max)
_ALU_SHIFTS = ("tir.shift_left", "tir.shift_right")
# The shift amount of the VTA ALU is 5 bits, signed (see
# vtar.relax.transform.MAX_ALU_SHIFT): 15 to the right, 16 to the left.
_MAX_SHIFT_RIGHT, _MAX_SHIFT_LEFT = 15, 16

def _is_alu_leaf(e: tir.PrimExpr) -> bool:
    return isinstance(e, (tir.BufferLoad, tir.IntImm))

def _alu_rebuild(e: tir.PrimExpr, a: tir.PrimExpr, b: tir.PrimExpr) -> tir.PrimExpr:
    """The ALU operation e (see _alu_steps) with operands a and b."""
    if isinstance(e, tir.Call):
        return tir.Call(e.dtype, e.op, [a, b])
    return type(e)(a, b)

def _alu_sum_chain(e: tir.PrimExpr) -> tir.PrimExpr | None:
    """The sum e (of Add and Sub) reassociated as a chain, ((t + l1) + l2) + k,
    with t the only term that is not a leaf, l_i the leaves and k the sum of
    the constants. The simplifier (also in te.create_prim_func) reorders sums,
    e.g. it writes (a * -3 + b) + 5 as b + 5 - a * 3. The ALU cannot subtract
    a tensor, so the subtracted terms must be constants or products by a
    constant (negated: equal modulo 2^32). None if e cannot be a chain."""
    terms = []
    def flatten(x, sign):
        if isinstance(x, tir.Add):
            flatten(x.a, sign); flatten(x.b, sign)
        elif isinstance(x, tir.Sub):
            flatten(x.a, sign); flatten(x.b, -sign)
        else:
            terms.append((sign, x))
    flatten(e, 1)
    const, leaves, others = 0, [], []
    for sign, t in terms:
        if isinstance(t, tir.IntImm):
            const += sign * t.value
        elif sign > 0:
            (leaves if _is_alu_leaf(t) else others).append(t)
        elif isinstance(t, tir.Mul) and isinstance(t.b, tir.IntImm):
            others.append(tir.Mul(t.a, tir.const(-t.b.value, t.b.dtype)))
        else:
            return None
    chain = others + leaves
    if len(others) > 1 or not chain:
        return None
    res = chain[0]
    for t in chain[1:]:
        res = tir.Add(res, t)
    const = (const + 2**31) % 2**32 - 2**31
    return tir.Add(res, tir.const(const, e.dtype)) if const else res

def _alu_steps(e: tir.PrimExpr, dst: tir.BufferLoad) -> List[tir.PrimExpr] | None:
    """The expression e as a list of ALU operations: the first one on two
    leaves (loads or immediates), the following ones dst op leaf, dst being
    the result so far. None if e is not such a chain, e.g. ((a + b) >> 8) + c
    is [a + b, dst >> 8, dst + c], but (a + b) * (c + d) needs a temporary."""
    if isinstance(e, (tir.Add, tir.Sub)):
        e = _alu_sum_chain(e)
        if e is None:
            return None
    if isinstance(e, _ALU_BINARY):
        a, b = e.a, e.b
    elif isinstance(e, tir.Call) and e.op.name in _ALU_SHIFTS:
        a, b = e.args
    else:
        return None
    if _is_alu_leaf(a) and _is_alu_leaf(b):
        return [e]
    if _is_alu_leaf(b):
        inner, other = a, b
    elif _is_alu_leaf(a) and isinstance(e, _ALU_COMMUTATIVE):
        inner, other = b, a
    else:
        return None
    steps = _alu_steps(inner, dst)
    return None if steps is None else steps + [_alu_rebuild(e, dst, other)]

def _split_alu_shift(e: tir.PrimExpr, dst: tir.BufferLoad) -> List[tir.PrimExpr]:
    """A shift by an immediate bigger than the hardware allows, as several
    shifts: exact, since (x >> a) >> b == x >> (a + b) for the arithmetic
    shift (floor division) and the left shifts compose modulo 2^32."""
    if not (isinstance(e, tir.Call) and e.op.name in _ALU_SHIFTS and isinstance(e.args[1], tir.IntImm)):
        return [e]
    x, k = e.args[0], e.args[1].value
    limit = _MAX_SHIFT_RIGHT if e.op.name == "tir.shift_right" else _MAX_SHIFT_LEFT
    if k <= limit:
        return [e]
    steps = [_alu_rebuild(e, x, tir.const(limit, e.args[1].dtype))]
    return steps + _split_alu_shift(_alu_rebuild(e, dst, tir.const(k - limit, e.args[1].dtype)), dst)

def _alu_nest_store(s: tir.Stmt) -> tir.BufferStore | None:
    """The store at the bottom of a loop nest with opaque blocks."""
    while True:
        if isinstance(s, tir.For):
            s = s.body
        elif isinstance(s, tir.BlockRealize) and not s.iter_values:
            s = s.block
        elif isinstance(s, tir.Block) and not s.alloc_buffers and not s.match_buffers and s.init is None:
            s = s.body
        else:
            return s if isinstance(s, tir.BufferStore) else None

def _alu_nest_with_value(nest: tir.For, value: tir.PrimExpr) -> tir.Stmt:
    """A copy of the loop nest (see _alu_nest_store), with fresh loop
    variables, that stores value instead."""
    vmap = {}
    def copy(s):
        if isinstance(s, tir.For):
            v = tir.Var(s.loop_var.name, s.loop_var.dtype)
            vmap[s.loop_var] = v
            return tir.For(v, s.min, s.extent, s.kind, copy(s.body), s.thread_binding, s.annotations)
        if isinstance(s, tir.BlockRealize):
            return tir.BlockRealize(s.iter_values, s.predicate, copy(s.block))
        if isinstance(s, tir.Block):
            return tir.Block(s.iter_vars, s.reads, s.writes, s.name_hint, copy(s.body),
                annotations=s.annotations)
        return tir.BufferStore(s.buffer, value, s.indices, s.predicate)
    return tir.stmt_functor.substitute(copy(nest), vmap)

@tir.transform.prim_func_pass(opt_level=0)
def SplitALUExpressions(func: tir.PrimFunc, mod, ctx) -> tir.PrimFunc:
    """Splits the store of an "alu" loop nest whose value is a chain of
    operations, like (((a >> 8) + b) >> 7) + 64, into one loop nest per
    operation, each computing in place on the destination
    (dst = a >> 8; dst = dst + b; ...), as InjectALUIntrin needs. Shifts by
    more than the hardware allows are split too (x >> 24 is
    (x >> 15) >> 9). It must run after ConvertBlocksToOpaque and before the
    first Simplify, which would rewrite the chains (e.g. (a + b) * -102 into
    0 - a * 102 - b * 102), and before StorageRewrite, which places the first
    operation in place when one of its operands dies."""
    def postorder(stmt):
        if env.alu not in stmt.annotations:
            return None
        store = _alu_nest_store(stmt)
        if store is None:
            return None
        dst = tir.BufferLoad(store.buffer, store.indices)
        # What Simplify already turns into one operation (e.g. (x + 1) + 2) is
        # left to it.
        simple = _alu_steps(tvm.arith.Analyzer().simplify(store.value), dst)
        if simple is not None and len(simple) == 1 and len(_split_alu_shift(simple[0], dst)) == 1:
            return None
        steps = _alu_steps(store.value, dst) or [store.value]
        steps = [s for step in steps for s in _split_alu_shift(step, dst)]
        if len(steps) == 1:
            return None
        return tir.SeqStmt([_alu_nest_with_value(stmt, s) for s in steps])
    return func.with_body(tir.stmt_functor.ir_transform(func.body, None, postorder, ["tir.For"]))

# The VTA pipeline, after splitting the ALU expressions (before its first
# Simplify, which would rewrite them; the first passes of the VTA pipeline run
# again, harmlessly).
pipeline = tvm.transform.Sequential([
    tir.transform.LowerInitBlock(),
    tir.transform.PlanAndUpdateBufferAllocationLocation(),
    tir.transform.ConvertBlocksToOpaque(),
    SplitALUExpressions,
    vtar.tir.get_vtar_tir_transform(),
])

# The kernel ###################################################################

M = 1518500250 # Q31 multiplier, about 0.707.
N = 9          # Right shift.
ZERO_POINT = -3

# Signed base-256 digits of M (none can be 0 or 1: x * 0 and x * 1 would be
# simplified away and could not be lowered to an ALU instruction).
m0, m1, m2, m3 = -102, 122, -126, 91
assert M == m0 + (m1 << 8) + (m2 << 16) + (m3 << 24)

shape = (1, 64, env.BATCH, env.BLOCK_OUT)
X = te.placeholder(shape, name="X", dtype=env.acc_dtype)
Z = te.placeholder(shape, name="Z", dtype=env.acc_dtype)

# x = xh 2^16 + xl
xh = te.compute(shape, lambda *i: ((X(*i) >> 15) + 1) >> 1, "xh")
xl = te.compute(shape, lambda *i: (X(*i) << 16) >> 16, "xl")

# Copies of xl and xh (Z + v) for all but their last use. They are separate
# stages because te.create_prim_func would distribute (Z + xl) * m0.
xl_c0 = te.compute(shape, lambda *i: Z(*i) + xl(*i), "xl_c0")
xl_c1 = te.compute(shape, lambda *i: Z(*i) + xl(*i), "xl_c1")
xl_c2 = te.compute(shape, lambda *i: Z(*i) + xl(*i), "xl_c2")
xh_c0 = te.compute(shape, lambda *i: Z(*i) + xh(*i), "xh_c0")
xh_c1 = te.compute(shape, lambda *i: Z(*i) + xh(*i), "xh_c1")
xh_c2 = te.compute(shape, lambda *i: Z(*i) + xh(*i), "xh_c2")

# The products with weight 2^(8k) summed in S_k (S4 and S5 already shifted to
# the weight 2^31), with the nudge 2^30 = 64 2^24 in S3.
S0 = te.compute(shape, lambda *i: xl_c0(*i) * m0, "S0")
S1 = te.compute(shape, lambda *i: xl_c1(*i) * m1, "S1")
xh_m0 = te.compute(shape, lambda *i: xh_c0(*i) * m0, "xh_m0")
S2 = te.compute(shape, lambda *i: xl_c2(*i) * m2 + xh_m0(*i), "S2")
xh_m1 = te.compute(shape, lambda *i: xh_c1(*i) * m1, "xh_m1")
S3 = te.compute(shape, lambda *i: xl(*i) * m3 + xh_m1(*i) + 64, "S3")
S4 = te.compute(shape, lambda *i: (xh_c2(*i) * m2) << 1, "S4")
S5 = te.compute(shape, lambda *i: (xh(*i) * m3) << 9, "S5")

# The carries up to the weight 2^31, then the high weights.
c = te.compute(shape, lambda *i:
    (((((((S0(*i) >> 8) + S1(*i)) >> 8) + S2(*i)) >> 8) + S3(*i)) >> 7) + S4(*i) + S5(*i), "c")

# RoundingDivideByPOT, floor((c + s + 2^(N-1)) / 2^N) with s = -1 when c < 0,
# then the zero point and the saturation.
s = te.compute(shape, lambda *i: te.min(te.max(Z(*i) + c(*i), -1), 0), "s")
y = te.compute(shape, lambda *i:
    te.min(te.max(((((c(*i) + s(*i)) >> (N - 1)) + 1) >> 1) + ZERO_POINT, -128), 127), "y")
Y = te.compute(shape, lambda *i: y(*i).astype(env.out_dtype), "Y")
outputs = [Y]

if DEBUG:
    # Also stored are the 4 bytes of c (VTA stores the low 8 bits of the
    # accumulator): a wrong c is rarely visible in the final output.
    cb0 = te.compute(shape, lambda *i: Z(*i) + c(*i), "cb0")
    cb1 = te.compute(shape, lambda *i: (Z(*i) + c(*i)) >> 8, "cb1")
    cb2 = te.compute(shape, lambda *i: (Z(*i) + c(*i)) >> 16, "cb2")
    cb3 = te.compute(shape, lambda *i: (Z(*i) + c(*i)) >> 24, "cb3")
    C0 = te.compute(shape, lambda *i: cb0(*i).astype(env.out_dtype), "C0")
    C1 = te.compute(shape, lambda *i: cb1(*i).astype(env.out_dtype), "C1")
    C2 = te.compute(shape, lambda *i: cb2(*i).astype(env.out_dtype), "C2")
    C3 = te.compute(shape, lambda *i: cb3(*i).astype(env.out_dtype), "C3")
    outputs += [C0, C1, C2, C3]

requant = te.create_prim_func([X, Z, *outputs]).with_attr({"global_symbol": "requant"})
sch = tir.Schedule(tvm.IRModule({"requant": requant}))
sch.work_on("requant")

for block in sch.get_child_blocks(sch.get_block("root")):
    if sch.get(block).name_hint in [o.op.name for o in outputs]:
        sch.annotate(sch.get_loops(block)[0], env.dma_copy, True)
        continue
    for idx, region in enumerate(sch.get(block).reads):
        if region.buffer.name in ("X", "Z"):
            # A load for each use: shared, the stages could not be in place.
            cache = sch.cache_read(block, idx, env.acc_scope, consumer_blocks=[block])
            sch.annotate(sch.get_loops(cache)[0], env.dma_copy, True)
    sch.set_scope(block, 0, env.acc_scope)
    sch.annotate(sch.get_loops(block)[0], env.alu, True)

ex = tir.build(sch.mod, target, pipeline)

def reference(x: numpy.ndarray) -> tuple:
    """gemmlowp, with Python integers (M > 0, so no saturation): the output of
    SaturatingRoundingDoublingHighMul and the final one."""
    c, y = [], []
    for v in x.tolist():
        ab = v * M
        nudge = 1 << 30 if ab >= 0 else 1 - (1 << 30)
        h = abs(ab + nudge) // (1 << 31) * (1 if ab + nudge >= 0 else -1) # C division
        mask = (1 << N) - 1
        threshold = (mask >> 1) + (h < 0)
        c.append(h)
        y.append((h >> N) + ((h & mask) > threshold) + ZERO_POINT)
    return numpy.array(c), numpy.clip(y, -128, 127)

for x in (rng.integers(-2**(N + 8), 2**(N + 8), shape), # Mostly in range.
          rng.integers(-2**31, 2**31, shape)):          # Mostly saturated.
    x.flat[:5] = (-2**31, 2**31 - 1, 0, -1, 1)
    X_dev = tvm.runtime.tensor(x.astype("int32"), dev)
    Z_dev = tvm.runtime.tensor(numpy.zeros(shape, "int32"), dev)
    outs = [tvm.runtime.tensor(numpy.zeros(shape, "int8"), dev) for _ in outputs]
    ex(X_dev, Z_dev, *outs)
    Y_np, *C_np = [o.numpy().reshape(-1) for o in outs]
    c_ref, y_ref = reference(x.reshape(-1))
    numpy.testing.assert_equal(Y_np, y_ref)
    if DEBUG:
        c_np = sum((b.astype("int64") & 0xFF) << (8 * k) for k, b in enumerate(C_np))
        c_np = c_np.astype("uint32").view("int32")
        numpy.testing.assert_equal(c_np, c_ref)
print("Bit exact with gemmlowp on %d values%s" % (2 * x.size, " (also c)" if DEBUG else ""))
