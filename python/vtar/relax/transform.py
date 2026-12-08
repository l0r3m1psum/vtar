import tvm
from tvm import ir, relax, topi, tir

from .. import relax as vtar_relax, utils as vtar_utils

import numpy

from typing import List, Tuple, Dict, Set
from collections import defaultdict

def _get_shape(data: relax.Var) -> Tuple[int]:
	res = topi.utils.get_const_tuple(relax.get_shape_of(data))
	return res

# Operators that are applied element by element (with broadcasting) and hence
# can be computed directly on the packed NCHWnc layout.
_PACKED_ELEMWISE_OPS = {
	"relax.add", "relax.subtract", "relax.multiply", "relax.divide",
	"relax.right_shift", "relax.left_shift", "relax.bidi_shift",
	"relax.maximum", "relax.minimum", "relax.where",
	"relax.greater", "relax.greater_equal", "relax.less", "relax.less_equal",
	"relax.equal", "relax.not_equal",
	"relax.astype", "relax.round", "relax.floor", "relax.ceil", "relax.clip",
	"relax.negative", "relax.abs", "relax.nn.relu", "relax.sigmoid",
}

def _is_vta_conv2d(call: relax.Call) -> bool:
	"""The convolutions that VTA can run."""
	return (
		isinstance(call, relax.Call) and getattr(call.op, "name", "") == "relax.nn.conv2d"
		and call.attrs["out_dtype"] == "int32"
		and call.args[0].struct_info.dtype == "int8" and isinstance(call.args[1], relax.Constant)
		and int(call.attrs["groups"]) == 1 and str(call.attrs["data_layout"]) == "NCHW"
	)

def _pad_conv_channels(func: relax.Function, cfactor: int) -> relax.Function:
	"""Pads the output channels of the VTA convolutions to a multiple of
	cfactor (with zero weights), carries the padding through the element-wise
	operators that follow (padding their per-channel constants) and slices it
	away before any other operator. ConvertLayout can then pack them."""
	bb = relax.BlockBuilder()
	remap = {}
	orig_channels = {} # padded var -> channels before padding

	def sub(expr):
		if isinstance(expr, relax.Var):
			return remap.get(expr, expr)
		if isinstance(expr, relax.Tuple):
			return relax.Tuple([sub(f) for f in expr.fields])
		if isinstance(expr, relax.TupleGetItem):
			# e.g. the outputs of NonMaxSuppression (a tuple)
			return relax.TupleGetItem(sub(expr.tuple_value), expr.index)
		return expr

	def unpad(expr):
		if isinstance(expr, relax.Tuple):
			return relax.Tuple([unpad(f) for f in expr.fields])
		if isinstance(expr, relax.Var) and expr in orig_channels:
			return bb.emit(relax.op.strided_slice(expr, axes=[1], begin=[0], end=[orig_channels[expr]]))
		return expr

	def pad_const(c: relax.Constant, channels: int) -> relax.Constant:
		v = c.data.numpy()
		if v.ndim == 4 and v.shape[1] == channels:
			widths = [(0, 0)] * 4
			widths[1] = (0, (-channels) % cfactor)
			return relax.const(numpy.pad(v, widths))
		return c

	def rewrite(value: relax.Expr):
		if not isinstance(value, relax.Call):
			return sub(value), None
		args = [sub(a) for a in value.args]
		if _is_vta_conv2d(value):
			w = value.args[1].data.numpy()
			out_channels, in_channels = w.shape[:2]
			if out_channels % cfactor and in_channels % cfactor == 0 and args[0] not in orig_channels:
				w = numpy.pad(w, [(0, (-out_channels) % cfactor), (0, 0), (0, 0), (0, 0)])
				args[1] = relax.const(w)
				return relax.Call(value.op, args, value.attrs, value.sinfo_args), out_channels
		padded = {orig_channels[a] for a in args if isinstance(a, relax.Var) and a in orig_channels}
		if getattr(value.op, "name", "") in _PACKED_ELEMWISE_OPS and len(padded) == 1:
			channels = padded.pop()
			full = channels + (-channels) % cfactor
			new_args = [pad_const(a, channels) if isinstance(a, relax.Constant) else a for a in args]
			# Every operand must now broadcast with the padded channels.
			if all(
				(isinstance(a, relax.Var) and a in orig_channels)
				or len(_get_shape(a)) < 2 or _get_shape(a)[1] in (1, full)
				for a in new_args
			):
				return relax.Call(value.op, new_args, value.attrs, value.sinfo_args), channels
		return relax.Call(value.op, [unpad(a) for a in args], value.attrs, value.sinfo_args), None

	attrs = {k: v for k, v in func.attrs.items()} if func.attrs is not None else None
	with bb.function("main", func.params, attrs=attrs, pure=func.is_pure):
		for block in func.body.blocks:
			if not isinstance(block, relax.DataflowBlock):
				raise ValueError("Only dataflow blocks are supported")
			with bb.dataflow():
				for binding in block.bindings:
					if not isinstance(binding, relax.VarBinding):
						raise ValueError("Only var bindings are supported")
					value, channels = rewrite(binding.value)
					if channels is not None:
						tmp = bb.emit(value)
						orig_channels[tmp] = channels
						value = tmp
					if isinstance(binding.var, relax.DataflowVar):
						new_var = bb.emit(value, name_hint=binding.var.name_hint) if channels is None else value
					else:
						new_var = bb.emit_output(unpad(value), name_hint=binding.var.name_hint)
					remap[binding.var] = new_var
		bb.emit_func_output(sub(func.body.body))
	return bb.get()["main"]

def _pad_in_packed_layout(mod: tvm.IRModule) -> tvm.IRModule:
	"""relax.nn.pad has no FRelaxInferLayout, so ConvertLayout unpacks its input
	and packs its output: layout_transform(pad(layout_transform(x))) becomes a
	pad of the packed x (when the batch and channel dimensions are not padded)."""
	unpack = relax.dpl.is_op("relax.layout_transform")(relax.dpl.wildcard())
	pad = relax.dpl.is_op("relax.nn.pad")(unpack)
	pack = relax.dpl.is_op("relax.layout_transform")(pad)

	def rewriter(call, match):
		x = match[unpack].args[0]
		pad_call = match[pad]
		width = [int(w) for w in pad_call.attrs.pad_width]
		x_shape = _get_shape(x)
		if len(x_shape) != 6 or width[:4] != [0, 0, 0, 0]:
			return call
		expected = list(x_shape)
		expected[2] += width[4] + width[5]
		expected[3] += width[6] + width[7]
		if list(_get_shape(call)) != expected:
			return call
		return relax.op.nn.pad(x, width + [0, 0, 0, 0], pad_call.attrs.pad_mode, pad_call.attrs.pad_value)

	mod = mod.clone()
	for g_var, func in mod.functions_items():
		if isinstance(func, relax.Function):
			mod.update_func(g_var, relax.dpl.rewrite_call(pack, rewriter, func))
	return mod

_INDEX_BINOPS = {
	tir.Add: numpy.add,
	tir.Sub: numpy.subtract,
	tir.Mul: numpy.multiply,
	tir.FloorDiv: numpy.floor_divide,
	tir.FloorMod: numpy.mod,
}

def _eval_index(expr: tir.PrimExpr, env: Dict) -> numpy.ndarray:
	"""Evaluates an index expression of an IndexMap on numpy arrays of
	indices, raises ValueError on what it does not know."""
	if isinstance(expr, tir.Var):
		return env[expr]
	if isinstance(expr, tir.IntImm):
		return numpy.int64(expr.value)
	op = _INDEX_BINOPS.get(type(expr))
	if op is None:
		raise ValueError("unsupported index expression %s" % type(expr).__name__)
	return op(_eval_index(expr.a, env), _eval_index(expr.b, env))

def _layout_transform_numpy(data: numpy.ndarray, attrs) -> numpy.ndarray:
	"""relax.layout_transform of a constant, scattering every element to the
	position given by the index map (padding gets pad_value, or 0)."""
	if attrs.axis_separators or attrs.input_axis_separators:
		raise ValueError("axis separators are not supported")
	index_map = attrs.index_map
	dst_shape = [int(s) for s in index_map.map_shape(list(data.shape))]
	src = numpy.indices(data.shape, dtype=numpy.int64)
	env = dict(zip(index_map.initial_indices, src))
	dst = tuple(numpy.broadcast_to(_eval_index(e, env), data.shape) for e in index_map.final_indices)
	pad_value = attrs.pad_value.value.value if attrs.pad_value is not None else 0
	res = numpy.full(dst_shape, pad_value, dtype=data.dtype)
	res[dst] = data
	return res

@relax.expr_functor.mutator
class _ConstantLayoutTransformFolder(relax.PyExprMutator):
	def visit_call_(self, call):
		call = super().visit_call_(call)
		if not (isinstance(call.op, ir.Op) and call.op.name == "relax.layout_transform"):
			return call
		data = call.args[0]
		if isinstance(data, relax.Var):
			data = self.lookup_binding(data)
		if not isinstance(data, relax.Constant):
			return call
		try:
			return relax.const(_layout_transform_numpy(data.data.numpy(), call.attrs))
		except ValueError:
			return call

def _fold_constant_layout_transforms(mod: tvm.IRModule) -> tvm.IRModule:
	"""Folds the layout_transform of the constants (the packing of the weights,
	biases and scales) with numpy.

	relax.transform.FoldConstant would do it, but it compiles a kernel with
	LLVM for every distinct shape (~300 for YOLOv3, ~7 s each with the Debug
	build of TVM and LLVM) just to run it once."""
	folder = _ConstantLayoutTransformFolder(mod)
	for g_var, func in mod.functions_items():
		if isinstance(func, relax.Function):
			folder.builder_.update_func(g_var, folder.visit_expr(func))
	return folder.builder_.get()

@ir.transform.module_pass(opt_level=0)
class GraphPack:
	"""Packs the VTA convolutions (and the operators around them) in the
	NCHW1n16c layout with relax.transform.ConvertLayout.

	NOTE: it needs TVM >= v0.23 (apache/tvm#17599): before it
	InferLayoutBinaryEwise crashes ("Cannot broadcast from 6 to 4") when both
	operands of a binary operator are already packed (e.g. a residual addition
	or the leaky ReLU max(x*a, x*b)), it calls CanProveLayoutTransform with the
	6-D layout of an operand and its 4-D shape.

	ConvertLayout propagates the NCHW1n16c layout of the convolutions through
	the element-wise operators (relax.bidi_shift gets the rule of the binary
	operators in vtar.relax.op) and the channel concatenations. Two things are
	missing:
	  * relax.nn.pad has no FRelaxInferLayout, see _pad_in_packed_layout;
	  * convolutions whose output channels are not a multiple of the block
	    are not converted, they are padded with zero weights first
	    (_pad_conv_channels).
	Every conv2d whose channels are multiples of the block is converted,
	including the floating point ones."""

	def __init__(self, cfactor: int = 16):
		self.cfactor = cfactor

	def transform_module(self, mod: tvm.IRModule, _ctx: tvm.transform.PassContext) -> tvm.IRModule:
		mod = relax.transform.Normalize()(mod).clone()
		for g_var, func in mod.functions_items():
			if isinstance(func, relax.Function):
				mod.update_func(g_var, _pad_conv_channels(func, self.cfactor))
		c = self.cfactor
		mod = relax.transform.ConvertLayout({
			"relax.nn.conv2d": ["NCHW1n%dc" % c, "OIHW%do%di" % (c, c)],
		})(mod)
		mod = _pad_in_packed_layout(mod)
		mod = _fold_constant_layout_transforms(mod)
		return relax.transform.DeadCodeElimination()(mod)

################################################################################

# https://mlc.ai/chapter_graph_optimization/index.html#fuse-linear-and-relu
# TODO: rename in QDQPairSimplify
@relax.expr_functor.mutator
class UnnecessaryDequantizeQuantizeWrappingRemover(relax.PyExprMutator):
	def __init__(self, mod: tvm.IRModule) -> None:
		super().__init__(mod)
		# TODO: make this more general

	def _bound_op_call(self, expr):
		"""The call to an operator bound to the variable expr, else None.

		NOTE: never let TVM raise here (e.g. lookup_binding of a Constant):
		every TVM error symbolizes a backtrace, ~0.9 s each with the Debug
		build on Windows, and this is called for every call in the model."""
		if isinstance(expr, relax.Var):
			value = self.lookup_binding(expr)
			if isinstance(value, relax.Call) and isinstance(value.op, ir.Op) and value.args:
				return value
		return None

	def visit_call_(self, call):
		prev = self._bound_op_call(call.args[0]) if call.args else None
		prev_prev = self._bound_op_call(prev.args[0]) if prev is not None else None

		wrapper_in_dequant_quant = (
			isinstance(call.op, ir.Op)
			and call.op.name == 'relax.quantize'
			and prev_prev is not None
			and prev_prev.op.name == 'relax.dequantize'
			and call.args[1].data.numpy() == prev_prev.args[1].data.numpy() # same scale
			and call.args[2].data.numpy() == prev_prev.args[2].data.numpy() # same zero_point
		)

		# FIXME: how do I check that in the pattern "dequant -> X -> duant"
		# the X node has only one outgoing edge to dequant and no other node is
		# using it downstream?

		res = call
		if wrapper_in_dequant_quant:
			if prev.op.name == 'relax.reshape':
				res = relax.Call(prev.op, (prev_prev.args[0], prev.args[1]), prev.attrs)
			elif prev.op.name == 'relax.nn.max_pool2d':
				res = relax.Call(prev.op, (prev_prev.args[0],), prev.attrs)
			elif prev.op.name == 'relax.nn.relu':
				res = relax.Call(prev.op, (prev_prev.args[0],), prev.attrs)

		if res is call:
			res = super().visit_call_(call)

		return res

# Apparently it is a common pattern to wrap non quantized operations in
# dequantize quantize blocks to fake support for them and leave the support to
# the backend/runtime.
# https://github.com/onnx/onnx/issues/5895#issuecomment-1928446285
# TODO: in the future this should support also binary operations like addition
@ir.transform.module_pass(opt_level=0)
class RemoveUnnecessaryDequantizeQuantizeWrapping:
	def transform_module(self, mod, ctx):
		rewriter = UnnecessaryDequantizeQuantizeWrappingRemover(mod)

		for global_var, func in mod.functions.items():
			if isinstance(func, relax.Function):
				updated_func = rewriter.visit_expr(func)
				updated_func = relax.analysis.remove_all_unused(updated_func)
				rewriter.builder_.update_func(global_var, updated_func)

		return rewriter.builder_.get()

def to_dict(attrs: ir.Attrs) -> Dict:
	if str(attrs).startswith('relax.attrs.QuantizeAttrs'):
		return {'axis': attrs.axis, 'out_dtype': attrs.out_dtype}
	assert isinstance(attrs, ir.Attrs)
	return {key: attrs[key] for key in attrs.keys()}

@relax.expr_functor.mutator
class MaxpoolDequantizeQuantizeWrapper(relax.PyExprMutator):
	def __init__(self, mod: tvm.IRModule) -> None:
		super().__init__(mod)

	def visit_call_(self, call):

		if call.op.name == 'relax.nn.max_pool2d':
			# TODO: This is a naive search for quantization values. A proper
			# algorithm should be used here.
			try:
				quantize = call
				while quantize.op.name != 'relax.quantize':
					quantize = self.lookup_binding(call.args[0])
			except Exception as e:
				raise ValueError("could not find quantization values") from e

			res = self.builder_.emit(relax.op.dequantize(call.args[0], *quantize.args[1:]))
			res = self.builder_.emit(relax.op.nn.max_pool2d(res, **to_dict(call.attrs)))
			res = self.builder_.emit(relax.op.quantize(res, *quantize.args[1:]))
		else:
			res = call

		return res

@ir.transform.module_pass(opt_level=0)
class WrapMaxpoolDequantizeQuantize:
	def transform_module(self, mod, ctx):
		rewriter = MaxpoolDequantizeQuantizeWrapper(mod)

		for global_var, func in mod.functions.items():
			if isinstance(func, relax.Function):
				updated_func = rewriter.visit_expr(func)
				updated_func = relax.analysis.remove_all_unused(updated_func)
				rewriter.builder_.update_func(global_var, updated_func)

		return rewriter.builder_.get()

@relax.expr_functor.mutator
class ConstAstypeSimplifier(relax.PyExprMutator):
	def __init__(self, mod: tvm.IRModule) -> None:
		super().__init__(mod)
		self.pattern = relax.dpl.is_op("relax.astype")(relax.dpl.is_const())

	def visit_call_(self, call):

		res = call
		if self.pattern.match(call):
			res = relax.const(call.args[0].data.numpy().astype(call.struct_info.dtype))

		return res

@ir.transform.module_pass(opt_level=0)
class SimplifyConstAstype:
	def transform_module(self, mod, ctx):
		rewriter = ConstAstypeSimplifier(mod)

		for global_var, func in mod.functions.items():
			if isinstance(func, relax.Function):
				updated_func = rewriter.visit_expr(func)
				updated_func = relax.analysis.remove_all_unused(updated_func)
				rewriter.builder_.update_func(global_var, updated_func)

		return rewriter.builder_.get()

@relax.expr_functor.mutator
class RingSimplifier(relax.PyExprMutator):
	def __init__(self, mod: tvm.IRModule) -> None:
		super().__init__(mod)
		# Yes, the pattern of commutative operations is commutative.
		self.const = relax.dpl.is_const()
		self.var = relax.dpl.wildcard()
		self.op = (
			relax.dpl.is_op("relax.multiply")
			| relax.dpl.is_op("relax.add")
			| relax.dpl.is_op("relax.subtract")
		)
		self.pattern = self.op(self.const, self.var) | self.op(self.var, self.const)

	def visit_function_(self, func: relax.Function) -> relax.Expr:
		self.var2val = relax.analysis.get_var2val(func)
		return super().visit_function_(func)

	def visit_call_(self, call):

		res = call
		matched_expr = self.pattern.extract_matched_expr(call, self.var2val)
		if matched_expr:
			matched_const = matched_expr[self.const]
			const = self.visit_expr(matched_const)
			var = self.visit_expr(matched_expr[self.var])
			const_np = const.data.numpy()
			# TODO: what if both are const?
			if call.op.name == "relax.multiply":
				if (const_np == 1).all():
					res = var
				elif (const_np == 0).all():
					res = const
			if call.op.name == "relax.add":
				if (const_np == 0).all():
					res = var
			if call.op.name == "relax.subtract":
				if (const_np == 0).all():
					is_lhs = matched_const.same_as(self.builder_.lookup_binding(call.args[0]))
					if is_lhs:
						res = relax.op.negative(var)
					else:
						res = var
			# TODO: add support for division by one and shifts by zero.

		if res is call:
			new_args = [self.visit_expr(arg) for arg in call.args]
			res = relax.Call(call.op, new_args, call.attrs, call.sinfo_args)
		return res

@ir.transform.module_pass(opt_level=0)
class SimplifyRing:
	def transform_module(self, mod, ctx):
		rewriter = RingSimplifier(mod)

		for global_var, func in mod.functions.items():
			if isinstance(func, relax.Function):
				old_func = func
				updated_func = rewriter.visit_expr(old_func)
				while not ir.structural_equal(updated_func, old_func):
					old_func = updated_func
					updated_func = rewriter.visit_expr(old_func)
				updated_func = relax.analysis.remove_all_unused(updated_func)
				rewriter.builder_.update_func(global_var, updated_func)

		return rewriter.builder_.get()

@relax.expr_functor.mutator
class AddChainSimplifier(relax.PyExprMutator):
	def __init__(self, mod: tvm.IRModule) -> None:
		super().__init__(mod)
		# lvN: = R.add(metadata["relax.expr.Constant"][N], lvO)
		# lvM: = R.add(lvN, metadata["relax.expr.Constant"][M])
		self.c1 = relax.dpl.is_const()
		self.c2 = relax.dpl.is_const()
		self.var = relax.dpl.wildcard()
		# TODO: make this invariant to "chain" length
		self.pattern = relax.dpl.is_op("relax.add")(
			relax.dpl.is_op("relax.add")(self.c1, self.var),
			self.c2
		)

	def visit_function_(self, func: relax.Function) -> relax.Expr:
		self.var2val = relax.analysis.get_var2val(func)
		return super().visit_function_(func)

	def visit_call_(self, call: relax.Call) -> relax.Expr:
		# We rebuild the graph.
		new_args = [self.visit_expr(arg) for arg in call.args]

		res = call
		matched_expr = self.pattern.extract_matched_expr(call, self.var2val)
		if matched_expr:
			new_data = matched_expr[self.c1].data.numpy() + matched_expr[self.c2].data.numpy()
			new_var = self.visit_expr(matched_expr[self.var])

			res = relax.op.add(new_var, relax.const(new_data))

		if res is call:
			res = relax.Call(call.op, new_args, call.attrs, call.sinfo_args)
		return res

@ir.transform.module_pass(opt_level=0)
class AddChainSimplify:
	def transform_module(self, mod, ctx):
		rewriter = AddChainSimplifier(mod)

		for global_var, func in mod.functions.items():
			if isinstance(func, relax.Function):
				old_func = func
				updated_func = rewriter.visit_expr(old_func)
				while not ir.structural_equal(updated_func, old_func):
					old_func = updated_func
					updated_func = rewriter.visit_expr(old_func)
				updated_func = relax.analysis.remove_all_unused(updated_func)
				rewriter.builder_.update_func(global_var, updated_func)

		return rewriter.builder_.get()

@relax.expr_functor.mutator
class FunctionToBindRewriter(relax.PyExprMutator):
	def __init__(self, mod: ir.IRModule) -> None:
		super().__init__(mod)
		self.mod = mod

	def visit_call_(self, call: relax.Call) -> relax.Expr:
		res = call
		if isinstance(call.op, ir.GlobalVar):

			params_to_bind = {}
			params_to_leave = []
			for arg, var in zip(call.args, self.mod[call.op].params):
				if isinstance(arg, relax.Constant) \
					and not arg.data.numpy().shape:
					params_to_bind[var] = arg
				else:
					params_to_leave.append(arg)
			if params_to_bind:
				new_func = self.mod[call.op].bind_params(params_to_bind)
				new_func_name = self.builder_.get_unique_name(call.op.name_hint + "_binded")
				# This populates the struct_info of gv!
				gv = self.builder_.add_func(new_func, new_func_name)
				res = relax.Call(gv, params_to_leave, call.attrs)
		if res is call:
			res = super().visit_call_(call)
		return res

@ir.transform.module_pass(opt_level=0)
class BindScalarToFunctions:
	def transform_module(self, mod, ctx):
		rewriter = FunctionToBindRewriter(mod)

		for global_var, func in mod.functions.items():
			if isinstance(func, relax.Function):
				updated_func = rewriter.visit_expr(func)
				updated_func = relax.analysis.remove_all_unused(updated_func)
				rewriter.builder_.update_func(global_var, updated_func)

		return rewriter.builder_.get()

@relax.expr_functor.visitor
class OpAttrCounter(relax.PyExprVisitor):
	def __init__(self):
		super().__init__()
		self.counts = defaultdict(int)

	def visit_call_(self, call: relax.Call) -> None:
		is_non_module_method = isinstance(call.op, ir.Op)
		if is_non_module_method:
			op_name = call.op.name
			# TODO: some attributes can be "compressed" thing of
			# stride=1 vs stride=(1,1), also integers are printed as
			# T.int64...

			if call.attrs is None:
				dict_attrs = {}
			if isinstance(call.attrs, (ir.Attrs, ir.DictAttrs)):
				dict_attrs = dict(call.attrs)
			elif isinstance(call.attrs, tvm.runtime.Object):
				# FIXME: how do I discriminate over non QuantizeAttrs?
				dict_attrs = {
					"axis": call.attrs.axis,
					"out_dtype": call.attrs.out_dtype,
				}
			attrs_key = str(dict_attrs)

			self.counts[(op_name, attrs_key)] += 1

	def print_report(self) -> None:
		print("%-30s | %-5s | Attributes" % ('Operation', 'Count'))
		print("-" * 80)

		sorted_counts = sorted(self.counts.items(), key=lambda x: x[1], reverse=True)

		for (op, attrs), count in sorted_counts:
			attr_display = (attrs[:75] + '..') if len(attrs) > 75 else attrs

			print("%-30s | %-5d | %s" % (op, count, attr_display))

@ir.transform.module_pass(opt_level=0)
def print_report(mod, ctx):
	counter = OpAttrCounter()
	for function in mod.functions.values():
		if isinstance(function, relax.Function):
			counter.visit_expr(function)
	counter.print_report()
	return mod

@ir.transform.module_pass(opt_level=0)
class RemoveRelu:
	def transform_module(self, mod, ctx):
		pat_input = relax.dpl.wildcard()
		pat_const = relax.dpl.is_const()

		pattern = relax.dpl.is_op("relax.maximum")(pat_const, pat_input)
		pattern = relax.dpl.is_op("relax.astype")(pattern)
		pattern = relax.dpl.is_op("relax.nn.relu")(pattern)
		# NOTE: this pattern matches only if used from relax.dpl.rewrite_call
		# and not if used bear from a relax.PyExprVisitor.visit_call_
		# the problem may be caused by the fact that if the operation is
		# interleaved with other like so
		# relax.maximum
		# relax.add
		# relax.astype
		# relax.relu

		def rewriter(call, match_map) -> relax.Expr:
			const_expr = match_map[pat_const]
			input_expr = match_map[pat_input]

			const_np = const_expr.data.numpy()
			if (const_np <= 0).all():
				res = relax.op.maximum(relax.const(0, input_expr.struct_info.dtype), input_expr)
				res = relax.op.astype(res, dtype=call.struct_info.dtype)
			else:
				res = call

			return res

		for global_var, func in mod.functions.items():
			if isinstance(func, relax.Function):
				new_func = relax.dpl.rewrite_call(pattern, rewriter, func)
				new_func = relax.analysis.remove_all_unused(new_func)
				mod.update_func(global_var, new_func)

		return mod

@ir.transform.module_pass(opt_level=0)
class RewriteBidiShift:
	def transform_module(self, mod, ctx):
		data_pat = relax.dpl.wildcard()
		shift_pat = relax.dpl.is_const()
		zero_pat = relax.dpl.is_const()

		pattern = relax.dpl.is_op("relax.where")(
			(
				relax.dpl.is_op("relax.greater_equal")
				| relax.dpl.is_op("relax.greater")
			)(shift_pat, zero_pat)
			| (
				relax.dpl.is_op("relax.less_equal")
				| relax.dpl.is_op("relax.less")
			)(zero_pat, shift_pat),
			relax.dpl.is_op("relax.right_shift")(data_pat, shift_pat),
			relax.dpl.is_op("relax.left_shift")(
				data_pat,
				relax.dpl.is_op("relax.negative")(shift_pat)
			),
		)

		def rewriter(call, match_map) -> relax.Expr:
			const_expr = match_map[zero_pat]

			const_np = const_expr.data.numpy()
			res = call
			if (const_np == 0).all():
				res = vtar_relax.op.bidi_shift(match_map[data_pat], match_map[shift_pat])

			return res

		for global_var, func in mod.functions.items():
			if isinstance(func, relax.Function):
				new_func = relax.dpl.rewrite_call(pattern, rewriter, func)
				new_func = relax.analysis.remove_all_unused(new_func)
				mod.update_func(global_var, new_func)

		return mod

# Re-scale (RS) from "Speed up integer-arithmetic-only inference via
# bit-shifting" (Song et al., Scientific Reports 15, 18765, 2025).
#
# The multipliers of a quantized element-wise layer M_i = s_i/s_y can only be
# implemented with bit-shifts if they are powers of two. RS does not round the
# multipliers (that changes the computed function by up to sqrt(2) per input),
# it changes the *scales* themselves: the output scale of every element-wise
# layer and of all its "relative" layers (the layers that produce its inputs,
# traced backward through other element-wise layers) are moved as little as
# possible (min ||delta s||_2) so that all their ratios become powers of two.
# The new scale of a tensor must then be used everywhere: by the layer that
# produces it (e.g. the y_scale of a convolution, whose requantization absorbs
# the change, which is why ReScale must run before ReQuantize) and by every
# layer that consumes it.
#
# Tensors that are related by Q(f(DQ(t, s)), s) with f in
# _SCALE_PRESERVING_OPS (what the ONNX QDQ exporter leaves around ReLU and max
# pooling) share the same scale: they form a "scale class" and are rescaled
# together. This is how the additions of a ResNet stage are connected (the
# output of an addition is, after a ReLU, the shortcut of the next one).

# Operators f for which Q(f(DQ(t, s)), s) is the same integer function for any s.
_SCALE_PRESERVING_OPS = ("relax.nn.relu", "relax.nn.max_pool2d", "relax.reshape")

# For each operator the (scale argument, tensor argument) pairs, None is the
# output of the operator.
_QNN_SCALE_ARGS = {
	"relax.qnn.conv2d": ((1, 0), (6, None)),
	"relax.qnn.linear": ((1, 0), (6, None)),
	"relax.qnn.avg_pool2d": ((1, 0), (3, None)),
	"relax.qnn.add": ((1, 0), (4, 3), (6, None)),
	"relax.quantize": ((1, None),),
	"relax.dequantize": ((1, 0),),
}

class _UnionFind:
	def __init__(self):
		self.parent = {}

	def find(self, x):
		self.parent.setdefault(x, x)
		root = x
		while not self.parent[root].same_as(root):
			root = self.parent[root]
		while not self.parent[x].same_as(root):
			self.parent[x], x = root, self.parent[x]
		return root

	def union(self, x, y):
		x, y = self.find(x), self.find(y)
		if not x.same_as(y):
			self.parent[y] = x

def _op_name(expr: relax.Expr) -> str:
	return getattr(expr.op, "name", "") if isinstance(expr, relax.Call) else ""

def _dequantize_source(expr: relax.Expr, var2val: Dict) -> relax.Call:
	"""If expr is f(...f(dequantize(t, s, z))) with every f scale preserving
	returns the dequantize call, None otherwise."""
	while True:
		if isinstance(expr, relax.Var):
			if expr not in var2val:
				return None
			expr = var2val[expr]
		name = _op_name(expr)
		if name == "relax.dequantize":
			return expr
		if name not in _SCALE_PRESERVING_OPS:
			return None
		expr = expr.args[0]

def _same_const(x: relax.Expr, y: relax.Expr) -> bool:
	return (
		isinstance(x, relax.Constant) and isinstance(y, relax.Constant)
		and x.data.shape == y.data.shape
		and (x.data.numpy() == y.data.numpy()).all()
	)

def power_of_two_exponent(m) -> int:
	"""Returns n if the scalar m is exactly 2**n, None otherwise."""
	m = numpy.asarray(m, dtype=numpy.float64)
	if m.size != 1:
		return None
	mantissa, exponent = numpy.frexp(m.item())
	return int(exponent) - 1 if mantissa == 0.5 else None

def rescale_scales(func: relax.Function, objective: str = "l2") -> Dict[relax.Var, Dict[int, relax.Constant]]:
	"""Computes the re-scaled scales of func, returns for the bindings that
	need it the new constants of their scale arguments. With objective "l2"
	the scales are the closest to the original ones (as in the paper), with
	"no_clip" they can only grow (so no tensor is clipped more than the
	calibration decided) and are the closest in relative terms."""
	var2val = relax.analysis.get_var2val(func)
	bindings = [
		(binding.var, binding.value)
		for block in func.body.blocks for binding in block.bindings
	]

	classes = _UnionFind()
	refs = [] # (binding var, scale argument index, tensor var)
	ref_positions = set() # (binding var, tensor argument index)
	for var, expr in bindings:
		name = _op_name(expr)
		if (
			name in _SCALE_PRESERVING_OPS and isinstance(expr.args[0], relax.Var)
			and expr.args[0] in classes.parent
		):
			# The same operators directly on the quantized tensor (when the
			# Q/DQ wrappers have already been removed).
			classes.union(expr.args[0], var)
			ref_positions.add((var, 0))
			continue
		if name not in _QNN_SCALE_ARGS:
			continue
		for s_idx, t_idx in _QNN_SCALE_ARGS[name]:
			t = var if t_idx is None else expr.args[t_idx]
			if isinstance(t, relax.Var):
				refs.append((var, s_idx, t))
				ref_positions.add((var, t_idx))
				classes.find(t)
		if name == "relax.quantize":
			_, s, z = expr.args
			dq = _dequantize_source(expr.args[0], var2val)
			if (
				dq is not None and isinstance(dq.args[0], relax.Var)
				and _same_const(dq.args[1], s) and _same_const(dq.args[2], z)
			):
				classes.union(dq.args[0], var)

	# The scale of a class can be changed only if all the scales that refer to
	# it are the same per-tensor constant, if it is produced inside the
	# function (not a parameter) and if its integer values are not used by
	# operators that do not know about its scale (or returned).
	scale_of = {}
	fixed = set()
	produced = set()
	for var, s_idx, t in refs:
		c = classes.find(t)
		s = var2val[var].args[s_idx]
		if t.same_as(var):
			produced.add(c)
		if not isinstance(s, relax.Constant) or s.data.numpy().size != 1:
			fixed.add(c)
			continue
		s = float(s.data.numpy().reshape(()))
		if scale_of.setdefault(c, s) != s:
			fixed.add(c)
	for var, expr in bindings:
		if not isinstance(expr, relax.Call):
			continue
		for i, arg in enumerate(expr.args):
			if isinstance(arg, relax.Var) and arg in classes.parent and (var, i) not in ref_positions:
				fixed.add(classes.find(arg))
			if isinstance(arg, relax.Tuple):
				fixed.update(classes.find(f) for f in arg.fields if f in classes.parent)
	for var, expr in bindings:
		if isinstance(expr, relax.Tuple):
			fixed.update(classes.find(f) for f in expr.fields if f in classes.parent)
	for t in relax.analysis.free_vars(func.body.body):
		if t in classes.parent:
			fixed.add(classes.find(t))
	fixed.update(c for c in scale_of if c not in produced)

	# Element-wise layers connected by the classes of their inputs and outputs.
	groups = _UnionFind()
	add_outputs = []
	for var, expr in bindings:
		if _op_name(expr) != "relax.qnn.add":
			continue
		a, b = expr.args[0], expr.args[3]
		out = classes.find(var)
		add_outputs.append(out)
		for t in (a, b):
			if isinstance(t, relax.Var):
				groups.union(out, classes.find(t))
	last_add = {groups.find(out): out for out in add_outputs}
	members = defaultdict(list)
	for c in list(groups.parent):
		members[groups.find(c)].append(c)

	new_scale = {}
	for root, cs in members.items():
		# The paper starts from the last element-wise layer, its output scale
		# is s_y (any reference gives the same set of solutions).
		ref = last_add[groups.find(root)]
		others = [c for c in cs if not c.same_as(ref)]
		fixed_cs = [c for c in cs if c in fixed]
		if len(fixed_cs) > 1:
			print("ReScale: skipping a group with %d scales that cannot be changed" % len(fixed_cs))
			continue
		if fixed_cs:
			# Only the other scales can move: each one independently to the
			# closest power of two multiple of the fixed one.
			ref = fixed_cs[0]
			others = [c for c in cs if not c.same_as(ref)]
			s_y = numpy.float32(scale_of[ref])
			s_i = numpy.array([scale_of[c] for c in others], numpy.float64)
			n = numpy.log2(s_i / s_y)
			lo, hi = numpy.floor(n), numpy.ceil(n)
			n = numpy.where(numpy.abs(2**lo * s_y - s_i) <= numpy.abs(2**hi * s_y - s_i), lo, hi)
		else:
			s_i = numpy.array([scale_of[c] for c in others], numpy.float64)
			if objective == "l2":
				s_y, n = vtar_utils.rescale_scales(scale_of[ref], s_i)
			elif objective == "no_clip":
				s_y, n = vtar_utils.rescale_scales_no_clip(scale_of[ref], s_i)
			else:
				raise ValueError("Unknown objective %s" % objective)
			s_y = numpy.float32(s_y)
		new_scale[ref] = s_y
		for c, n_c in zip(others, n):
			# Multiplying by a power of two is exact so the ratios of the
			# float32 scales are exactly powers of two.
			new_scale[c] = numpy.float32(s_y * numpy.float32(2.0**n_c))

	updates = defaultdict(dict)
	for var, s_idx, t in refs:
		c = classes.find(t)
		if c in new_scale:
			expr = var2val[var]
			old = expr.args[s_idx].data.numpy()
			updates[var][s_idx] = relax.const(numpy.full_like(old, new_scale[c]))
			# The (int32) bias of a convolution is quantized with scale
			# x_scale*w_scale, it must follow the new input scale.
			if (
				_op_name(expr) in ("relax.qnn.conv2d", "relax.qnn.linear")
				and s_idx == 1 and len(expr.args) == 9
			):
				b = expr.args[8].data.numpy()
				ratio = numpy.float64(old.reshape(())) / numpy.float64(new_scale[c])
				b = numpy.round(b.astype(numpy.float64) * ratio)
				updates[var][8] = relax.const(b.astype(expr.args[8].data.dtype))
	return updates

@relax.expr_functor.mutator
class ReScaleMutator(relax.PyExprMutator):
	def __init__(self, mod: ir.IRModule, updates: Dict[relax.Var, Dict[int, relax.Constant]]):
		super().__init__(mod)
		self.updates = updates

	def visit_var_binding_(self, binding: relax.VarBinding) -> None:
		if binding.var not in self.updates:
			return super().visit_var_binding_(binding)
		call = binding.value
		args = [self.visit_expr(arg) for arg in call.args]
		for i, s in self.updates[binding.var].items():
			args[i] = s
		res = relax.Call(call.op, args, call.attrs, call.sinfo_args)
		if isinstance(binding.var, relax.DataflowVar):
			new_var = self.builder_.emit(res, name_hint=binding.var.name_hint)
		else:
			new_var = self.builder_.emit_output(res, name_hint=binding.var.name_hint)
		self.set_var_remap(binding.var.vid, new_var)

@ir.transform.module_pass(opt_level=0)
class ReScale:
	"""Makes the multipliers of the quantized additions powers of two by
	re-scaling the tensors involved (see above). Must run before ReQuantize and
	LowerQNNOps, that lower the additions with bit-shifts only."""
	def __init__(self, objective: str = "l2"):
		self.objective = objective

	def transform_module(self, mod, ctx):
		# update_func modifies the module in place, which would also change
		# the module of the caller.
		mod = mod.clone()
		for global_var, func in mod.functions.items():
			if isinstance(func, relax.Function):
				updates = rescale_scales(func, self.objective)
				if updates:
					func = ReScaleMutator(mod, updates).visit_expr(func)
					mod.update_func(global_var, func)
		return mod

def shift_qnn_add(call: relax.Call) -> relax.Expr:
	"""Lowers a qnn.add whose multipliers are powers of two with integer
	additions and bit-shifts only (correctly rounded, half up), returns None if
	the multipliers are not powers of two."""
	a, a_s, a_zp, b, b_s, b_zp, c_s, c_zp = call.args
	if not all(isinstance(s, relax.Constant) for s in (a_s, b_s, c_s)):
		return None
	c_s_float = c_s.data.numpy().astype(numpy.float64)
	n_a = power_of_two_exponent(a_s.data.numpy().astype(numpy.float64) / c_s_float)
	n_b = power_of_two_exponent(b_s.data.numpy().astype(numpy.float64) / c_s_float)
	if n_a is None or n_b is None:
		return None
	# c = round(2**n_a (a - a_zp) + 2**n_b (b - b_zp)) + c_zp
	#   = ((a - a_zp) << (n_a - m)) + ((b - b_zp) << (n_b - m)) >> -m (rounded)
	m = min(n_a, n_b, 0)
	def term(x, zp, shift):
		res = x.astype("int32")
		if not (zp.data.numpy() == 0).all():
			res -= const_astype(zp, "int32")
		if shift:
			res = relax.op.left_shift(res, relax.const(shift, "int32"))
		return res
	res = term(a, a_zp, n_a - m) + term(b, b_zp, n_b - m)
	if m < 0:
		res += relax.const(1 << (-m - 1), "int32")
		res = relax.op.right_shift(res, relax.const(-m, "int32"))
	if not (c_zp.data.numpy() == 0).all():
		res += const_astype(c_zp, "int32")
	dtype = call.struct_info.dtype
	return clamp(res, int(tir.min_value(dtype).value), int(tir.max_value(dtype).value)).astype(dtype)

@ir.transform.module_pass(opt_level=0)
class RewriteQDQPatterns:
	def transform_module(self, mod, ctx):

		qconv2d_x = relax.dpl.wildcard()
		qconv2d_x_s = relax.dpl.is_const()
		qconv2d_x_zp = relax.dpl.is_const()

		qconv2d_w = relax.dpl.wildcard()
		qconv2d_w_s = relax.dpl.is_const()
		qconv2d_w_zp = relax.dpl.is_const()

		qconv2d_b = relax.dpl.is_const()
		qconv2d_b_s = relax.dpl.is_const()
		qconv2d_b_zp = relax.dpl.is_const()

		qconv2d_y_s = relax.dpl.is_const()
		qconv2d_y_zp = relax.dpl.is_const()

		qconv2d_relu = relax.dpl.is_op("relax.nn.relu")

		qconv2d_conv = relax.dpl.is_op("relax.nn.conv2d")(
			relax.dpl.is_op("relax.dequantize")(
				qconv2d_x, qconv2d_x_s, qconv2d_x_zp
			),
			relax.dpl.is_op("relax.dequantize")(
				qconv2d_w, qconv2d_w_s, qconv2d_w_zp
			),
		)
		qconv2d = relax.dpl.is_op("relax.add")(
			qconv2d_conv,
			relax.dpl.is_op("relax.reshape")(
				relax.dpl.is_op("relax.dequantize")(qconv2d_b, qconv2d_b_s, qconv2d_b_zp) | qconv2d_b,
				relax.dpl.wildcard()
			)
		) | qconv2d_conv
		qconv2d = qconv2d_relu(qconv2d) | qconv2d
		qconv2d = relax.dpl.is_op("relax.quantize")(
			qconv2d, qconv2d_y_s, qconv2d_y_zp
		)

		qadd_a = relax.dpl.wildcard()
		qadd_a_s = relax.dpl.is_const()
		qadd_a_zp = relax.dpl.is_const()

		qadd_b = relax.dpl.wildcard()
		qadd_b_s = relax.dpl.is_const()
		qadd_b_zp = relax.dpl.is_const()

		qadd_c_s = relax.dpl.is_const()
		qadd_c_zp = relax.dpl.is_const()

		qadd_relu = relax.dpl.is_op("relax.nn.relu")

		qadd = relax.dpl.is_op("relax.add")(
			relax.dpl.is_op("relax.dequantize")(qadd_a, qadd_a_s, qadd_a_zp),
			relax.dpl.is_op("relax.dequantize")(qadd_b, qadd_b_s, qadd_b_zp),
		)
		qadd = qadd_relu(qadd) | qadd
		qadd = relax.dpl.is_op("relax.quantize")(qadd, qadd_c_s, qadd_c_zp)

		# A single pattern must be used in this case because if this is
		# splitted in two passes of relax.dpl.rewrite_call (or using
		# relax.transform.FuseOpsByPattern with two different patterns) there
		# are some dequantize which have out degree 2 i.e are used by more than
		# one node after. If two patterns are used the dequantize node are
		# removed by the first and the second one can't use it.
		pattern = qadd | qconv2d

		def rewriter(call: relax.Call, match_map: ir.Map) -> relax.Expr:
			if qadd in match_map:
				res = vtar_relax.op.qnn.add(
					match_map[qadd_a], match_map[qadd_a_s], match_map[qadd_a_zp],
					match_map[qadd_b], match_map[qadd_b_s], match_map[qadd_b_zp],
					match_map[qadd_c_s], match_map[qadd_c_zp],
				)
				if qadd_relu in match_map:
					res = relax.op.nn.relu(res)
				return res
			else:
				args = [
					match_map[qconv2d_x], match_map[qconv2d_x_s], match_map[qconv2d_x_zp],
					match_map[qconv2d_w], match_map[qconv2d_w_s], match_map[qconv2d_w_zp],
					match_map[qconv2d_y_s], match_map[qconv2d_y_zp],
				]
				if qconv2d_b in match_map:
					if qconv2d_b_s in match_map:
						# NOTE: is there a way to avoid re dequantization?
						b_s_old = match_map[qconv2d_b_s].data.numpy()
						b_zp_old = match_map[qconv2d_b_zp].data.numpy()
						b_float = (match_map[qconv2d_b].data.numpy() - b_zp_old) * b_s_old
					else:
						# 1. It is a float tensor (unquantized)
						b_float = match_map[qconv2d_b].data.numpy()

					# 2. Requantize using the ONNX convention
					b_s = (
						match_map[qconv2d_x_s].data.numpy().astype("float64")
						* match_map[qconv2d_w_s].data.numpy().astype("float64")
					).astype("float32")
					b_zp = numpy.zeros_like(b_s)

					b = relax.const(
						numpy.clip(
							numpy.round(b_float / b_s + b_zp),
							numpy.iinfo("int32").min,
							numpy.iinfo("int32").max,
						).astype("int32")
					)
					args.append(b)
				new_attrs = {str(k): v for k, v in dict(match_map[qconv2d_conv].attrs).items()}
				res = vtar_relax.op.qnn.conv2d(*args, **new_attrs)
				if qconv2d_relu in match_map:
					res = relax.op.nn.relu(res)
				return res

		for global_var, func in mod.functions.items():
			if isinstance(func, relax.Function):
				new_func = relax.dpl.rewrite_call(pattern, rewriter, func)
				new_func = relax.analysis.remove_all_unused(new_func)
				mod.update_func(global_var, new_func)

		return mod

def clamp(data: relax.Expr, min, max) -> relax.Expr:
	res = relax.op.minimum(data, relax.const(max))
	res = relax.op.maximum(relax.const(min), res)
	return res

def const_astype(x: relax.Constant, dtype: str) -> relax.Constant:
	# TODO: check that conversion is safe to do
	return relax.const(x.data.numpy().astype(dtype))

def requantize(s: relax.Constant, x: relax.Expr, z: relax.Constant) -> relax.Expr:
	res = x
	if not (s.data.numpy() == 1).all():
		res *= s
	if not (z.data.numpy() == 0).all():
		res += const_astype(z, "float32")
	res = relax.op.round(res)
	res = clamp(res, -128., 127.).astype("int8")
	return res

# Maximum right shift of a single VTA ALU SHR instruction (the shift amount is
# a signed VTA_LOG_ACC_WIDTH = 5 bit number in the hardware).
MAX_ALU_SHIFT = 15

def reshape_if_needed(x: relax.Constant, shape: Tuple[int, int, int, int]) -> relax.Constant:
	x_np = x.data.numpy()
	# FIXME: GrapPhack breaks if scalar are reshaped to (1, 1, 1, 1)...
	res = relax.const(x_np.reshape(shape)) if x_np.shape else x
	return res

@relax.expr_functor.mutator
class ReQuantizeMutator(relax.PyExprMutator):
	def visit_call_(self, call: relax.Call) -> relax.Call:
		if getattr(call.op, "name", "") == "relax.qnn.add":
			# Additions with power of two multipliers (see ReScale), the others
			# are left to LowerQNNOps.
			res = shift_qnn_add(call)
			if res is not None:
				return res
		if getattr(call.op, "name", "") == "relax.qnn.conv2d":
			(
				x, x_s, x_zp,
				w, w_s, w_zp,
				y_s, y_zp,
			) = call.args[:8]
			x_s = x_s.data.numpy()
			w_s = w_s.data.numpy()
			y_s = y_s.data.numpy()
			b = call.args[8].data.numpy() if len(call.args) == 9 else numpy.array((), dtype=numpy.int32)

			n, w, b = vtar_utils.re_quantize(x_s, w_s, y_s, w.data.numpy(), w_zp.data.numpy(), b)
			# The shift amount of the VTA ALU is only VTA_SHR_ARG_BIT_WIDTH =
			# VTA_LOG_ACC_WIDTH = 5 bits (signed) in the hardware, i.e. at most
			# 15 to the right (the C++ fast simulator does not truncate it).
			# Bigger shifts are split in two (floor shifts compose exactly:
			# (x >> 15) >> (n - 15) == x >> n), see MAX_ALU_SHIFT. Very big
			# ones happen for "dead" channels with a tiny weight scale (e.g.
			# 2**-42 in YOLOv3): since |acc| < 2**29 shifting by 30 gives the
			# same result (zero).
			n = numpy.maximum(n, -2 * MAX_ALU_SHIFT)
			if (n > MAX_ALU_SHIFT + 1).any():
				raise ValueError("Left shifts bigger than %d are not supported" % (MAX_ALU_SHIFT + 1))

			x_zp_int = reshape_if_needed(const_astype(x_zp, "int32"), (1, -1, 1, 1))
			w_zp_int = reshape_if_needed(const_astype(w_zp, "int32"), (1, -1, 1, 1))

			x_zp_zero = (x_zp.data.numpy() == 0).all()
			w_zp_zero = (w_zp.data.numpy() == 0).all()

			# TODO: based on kwargs some of those terms can be drastically
			# simplified.
			# TODO: implement "scalarization" of tensors with all the same value.
			kwargs = vtar_relax.op.qnn.conv2d_attrs_to_dict(call.attrs)
			kwargs["out_dtype"] = "int32"

			# A per-tensor input zero point with constant weights (activations
			# quantized with uint8 like YOLOv3 from the ONNX model zoo): since
			# conv(x - x_zp, w) = conv(x, w) - x_zp*sum(w) when the padding is
			# done with x_zp (the real 0), the padding is made explicit (VTA
			# can only pad with zeros) and the correction is folded in the bias.
			# This avoids computing conv(ones_like(x), w) at run time.
			fold_x_zp = not x_zp_zero and w_zp_zero and x_zp.data.numpy().size == 1
			if fold_x_zp:
				x_zp_val = int(x_zp.data.numpy().reshape(()))
				if b.size == 0:
					b = numpy.zeros(w.shape[0], numpy.int32)
				correction = x_zp_val * w.astype(numpy.int64).sum(axis=(1, 2, 3))
				b = (b.astype(numpy.int64) - correction).astype(numpy.int32)
				padding = [int(p) for p in kwargs["padding"]]
				if len(padding) == 1:
					padding *= 4
				elif len(padding) == 2:
					padding *= 2
				top, left, bottom, right = padding
				if top or left or bottom or right:
					x = relax.op.nn.pad(
						x, (0, 0, 0, 0, top, bottom, left, right),
						pad_value=float(x_zp_val))
					kwargs["padding"] = (0, 0, 0, 0)
				x_zp_zero = True

			w = relax.const(w)
			b = relax.const(b)
			x_ones = relax.op.ones_like(x)
			w_ones = relax.op.ones_like(w)

			res = relax.op.nn.conv2d(x, w, **kwargs)
			if not x_zp_zero:
				res -= x_zp_int*relax.op.nn.conv2d(x_ones, w, **kwargs)
			if not w_zp_zero:
				res -= w_zp_int*relax.op.nn.conv2d(x, w_ones, **kwargs)
			if not x_zp_zero and not w_zp_zero:
				res += x_zp_int*w_zp_int*relax.op.nn.conv2d(x_ones, w_ones, **kwargs)
			if b.data.shape != (0,):
				res += reshape_if_needed(b, (1, -1, 1, 1))

			# We negate it because when the exponent of the two is negative we
			# we want the direction of the shift to be positive (right direction
			# of the number line.)
			if n.ndim == 0:
				# Per-tensor: a scalar shift that VTA encodes as an immediate
				# (like the old ioa_requantize), M* = 2**n.
				n_val = int(n)
				if n_val < 0:
					res += relax.const(1 << (-n_val - 1), "int32")
					first = min(-n_val, MAX_ALU_SHIFT)
					res = relax.op.right_shift(res, relax.const(first, "int32"))
					if -n_val > first:
						res = relax.op.right_shift(res, relax.const(-n_val - first, "int32"))
				elif n_val > 0:
					res = relax.op.left_shift(res, relax.const(n_val, "int32"))
				if (y_zp.data.numpy() != 0).any():
					res += const_astype(y_zp, "int32")
				return clamp(res, -128, 127).astype("int8")
			shift_dir = -n.reshape(1, -1, 1, 1)
			# This implements round to nearest after multiplication because the
			# semantics of x >> n is floor(x*2**(-n)) and to get round(x*2**(-n))
			# we need to do x + 2^(n-1) >> n, i.e. the rounding term must be
			# added *before* the shift (as the old ioa_requantize did).
			is_right_shift = shift_dir > 0
			any_right_shift = (is_right_shift).any()
			if any_right_shift:
				# The max avoids 1 << -1 on the lanes that are not right shifts,
				# which are zeroed by the where anyway.
				half = numpy.left_shift(1, numpy.maximum(shift_dir - 1, 0))
				half = numpy.where(is_right_shift, half, 0).astype(numpy.int32)
				res += relax.const(half)
			first = numpy.minimum(shift_dir, MAX_ALU_SHIFT).astype(shift_dir.dtype)
			res = vtar_relax.op.bidi_shift(res, relax.const(first))
			if (shift_dir > first).any():
				res = vtar_relax.op.bidi_shift(res, relax.const((shift_dir - first).astype(shift_dir.dtype)))
			if (y_zp.data.numpy() != 0).any():
				# The conditional reshape is needed because the dlight schedule is
				# fragile (also the transform that binds scalars does not recognize
				# tensors of shape (1, 1, 1, 1) as equivalent to scalars)
				res += const_astype(reshape_if_needed(y_zp, (1, -1, 1, 1)), "int32")
			res = clamp(res, -128, 127).astype("int8")

			return res

		return super().visit_call_(call)

@ir.transform.module_pass(opt_level=0)
class ReQuantize:
	def transform_module(self, mod: ir.IRModule, _ctx: ir.transform.PassContext) -> ir.IRModule:
		mutator = ReQuantizeMutator(mod)

		for global_var, func in mod.functions.items():
			if isinstance(func, relax.Function):
				updated_func = mutator.visit_expr(func)
				updated_func = relax.analysis.remove_all_unused(updated_func)
				mod.update_func(global_var, updated_func)

		return mod

# An important difference between between the ReScale and LowerQNNOps
# transformations is that the former requires weight and biases to be compile
# time known while the latter does not.

# TODO: use decimal module to determine the correctly rounded result for the
# multiplier M

@relax.expr_functor.mutator
class LowerQNNOpsMutator(relax.PyExprMutator):
	def visit_call_(self, call: relax.Call) -> relax.Call:
		res = call
		op_name = getattr(call.op, "name", "")
		if op_name == "relax.qnn.conv2d":
			(
				x, x_s, x_zp,
				w, w_s, w_zp,
				y_s, y_zp,
			) = call.args[:8]
			b = call.args[8] if len(call.args) == 9 else None

			kwargs = vtar_relax.op.qnn.conv2d_attrs_to_dict(call.attrs)
			kwargs["out_dtype"] = "int32"
			m = relax.const(
				(x_s.data.numpy().astype("float64")
					* w_s.data.numpy().astype("float64"))
				/ y_s.data.numpy().astype("float64"),
				dtype="float32"
			)
			x_ones = relax.op.ones_like(x)
			w_ones = relax.op.ones_like(w)
			x_zp_int = reshape_if_needed(const_astype(x_zp, "int32"), (1, -1, 1, 1))
			w_zp_int = reshape_if_needed(const_astype(w_zp, "int32"), (1, -1, 1, 1))

			x_zp_zero = (x_zp.data.numpy() == 0).all()
			w_zp_zero = (w_zp.data.numpy() == 0).all()

			res = relax.op.nn.conv2d(x, w, **kwargs)
			if not x_zp_zero:
				res -= x_zp_int*relax.op.nn.conv2d(x_ones, w, **kwargs)
			if not w_zp_zero:
				res -= w_zp_int*relax.op.nn.conv2d(x, w_ones, **kwargs)
			if not x_zp_zero and not w_zp_zero:
				res += x_zp_int*w_zp_int*relax.op.nn.conv2d(x_ones, w_ones, **kwargs)
			if b:
				res += relax.op.reshape(b, (1, -1, 1, 1))
				# res += reshape_if_needed(b, (1, -1, 1, 1))

			res = requantize(
				reshape_if_needed(m, (1, -1, 1, 1)),
				res.astype("float32"),
				reshape_if_needed(y_zp, (1, -1, 1, 1))
			)
		elif op_name == "relax.qnn.add" and shift_qnn_add(call) is not None:
			res = shift_qnn_add(call)
		elif op_name == "relax.qnn.add":
			(
				a, a_s, a_zp,
				b, b_s, b_zp,
				c_s, c_zp,
			) = call.args
			# C = (A_s * (A - A_z) + B_s * (B - B_z))/C_s + C_z
			# C = A_s/C_s * (A - A_z) + B_s/C_s * (B - B_z) + C_z
			c_s_float = c_s.data.numpy().astype("float64")
			a_m_float = a_s.data.numpy().astype("float64") / c_s_float
			b_m_float = b_s.data.numpy().astype("float64") / c_s_float
			a_m = relax.const(a_m_float, dtype="float32")
			b_m = relax.const(b_m_float, dtype="float32")

			lhs = a.astype("int32")
			if not (a_zp.data.numpy() == 0).all():
				lhs -= const_astype(a_zp, "int32")
			lhs = lhs.astype("float32")
			if not (a_m_float == 1).all():
				lhs *= a_m

			rhs = b.astype("int32")
			if not (b_zp.data.numpy() == 0).all():
				rhs -= const_astype(b_zp, "int32")
			rhs = rhs.astype("float32")
			if not (b_m_float == 1).all():
				rhs *= b_m

			res = lhs + rhs
			res = requantize(relax.const(1.0), res, c_zp)
		elif op_name == "relax.qnn.linear":
			(
				x, x_s, x_zp,
				w, w_s, w_zp,
				y_s, y_zp,
			) = call.args[:8]
			b = call.args[8] if len(call.args) == 9 else None

			# This does not guarantee correctly rounded results...
			m = relax.const(
				(x_s.data.numpy().astype("float64")
					* w_s.data.numpy().astype("float64"))
				/ y_s.data.numpy().astype("float64"),
				dtype="float32"
			)
			x_zp_int = reshape_if_needed(const_astype(x_zp, "int32"), (1, -1, 1, 1))
			w_zp_int = reshape_if_needed(const_astype(w_zp, "int32"), (1, -1, 1, 1))

			x_zp_zero = (x_zp.data.numpy() == 0).all()
			w_zp_zero = (w_zp.data.numpy() == 0).all()

			rows, cols = 0, 1
			# From "Quantization and Training of Neural Networks for Efficient
			# Integer-Arithmetic-Only Inference"
			n = relax.const(topi.utils.get_const_tuple(relax.get_shape_of(x))[1])
			res = relax.op.matmul(x, w, out_dtype="int32")
			if not x_zp_zero:
				res -= x_zp_int*relax.op.sum(w.astype("int32"), axis=rows, keepdims=True)
			if not w_zp_zero:
				res -= w_zp_int*relax.op.sum(x.astype("int32"), axis=cols, keepdims=True)
			if not x_zp_zero and not w_zp_zero:
				res += n*x_zp_int*w_zp_int
			if b:
				res += b

			res = requantize(m, res.astype("float32"), y_zp)
		elif op_name == "relax.qnn.avg_pool2d":
			(
				x, x_s, x_zp,
				   y_s, y_zp,
			) = call.args

			m = relax.const(x_s.data.numpy()/y_s.data.numpy())
			res = relax.op.nn.avg_pool2d(
				data=x.astype("int32"),
				**vtar_relax.op.qnn.avg_pool2d_attrs_to_dict(call.attrs)
			).astype("int32")
			if (x_zp.data.numpy() != 0).any():
				res -= const_astype(x_zp, "int32")
			res = requantize(
				reshape_if_needed(m, (1, -1, 1, 1)),
				res.astype("float32"),
				reshape_if_needed(y_zp, (1, -1, 1, 1))
			)

		if res is call:
			res = super().visit_call_(call)

		return res

@ir.transform.module_pass(opt_level=0)
class LowerQNNOps:
	def transform_module(self, mod: ir.IRModule, _ctx: ir.transform.PassContext) -> ir.IRModule:
		mutator = LowerQNNOpsMutator(mod)

		for global_var, func in mod.functions.items():
			if isinstance(func, relax.Function):
				updated_func = mutator.visit_expr(func)
				updated_func = relax.analysis.remove_all_unused(updated_func)
				mod.update_func(global_var, updated_func)

		return mod
