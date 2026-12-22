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

def _is_depthwise_conv2d(call: relax.Call) -> bool:
	"""The integer depthwise convolutions (one input channel per output
	channel) that the CPU computes, see _pack_depthwise."""
	return (
		isinstance(call, relax.Call) and getattr(call.op, "name", "") == "relax.nn.conv2d"
		and call.attrs["out_dtype"] == "int32"
		and call.args[0].struct_info.dtype == "int8" and isinstance(call.args[1], relax.Constant)
		and str(call.attrs["data_layout"]) == "NCHW" and str(call.attrs["kernel_layout"]) == "OIHW"
		and call.args[1].data.shape[1] == 1 and int(call.attrs["groups"]) == call.args[1].data.shape[0]
	)

def _pad_conv_channels(func: relax.Function, cfactor: int) -> relax.Function:
	"""Pads the input and output channels of the VTA convolutions to a
	multiple of cfactor (with zero weights), carries the padding of the output
	through the element-wise operators that follow (padding their per-channel
	constants) and slices it away before any other operator, except a VTA
	convolution that takes it as is. ConvertLayout can then pack them."""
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
			in_pad, out_pad = (-in_channels) % cfactor, (-out_channels) % cfactor
			if in_pad or out_pad:
				if in_pad:
					# The padded input channels meet zero weights, their
					# values do not matter: the output of a padded convolution
					# is used as is, any other input is padded with zeros (e.g.
					# ShuffleNet's 58 channels coming out of the channel
					# shuffle and the depthwise convolutions).
					if args[0] not in orig_channels:
						args[0] = bb.emit(relax.op.nn.pad(args[0], [0, 0, 0, in_pad, 0, 0, 0, 0]))
				else:
					assert args[0] not in orig_channels
				w = numpy.pad(w, [(0, out_pad), (0, in_pad), (0, 0), (0, 0)])
				args[1] = relax.const(w)
				call = relax.Call(value.op, args, value.attrs, value.sinfo_args)
				return call, (out_channels if out_pad else None)
		if _is_depthwise_conv2d(value):
			# Padded like the VTA convolutions (zero weights), so that it can
			# be computed in the packed layout (_pack_depthwise), e.g.
			# ShuffleNet's 58, 116 and 232 channels.
			w = value.args[1].data.numpy()
			channels = w.shape[0]
			pad = (-channels) % cfactor
			if pad:
				if args[0] not in orig_channels:
					args[0] = bb.emit(relax.op.nn.pad(args[0], [0, 0, 0, pad, 0, 0, 0, 0]))
				attrs = value.attrs
				call = relax.op.nn.conv2d(args[0], relax.const(numpy.pad(w, [(0, pad), (0, 0), (0, 0), (0, 0)])),
					attrs.strides, attrs.padding, attrs.dilation, channels + pad,
					attrs.data_layout, attrs.kernel_layout, attrs.out_layout, attrs.out_dtype)
				return call, channels
		if (getattr(value.op, "name", "") == "relax.nn.pad" and args[0] in orig_channels
			and [int(p) for p in value.attrs.pad_width][:4] == [0, 0, 0, 0]):
			# A spatial padding (e.g. of a depthwise convolution) keeps the
			# padded channels.
			return relax.Call(value.op, args, value.attrs, value.sinfo_args), orig_channels[args[0]]
		padded = {orig_channels[a] for a in args if isinstance(a, relax.Var) and a in orig_channels}
		if getattr(value.op, "name", "") in _PACKED_ELEMWISE_OPS and len(padded) == 1:
			channels = padded.pop()
			full = channels + (-channels) % cfactor
			new_args = [pad_const(a, channels) if isinstance(a, relax.Constant) else a for a in args]
			# Every operand must now broadcast with the padded channels.
			if all(
				(isinstance(a, relax.Var) and a in orig_channels)
				# e.g. the PrimValue bounds of relax.clip
				or not isinstance(a.struct_info, relax.TensorStructInfo)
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
					if isinstance(binding, relax.MatchCast):
						# e.g. the symbolic k of TopK (frontend.onnx.TopK).
						new_var = bb.match_cast(unpad(sub(binding.value)), binding.struct_info,
							name_hint=binding.var.name_hint)
						if not isinstance(binding.var, relax.DataflowVar):
							new_var = bb.emit_output(new_var, name_hint=binding.var.name_hint)
						remap[binding.var] = new_var
						continue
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

def _pack_depthwise(func: relax.Function, cfactor: int) -> relax.Function:
	"""ConvertLayout leaves the depthwise convolutions in NCHW (their OIHW
	weights have one input channel, they can't be OIHW16o16i), between an
	unpack and a pack of the VTA layout (MobileNetV2):
	    pack(ew(... ew(conv2d(pad?(unpack(x)), w)))) (ew element-wise)
	is rewritten in the packed layout, with the weights in OIHW16o (the 16
	channels of a block contiguous):
	    ew(... ew(conv2d(pad?(x), w', data_layout=NCHW1n16c)))
	The channels must be a multiple of the block (ShuffleNet's are not, the
	unpack and pack stay)."""
	bindings, uses = {}, {}
	for block in func.body.blocks:
		for binding in block.bindings:
			if isinstance(binding, relax.VarBinding):
				bindings[binding.var] = binding.value
			for v in relax.analysis.free_vars(binding.value) if isinstance(binding.value, relax.Expr) else []:
				uses[v] = uses.get(v, 0) + 1
	for v in relax.analysis.free_vars(func.body.body):
		uses[v] = uses.get(v, 0) + 1

	def op_name(expr):
		value = bindings.get(expr) if isinstance(expr, relax.Var) else None
		return getattr(value.op, "name", "") if isinstance(value, relax.Call) else ""

	def rewriter(pack, _match):
		out_shape = _get_shape(pack)
		if len(out_shape) != 6 or len(_get_shape(pack.args[0])) != 4 or out_shape[5] != cfactor:
			return pack
		channels = out_shape[1] * cfactor
		# The element-wise operators, from the last one back to the convolution.
		ews, v = [], pack.args[0]
		while op_name(v) in _PACKED_ELEMWISE_OPS and uses.get(v) == 1:
			call = bindings[v]
			chain = [a for a in call.args if isinstance(a, relax.Var)]
			if len(chain) != 1:
				return pack
			ews.append(call)
			v = chain[0]
		if op_name(v) != "relax.nn.conv2d" or uses.get(v) != 1:
			return pack
		conv = bindings[v]
		w = conv.args[1]
		if (not isinstance(w, relax.Constant) or str(conv.attrs["data_layout"]) != "NCHW"
			or str(conv.attrs["kernel_layout"]) != "OIHW" or int(conv.attrs["groups"]) != channels
			or w.data.shape[:2] != (channels, 1)):
			return pack
		x, pad = conv.args[0], None
		if op_name(x) == "relax.nn.pad" and uses.get(x) == 1:
			pad = bindings[x]
			if [int(p) for p in pad.attrs.pad_width][:4] != [0, 0, 0, 0]:
				return pack
			x = pad.args[0]
		if op_name(x) != "relax.layout_transform" or len(_get_shape(bindings[x].args[0])) != 6:
			return pack
		x = bindings[x].args[0]
		if _get_shape(x)[1] * cfactor != channels:
			return pack

		def pack_const(c):
			if not isinstance(c, relax.Constant) or c.data.numpy().size == 1:
				return c # e.g. the PrimValue bounds of relax.clip
			v = c.data.numpy()
			if v.shape != (1, channels, 1, 1):
				return None
			return relax.const(v.reshape(1, channels // cfactor, 1, 1, 1, cfactor))

		if pad is not None:
			x = relax.op.nn.pad(x, [int(p) for p in pad.attrs.pad_width] + [0, 0, 0, 0],
				pad.attrs.pad_mode, pad.attrs.pad_value)
		wv = w.data.numpy()
		wv = wv.reshape(channels // cfactor, cfactor, 1, *wv.shape[2:]).transpose(0, 2, 3, 4, 1)
		attrs = conv.attrs
		res = relax.op.nn.conv2d(x, relax.const(numpy.ascontiguousarray(wv)),
			attrs.strides, attrs.padding, attrs.dilation, attrs.groups,
			data_layout="NCHW1n%dc" % cfactor, kernel_layout="OIHW%do" % cfactor,
			out_layout="NCHW1n%dc" % cfactor, out_dtype=attrs.out_dtype)
		for call in reversed(ews):
			args = [res if isinstance(a, relax.Var) else pack_const(a) for a in call.args]
			if any(a is None for a in args):
				return pack
			res = relax.Call(call.op, args, call.attrs, call.sinfo_args)
		return res

	pattern = relax.dpl.is_op("relax.layout_transform")(relax.dpl.wildcard())
	return relax.dpl.rewrite_call(pattern, rewriter, func)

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

def _static_shape(call: relax.Call) -> List[int]:
	"""The static output shape of the call, ValueError if it is symbolic."""
	return [int(s) for s in call.struct_info.shape]

def _reduce(f):
	def fold(call, x):
		axis = call.attrs.axis
		axis = None if axis is None else tuple(int(a) for a in axis)
		return f(x, axis=axis, keepdims=bool(call.attrs.keepdims))
	return fold

def _permute_dims(call, x):
	axes = call.attrs.axes
	return numpy.transpose(x, None if axes is None else [int(a) for a in axes])

# Operators folded with numpy: op name -> (indices of the tensor arguments,
# function of the call and of those arguments as numpy arrays). The result is
# cast to the dtype of the call.
_NUMPY_FOLDERS = {
	"relax.layout_transform": ((0,), lambda call, x: _layout_transform_numpy(x, call.attrs)),
	"relax.reshape":          ((0,), lambda call, x: x.reshape(_static_shape(call))),
	"relax.expand_dims":      ((0,), lambda call, x: x.reshape(_static_shape(call))),
	"relax.squeeze":          ((0,), lambda call, x: x.reshape(_static_shape(call))),
	"relax.broadcast_to":     ((0,), lambda call, x: numpy.broadcast_to(x, _static_shape(call))),
	"relax.permute_dims":     ((0,), _permute_dims),
	"relax.astype":           ((0,), lambda call, x: x),
	"relax.negative":         ((0,), lambda call, x: numpy.negative(x)),
	"relax.add":              ((0, 1), lambda call, x, y: numpy.add(x, y)),
	"relax.subtract":         ((0, 1), lambda call, x, y: numpy.subtract(x, y)),
	"relax.multiply":         ((0, 1), lambda call, x, y: numpy.multiply(x, y)),
	"relax.maximum":          ((0, 1), lambda call, x, y: numpy.maximum(x, y)),
	"relax.minimum":          ((0, 1), lambda call, x, y: numpy.minimum(x, y)),
	"relax.where":            ((0, 1, 2), lambda call, c, x, y: numpy.where(c, x, y)),
	"relax.sum":              ((0,), _reduce(numpy.sum)),
	"relax.max":              ((0,), _reduce(numpy.max)),
	"relax.min":              ((0,), _reduce(numpy.min)),
}

@relax.expr_functor.mutator
class _NumpyConstantFolder(relax.PyExprMutator):
	def visit_call_(self, call):
		call = super().visit_call_(call)
		if isinstance(call.op, ir.Op) and call.op.name == "relax.shape_to_tensor":
			# Folded from the struct info of its argument: upstream FoldConstant
			# crashes when the argument is a variable (e.g. bound to shape_of).
			sinfo = call.args[0].struct_info
			values = getattr(sinfo, "values", None)
			if values is not None and all(isinstance(v, tir.IntImm) for v in values):
				return relax.const(numpy.array([int(v) for v in values], "int64"), "int64")
			return call
		folder = _NUMPY_FOLDERS.get(call.op.name) if isinstance(call.op, ir.Op) else None
		if folder is None:
			return call
		tensor_args, fold = folder
		args = []
		for i in tensor_args:
			arg = call.args[i]
			if isinstance(arg, relax.Var):
				arg = self.lookup_binding(arg)
			if not isinstance(arg, relax.Constant):
				return call
			args.append(arg.data.numpy())
		try:
			res = fold(call, *args)
		except (ValueError, TypeError):
			return call
		dtype = call.struct_info.dtype
		# dtype passed explicitly: relax.const makes float64 arrays float32.
		return relax.const(numpy.asarray(res).astype(dtype), dtype)

def _fold_constants_numpy(mod: tvm.IRModule) -> tvm.IRModule:
	folder = _NumpyConstantFolder(mod)
	for g_var, func in mod.functions_items():
		if isinstance(func, relax.Function):
			folder.builder_.update_func(g_var, folder.visit_expr(func))
	mod = folder.builder_.get()
	return relax.transform.DeadCodeElimination()(mod)

def _remove_fold_constant_leftovers(mod: tvm.IRModule) -> tvm.IRModule:
	"""Upstream FoldConstant legalizes the operators to try to fold them and
	the legalization of dynamic_strided_slice (e.g. TopK in SSD) emits a call
	to a shape function, its tensor_to_shape and a match_cast of the shape
	(with a new symbolic variable) even when nothing is folded. The shape
	function is never added to the module (FuseOps then fails) and every run
	adds symbolic variables with the same name (ConvertLayout then fails).
	They are unused: remove them."""
	defined = set(mod.get_global_vars())

	def is_leftover(binding) -> bool:
		if isinstance(binding, relax.MatchCast):
			return isinstance(binding.struct_info, relax.ShapeStructInfo)
		value = binding.value
		if not isinstance(value, relax.Call) or not isinstance(value.op, ir.Op):
			return False
		if value.op.name == "relax.tensor_to_shape":
			return True
		return (value.op.name == "relax.call_tir" and isinstance(value.args[0], ir.GlobalVar)
			and value.args[0] not in defined)

	for g_var, func in list(mod.functions_items()):
		if not isinstance(func, relax.Function) or not isinstance(func.body, relax.SeqExpr):
			continue
		blocks = list(func.body.blocks)
		changed = True
		while changed:
			changed = False
			used = set(relax.analysis.free_vars(func.body.body))
			for block in blocks:
				for binding in block.bindings:
					used.update(relax.analysis.free_vars(binding.value))
			new_blocks = []
			for block in blocks:
				bindings = [b for b in block.bindings if not (is_leftover(b) and b.var not in used)]
				changed |= len(bindings) != len(block.bindings)
				make = relax.DataflowBlock if isinstance(block, relax.DataflowBlock) else relax.BindingBlock
				new_blocks.append(make(bindings))
			blocks = new_blocks
		body = relax.SeqExpr(blocks, func.body.body)
		mod[g_var] = relax.Function(func.params, body, func.ret_struct_info, func.is_pure, func.attrs)
	return mod

@ir.transform.module_pass(opt_level=0)
class FoldConstant:
	"""relax.transform.FoldConstant without the leftovers of the operators it
	could not fold (see _remove_fold_constant_leftovers)."""
	def transform_module(self, mod: ir.IRModule, _ctx: ir.transform.PassContext) -> ir.IRModule:
		return _remove_fold_constant_leftovers(relax.transform.FoldConstant()(mod))

@ir.transform.module_pass(opt_level=0)
class FoldConstantNumpy:
	"""Folds the operators of _NUMPY_FOLDERS on constants with numpy (e.g. the
	packing of the weights, the reshape of the biases and the zero point
	corrections of LowerQNNOps). Run it before relax.transform.FoldConstant,
	which would fold them too but compiles a kernel with LLVM for every
	distinct shape (~3-12 s each, ~700 s for MobileNetV2) just to run it once."""
	def transform_module(self, mod: ir.IRModule, _ctx: ir.transform.PassContext) -> ir.IRModule:
		return _fold_constants_numpy(mod)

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
	  * convolutions whose input or output channels are not a multiple of
	    the block are not converted, they are padded with zero weights first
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
		for g_var, func in mod.functions_items():
			if isinstance(func, relax.Function):
				mod.update_func(g_var, _pack_depthwise(func, c))
		mod = relax.transform.DeadCodeElimination()(mod)
		return _fold_constants_numpy(mod)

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

# Operators that only move elements or take their maximum: they commute with
# quantization, which is element by element and monotone.
_QDQ_MOVABLE = {
	"relax.reshape", "relax.squeeze", "relax.expand_dims", "relax.flatten",
	"relax.permute_dims", "relax.concat", "relax.nn.max_pool2d",
}

# Operators that read only the shape (and possibly the type) of some of their
# arguments, not their values: for each one the indices of these arguments. A
# dequantization there is useless (e.g. the Dequantize -> Shape of the flatten
# exported by PyTorch, ONNX Shape takes a tensor).
_METADATA_ONLY_ARGS = {
	"relax.shape_of": (0,),
	"relax.zeros_like": (0,),
	"relax.ones_like": (0,),
	"relax.full_like": (0,),
	"relax.collapse_sum_like": (1,),
}

def _is_op(e: relax.Expr, *names: str) -> bool:
	return isinstance(e, relax.Call) and isinstance(e.op, ir.Op) and e.op.name in names

def _channel_axis(qdq: relax.Call) -> int:
	"""The axis of a per channel quantize/dequantize, None if per tensor."""
	if qdq.args[1].data.numpy().size == 1:
		return None
	return int(qdq.attrs.axis) % qdq.args[0].struct_info.ndim

def _constant_qparams(qdq: relax.Call) -> bool:
	return all(isinstance(p, relax.Constant) for p in qdq.args[1:])

def _same_qparams(a: relax.Call, b: relax.Call) -> bool:
	"""a and b (quantize or dequantize) have the same constant parameters."""
	return _constant_qparams(a) and _constant_qparams(b) and ir.structural_equal(a.args[1:], b.args[1:]) and _channel_axis(a) == _channel_axis(b)

def _data_args(f: relax.Call) -> List[relax.Expr]:
	return list(f.args[0].fields) if isinstance(f.args[0], relax.Tuple) else [f.args[0]]

def _with_data_args(f: relax.Call, args: List[relax.Expr]) -> relax.Call:
	data = relax.Tuple(args) if isinstance(f.args[0], relax.Tuple) else args[0]
	return relax.Call(f.op, [data, *f.args[1:]], f.attrs, f.sinfo_args)

def _moved_axis(f: relax.Call, qdq: relax.Call, hoist: bool) -> int:
	"""The axis of qdq once hoisted above f (or sunk below it), None if they
	do not commute."""
	if f.op.name == "relax.nn.max_pool2d" and (qdq.args[1].data.numpy() <= 0).any():
		return None
	axis = _channel_axis(qdq)
	if axis is None:
		# Per tensor the axis means nothing, but it is kept for CSE.
		ndim = (_data_args(f)[0] if hoist else f).struct_info.ndim
		return int(qdq.attrs.axis) if -ndim <= int(qdq.attrs.axis) < ndim else -1
	if f.op.name == "relax.permute_dims":
		ndim = f.struct_info.ndim
		axes = [int(a) % ndim for a in f.attrs.axes] if f.attrs.axes is not None else list(range(ndim))[::-1]
		return axes[axis] if hoist else axes.index(axis)
	if f.op.name == "relax.concat" and axis != int(f.attrs.axis) % f.struct_info.ndim:
		return axis
	if f.op.name == "relax.nn.max_pool2d" and f.attrs.layout == f.attrs.out_layout \
			and axis == f.attrs.layout.index("C"):
		return axis
	return None

def _per_tensor_qparams(qdq: relax.Call) -> bool:
	return _constant_qparams(qdq) and _channel_axis(qdq) is None

def _is_qconcat(f: relax.Expr, value) -> bool:
	"""f is concat(d(x1, p1), ..., d(xn, pn)) with per tensor parameters,
	value gives the value bound to the arguments."""
	return _is_op(f, "relax.concat") and all(_is_op(d, "relax.dequantize") and _per_tensor_qparams(d)
		for d in map(value, _data_args(f)))

@relax.expr_functor.mutator
class _QDQPropagator(relax.PyExprMutator):
	"""One sweep of the rewrites of PropagateQDQ."""
	def _value(self, e: relax.Expr) -> relax.Expr:
		return self.lookup_binding(e) if isinstance(e, relax.Var) else e

	def visit_call_(self, call: relax.Call) -> relax.Expr:
		call = super().visit_call_(call)
		if _is_op(call, "relax.quantize"):
			return self._hoist(call)
		if _is_op(call, *_QDQ_MOVABLE, *_METADATA_ONLY_ARGS):
			return self._sink(call)
		return call

	def _sink(self, f: relax.Call) -> relax.Expr:
		if f.op.name in _METADATA_ONLY_ARGS:
			return self._skip_metadata_dequantize(f)
		# F(d(x1, p), ..., d(xn, p)) -> d(F(x1, ..., xn), p), for activations
		# (the dequantizations of constants are for RewriteQDQPatterns).
		ds = [self._value(a) for a in _data_args(f)]
		if not all(_is_op(d, "relax.dequantize") and not isinstance(d.args[0], relax.Constant)
				and _same_qparams(d, ds[0]) for d in ds):
			return f
		axis = _moved_axis(f, ds[0], hoist=False)
		if axis is None:
			return f
		moved = self.builder_.emit(_with_data_args(f, [d.args[0] for d in ds]))
		return relax.op.dequantize(moved, *ds[0].args[1:], axis, ds[0].attrs.out_dtype)

	def _skip_metadata_dequantize(self, f: relax.Call) -> relax.Expr:
		# F(d(x, p)) -> F(x) when F reads only the shape of x (any p, the
		# dequantization keeps the shape). The *_like operators also take the
		# type of x when they have no dtype: the float one is made explicit.
		args = list(f.args)
		for i in _METADATA_ONLY_ARGS[f.op.name]:
			d = self._value(args[i])
			if _is_op(d, "relax.dequantize"):
				args[i] = d.args[0]
		if all(a.same_as(b) for a, b in zip(args, f.args)):
			return f
		name, dtype = f.op.name, f.struct_info.dtype if isinstance(f.struct_info, relax.TensorStructInfo) else None
		if name == "relax.shape_of":
			return relax.op.shape_of(args[0])
		if name == "relax.zeros_like":
			return relax.op.zeros_like(args[0], dtype)
		if name == "relax.ones_like":
			return relax.op.ones_like(args[0], dtype)
		if name == "relax.full_like":
			return relax.op.full_like(args[0], args[1], dtype)
		return relax.op.collapse_sum_like(*args)

	def _hoist(self, q: relax.Call) -> relax.Expr:
		x = self._value(q.args[0])
		# q(d(x, p), p) -> x
		if _is_op(x, "relax.dequantize") and _same_qparams(x, q) \
				and x.args[0].struct_info.dtype == q.attrs.out_dtype:
			return x.args[0]
		# q(F(x1, ..., xn), p) -> F(q(x1, p), ..., q(xn, p)), but not
		# q(concat(d(x1, p1), ..., d(xn, pn)), p) which is a qnn.concat.
		if not _is_op(x, *_QDQ_MOVABLE) or not _constant_qparams(q) or _is_qconcat(x, self._value):
			return q
		axis = _moved_axis(x, q, hoist=True)
		if axis is None:
			return q
		return _with_data_args(x, [self.builder_.emit(relax.op.quantize(a, *q.args[1:], axis, q.attrs.out_dtype))
			for a in _data_args(x)])

@ir.transform.module_pass(opt_level=0)
class PropagateQDQ:
	"""Turns the Q(DQ) artifacts around data movement and max pooling (e.g.
	ShuffleNet's channel shuffle: Dequantize, Concat, Reshape, Transpose,
	Reshape, Quantize) into primitive ones for RewriteQDQPatterns, by
	rewriting until nothing changes:
	    F(d(x1, p), ..., d(xn, p)) -> d(F(x1, ..., xn), p)
	    q(F(x1, ..., xn), p)       -> F(q(x1, p), ..., q(xn, p))
	    q(d(x, p), p)              -> x
	    G(d(x, p))                 -> G(x)
	with F in _QDQ_MOVABLE and G an operator that reads only the shape of that
	argument (see _METADATA_ONLY_ARGS). Per channel parameters are moved only
	through a transposition (which moves their axis), a concatenation along
	another axis and a max pooling along C, and max pooling needs positive
	scales.
	CSE then merges the copies made by hoisting, e.g. q(cat(d(x), d(y)), p)
	and q(d(x), p) both give q(d(x), p)."""
	def transform_module(self, mod: ir.IRModule, _ctx: ir.transform.PassContext) -> ir.IRModule:
		while True:
			rewriter = _QDQPropagator(mod)
			for g_var, func in mod.functions_items():
				if isinstance(func, relax.Function):
					rewriter.builder_.update_func(g_var, relax.analysis.remove_all_unused(rewriter.visit_expr(func)))
			new = rewriter.builder_.get()
			if ir.structural_equal(new, mod):
				break
			mod = new
		# q(d(x, p), p) -> x leaves y = x bindings, later passes (e.g. the
		# channel padding of GraphPack) only see through calls.
		mod = relax.transform.CanonicalizeBindings()(mod)
		mod = relax.transform.EliminateCommonSubexpr()(mod)
		return relax.transform.DeadCodeElimination()(mod)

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

			res = self.builder_.emit(relax.op.dequantize(call.args[0], *quantize.args[1:], axis=quantize.attrs.axis))
			res = self.builder_.emit(relax.op.nn.max_pool2d(res, **to_dict(call.attrs)))
			res = self.builder_.emit(relax.op.quantize(res, *quantize.args[1:], **to_dict(quantize.attrs)))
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

def _simplify_ring(func: relax.Function) -> relax.Function:
	"""x + 0, 0 + x, x - 0, 0 - x, x * 1, 1 * x, x * 0 and 0 * x with x not a
	constant (relax has no such simplification, FoldConstant needs all the
	arguments constant). x is returned only if it has the struct info of the
	call (shape and dtype), so a constant that broadcasts x to a larger shape
	is kept. x * 0 becomes a zeros of the shape of the call."""
	const = relax.dpl.is_const()
	var = relax.dpl.wildcard()
	ops = {name: relax.dpl.is_op(name) for name in ("relax.add", "relax.subtract", "relax.multiply")}
	pattern = None
	for op in ops.values():
		p = op(const, var) | op(var, const)
		pattern = p if pattern is None else pattern | p

	def rewriter(call: relax.Call, matches) -> relax.Expr:
		c, x = matches[const], matches[var]
		if isinstance(x, relax.Constant):
			return call # FoldConstant's job.
		c_np = c.data.numpy()
		all_zero, all_one = bool((c_np == 0).all()), bool((c_np == 1).all())
		# Which side the constant is on (x may be matched through a binding,
		# so it is not necessarily the argument itself).
		def is_c(arg) -> bool:
			return arg.same_as(c) or isinstance(arg, relax.Constant)
		if is_c(call.args[1]) and not is_c(call.args[0]):
			const_first = False
		elif is_c(call.args[0]) and not is_c(call.args[1]):
			const_first = True
		else:
			return call

		def same_sinfo(e: relax.Expr) -> bool:
			return ir.structural_equal(e.struct_info, call.struct_info)

		name = call.op.name
		if name == "relax.add" and all_zero and same_sinfo(x):
			return x
		if name == "relax.subtract" and all_zero and same_sinfo(x):
			return relax.op.negative(x) if const_first else x
		if name == "relax.multiply":
			if all_one and same_sinfo(x):
				return x
			if all_zero:
				# A zero of the shape of the result (c may be broadcast).
				# Note that for floats this ignores x being inf or NaN.
				if same_sinfo(c):
					return c
				sinfo = call.struct_info
				if isinstance(sinfo, relax.TensorStructInfo) and sinfo.shape is not None:
					return relax.op.zeros(sinfo.shape, sinfo.dtype)
		# TODO: division by one and shifts by zero.
		return call

	return relax.dpl.rewrite_call(pattern, rewriter, func)

@ir.transform.module_pass(opt_level=0)
class SimplifyRing:
	def transform_module(self, mod, ctx):
		mod = mod.clone()
		for global_var, func in list(mod.functions.items()):
			if isinstance(func, relax.Function):
				mod[global_var] = _simplify_ring(func)
		return mod

def _simplify_add_chain(func: relax.Function) -> relax.Function:
	"""(x + c1) + c2 -> x + (c1 + c2), with the constants on either side of
	each add (relax has no reassociation). rewrite_call repeats until nothing
	changes, so chains of any length end up with a single add. For floats
	this can change the rounding."""
	c1, c2, x = relax.dpl.is_const(), relax.dpl.is_const(), relax.dpl.wildcard()
	add = relax.dpl.is_op("relax.add")
	inner = add(c1, x) | add(x, c1)
	pattern = add(inner, c2) | add(c2, inner)

	def rewriter(call: relax.Call, matches) -> relax.Expr:
		if isinstance(matches[x], relax.Constant):
			return call # FoldConstant's job.
		dtype = call.struct_info.dtype
		c = matches[c1].data.numpy() + matches[c2].data.numpy()
		# Same dtype as the call, and the broadcast shape of x, c1 and c2 is
		# the one of the call.
		return relax.op.add(matches[x], relax.const(c.astype(dtype), dtype))

	return relax.dpl.rewrite_call(pattern, rewriter, func)

@ir.transform.module_pass(opt_level=0)
class AddChainSimplify:
	def transform_module(self, mod, ctx):
		mod = mod.clone()
		for global_var, func in list(mod.functions.items()):
			if isinstance(func, relax.Function):
				mod[global_var] = _simplify_add_chain(func)
		return mod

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

def _remove_relu(func: relax.Function) -> relax.Function:
	"""relu(astype(maximum(c, x))) with c <= 0 -> astype(maximum(0, x)): the
	clip of the requantization already removes the negative values relu would
	(c is the zero point clamp), so the relu is folded into it. x is kept only
	if maximum(0, x) has the shape of maximum(c, x) (c does not broadcast it)."""
	c, x = relax.dpl.is_const(), relax.dpl.wildcard()
	maximum = relax.dpl.is_op("relax.maximum")
	clip = maximum(c, x) | maximum(x, c)
	pattern = relax.dpl.is_op("relax.nn.relu")(relax.dpl.is_op("relax.astype")(clip))

	def rewriter(call: relax.Call, matches) -> relax.Expr:
		if not (matches[c].data.numpy() <= 0).all():
			return call
		data = matches[x]
		if not ir.structural_equal(data.struct_info.shape, call.struct_info.shape):
			return call
		res = relax.op.maximum(relax.const(0, data.struct_info.dtype), data)
		return relax.op.astype(res, call.struct_info.dtype)

	return relax.dpl.rewrite_call(pattern, rewriter, func)

@ir.transform.module_pass(opt_level=0)
class RemoveRelu:
	def transform_module(self, mod, ctx):
		mod = mod.clone()
		for global_var, func in list(mod.functions.items()):
			if isinstance(func, relax.Function):
				mod[global_var] = _remove_relu(func)
		return mod

def _rewrite_bidi_shift(func: relax.Function) -> relax.Function:
	"""where(s >= 0, x >> s, x << -s) -> bidi_shift(x, s) (also with > and
	the comparison written as 0 <= s or 0 < s; with s = 0 both branches are x).
	"""
	x, s, zero = relax.dpl.wildcard(), relax.dpl.is_const(), relax.dpl.is_const()
	op = relax.dpl.is_op
	positive = ((op("relax.greater_equal") | op("relax.greater"))(s, zero)
		| (op("relax.less_equal") | op("relax.less"))(zero, s))
	pattern = op("relax.where")(positive, op("relax.right_shift")(x, s),
		op("relax.left_shift")(x, op("relax.negative")(s)))

	def rewriter(call: relax.Call, matches) -> relax.Expr:
		if not (matches[zero].data.numpy() == 0).all():
			return call
		# Same struct info as the where: the dtype of x and the broadcast
		# shape of x and s.
		return vtar_relax.op.bidi_shift(matches[x], matches[s])

	return relax.dpl.rewrite_call(pattern, rewriter, func)

@ir.transform.module_pass(opt_level=0)
class RewriteBidiShift:
	def transform_module(self, mod, ctx):
		mod = mod.clone()
		for global_var, func in list(mod.functions.items()):
			if isinstance(func, relax.Function):
				mod[global_var] = _rewrite_bidi_shift(func)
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
	"relax.qnn.mean": ((1, 0), (3, None)),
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

		# ONNX ReduceMean between a DequantizeLinear and a QuantizeLinear (the
		# global average pooling of ShuffleNet).
		qmean_x = relax.dpl.wildcard()
		qmean_x_s = relax.dpl.is_const()
		qmean_x_zp = relax.dpl.is_const()
		qmean_y_s = relax.dpl.is_const()
		qmean_y_zp = relax.dpl.is_const()
		qmean_mean = relax.dpl.is_op("relax.mean")(
			relax.dpl.is_op("relax.dequantize")(qmean_x, qmean_x_s, qmean_x_zp)
		)
		qmean = relax.dpl.is_op("relax.quantize")(qmean_mean, qmean_y_s, qmean_y_zp)

		# A single pattern must be used in this case because if this is
		# splitted in two passes of relax.dpl.rewrite_call (or using
		# relax.transform.FuseOpsByPattern with two different patterns) there
		# are some dequantize which have out degree 2 i.e are used by more than
		# one node after. If two patterns are used the dequantize node are
		# removed by the first and the second one can't use it.
		pattern = qadd | qconv2d | qmean

		def rewriter(call: relax.Call, match_map: ir.Map) -> relax.Expr:
			def tensor_zp(tensor, zp):
				return int_zero_point(match_map[zp], match_map[tensor].struct_info.dtype)
			def output_zp(quantize, zp):
				return int_zero_point(match_map[zp], str(match_map[quantize].attrs.out_dtype))
			if qadd in match_map:
				res = vtar_relax.op.qnn.add(
					match_map[qadd_a], match_map[qadd_a_s], tensor_zp(qadd_a, qadd_a_zp),
					match_map[qadd_b], match_map[qadd_b_s], tensor_zp(qadd_b, qadd_b_zp),
					match_map[qadd_c_s], output_zp(qadd, qadd_c_zp),
				)
				if qadd_relu in match_map:
					res = relax.op.nn.relu(res)
				return res
			elif qmean in match_map:
				# Per tensor parameters only (the lowering requantizes with a
				# single multiplier).
				if any(match_map[p].data.numpy().size != 1
						for p in (qmean_x_s, qmean_x_zp, qmean_y_s, qmean_y_zp)):
					return call
				attrs = match_map[qmean_mean].attrs
				axis = None if attrs.axis is None else [int(a) for a in attrs.axis]
				return vtar_relax.op.qnn.mean(
					match_map[qmean_x], match_map[qmean_x_s], tensor_zp(qmean_x, qmean_x_zp),
					match_map[qmean_y_s], output_zp(qmean, qmean_y_zp),
					axis=axis, keepdims=bool(attrs.keepdims),
				)
			else:
				args = [
					match_map[qconv2d_x], match_map[qconv2d_x_s], tensor_zp(qconv2d_x, qconv2d_x_zp),
					match_map[qconv2d_w], match_map[qconv2d_w_s], tensor_zp(qconv2d_w, qconv2d_w_zp),
					match_map[qconv2d_y_s], output_zp(qconv2d, qconv2d_y_zp),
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
				# Since TVM 0.23 the attributes are not a dict anymore.
				attrs = match_map[qconv2d_conv].attrs
				new_attrs = {k: getattr(attrs, k) for k in ("strides", "padding", "dilation",
					"groups", "data_layout", "kernel_layout", "out_layout")}
				res = vtar_relax.op.qnn.conv2d(*args, **new_attrs)
				if qconv2d_relu in match_map:
					res = relax.op.nn.relu(res)
				return res

		for global_var, func in mod.functions.items():
			if isinstance(func, relax.Function):
				new_func = relax.dpl.rewrite_call(pattern, rewriter, func)
				new_func = relax.analysis.remove_all_unused(new_func)
				mod.update_func(global_var, new_func)

		# The concatenation has any number of inputs, which the patterns
		# cannot match.
		rewriter = _QConcatRewriter(mod)
		for global_var, func in mod.functions_items():
			if isinstance(func, relax.Function):
				func = relax.analysis.remove_all_unused(rewriter.visit_expr(func))
				rewriter.builder_.update_func(global_var, func)
		return rewriter.builder_.get()

@relax.expr_functor.mutator
class _QConcatRewriter(relax.PyExprMutator):
	"""q(concat(d(x1, p1), ..., d(xn, pn)), p) -> qnn.concat, per tensor."""
	def _value(self, e: relax.Expr) -> relax.Expr:
		return self.lookup_binding(e) if isinstance(e, relax.Var) else e

	def visit_call_(self, call: relax.Call) -> relax.Expr:
		call = super().visit_call_(call)
		if not _is_op(call, "relax.quantize") or not _per_tensor_qparams(call):
			return call
		cat = self._value(call.args[0])
		if not _is_qconcat(cat, self._value):
			return call
		ds = [self._value(a) for a in _data_args(cat)]
		return vtar_relax.op.qnn.concat(
			[d.args[0] for d in ds], [d.args[1] for d in ds],
			[int_zero_point(d.args[2], d.args[0].struct_info.dtype) for d in ds],
			call.args[1], int_zero_point(call.args[2], call.attrs.out_dtype),
			axis=int(cat.attrs.axis),
		)

def clamp(data: relax.Expr, min, max) -> relax.Expr:
	res = relax.op.minimum(data, relax.const(max))
	res = relax.op.maximum(relax.const(min), res)
	return res

def const_astype(x: relax.Constant, dtype: str) -> relax.Constant:
	# TODO: check that conversion is safe to do
	# dtype passed explicitly: relax.const makes a float64 numpy scalar float32.
	return relax.const(numpy.asarray(x.data.numpy()).astype(dtype), dtype)

def int_range(dtype: str) -> Tuple[int, int]:
	return int(tir.min_value(dtype).value), int(tir.max_value(dtype).value)

def clamp_cast(x: relax.Expr, dtype: str, float_input: bool = True) -> relax.Expr:
	"""x (float32, or int32 if not float_input) saturated to the range of the
	integer dtype and cast to it."""
	lo, hi = int_range(dtype)
	if float_input:
		lo, hi = float(lo), float(hi)
	return clamp(x, lo, hi).astype(dtype)

def int_zero_point(zero_point: relax.Constant, dtype: str) -> relax.Constant:
	"""The zero point of relax.quantize and relax.dequantize (float16 for the
	types that are not int8, see frontend.onnx.qdq_zero_point) as an integer
	constant of the type of the quantized tensor."""
	if zero_point.struct_info.dtype == dtype:
		return zero_point
	return const_astype(zero_point, dtype)

def requantize(s: relax.Constant, x: relax.Expr, z: relax.Constant) -> relax.Expr:
	"""round(s*x) + z, saturated to the type of z (the quantized output)."""
	res = x
	if not (s.data.numpy() == 1).all():
		res *= s
	# Rounded before adding the zero point, like onnxruntime: with the halves
	# rounded to even an odd zero point would flip the ties.
	res = round_half_to_even(res)
	if not (z.data.numpy() == 0).all():
		res += const_astype(z, "float32")
	return clamp_cast(res, z.struct_info.dtype)

def round_half_to_even(x: relax.Expr) -> relax.Expr:
	"""Rounds like ONNX QuantizeLinear (and onnxruntime): relax.op.round rounds
	the halves away from zero, which on the exact float products of the
	requantization differs by one step often enough to drift in deep models
	(MobileNetV2)."""
	# Only float arithmetic (no boolean tensors, which GraphPack cannot pack):
	# tie and odd are 0 or 1, and a tie rounded to an odd number is moved back
	# by one towards zero.
	r = relax.op.round(x)
	half = relax.const(0.5, "float32")
	tie = relax.const(1.0, "float32") - relax.op.sign(relax.op.abs(relax.op.abs(r - x) - half))
	odd = relax.op.floor_mod(r, relax.const(2.0, "float32"))
	return r - tie * odd * relax.op.sign(x)

# Maximum right shift of a single VTA ALU SHR instruction (the shift amount is
# a signed VTA_LOG_ACC_WIDTH = 5 bit number in the hardware).
MAX_ALU_SHIFT = 15

def reshape_if_needed(x: relax.Constant, shape: Tuple[int, int, int, int]) -> relax.Constant:
	x_np = x.data.numpy()
	# FIXME: GrapPhack breaks if scalar are reshaped to (1, 1, 1, 1)...
	res = relax.const(x_np.reshape(shape)) if x_np.shape else x
	return res

def uint8_to_int8_expr(x: relax.Expr) -> relax.Expr:
	"""The uint8 x as the int8 x - 128: with the zero point shifted too the
	quantized value q - z does not change."""
	return (x.astype("int32") - relax.const(128, "int32")).astype("int8")

def int8_to_uint8_expr(x: relax.Expr) -> relax.Expr:
	"""The inverse of uint8_to_int8_expr."""
	return (x.astype("int32") + relax.const(128, "int32")).astype("uint8")

def _shifted_zero_point(zero_point: relax.Constant) -> relax.Constant:
	return relax.const(zero_point.data.numpy().astype(numpy.int32) - 128, "int8")

# For each qnn operator the (tensor, zero point) argument pairs of its inputs
# and the argument of the zero point of its output.
_QNN_ZERO_POINT_ARGS = {
	"relax.qnn.conv2d": (((0, 2), (3, 5)), 7),
	"relax.qnn.linear": (((0, 2), (3, 5)), 7),
	"relax.qnn.add": (((0, 2), (3, 5)), 7),
	"relax.qnn.avg_pool2d": (((0, 2),), 4),
	"relax.qnn.mean": (((0, 2),), 4),
}

@relax.expr_functor.mutator
class _QNNUint8ToInt8Mutator(relax.PyExprMutator):
	def _call_of(self, var: relax.Expr, op_name: str) -> relax.Call | None:
		if not isinstance(var, relax.Var):
			return None
		value = self.lookup_binding(var)
		if isinstance(value, relax.Call) and getattr(value.op, "name", "") == op_name:
			return value
		return None

	def _int8_source(self, x: relax.Expr) -> relax.Expr | None:
		"""v if x is int8_to_uint8_expr(v)."""
		cast = self._call_of(x, "relax.astype")
		add = self._call_of(cast.args[0], "relax.add") if cast is not None else None
		if add is None or not isinstance(add.args[1], relax.Constant) or add.args[1].data.numpy().tolist() != 128:
			return None
		widen = self._call_of(add.args[0], "relax.astype")
		if widen is None or widen.args[0].struct_info.dtype != "int8":
			return None
		return widen.args[0]

	def _to_int8(self, x: relax.Expr) -> relax.Expr:
		if isinstance(x, relax.Constant):
			return relax.const((x.data.numpy().astype(numpy.int16) - 128).astype(numpy.int8), "int8")
		# The output of another qnn operator: the conversions cancel out.
		source = self._int8_source(x)
		if source is not None:
			return source
		# Quantized directly to int8.
		quantize = self._call_of(x, "relax.quantize")
		if quantize is not None:
			data, scale, zero_point = quantize.args
			return relax.op.quantize(data, scale, _shifted_zero_point(zero_point),
				axis=quantize.attrs.axis, out_dtype="int8")
		return uint8_to_int8_expr(x)

	def visit_call_(self, call: relax.Call) -> relax.Expr:
		op_name = getattr(call.op, "name", "")
		call = super().visit_call_(call)
		if op_name == "relax.dequantize":
			# Dequantized directly from int8.
			source = self._int8_source(call.args[0])
			if source is None:
				return call
			_, scale, zero_point = call.args
			return relax.op.dequantize(source, scale, _shifted_zero_point(zero_point),
				axis=call.attrs.axis, out_dtype=call.attrs.out_dtype)
		if op_name not in _QNN_ZERO_POINT_ARGS:
			return call
		inputs, output_zp = _QNN_ZERO_POINT_ARGS[op_name]
		args = list(call.args)
		changed = False
		for t_idx, zp_idx in inputs:
			if args[t_idx].struct_info.dtype == "uint8":
				args[t_idx] = self._to_int8(args[t_idx])
				args[zp_idx] = _shifted_zero_point(args[zp_idx])
				changed = True
		out_uint8 = args[output_zp].struct_info.dtype == "uint8"
		if out_uint8:
			args[output_zp] = _shifted_zero_point(args[output_zp])
			changed = True
		if not changed:
			return call
		res = relax.Call(call.op, args, call.attrs, call.sinfo_args)
		return int8_to_uint8_expr(res) if out_uint8 else res

@ir.transform.module_pass(opt_level=0)
class QNNUint8ToInt8:
	"""Computes the qnn operators on uint8 tensors with int8 ones (VTA only
	supports int8): the uint8 q with zero point z becomes the int8 q - 128 with
	zero point z - 128, which is exact since q - z does not change (and the
	uint8 saturation at 0, often an implicit ReLU, becomes the int8 one at
	-128). The outputs are converted back to uint8 for the other operators,
	the conversions between two qnn operators cancel out and the ones next to
	a quantize or dequantize are folded in them."""
	def transform_module(self, mod: ir.IRModule, _ctx: ir.transform.PassContext) -> ir.IRModule:
		mutator = _QNNUint8ToInt8Mutator(mod)
		for global_var, func in mod.functions.items():
			if isinstance(func, relax.Function):
				updated_func = mutator.visit_expr(func)
				updated_func = relax.analysis.remove_all_unused(updated_func)
				mutator.builder_.update_func(global_var, updated_func)
		return mutator.builder_.get()

@relax.expr_functor.mutator
class _LinearToConv2dMutator(relax.PyExprMutator):
	def _constant(self, expr: relax.Expr):
		"""The value of expr if it is a constant, or the transpose of one (the
		transB of QGemm), else None."""
		if isinstance(expr, relax.Var):
			expr = self.lookup_binding(expr)
		if isinstance(expr, relax.Constant):
			return expr.data.numpy()
		if (isinstance(expr, relax.Call) and getattr(expr.op, "name", "") == "relax.permute_dims"
				and expr.attrs.axes is None):
			value = self._constant(expr.args[0])
			return None if value is None else value.T
		return None

	def visit_call_(self, call: relax.Call) -> relax.Expr:
		call = super().visit_call_(call)
		if getattr(call.op, "name", "") != "relax.qnn.linear":
			return call
		x, x_s, x_zp, w, w_s, w_zp, y_s, y_zp = call.args[:8]
		w_value = self._constant(w)
		consts = [x_s, x_zp, w_s, w_zp, y_s, y_zp] + list(call.args[8:])
		x_sinfo = x.struct_info
		if (w_value is None or w_value.ndim != 2 or w_value.dtype != numpy.int8
				or x_sinfo.dtype != "int8" or x_sinfo.ndim != 2
				or not all(isinstance(c, relax.Constant) for c in consts)):
			return call
		(m, k), n = _get_shape(x), w_value.shape[1]
		# x (M, K) @ w (K, N) is the 1x1 convolution of x as (M, K, 1, 1) with
		# w.T as (N, K, 1, 1): a per-channel w_zp and w_s along N become per
		# output channel.
		x4 = self.builder_.emit(relax.op.reshape(x, (m, k, 1, 1)))
		w4 = relax.const(numpy.ascontiguousarray(w_value.T).reshape(n, k, 1, 1))
		args = [x4, x_s, x_zp, w4, w_s, w_zp, y_s, y_zp] + list(call.args[8:])
		conv = self.builder_.emit(vtar_relax.op.qnn.conv2d(*args))
		return relax.op.reshape(conv, (m, n))

@ir.transform.module_pass(opt_level=0)
class LinearToConv2d:
	"""Rewrites the int8 relax.qnn.linear with constant weights (the fully
	connected layers, ONNX QGemm and QLinearMatMul) as 1x1 relax.qnn.conv2d, so
	that they run on VTA like the convolutions (with the same integer-only
	requantization). On the CPU they are a plain matmul that reads the
	weights with a stride of N elements: 7.6 s for the first fully connected
	layer of VGG-16 (25088x4096) on the ZCU104.

	Run it after QNNUint8ToInt8 (VTA only supports int8) and before
	ReQuantize."""
	def transform_module(self, mod: ir.IRModule, _ctx: ir.transform.PassContext) -> ir.IRModule:
		mutator = _LinearToConv2dMutator(mod)
		for global_var, func in mod.functions.items():
			if isinstance(func, relax.Function):
				updated_func = mutator.visit_expr(func)
				updated_func = relax.analysis.remove_all_unused(updated_func)
				mutator.builder_.update_func(global_var, updated_func)
		return mutator.builder_.get()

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
			x = self.visit_expr(x)
			# VTA only supports int8 (see QNNUint8ToInt8), other types are
			# computed on the CPU.
			out_dtype = y_zp.struct_info.dtype
			def finish(res):
				return clamp_cast(res, out_dtype, float_input=False)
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

			# The output zero point is added before the shift, in the bias: one
			# ALU operation less per output (of the 5 left, which take most of
			# the time of the 1x1 convolutions with few input channels). It is
			# exact, since floor shifts commute with the multiples of 2**s:
			#   (r >> s) + zp == (r + (zp << s)) >> s
			#   (r << t) + zp == (r + (zp >> t)) << t   if 2**t divides zp
			# as long as the sum does not overflow int32, which is checked with
			# |r| <= 256*sum|w| (the input minus its zero point is in
			# [-255, 255]) plus the bias and the rounding term.
			fold_y_zp = False
			zp = y_zp.data.numpy().astype(numpy.int64).reshape(-1)
			if w_zp_zero and b.size != 0 and (zp != 0).any():
				s = -numpy.asarray(n, numpy.int64).reshape(-1)
				zp = numpy.broadcast_to(zp, b.shape)
				s = numpy.broadcast_to(s, b.shape)
				right, left = numpy.maximum(s, 0), numpy.maximum(-s, 0)
				adj = numpy.where(s >= 0, zp << right, zp >> left)
				exact = (s >= 0) | (zp % (1 << left) == 0)
				bound = (256 * numpy.abs(w.astype(numpy.int64)).sum(axis=(1, 2, 3))
					+ numpy.abs(b.astype(numpy.int64) + adj) + (1 << right))
				if exact.all() and (bound < 2**31).all():
					b = (b.astype(numpy.int64) + adj).astype(numpy.int32)
					fold_y_zp = True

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
				if not fold_y_zp and (y_zp.data.numpy() != 0).any():
					res += const_astype(y_zp, "int32")
				return finish(res)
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
			if not fold_y_zp and (y_zp.data.numpy() != 0).any():
				# The conditional reshape is needed because the dlight schedule is
				# fragile (also the transform that binds scalars does not recognize
				# tensors of shape (1, 1, 1, 1) as equivalent to scalars)
				res += const_astype(reshape_if_needed(y_zp, (1, -1, 1, 1)), "int32")
			return finish(res)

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

def _conv2d_of_ones_numpy(call: relax.Call, x: relax.Expr, kwargs: dict):
	"""A function of the (OIHW, constant) weights w that returns
	conv2d(ones_like(x), w) as an int32 numpy array, or None if the shapes are
	not static or the layouts are not NCHW/OIHW. With an input of ones every
	output is the sum of the weights inside the (padded) window, so the weights
	are summed over the input channels (whatever the groups are) and
	accumulated over the kernel positions on a padded mask of ones."""
	if (kwargs["data_layout"], kwargs["kernel_layout"], kwargs["out_layout"]) != ("NCHW", "OIHW", "NCHW"):
		return None
	if not isinstance(call.args[3], relax.Constant):
		return None
	try:
		_, _, h, w_ = [int(d) for d in x.struct_info.shape]
		_, _, oh, ow = [int(d) for d in call.struct_info.shape]
	except (TypeError, ValueError):
		return None
	sh, sw = kwargs["strides"]
	dh, dw = kwargs["dilation"]
	padding = list(kwargs["padding"])
	pt, pl, pb, pr = padding if len(padding) == 4 else padding * 2
	mask = numpy.zeros((h + pt + pb, w_ + pl + pr), numpy.int64)
	mask[pt:pt + h, pl:pl + w_] = 1

	def ones_conv(weights: numpy.ndarray) -> numpy.ndarray:
		wsum = weights.astype(numpy.int64).sum(axis=1) # (O, KH, KW)
		res = numpy.zeros((wsum.shape[0], oh, ow), numpy.int64)
		for kh in range(wsum.shape[1]):
			for kw in range(wsum.shape[2]):
				window = mask[kh*dh:kh*dh + (oh - 1)*sh + 1:sh, kw*dw:kw*dw + (ow - 1)*sw + 1:sw]
				res += wsum[:, kh, kw, None, None] * window[None]
		return res[None].astype(numpy.int32)
	return ones_conv

@relax.expr_functor.mutator
class LowerQNNOpsMutator(relax.PyExprMutator):
	def visit_call_(self, call: relax.Call) -> relax.Call:
		op_name = getattr(call.op, "name", "")
		if op_name in ("relax.qnn.conv2d", "relax.qnn.add", "relax.qnn.linear", "relax.qnn.avg_pool2d",
				"relax.qnn.concat", "relax.qnn.mean"):
			# The arguments may refer to variables that were re-bound by an
			# earlier rewrite, the lowering must use the new ones.
			call = self.builder_.normalize(
				relax.Call(call.op, [self.visit_expr(a) for a in call.args], call.attrs, call.sinfo_args))
		res = call
		if op_name == "relax.qnn.conv2d":
			(
				x, x_s, x_zp,
				w, w_s, w_zp,
				y_s, y_zp,
			) = call.args[:8]
			b = call.args[8] if len(call.args) == 9 else None

			kwargs = vtar_relax.op.qnn.conv2d_attrs_to_dict(call.attrs)
			kwargs["out_dtype"] = "int32"
			# In float32 like onnxruntime (x_s*w_s/y_s), in float64 the
			# multiplier can differ in the last bit and some outputs by one.
			m = relax.const(
				(x_s.data.numpy().astype("float32")
					* w_s.data.numpy().astype("float32"))
				/ y_s.data.numpy().astype("float32"),
				dtype="float32"
			)
			x_ones = relax.op.ones_like(x)
			w_ones = relax.op.ones_like(w)
			x_zp_int = reshape_if_needed(const_astype(x_zp, "int32"), (1, -1, 1, 1))
			w_zp_int = reshape_if_needed(const_astype(w_zp, "int32"), (1, -1, 1, 1))

			x_zp_zero = (x_zp.data.numpy() == 0).all()
			w_zp_zero = (w_zp.data.numpy() == 0).all()

			# conv2d(ones_like(x), ...) depends only on the weights: with static
			# shapes compute it with numpy, upstream FoldConstant would compile
			# three LLVM kernels per convolution to fold it (~10 s).
			ones_conv = _conv2d_of_ones_numpy(call, x, kwargs)
			res = relax.op.nn.conv2d(x, w, **kwargs)
			if not x_zp_zero:
				if ones_conv is not None:
					res -= relax.const(x_zp_int.data.numpy() * ones_conv(w.data.numpy()))
				else:
					res -= x_zp_int*relax.op.nn.conv2d(x_ones, w, **kwargs)
			if not w_zp_zero:
				res -= w_zp_int*relax.op.nn.conv2d(x, w_ones, **kwargs)
			if not x_zp_zero and not w_zp_zero:
				if ones_conv is not None:
					res += relax.const(x_zp_int.data.numpy() * w_zp_int.data.numpy()
						* ones_conv(numpy.ones(w.data.numpy().shape, "int32")))
				else:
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
			# In float32 and with the zero point added before rounding, like
			# onnxruntime. Its x86 kernel uses fused multiply-adds on the uint8
			# values, so a near tie can still round differently (EfficientNet-
			# Lite4 has 1 such output in 100k in its first QLinearAdd).
			c_s_float = c_s.data.numpy().astype("float32")
			a_m_float = a_s.data.numpy().astype("float32") / c_s_float
			b_m_float = b_s.data.numpy().astype("float32") / c_s_float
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
			if not (c_zp.data.numpy() == 0).all():
				res += const_astype(c_zp, "float32")
			res = round_half_to_even(res)
			res = clamp_cast(res, c_zp.struct_info.dtype)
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
			# x is (M, K) and w is (K, N): a per-channel w_zp is along N.
			x_zp_int = const_astype(x_zp, "int32")
			w_zp_int = reshape_if_needed(const_astype(w_zp, "int32"), (1, -1))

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
			# The average is taken in float32 (like the multiplier of the
			# requantization): an int32 average truncates and biases every
			# output by up to one input step (amplified by m), e.g. in
			# SqueezeNet's global average pool.
			res = x.astype("int32")
			if (x_zp.data.numpy() != 0).any():
				res -= reshape_if_needed(const_astype(x_zp, "int32"), (1, -1, 1, 1))
			res = relax.op.nn.avg_pool2d(
				data=res.astype("float32"),
				**vtar_relax.op.qnn.avg_pool2d_attrs_to_dict(call.attrs)
			)
			res = requantize(
				reshape_if_needed(m, (1, -1, 1, 1)),
				res,
				reshape_if_needed(y_zp, (1, -1, 1, 1))
			)
		elif op_name == "relax.qnn.mean":
			x, x_s, x_zp, y_s, y_zp = call.args
			axis = call.attrs["axis"]
			axis = list(range(len(x.struct_info.shape))) if axis is None else [int(a) for a in axis]
			n = 1
			for a in axis:
				n *= int(list(x.struct_info.shape.values)[a])
			# The sum is exact in int32, the division by n is in the multiplier
			# of the requantization: round(x_s/y_s * sum(x - x_zp)/n) + y_zp.
			res = relax.op.sum(x.astype("int32"), axis, bool(call.attrs["keepdims"]))
			if (x_zp.data.numpy() != 0).any():
				res -= relax.const(n * int(x_zp.data.numpy().reshape(())), "int32")
			m = numpy.float64(x_s.data.numpy().reshape(())) / numpy.float64(y_s.data.numpy().reshape(())) / n
			res = requantize(relax.const(numpy.float32(m)), res.astype("float32"), y_zp)
		elif op_name == "relax.qnn.concat":
			xs, x_ss, x_zps, y_s, y_zp = call.args
			def requantized(x, x_s, x_zp):
				if _same_const(x_s, y_s) and _same_const(x_zp, y_zp):
					return x
				res = x.astype("float32")
				if (x_zp.data.numpy() != 0).any():
					res -= const_astype(x_zp, "float32")
				return requantize(relax.const(x_s.data.numpy()/y_s.data.numpy()), res, y_zp)
			res = relax.op.concat([requantized(*a) for a in zip(xs.fields, x_ss.fields, x_zps.fields)],
				axis=int(call.attrs["axis"]))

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
