import tvm
from tvm import relax
from tvm import tir
from tvm import topi

import vtar.topi

import re
import copy


# relax.BlockBuilder.call_te transforms relax.Var in te.Tensor allowing easy use
# of topi operations.

def customize_legalize_conv2d(bb: relax.BlockBuilder, call: relax.Call) -> relax.Expr:
	data = call.args[0]
	kernel = call.args[1]
	strides = topi.utils.get_const_tuple(call.attrs.strides)
	padding = topi.utils.get_const_tuple(call.attrs.padding)
	dilation = topi.utils.get_const_tuple(call.attrs.dilation)
	layout = call.attrs.data_layout
	out_dtype = call.attrs.out_dtype
	if out_dtype is None or str(out_dtype) in ("", "void"):
		out_dtype = call.struct_info.dtype
	# for conv2d
	kernel_layout = call.attrs.kernel_layout
	# For conv2d_NCHWnc
	out_layout = call.attrs.out_layout
	groups = int(call.attrs.groups)

	if groups != 1 and re.match("^NCHW1n\\d+c$", layout) and re.match("^OIHW\\d+o$", kernel_layout):
		# The depthwise convolutions packed by GraphPack (_pack_depthwise),
		# computed in the packed layout on the CPU: the channels of a block
		# are contiguous in the input, the weights and the output.
		def depthwise_conv2d_nchwc(data, kernel):
			pt, pl, pb, pr = topi.nn.get_pad_tuple(padding, (kernel.shape[2], kernel.shape[3]))
			if pt or pl or pb or pr:
				data = topi.nn.pad(data, [0, 0, pt, pl, 0, 0], [0, 0, pb, pr, 0, 0])
			n, cb, h, w, bn, bc = data.shape
			_, _, kh, kw, _ = kernel.shape
			(sh, sw), (dh, dw) = strides, dilation
			oh = (h - (kh - 1) * dh - 1) // sh + 1
			ow = (w - (kw - 1) * dw - 1) // sw + 1
			ry = tvm.te.reduce_axis((0, kh), name="ry")
			rx = tvm.te.reduce_axis((0, kw), name="rx")
			return tvm.te.compute(
				(n, cb, oh, ow, bn, bc),
				lambda i, c, y, x, b, k: tvm.te.sum(
					data[i, c, y * sh + ry * dh, x * sw + rx * dw, b, k].astype(out_dtype)
					* kernel[c, 0, ry, rx, k].astype(out_dtype),
					axis=[ry, rx]),
				name="depthwise_conv2d_nchwc")
		res = bb.call_te(depthwise_conv2d_nchwc, data, kernel, primfunc_name_hint="depthwise_conv2d")
	elif groups != 1:
		# Grouped and depthwise convolutions (VTA does not run them). GraphPack
		# packs them like the others (e.g. CaffeNet), they are unpacked to
		# NCHW for the computation.
		def group_conv2d(data, kernel):
			if layout != "NCHW":
				data = topi.layout_transform(data, layout, "NCHW")
			if kernel_layout != "OIHW":
				kernel = topi.layout_transform(kernel, kernel_layout, "OIHW")
			res = topi.nn.group_conv2d_nchw(data, kernel, strides, padding, dilation, groups, out_dtype)
			out = out_layout if out_layout else layout
			return res if out == "NCHW" else topi.layout_transform(res, "NCHW", out)
		res = bb.call_te(group_conv2d, data, kernel, primfunc_name_hint="group_conv2d")
	elif layout == "NCHW":
		res = bb.call_te(
			topi.nn.conv2d,
			data, kernel, strides, padding, dilation, layout,
			kernel_layout, out_dtype)
	elif re.match("^NCHW\\d+n\\d+c$", layout):
		res = bb.call_te(
			vtar.topi.conv2d_NCHWnc,
			data, kernel, strides, padding, dilation, out_dtype)
	else:
		raise ValueError("Unsupported conv2d layout '%s', if if it matches "
			"NCHW\\d+c it may be trivial to add support for it." % layout)

	return res

def customize_legalize_avg_pool2d(bb: relax.BlockBuilder, call: relax.Call) -> relax.Expr:
	data = call.args[0]
	pool_size = topi.utils.get_const_tuple(call.attrs.pool_size)
	strides = topi.utils.get_const_tuple(call.attrs.strides)
	padding = topi.utils.get_const_tuple(call.attrs.padding)
	dilation = topi.utils.get_const_tuple(call.attrs.dilation)
	ceil_mode = call.attrs.ceil_mode
	count_include_pad = call.attrs.count_include_pad
	layout = call.attrs.layout
	out_layout = call.attrs.out_layout

	in_dtype = data.struct_info.dtype
	out_dtype = call.struct_info.dtype
	if in_dtype == out_dtype and in_dtype.startswith("int"):
		res = bb.call_te(
			vtar.topi.avg_pool2d_int,
			data,
			pool_size,
			strides,
			dilation,
			padding[-2:] if len(padding) == 4 else padding,
			layout=layout,
			out_layout=out_layout,
		)
	else:
		# Taken from relax.transform.legalize_ops.nn._nn_avg_pool2d
		res = bb.call_te(
			topi.nn.pool2d,
			call.args[0],
			kernel=call.attrs.pool_size,
			stride=call.attrs.strides,
			dilation=call.attrs.dilation,
			padding=call.attrs.padding,
			pool_type="avg",
			ceil_mode=call.attrs.ceil_mode,
			layout=call.attrs.layout,
			count_include_pad=call.attrs.count_include_pad,
			primfunc_name_hint="avg_pool2d",
		)

	return res

def customize_legalize_quantize(bb: relax.BlockBuilder, call: relax.Call) -> relax.Expr:
	"""Like relax.transform.legalize_ops.qdq._quantize but rounding the halves
	to even like ONNX QuantizeLinear (te.round rounds them away from zero) and
	with the zero point converted to float32 (it is float16 for uint8, see
	frontend.onnx.qdq_zero_point)."""
	from tvm import te
	from tvm.relax.transform.legalize_ops.qdq import (
		_try_convert_to_scalar_const, is_const_scalar, clip_cast,
	)
	axis = call.attrs.axis
	out_dtype = call.attrs.out_dtype

	def te_quantize(data, scale, zp):
		def quantize_compute(*indices):
			scale_value = scale if is_const_scalar(scale) else scale[indices[axis]]
			zp_value = zp if is_const_scalar(zp) else zp[indices[axis]]
			scaled = data[indices] / scale_value
			round_val = (tir.nearbyint(scaled) if "int" in out_dtype else scaled) + zp_value.astype(scaled.dtype)
			return clip_cast(round_val, out_dtype)
		return te.compute(data.shape, quantize_compute, name="quantized")

	return bb.call_te(
		te_quantize,
		call.args[0],
		_try_convert_to_scalar_const(call.args[1]),
		_try_convert_to_scalar_const(call.args[2]),
		primfunc_name_hint="quantize",
	)

def customize_legalize_dequantize(bb: relax.BlockBuilder, call: relax.Call) -> relax.Expr:
	"""Like relax.transform.legalize_ops.qdq._dequantize (float32 output only)
	but with the zero point converted to the type of the computation (it is
	float16 for uint8, see frontend.onnx.qdq_zero_point)."""
	from tvm import te
	from tvm.relax.transform.legalize_ops.qdq import _try_convert_to_scalar_const, is_const_scalar
	axis = call.attrs.axis
	if call.attrs.out_dtype != "float32":
		raise NotImplementedError(f"dequantize to {call.attrs.out_dtype} is not supported.")

	def te_dequantize(data, scale, zp):
		def dequantize_compute(*indices):
			scale_value = scale if is_const_scalar(scale) else scale[indices[axis]]
			zp_value = zp if is_const_scalar(zp) else zp[indices[axis]]
			dtype = "float32" if "float" in data.dtype else "int32"
			sub = data[indices].astype(dtype) - zp_value.astype(dtype)
			return sub.astype("float32") * scale_value.astype("float32")
		return te.compute(data.shape, dequantize_compute, name="dequantized")

	return bb.call_te(
		te_dequantize,
		call.args[0],
		_try_convert_to_scalar_const(call.args[1]),
		_try_convert_to_scalar_const(call.args[2]),
		primfunc_name_hint="dequantize",
	)

def customize_legalize_bidi_shift(bb: relax.BlockBuilder, call: relax.Call) -> relax.Expr:
	res = bb.call_te(vtar.topi.bidi_shift, *call.args)
	return res

# This is what zero_pipeline does but wiht the custom LegalizeOps
@tvm.relax.register_pipeline("vtar_zero")
def vtar_zero_pipeline():
	@tvm.transform.module_pass(opt_level=0)
	def _pipeline(mod: tvm.ir.IRModule, _ctx: tvm.transform.PassContext) -> tvm.ir.IRModule:
		seq = tvm.transform.Sequential(
			[
				# TODO: look into register_legalize
				relax.transform.LegalizeOps(
					{
						"relax.nn.conv2d": vtar.relax.pipeline.customize_legalize_conv2d,
						"relax.nn.avg_pool2d": vtar.relax.pipeline.customize_legalize_avg_pool2d,
						"relax.bidi_shift": customize_legalize_bidi_shift,
						"relax.quantize": customize_legalize_quantize,
						"relax.dequantize": customize_legalize_dequantize,
					}, enable_warning=True
				),
				relax.transform.AnnotateTIROpPattern(),
				relax.transform.FoldConstant(),
				relax.transform.FuseOps(),
				relax.transform.FuseTIR(),
			]
		)
		mod = seq(mod)
		return mod
	return _pipeline

def vtar_qnn_pipeline(rescale: bool = False) -> tvm.transform.Pass:
	"""From the imported model (with qnn operators) to the input of
	vtar_actual_pipeline: integer-arithmetic-only lowering and packing for
	VTA."""
	return tvm.transform.Sequential([
		# Frontend: remove Q(DQ) artifacts and lower the QNN ops to
		# integer-arithmetic-only.
		# The Q(DQ) around data movement (e.g. ShuffleNet's channel shuffle)
		# moved until they become primitive patterns.
		vtar.relax.transform.PropagateQDQ(),
		vtar.relax.transform.RewriteQDQPatterns(),
		# Re-scale makes the multipliers of the additions powers of two (by
		# changing the scales of the convolutions around them), it must come
		# before ReQuantize. The additions are then lowered with shifts
		# instead of float multiplications (by LowerQNNOps otherwise).
		*([vtar.relax.transform.ReScale()] if rescale else []),
		# VTA only supports int8.
		vtar.relax.transform.QNNUint8ToInt8(),
		# The fully connected layers as 1x1 convolutions, for VTA.
		vtar.relax.transform.LinearToConv2d(),
		vtar.relax.transform.ReQuantize(),
		vtar.relax.transform.LowerQNNOps(),
		# Fast, before the upstream one (which compiles a kernel per fold).
		vtar.relax.transform.FoldConstantNumpy(),
		vtar.relax.transform.FoldConstant(),
		# Remove the DQ -> relu/max_pool/reshape -> Q wrappers (with the same
		# scales) left by the exporter, twice since removing a wrapper can
		# expose the next one (e.g. relu followed by max_pool).
		vtar.relax.transform.RemoveUnnecessaryDequantizeQuantizeWrapping(),
		vtar.relax.transform.RemoveUnnecessaryDequantizeQuantizeWrapping(),
		# Backend preparation.
		vtar.relax.transform.SimplifyRing(),
		vtar.relax.transform.FoldConstant(),
		vtar.relax.transform.GraphPack(),
		vtar.relax.transform.FoldConstant(),
		vtar.relax.transform.AddChainSimplify(),
		relax.transform.CanonicalizeBindings(),
		vtar.relax.transform.RemoveRelu(),
	])

def vtar_actual_pipeline():
	@tvm.transform.module_pass(opt_level=0)
	def _pipeline(mod: tvm.ir.IRModule, _ctx: tvm.transform.PassContext) -> tvm.ir.IRModule:
		patterns = relax.backend.get_patterns_with_prefix("vtar")
		seq = tvm.transform.Sequential([
			# At this point the graph has hopefully been normalized and
			# simplified enough that most of it can be fused in known
			# patterns.
			relax.transform.FuseOpsByPattern(patterns, bind_constants=False),
			# Next to allow putting scalar constants as immediate values in
			# the assembly specialized functions are generated with the
			# scalar constants binded to the arguments. Dead code
			# elimination is used subsequently to remove the old functions
			# with no constant binded.
			vtar.relax.transform.BindScalarToFunctions(),
			relax.transform.DeadCodeElimination(),
			relax.transform.LegalizeOps(
				{
					"relax.nn.conv2d": vtar.relax.pipeline.customize_legalize_conv2d,
					"relax.nn.avg_pool2d": vtar.relax.pipeline.customize_legalize_avg_pool2d,
					"relax.bidi_shift": customize_legalize_bidi_shift,
					"relax.quantize": customize_legalize_quantize,
					"relax.dequantize": customize_legalize_dequantize,
				}, enable_warning=True
			),
			# Fuses the chains of operators left to the CPU (e.g. the
			# requantizations of DenseNet, each operator was a pass over the
			# whole tensor), the "default" pipeline below does not. The VTA
			# operators are still calls to the functions of
			# FuseOpsByPattern here, which FuseOps leaves alone.
			relax.transform.AnnotateTIROpPattern(),
			relax.transform.FuseOps(),
			relax.transform.FuseTIR(),
			# TODO: identify which transformations are necessary from the "default" pipeline
			relax.get_pipeline("default"),
		])
		mod = seq(mod)
		return mod
	return _pipeline
