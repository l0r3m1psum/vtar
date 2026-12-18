from tvm import ir, tir, topi, relax
from tvm.script import relax as R
import tvm.relax.frontend.onnx
from tvm.relax.frontend.onnx.onnx_frontend import get_constant

from ... import relax as vtar_relax

import onnx
import numpy

from typing import Dict, List, Tuple, Optional
import warnings
import math

from ... import topi as mytopi
from ..transform import requantize, const_astype

# TODO: implement custom relax function for quantization and dequantization with
# non 'int8' zero_point.

# TODO: what is the difference between using get_constant(inputs[n], params) and
# just inputs[n]?

def qdq_zero_point(zero_point: relax.Constant | None) -> relax.Constant:
	"""The zero point of relax.quantize and relax.dequantize, which only accept
	int8 or float16 zero points: the other integer types (uint8) are passed as
	float16, which represents exactly every integer up to 2048. A missing zero
	point (optional in ONNX) is 0."""
	if zero_point is None:
		return relax.const(0, "int8")
	if zero_point.struct_info.dtype == "int8":
		return zero_point
	z = zero_point.data.numpy()
	if (numpy.abs(z) > 2048).any():
		raise ValueError(f"Zero point {z} is not representable exactly in float16.")
	return relax.const(z.astype("float16"), "float16")

def quantized_dtype(zero_point: relax.Constant | None) -> str:
	"""The type of a quantized tensor in ONNX is the type of its zero point
	(uint8 when the zero point is missing)."""
	return "uint8" if zero_point is None else zero_point.struct_info.dtype

class QuantizeLinear(relax.frontend.onnx.onnx_frontend.OnnxOpConverter):
	@classmethod
	def _impl_v13(cls, bb, inputs, attr, params: List[Dict[str, relax.Var]]):
		# https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html#quantizelinear-13
		x = inputs[0]
		y_scale = get_constant(inputs[1], params)
		y_zero_point = get_constant(inputs[2], params) if inputs[2] is not None else None
		axis = attr.get("axis", 1)

		return relax.op.quantize(
			x, y_scale, qdq_zero_point(y_zero_point), axis,
			out_dtype=quantized_dtype(y_zero_point),
		)

class DequantizeLinear(relax.frontend.onnx.onnx_frontend.OnnxOpConverter):
	@classmethod
	def _impl_v13(cls, bb, inputs, attr, params):
		# https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html#dequantizelinear-13
		params_var, params_val = params
		x = inputs[0]
		x_scale = get_constant(inputs[1], params)
		x_zero_point = get_constant(inputs[2], params) if inputs[2] is not None else None
		axis = attr.get("axis", 1)

		return relax.op.dequantize(x, x_scale, qdq_zero_point(x_zero_point), axis)

# Bilinear operators ###########################################################

class QLinearConv(relax.frontend.onnx.onnx_frontend.OnnxOpConverter):
	@classmethod
	def _impl_v10(cls, bb, inputs, attr, params):
		# https://onnx.ai/onnx/operators/onnx__QLinearConv.html#qlinearconv-10
		X   = inputs[0]
		X_s = get_constant(inputs[1], params)
		X_z = get_constant(inputs[2], params)
		W   = get_constant(inputs[3], params)
		W_s = get_constant(inputs[4], params)
		W_z = get_constant(inputs[5], params)
		Y_s = get_constant(inputs[6], params)
		Y_z = get_constant(inputs[7], params)
		B   = get_constant(inputs[8], params)
		assert len(X.struct_info.shape) == 4
		assert len(W.struct_info.shape) == 4
		# assert get_constant(inputs[5], params) == 0

		auto_pad = attr.get("auto_pad", b"NOTSET").decode()

		def same_padding_totals():
			# Only SAME_* needs the spatial sizes, which must be static (YOLOv3
			# for example has symbolic H and W).
			ih, iw = topi.utils.get_const_tuple(relax.get_shape_of(X))[2:]
			kh, kw = topi.utils.get_const_tuple(relax.get_shape_of(W))[2:]
			sh, sw = attr.get("strides", (1, 1))
			dh, dw = attr.get("dilations", (1, 1))
			# Effective kernel size (accounting for dilation).
			k_eff_h = dh * (kh - 1) + 1
			k_eff_w = dw * (kw - 1) + 1
			# With stride 1 the output size equals the input size, so the
			# total padding does not depend on it.
			if (sh, sw) == (1, 1):
				return k_eff_h - 1, k_eff_w - 1
			if not all(isinstance(d, int) for d in (ih, iw)):
				raise NotImplementedError(
					"QLinearConv auto_pad=SAME_* with stride > 1 needs static "
					"spatial shapes, pass a shape_dict to from_onnx.")
			# Output size (ceil mode for SAME).
			oh = math.ceil(ih / sh)
			ow = math.ceil(iw / sw)
			# Total padding needed.
			pad_h_total = max(0, (oh - 1) * sh + k_eff_h - ih)
			pad_w_total = max(0, (ow - 1) * sw + k_eff_w - iw)
			return pad_h_total, pad_w_total

		# ONNX pads and Relax padding are both (top, left, bottom, right).
		if auto_pad == "NOTSET":
			pad_top, pad_left, pad_bottom, pad_right = attr.get("pads", (0, 0, 0, 0))
		elif auto_pad == "SAME_UPPER":
			pad_h_total, pad_w_total = same_padding_totals()
			pad_left = pad_w_total // 2
			pad_right = pad_w_total - pad_left
			pad_top = pad_h_total // 2
			pad_bottom = pad_h_total - pad_top
		elif auto_pad == "SAME_LOWER":
			pad_h_total, pad_w_total = same_padding_totals()
			pad_right = pad_w_total // 2
			pad_left = pad_w_total - pad_right
			pad_bottom = pad_h_total // 2
			pad_top = pad_h_total - pad_bottom
		elif auto_pad == "VALID":
			pad_top, pad_left, pad_bottom, pad_right = 0, 0, 0, 0
		else:
			raise ValueError("Invalid auto_pad attribute '%s'" % auto_pad)
		padding = pad_top, pad_left, pad_bottom, pad_right

		args = [
			X, X_s, X_z,
			W, W_s, W_z,
			   Y_s, Y_z,
		]
		if B:
			args.append(B)
		kwargs = dict(
			strides=attr.get("strides", (1, 1)),
			padding=padding,
			dilation=attr.get("dilations", (1, 1)),
			groups=attr.get("group", 1),
			data_layout="NCHW",
			kernel_layout="OIHW",
		)
		res = vtar_relax.op.qnn.conv2d(*args, **kwargs)
		return res

class QGemm(relax.frontend.onnx.onnx_frontend.OnnxOpConverter):
	@classmethod
	def _impl_v1(cls, bb, inputs, attr, params):
		# https://github.com/microsoft/onnxruntime/blob/6ee4ea3b05423aaa3ecd3698a56b83eb45f4b2ad/docs/ContribOperators.md#com.microsoft.QGemm
		alpha  = attr.get('alpha', 0.0)
		transA = attr.get('transA', 0)
		transB = attr.get('transB', 0)

		assert len(relax.get_shape_of(inputs[0])) == 2
		assert inputs[3].struct_info.ndim == 2

		A   = inputs[0]
		A_s = get_constant(inputs[1], params)
		A_z = get_constant(inputs[2], params)
		B   = get_constant(inputs[3], params)
		B_s = get_constant(inputs[4], params)
		B_z = get_constant(inputs[5], params)
		C   = get_constant(inputs[6], params)
		Y_s = get_constant(inputs[7], params)
		Y_z = get_constant(inputs[8], params)

		A = relax.op.permute_dims(A) if transA else A
		B = relax.op.permute_dims(B) if transB else B
		# TODO: if both are constant pre-multiply.
		A_s = A_s if alpha == 1.0 else relax.const(alpha)*A_s

		res = vtar_relax.op.qnn.linear(
			A, A_s, A_z,
			B, B_s, B_z,
			   Y_s, Y_z,
			C,
		)
		return res

class QLinearMatMul(relax.frontend.onnx.onnx_frontend.OnnxOpConverter):
	@classmethod
	def _impl_v10(cls, bb, inputs, attr, params):
		# https://onnx.ai/onnx/operators/onnx__QLinearMatMul.html#qlinearmatmul-10
		A   = inputs[0]
		A_s = get_constant(inputs[1], params)
		A_z = get_constant(inputs[2], params)
		B   = get_constant(inputs[3], params)
		B_s = get_constant(inputs[4], params)
		B_z = get_constant(inputs[5], params)
		Y_s = get_constant(inputs[6], params)
		Y_z = get_constant(inputs[7], params)

		if len(relax.get_shape_of(A)) == 1:
			A = bb.normalize(relax.op.expand_dims(A, axis=0))

		if len(relax.get_shape_of(B)) == 1:
			B = bb.normalize(relax.op.expand_dims(B, axis=1))

		return vtar_relax.op.qnn.linear(A, A_s, A_z, B, B_s, B_z, Y_s, Y_z)

class QLinearMul(relax.frontend.onnx.onnx_frontend.OnnxOpConverter):
	@classmethod
	def _impl_v1(cls: type, bb: relax.BlockBuilder, inputs: relax.frontend.onnx.onnx_frontend.onnx_input, attr: dict, params: List[Dict[str, relax.Var]]) -> relax.Expr:
		# https://github.com/microsoft/onnxruntime/blob/6ee4ea3b05423aaa3ecd3698a56b83eb45f4b2ad/docs/ContribOperators.md#com.microsoft.QLinearMul
		A = inputs[0]
		A_s = get_constant(inputs[1], params).data.numpy()
		A_z = get_constant(inputs[2], params)
		B = get_constant(inputs[3], params)
		B_s = get_constant(inputs[4], params).data.numpy()
		B_z = get_constant(inputs[5], params)
		C_s = get_constant(inputs[6], params).data.numpy()
		C_z = get_constant(inputs[7], params)

		M = relax.const((A_s*B_s)/C_s)
		if False:
			mul = (A.astype("int32") - const_astype(A_z, "int32"))*(const_astype(B, "int32") - const_astype(B_z, "int32"))
		else:
			# This version can be performed by VTA loading from int8 and
			# outputing int32 using the GEMM core with diagonal matrices in 1
			# clock cycle.
			mul = (
				const_astype(A_z, "int32")*const_astype(B_z, "int32")
				- const_astype(B_z, "int32")*A.astype("int32")
				- const_astype(A_z, "int32")*const_astype(B, "int32")
				+ A.astype("int32")*const_astype(B, "int32")
			)
		res = mul.astype("float32")
		res = requantize(M, res, C_z)
		return res

# Linear Operators #############################################################

class QLinearAdd(relax.frontend.onnx.onnx_frontend.OnnxOpConverter):
	@classmethod
	def _impl_v1(cls, bb, inputs, attr, params):
		# https://github.com/microsoft/onnxruntime/blob/6ee4ea3b05423aaa3ecd3698a56b83eb45f4b2ad/docs/ContribOperators.md#com.microsoft.QLinearAdd
		# https://github.com/tensorflow/tflite-micro/blob/3b209129cc4ca0d9de64e23bd2b15def90345a7f/tensorflow/lite/micro/kernels/add_common.cc#L48C62-L48C64
		# https://github.com/tensorflow/tflite-micro/blob/3b209129cc4ca0d9de64e23bd2b15def90345a7f/tensorflow/lite/kernels/internal/reference/integer_ops/add.h#L211
		# https://github.com/tensorflow/tflite-micro/blob/3b209129cc4ca0d9de64e23bd2b15def90345a7f/tensorflow/lite/kernels/internal/reference/integer_ops/add.h#L204
		# https://github.com/tensorflow/tflite-micro/blob/3b209129cc4ca0d9de64e23bd2b15def90345a7f/tensorflow/lite/kernels/internal/reference/integer_ops/add.h#L180
		# https://github.com/tensorflow/tflite-micro/blob/3b209129cc4ca0d9de64e23bd2b15def90345a7f/tensorflow/lite/kernels/internal/common.h#L269
		# https://github.com/tensorflow/tflite-micro/blob/3b209129cc4ca0d9de64e23bd2b15def90345a7f/tensorflow/lite/kernels/internal/common.cc#L22

		# C = (A_s * (A - A_z) + B_s * (B - B_z))/C_s + C_z
		A   = inputs[0]
		A_s = get_constant(inputs[1], params)
		A_z = get_constant(inputs[2], params)
		B   = inputs[3]
		B_s = get_constant(inputs[4], params)
		B_z = get_constant(inputs[5], params)
		C_s = get_constant(inputs[6], params)
		C_z = get_constant(inputs[7], params)

		res = vtar_relax.op.qnn.add(
			A, A_s, A_z,
			B, B_s, B_z,
			   C_s, C_z,
		)

		return res

# NOTE: QLinearSplit does not exits...
# Concatenation and Split as linear operations
# c(x, y) = [I 0]' x + [0 I]' y
# s(x) = [I 0] x, [0 I] x
# c(x, y) = [I 0]' (s_x/s_c)(x - z_x) + [0 I]' (s_y/s_c)(y - z_y) + z_c
class QLinearConcat(relax.frontend.onnx.onnx_frontend.OnnxOpConverter):
	@classmethod
	def _impl_v1(cls: type, bb: relax.BlockBuilder, inputs: relax.frontend.onnx.onnx_frontend.onnx_input, attr: dict, params: List[Dict[str, relax.Var]]) -> relax.Expr:
		# https://github.com/microsoft/onnxruntime/blob/6ee4ea3b05423aaa3ecd3698a56b83eb45f4b2ad/docs/ContribOperators.md#com.microsoft.QLinearConcat
		y_s = get_constant(inputs[0], params).data.numpy()
		y_z = get_constant(inputs[1], params)
		xs = [get_constant(input, params) for i, input in enumerate(inputs[2:]) if i % 3 == 0]
		xs_s = [get_constant(input, params).data.numpy() for i, input in enumerate(inputs[2:]) if i % 3 == 1]
		xs_z = [get_constant(input, params) for i, input in enumerate(inputs[2:]) if i % 3 == 2]

		axis = attr['axis']
		# Scales and zero_zeropoint needs to be rasheped based on the axis?

		Ms = [relax.const(x_s/y_s) for x_s in xs_s]

		res = relax.op.concat(
			[M*(x.astype("int32") - const_astype(x_z, "int32")).astype("float32")
			for M, x, x_z in zip(Ms, xs, xs_z)],
			axis
		)

		res = requantize(relax.const(1.0), res, y_z)
		return res

# Single Argument Operators ####################################################

# TODO: Average pool performs the average by dividing by a constant n. This
# means that it can be implemented without using an explicit integer division
# using Chapter 10 of Hacker's Delight 2nd Edition.

class QLinearGlobalAveragePool(relax.frontend.onnx.onnx_frontend.OnnxOpConverter):
	@classmethod
	def _impl_v1(cls, bb, inputs, attr, params):
		# https://github.com/microsoft/onnxruntime/blob/6ee4ea3b05423aaa3ecd3698a56b83eb45f4b2ad/docs/ContribOperators.md#com.microsoft.QLinearGlobalAveragePool
		x = inputs[0]
		x_s = get_constant(inputs[1], params)
		x_z = get_constant(inputs[2], params)
		y_s = get_constant(inputs[3], params)
		y_z = get_constant(inputs[4], params)
		channels_last = attr.get("channels_last", 0)

		# relax.op.nn.avg_pool2d(...).astype("int32")
		# NOTE: that astype("int32") is needed because for some reason Relax
		# infers the type of the avg_pool2d expression to be an "int64". Is this
		# a TVM bug?
		res = vtar_relax.op.qnn.avg_pool2d(
			x, x_s, x_z,
			   y_s, y_z,
			pool_size=x.struct_info.shape.values[1:3] if channels_last else x.struct_info.shape.values[2:],
			layout="NHWC" if channels_last else "NCHW",
		)
		return res

class QLinearAveragePool(relax.frontend.onnx.onnx_frontend.OnnxOpConverter):
	@classmethod
	def _impl_v1(cls: type, bb: relax.BlockBuilder, inputs: relax.frontend.onnx.onnx_frontend.onnx_input, attr: dict, params: List[Dict[str, relax.Var]]) -> relax.Expr:
		# https://github.com/microsoft/onnxruntime/blob/6ee4ea3b05423aaa3ecd3698a56b83eb45f4b2ad/docs/ContribOperators.md#com.microsoft.QLinearAveragePool
		x = inputs[0]
		x_s = get_constant(inputs[1], params)
		x_z = get_constant(inputs[2], params)
		y_s = get_constant(inputs[3], params)
		y_z = get_constant(inputs[4], params)

		auto_pad = attr.get('auto_pad', "NOTSET")
		ceil_mode = attr.get('ceil_mode', 0)
		channels_last = attr.get("channels_last", 0)
		count_include_pad = attr.get('count_include_pad', 0)
		kernel_shape = attr['kernel_shape']
		pads = attr.get("pads", [0])
		strides = attr.get('strides', [1] * len(kernel_shape))

		if auto_pad not in (b"NOTSET", "NOTSET", b"VALID", "VALID"):
			raise NotImplementedError(f"QLinearAveragePool auto_pad={auto_pad!r} is not supported.")

		res = vtar_relax.op.qnn.avg_pool2d(
			x, x_s, x_z,
			   y_s, y_z,
			pool_size=kernel_shape,
			strides=strides,
			padding=pads,
			ceil_mode=ceil_mode,
			count_include_pad=count_include_pad,
			layout="NHWC" if channels_last else "NCHW",
		)

		return res

class QLinearSoftmax(relax.frontend.onnx.onnx_frontend.OnnxOpConverter):
	@classmethod
	def _impl_v1(cls: type, bb: relax.BlockBuilder, inputs: relax.frontend.onnx.onnx_frontend.onnx_input, attr: dict, params: List[Dict[str, relax.Var]]) -> relax.Expr:
		# https://github.com/microsoft/onnxruntime/blob/6ee4ea3b05423aaa3ecd3698a56b83eb45f4b2ad/docs/ContribOperators.md#com.microsoft.QLinearSoftmax
		# Not linear (and usually the last operator): the softmax in floating
		# point between a dequantization and a quantization.
		x = inputs[0]
		x_s = get_constant(inputs[1], params)
		x_z = get_constant(inputs[2], params) if inputs[2] is not None else None
		y_s = get_constant(inputs[3], params)
		y_z = get_constant(inputs[4], params) if inputs[4] is not None else None
		ndim = len(relax.get_shape_of(x))
		axis = attr.get("axis", -1) % ndim
		# Before opset 13 the softmax is over all the axes from axis on, the
		# same only when axis is the last one.
		if attr.get("opset", 13) < 13 and axis != ndim - 1:
			raise NotImplementedError("QLinearSoftmax with opset < 13 and axis %d of %d" % (axis, ndim))
		res = relax.op.dequantize(x, x_s, qdq_zero_point(x_z))
		res = relax.op.nn.softmax(res, axis)
		return relax.op.quantize(res, y_s, qdq_zero_point(y_z), out_dtype=quantized_dtype(y_z))

class QLinearLeakyRelu(relax.frontend.onnx.onnx_frontend.OnnxOpConverter):
	@classmethod
	def _impl_v1(cls: type, bb: relax.BlockBuilder, inputs: relax.frontend.onnx.onnx_frontend.onnx_input, attr: dict, params: List[Dict[str, relax.Var]]) -> relax.Expr:
		# https://github.com/microsoft/onnxruntime/blob/6ee4ea3b05423aaa3ecd3698a56b83eb45f4b2ad/docs/ContribOperators.md#com.microsoft.QLinearLeakyRelu
		# The function is homogeneous and could be used in re-scale.
		# y = a*max(0,x)
		# q_y = s_x/s_y * a * max(0,q_x-z_x) + z_y
		x = inputs[0]
		x_s = get_constant(inputs[1], params)
		x_z = get_constant(inputs[2], params)
		y_s = get_constant(inputs[3], params)
		y_z = get_constant(inputs[4], params)

		alpha = attr["alpha"]

		# Like onnxruntime (that uses a look up table built in float) the
		# function is computed in floating point. Since VTA has no multiplier in
		# the ALU (VTA_ALU_OPCODE_MUL is disabled in the HLS code) this is done
		# on the CPU. Since s_x/s_y > 0, a*m*v = max(m*v, a*m*v) for 0 <= a <= 1.
		if not 0 <= alpha <= 1:
			raise ValueError("Only 0 <= alpha <= 1 is supported")
		m = (x_s.data.numpy().astype("float64") / y_s.data.numpy().astype("float64"))
		v = x.astype("int32")
		if (x_z.data.numpy() != 0).any():
			v = v - const_astype(x_z, "int32")
		v = v.astype("float32")
		res = relax.op.maximum(
			v * relax.const(m, "float32"),
			v * relax.const(m * alpha, "float32"),
		)
		return requantize(relax.const(1.0), res, y_z)

# com.microsoft.QLinearReduceMean
# com.microsoft.QLinearSigmoid
# com.microsoft.QLinearSoftmax
# com.microsoft.QLinearWhere

class Squeeze(relax.frontend.onnx.onnx_frontend.Squeeze):
	@classmethod
	def _impl_v1(cls, bb, inputs, attr, params):
		# Before opset 13 axes is an attribute, upstream only reads it from the
		# second input and squeezes every unit dimension when it is missing.
		axes = attr.get("axes")
		if axes is not None:
			inputs = [inputs[0], relax.const(list(axes), "int64")]
		return cls._impl_v13(bb, inputs, attr, params)

class NonMaxSuppression(relax.frontend.onnx.onnx_frontend.NonMaxSuppression):
	@classmethod
	def _impl_v10(cls, bb, inputs, attr, params):
		# The spec says these are scalars but exporters often emit 1-element
		# 1-D tensors, which upstream's int()/float() reject on NumPy 2.
		inputs = list(inputs)
		for i in range(2, min(len(inputs), 5)):
			if isinstance(inputs[i], relax.Constant) and inputs[i].data.numpy().size == 1:
				value = inputs[i].data.numpy().reshape(())
				inputs[i] = relax.const(value, inputs[i].struct_info.dtype)
		return super()._impl_v10(bb, inputs, attr, params)

class TopK(relax.frontend.onnx.onnx_frontend.TopK):
	@classmethod
	def _impl_v11(cls, bb, inputs, attr, params):
		k = inputs[1]
		if isinstance(k, relax.Constant):
			return super()._impl_v11(bb, inputs, attr, params)

		# Data-dependent k (e.g. min(200, #NMS boxes) in SSD): sort the whole
		# axis, then keep the first k entries with a dynamic slice.
		data = inputs[0]
		ndim = data.struct_info.ndim
		axis = attr.get("axis", -1) % ndim
		if attr.get("sorted", 1) != 1:
			raise ValueError("TopK sorted must be 1 for Relax frontend")
		res = bb.normalize(relax.op.topk(data, 0, axis, ret_type="both", largest=attr.get("largest", 1)))

		k = bb.normalize(relax.op.astype(relax.op.reshape(k, (1,)), "int64"))
		shape = bb.normalize(relax.op.shape_to_tensor(relax.op.shape_of(data)))
		is_axis = relax.const(numpy.arange(ndim) == axis)
		begin = relax.const(numpy.zeros(ndim), "int64")
		end = bb.normalize(relax.op.where(is_axis, k, shape))
		strides = relax.const(numpy.ones(ndim), "int64")
		values = bb.normalize(relax.op.dynamic_strided_slice(res[0], begin, end, strides))
		indices = bb.normalize(relax.op.dynamic_strided_slice(res[1], begin, end, strides))
		# The slices have unknown shapes, which the ops using them cannot be
		# legalized with (emit_te needs a ShapeExpr): k becomes a symbolic dim.
		data_shape = data.struct_info.shape
		if isinstance(data_shape, relax.ShapeExpr):
			dims = list(data_shape.values)
			dims[axis] = tir.Var("topk_k", "int64")
			values = bb.match_cast(values, relax.TensorStructInfo(dims, values.struct_info.dtype))
			indices = bb.match_cast(indices, relax.TensorStructInfo(dims, indices.struct_info.dtype))
		return relax.Tuple([values, indices])

class Gather(relax.frontend.onnx.onnx_frontend.Gather):
	@classmethod
	def _impl_v13(cls, bb, inputs, attr, params):
		# Upstream gathers a single value from a shape and silently drops the
		# other indices (e.g. Gather(Shape(x), [0, 2, 3, 1]) in YOLOv3).
		data, indices = inputs[0], inputs[1]
		if (isinstance(data, relax.ShapeExpr) and isinstance(indices, relax.Constant)
				and indices.data.numpy().ndim == 1 and indices.data.numpy().size > 1):
			values = [data.values[int(i)] for i in indices.data.numpy()]
			if all(isinstance(v, tir.IntImm) for v in values):
				return relax.const(numpy.array([int(v) for v in values], "int64"))
			return relax.ShapeExpr(values)
		return super()._impl_v13(bb, inputs, attr, params)

class BatchNormalization(relax.frontend.onnx.onnx_frontend.BatchNormalization):
	@classmethod
	def _impl_v15(cls, bb, inputs, attr, params):
		# Upstream leaves relax.nn.batch_norm in its default training mode,
		# which normalizes with the statistics of the batch instead of the
		# running mean and variance of the model (e.g. DenseNet).
		return relax.op.nn.batch_norm(
			inputs[0], gamma=inputs[1], beta=inputs[2],
			moving_mean=inputs[3], moving_var=inputs[4],
			epsilon=attr.get("epsilon", 1e-05), axis=1, training=False,
		)

class Clip(relax.frontend.onnx.onnx_frontend.Clip):
	@classmethod
	def _impl_v11(cls, bb, inputs, attr, params):
		# Since opset 11 min and max are inputs (upstream reads them only from
		# opset 13, the attributes of opset 1 do not exist anymore). Relax
		# operators instead of upstream's TE functions, which are opaque to
		# ConvertLayout (in GraphPack a clip between VTA convolutions would be
		# computed in NCHW, with a layout transformation before and after it).
		res = inputs[0]
		if len(inputs) > 1 and inputs[1] is not None:
			res = relax.op.maximum(res, inputs[1])
		if len(inputs) > 2 and inputs[2] is not None:
			res = relax.op.minimum(res, inputs[2])
		return res

	@classmethod
	def _impl_v13(cls, bb, inputs, attr, params):
		return cls._impl_v11(bb, inputs, attr, params)

class Slice(relax.frontend.onnx.onnx_frontend.Slice):
	@classmethod
	def _impl_v13(cls, bb, inputs, attr, params):
		# Upstream does not fold a constant input, which breaks shape
		# computations that end in a Reshape (e.g. in YOLOv3's head).
		data = inputs[0]
		params_ = [get_constant(inputs[i], params) for i in range(1, 5)]
		if isinstance(data, relax.Constant) and all(p is None or isinstance(p, relax.Constant) for p in params_):
			array = data.data.numpy()
			starts, ends, axes, steps = (None if p is None else p.data.numpy().tolist() for p in params_)
			axes = axes if axes is not None else list(range(len(starts)))
			steps = steps if steps is not None else [1] * len(starts)
			index = [slice(None)] * array.ndim
			for s, e, a, st in zip(starts, ends, axes, steps):
				index[a] = slice(s, e, st)
			return relax.const(array[tuple(index)], data.struct_info.dtype)
		return super()._impl_v13(bb, inputs, attr, params)

convert_map = {
	"Clip": Clip,
	"BatchNormalization": BatchNormalization,
	"Slice": Slice,
	"Gather": Gather,
	"TopK": TopK,
	"Squeeze": Squeeze,
	"NonMaxSuppression": NonMaxSuppression,
	"QuantizeLinear": QuantizeLinear,
	"DequantizeLinear": DequantizeLinear,
	"QLinearConv": QLinearConv,
	"QGemm": QGemm,
	"QLinearMatMul": QLinearMatMul,
	"QLinearAdd": QLinearAdd,
	"QLinearGlobalAveragePool": QLinearGlobalAveragePool,
	"QLinearAveragePool": QLinearAveragePool,
	"QLinearConcat": QLinearConcat,
	"QLinearLeakyRelu": QLinearLeakyRelu,
	"QLinearMul": QLinearMul,
	"QLinearSoftmax": QLinearSoftmax,
}

def from_onnx(
		model: onnx.GraphProto,
		shape_dict: Dict[str, List] | None = None,
		dtype_dict: str | Dict[str, str] | None = 'float32',
		opset: int | None = None,
		keep_params_in_input: bool = False,
		sanitize_input_names: bool = True
	) -> ir.IRModule:

	def my_get_convert_map() -> dict:
		return original_get_convert_map() | convert_map

	# Upstream get_converter picks versions[-1] (the newest implementation)
	# when the model's opset is older than every implementation, e.g.
	# ReduceMean (v13, v18) in an opset 12 model would use v18, which ignores
	# the axes attribute. Fall back to the oldest implementation instead.
	def my_get_converter(cls, opset):
		versions = sorted(int(d.replace("_impl_v", "")) for d in dir(cls) if d.startswith("_impl_v"))
		older = [v for v in versions if v <= opset]
		version = older[-1] if older else versions[0]
		return getattr(cls, f"_impl_v{version}")

	OnnxOpConverter = relax.frontend.onnx.onnx_frontend.OnnxOpConverter
	original_get_converter = OnnxOpConverter.__dict__["get_converter"]
	OnnxOpConverter.get_converter = classmethod(my_get_converter)
	original_get_convert_map = relax.frontend.onnx.onnx_frontend._get_convert_map
	relax.frontend.onnx.onnx_frontend._get_convert_map = my_get_convert_map
	try:
		res = relax.frontend.onnx.from_onnx(
			model,
			shape_dict,
			dtype_dict,
			opset,
			keep_params_in_input,
			sanitize_input_names,
		)
	finally:
		relax.frontend.onnx.onnx_frontend._get_convert_map = original_get_convert_map
		OnnxOpConverter.get_converter = original_get_converter
	return res

from vtar.tir.util import prod # TODO: move prod in a util module inside vtar

def make_initializers_hollow(model: onnx.GraphProto):

	for tensor in model.graph.initializer:
		tensor.data_location = onnx.TensorProto.EXTERNAL

		tensor.ClearField("raw_data")

		tensor.external_data.clear()
		entry = tensor.external_data.add()
		entry.key = "location"
		entry.value = "weights.bin"

	print(onnx.printer.to_text(model))

def convert_weights_to_inputs(model: onnx.GraphProto):
	graph = model.graph

	initializers_to_keep = []
	existing_input_names = {inp.name for inp in graph.input}
	limit_elements = 1

	for init in graph.initializer:
		size = prod(init.dims)

		if size <= limit_elements:
			initializers_to_keep.append(init)
		elif init.name not in existing_input_names:
			input_arg = onnx.helper.make_tensor_value_info(
				name=init.name,
				elem_type=init.data_type,
				shape=init.dims
			)

			graph.input.append(input_arg)

	graph.initializer.clear()
	graph.initializer.extend(initializers_to_keep)

	print(onnx.printer.to_text(model))

# onnxscript monkeypatches the onnx module adding methods like remove and uses.
# https://github.com/onnx/onnx/issues/6404#issuecomment-2403738628
def move_constants_to_initializers(model: onnx.GraphProto):
	graph = model.graph

	new_nodes = []

	for node in graph.node:
		if node.op_type == "Constant":
			tensor_attr = next((attr for attr in node.attribute if attr.name == "value"), None)

			if tensor_attr:
				tensor_proto = tensor_attr.t
				tensor_proto.name = node.output[0]
				graph.initializer.append(tensor_proto)
				continue

		new_nodes.append(node)

	del graph.node[:]
	graph.node.extend(new_nodes)

	print(onnx.printer.to_text(model))
