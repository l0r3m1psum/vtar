@echo off
REM Evaluates ResNet18 (GluonCV v1b), ShuffleNet-v2, MobileNetV2, ResNet50-v1 and
REM GoogLeNet (fp32, ONNX model zoo) quantized per-tensor and per-axis on the
REM ZCU104 board:
REM   1. downloads the fp32 models into build\models (if missing);
REM   2. extracts the calibration images (1 per class) from the ImageNet
REM      training set;
REM   3. quantizes every model per-tensor and per-axis with quantize_model.py
REM      (symmetric int8 weights, asymmetric int8 activations, MinMax);
REM   4. compiles the quantized models for VTA with two virtual threads;
REM   5. measures the end-to-end latency on the board (python\latency_board.py):
REM      onnxruntime on the board's CPU for the fp32 and quantized models, the
REM      Relax VM for the VTA ones, both on 2 of the 4 cores;
REM   6. evaluates the accuracy on the ImageNet validation set
REM      (python\eval_imagenet_board.py): fp32 and quantized models in
REM      onnxruntime on the host, VTA models on the board.
REM
REM Run from the repository root after setup_env.bat, with the board's RPC
REM server running and onnxruntime installed in ~/ort-venv on the board. The
REM arguments are passed to eval_imagenet_board.py, e.g.
REM     eval_imagenet_board.bat --max-images 20 --output build\imagenet_test.csv
REM     eval_imagenet_board.bat --per-class 0
REM An interrupted evaluation resumes from its CSV when run again (the models
REM are recompiled every time, so a compiler change is never evaluated with
REM stale libraries: remove the CSV when the compiler has changed). The
REM quantized models are kept: remove them to quantize again.

setlocal

set "imagenet_val=%installdir%\ILSVRC2012_img_val"
set "imagenet_train=%installdir%\ILSVRC2012_img_train"
set "models=gluon_resnet18_v1b_Opset18 shufflenet-v2-12 mobilenetv2-12 resnet50-v1-12 googlenet-12"

for %%m in (%models%) do (
	if not exist build\models\%%m.onnx (
		echo Downloading %%m
		curl -sS -L -f -o build\models\%%m.onnx https://huggingface.co/onnxmodelzoo/%%m/resolve/main/%%m.onnx || goto :exit
	)
)

python python\imagenet_calib_subset.py --train "%imagenet_train%" || goto :exit

for %%m in (%models%) do (
	for %%q in (tensor axis) do (
		if not exist build\models\%%m-int8-%%q.onnx (
			echo Quantizing %%m per-%%q
			call :quantize %%m %%q || goto :exit
		)
	)
)

for %%m in (%models%) do (
	for %%q in (tensor axis) do (
		echo Compiling %%m-int8-%%q
		python python\compile_model_vta.py -m build\models\%%m-int8-%%q.onnx -o build\models\zcu104\%%m-int8-%%q_vt2.tar --v-threads 2 > build\models\zcu104\%%m-int8-%%q_vt2.log 2>&1 || (
			echo Compilation of %%m-int8-%%q failed, see build\models\zcu104\%%m-int8-%%q_vt2.log 1>&2
			goto :exit
		)
	)
)

python python\latency_board.py --cores 2 || goto :exit

python python\eval_imagenet_board.py --dataset "%imagenet_val%" %* || goto :exit

:exit
if %ERRORLEVEL% neq 0 echo An error occurred!
exit /b %ERRORLEVEL%

REM quantize <model> <tensor|axis>, GoogLeNet takes Caffe style BGR inputs.
:quantize
set "normalize="
if "%1"=="googlenet-12" set "normalize=--normalize caffe_bgr"
python python\quantize_model.py -m build\models\%1.onnx -d build\dataset\imagenet_calib -t %2 --activations asymmetric -o build\models\%1-int8-%2.onnx %normalize% > build\models\%1-int8-%2.log 2>&1
if errorlevel 1 echo Quantization of %1 per-%2 failed, see build\models\%1-int8-%2.log 1>&2
exit /b %ERRORLEVEL%
