# MyDets inference in Python

Runs an ONNX file exported by MyDets. MyDets and PyTorch are not needed.

| Backend | File |
| --- | --- |
| [OpenCV 5](#opencv-5) | `main_opencv.py` |
| [ONNX Runtime](#onnx-runtime) | `main_onnxruntime.py` |
| [ncnn](#ncnn) | `main_ncnn.py` |
| [TensorRT](#tensorrt) | `main_tensorrt.py` |

If you just want to try it out, start with OpenCV 5.  
It's a bit slower, but the easiest one to get running.

## Export ONNX

If you have no ONNX file, export one in the root of MyDets

```
uv run -m cli onnx export <name>
```

Example

```
uv run -m cli onnx export openimages_cspnextlike_m
```

Saved in `runs/<name>/export/`.

## Usage

Every backend takes the same arguments, in `inference_examples/python/`

```
uv sync --extra <extra>
uv run main_<backend>.py <onnx> <names.txt> <image> [--device DEVICE] [--score SCORE] [--size WIDTH HEIGHT]
```

- `--score`: minimum score of the detections, 0.3 by default
- `--size`: input size of an ONNX exported with `--dynamic`, multiples of 32, 512 512 by default

Prints the time of each step and saves the drawn image as `<image>_<backend>.jpg` in the current folder.

## OpenCV 5

| Extra | Device |
| --- | --- |
| none | `cpu` |

Example on a CPU

```
uv sync
uv run main_opencv.py ../../runs/openimages_cspnextlike_m/export/best_map_512x512.onnx ../../runs/openimages_cspnextlike_m/names.txt ../dog.jpg
```

## ONNX Runtime

| Extra | Device |
| --- | --- |
| `onnxruntime-cu13` | `cuda` (default) |
| `onnxruntime-cu12` | `cuda` (default), GTX 10 series or older |
| `onnxruntime` | `cpu` |

Example on an NVIDIA GPU

```
uv sync --extra onnxruntime-cu13
uv run main_onnxruntime.py ../../runs/openimages_cspnextlike_m/export/best_map_512x512.onnx ../../runs/openimages_cspnextlike_m/names.txt ../dog.jpg
```

Example on a CPU

```
uv sync --extra onnxruntime
uv run main_onnxruntime.py ../../runs/openimages_cspnextlike_m/export/best_map_512x512.onnx ../../runs/openimages_cspnextlike_m/names.txt ../dog.jpg --device cpu
```

## ncnn

| Extra | Device |
| --- | --- |
| `ncnn` | `vulkan` (default), `cpu` |

The `.ncnn.param` and `.ncnn.bin` are saved in `build/ncnn/`.

Example with Vulkan

```
uv sync --extra ncnn
uv run main_ncnn.py ../../runs/openimages_cspnextlike_m/export/best_map_512x512.onnx ../../runs/openimages_cspnextlike_m/names.txt ../dog.jpg
```

Example on a CPU

```
uv sync --extra ncnn
uv run main_ncnn.py ../../runs/openimages_cspnextlike_m/export/best_map_512x512.onnx ../../runs/openimages_cspnextlike_m/names.txt ../dog.jpg --device cpu
```

## TensorRT

| Extra | Device |
| --- | --- |
| `tensorrt-cu13` | `cuda`, GTX 16 series or newer, driver 580 or newer |

The engine is saved in `build/tensorrt/`.

Example on an NVIDIA GPU

```
uv sync --extra tensorrt-cu13
uv run main_tensorrt.py ../../runs/openimages_cspnextlike_m/export/best_map_512x512.onnx ../../runs/openimages_cspnextlike_m/names.txt ../dog.jpg
```