# MyDets inference in C++

C++ example for running an ONNX file exported by MyDets.

| Backend | File |
| --- | --- |
| [OpenCV 5](#opencv-5) | `main_opencv.cpp` |

## Requirements

- C++17 compiler
- CMake 3.21 or newer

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

Every backend takes the same arguments, in `inference_examples/cpp/`

```
main_<backend> <onnx> <names.txt> <image> [--score SCORE] [--size WIDTH HEIGHT]
```

- `--score`: minimum score of the detections, 0.3 by default
- `--size`: input size of an ONNX exported with `--dynamic`, multiples of 32, 512 512 by default

Prints the time of each step and saves the drawn image as `<image>_<backend>.jpg` in the current folder.

## OpenCV 5

| OpenCV | Device |
| --- | --- |
| [5.1 or newer](https://github.com/opencv/opencv/releases) | `cpu` |

`OpenCV_DIR` is the folder of `OpenCVConfig.cmake`, `opencv/build` in the Windows release.

Build

```
cmake -B build -DOpenCV_DIR=<OpenCV_DIR>
cmake --build build --config Release
```

Example

```
<exe_dir>/main_opencv ../../runs/openimages_cspnextlike_m/export/best_map_512x512.onnx ../../runs/openimages_cspnextlike_m/names.txt ../dog.jpg
```
