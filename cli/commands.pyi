def start_training(name: str, device: str | None = ...) -> None:
    """Start the training of a config in the background.

    Args:
        name: config name.
        device: device to train on. None for the default of the engine.
    """
    ...


def stop_training(name: str) -> None:
    """Stop a training, which resumes from its last.pt when it starts again.

    Args:
        name: config name.
    """
    ...


def delete_training(name: str) -> None:
    """Delete the output of a training, which can not be undone.

    Args:
        name: config name.
    """
    ...


def list_trainings() -> None:
    """Print every training with its state, device, finished epochs, progress, best mAP and time."""
    ...


def show_log(name: str) -> None:
    """Print the last output of a process, and keep printing what it writes until it ends or Ctrl+C closes the view.

    Args:
        name: process name, such as a config name for a training, schedule.<name> for a schedule or predict.<name> for a prediction.
    """
    ...


def save_schedule(name: str, devices: list[str], configs: list[str]) -> None:
    """Create or change a schedule, also while it runs.

    Args:
        name: schedule name.
        devices: devices to train on, one training on each.
        configs: config names in the order they are trained.
    """
    ...


def start_schedule(name: str) -> None:
    """Start a schedule in the background.

    Args:
        name: schedule name.
    """
    ...


def stop_schedule(name: str) -> None:
    """Stop a schedule and the trainings it started.

    Args:
        name: schedule name.
    """
    ...


def delete_schedule(name: str) -> None:
    """Delete a schedule, whose trainings stay.

    Args:
        name: schedule name.
    """
    ...


def list_schedules() -> None:
    """Print every schedule with its devices and the state of each training."""
    ...


def list_devices() -> None:
    """Print the devices of this machine and the process that uses each."""
    ...


def predict(name: str, input_path: str, weights: list[str] | None = ..., num_images: int | None = ..., seed: int | None = ..., score_threshold: float | None = ..., device: str | None = ...) -> None:
    """Draw the detections of a finished training with engine.predict, and print its output until it ends.

    Args:
        name: config name of the training.
        input_path: image, or folder to pick random images from.
        weights: weights to draw with. None for the default of the engine.
        num_images: number of random images in the grid. None for the default of the engine.
        seed: seed of the random images. None for the default of the engine.
        score_threshold: minimum score of the drawn boxes. None for the default of the engine.
        device: device to run on, refused while another process uses it. None for the default of the engine.
    """
    ...


def report(name: str, device: str | None = ...) -> None:
    """Summarize a training with engine.report, and print its output until it ends.

    Args:
        name: config name of the training.
        device: device to measure the inference on, refused while another process uses it. None for the default of the engine.
    """
    ...


def export_onnx(name: str, weights: list[str] | None = ..., image_size: list[int] | None = ..., dynamic: bool = ..., opset: int | None = ..., simplify: bool = ...) -> None:
    """Export the best models of a training to onnx with engine.onnx export, and print its output until it ends.

    Args:
        name: config name of the training.
        weights: weights to export. None for the default of the engine.
        image_size: fixed input size as (width, height). None for the image_size of the config.
        dynamic: whether the batch size and the input size are dynamic. Defaults to False.
        opset: onnx opset version. None for the default of the engine.
        simplify: whether to simplify the graph with onnxsim. Defaults to False.
    """
    ...


def verify_onnx(name: str, onnx_name: str, image_path: str, visualize: bool = ...) -> None:
    """Compare an onnx model with its torch model with engine.onnx verify, and print its output until it ends.

    Args:
        name: config name of the training.
        onnx_name: onnx file in the export folder of the training, such as best_map_320x320.onnx.
        image_path: image to compare on.
        visualize: whether to show the drawn comparison in a window. Defaults to False.
    """
    ...


def quantize_onnx(name: str, onnx_name: str, mode: str | None = ..., per_channel: bool = ..., reduce_range: bool = ...) -> None:
    """Quantize an onnx model with engine.onnx quantize, and print its output until it ends.

    Args:
        name: config name of the training.
        onnx_name: onnx file in the export folder of the training, such as best_map_320x320.onnx.
        mode: fp16, int8_static or int8_dynamic. None for the default of the engine.
        per_channel: whether to quantize the weights per channel. Defaults to False.
        reduce_range: whether to use the reduced quantization range. Defaults to False.
    """
    ...


def run_onnx(name: str, onnx_name: str, image_path: str) -> None:
    """Detect the objects of an image with an onnx model with engine.onnx inference, and print its output until it ends.

    Args:
        name: config name of the training.
        onnx_name: onnx file in the export folder of the training, such as best_map_320x320.onnx.
        image_path: image to detect the objects of.
    """
    ...


def list_datasets() -> None:
    """Print every dataset in the data directory and every one that can be downloaded, with its state."""
    ...


def download_dataset(name: str, long_side: int | None = ...) -> None:
    """Start downloading a dataset with engine.dataset in the background.

    Args:
        name: dataset name of engine.dataset, saved as <data_dir>/<name>.
        long_side: shrink the images whose long side is longer than this, in pixels. None to keep them as they are.
    """
    ...


def show_download(name: str) -> None:
    """Print the last output of the download of a dataset, and keep printing what it writes until it ends or Ctrl+C closes the view.

    Args:
        name: dataset name.
    """
    ...


def stop_download(name: str) -> None:
    """Stop the download of a dataset, which skips what it already saved when it starts again.

    Args:
        name: dataset name.
    """
    ...


def summarize_dataset(name: str) -> None:
    """Summarize a dataset with engine.dataset, and print its output until it ends.

    Args:
        name: dataset name, its directory in the data directory.
    """
    ...


def draw_dataset(name: str, split: str, out_file: str, image: str | None = ..., num_images: int | None = ..., seed: int | None = ...) -> None:
    """Draw one image of a dataset with its boxes, or random images in a grid, with engine.dataset, and print its output until it ends.

    Args:
        name: dataset name, its directory in the data directory.
        split: split directory name, such as train.
        out_file: image file to write.
        image: file name of the image without the suffix. None for random images.
        num_images: number of random images in the grid. None for the default of the engine.
        seed: seed of the random images. None for the default of the engine.
    """
    ...
