import argparse

from . import commands


def main():
    """Manage the trainings and the schedules, and run the entry points of the engine, from the command line.

    Usage: uv run -m cli <train|schedule|devices|predict|report|onnx|dataset> ...
    """
    # read the arguments
    parser = argparse.ArgumentParser(prog="uv run -m cli", description="Manage the trainings and the schedules, and run the entry points of the engine.")
    groups = parser.add_subparsers(dest="group", required=True)

    train = groups.add_parser("train", help="trainings of the configs").add_subparsers(dest="action", required=True)
    start = train.add_parser("start", help="start a training in the background")
    start.add_argument("name", help="config name, such as a for configs/a.yaml")
    start.add_argument("--device", help="device such as cuda:0 or cpu, the default of the engine when not given")
    train.add_parser("stop", help="stop a training").add_argument("name", help="config name")
    train.add_parser("delete", help="delete the output of a training").add_argument("name", help="config name")
    train.add_parser("list", help="list the trainings")
    train.add_parser("log", help="print the output of a process and follow it").add_argument("name", help="process name, such as a, schedule.night or predict.a")

    schedule = groups.add_parser("schedule", help="schedules that train configs one after another").add_subparsers(dest="action", required=True)
    save = schedule.add_parser("save", help="create or change a schedule")
    save.add_argument("name", help="schedule name")
    save.add_argument("--devices", nargs="+", required=True, help="devices to train on, such as cuda:0 cuda:1")
    save.add_argument("--configs", nargs="+", required=True, help="config names in the order they are trained")
    schedule.add_parser("start", help="start a schedule in the background").add_argument("name", help="schedule name")
    schedule.add_parser("stop", help="stop a schedule and its trainings").add_argument("name", help="schedule name")
    schedule.add_parser("delete", help="delete a schedule, whose trainings stay").add_argument("name", help="schedule name")
    schedule.add_parser("list", help="list the schedules")

    groups.add_parser("devices", help="list the devices and their use")

    predict = groups.add_parser("predict", help="draw the detections of a finished training, engine.predict")
    predict.add_argument("name", help="config name of the training")
    predict.add_argument("input_path", metavar="input", help="image, or folder to pick random images from")
    predict.add_argument("--weights", nargs="+", help="weights to draw with, best_loss.pt and best_map.pt by default")
    predict.add_argument("--num-images", type=int, help="number of random images in the grid")
    predict.add_argument("--seed", type=int, help="seed of the random images, the same seed picks the same images")
    predict.add_argument("--score-threshold", type=float, help="minimum score of the drawn boxes, the default of the engine when not given")
    predict.add_argument("--device", help="device such as cuda:0 or cpu, the default of the engine when not given")
    report = groups.add_parser("report", help="summarize a training, engine.report")
    report.add_argument("name", help="config name of the training")
    report.add_argument("--device", help="device such as cuda:0 or cpu, the default of the engine when not given")

    onnx = groups.add_parser("onnx", help="export, verify, quantize or run onnx models, engine.onnx").add_subparsers(dest="action", required=True)
    export = onnx.add_parser("export", help="save the best models as onnx")
    export.add_argument("name", help="config name of the training")
    export.add_argument("--weights", nargs="+", help="weights to export, best_loss.pt and best_map.pt by default")
    export.add_argument("--image-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"), help="fixed input size, the image_size of the config by default")
    export.add_argument("--dynamic", action="store_true", help="dynamic batch size and input size instead of a fixed input size")
    export.add_argument("--opset", type=int, help="onnx opset version")
    export.add_argument("--simplify", action="store_true", help="simplify the graph with onnxsim")
    verify = onnx.add_parser("verify", help="compare an onnx model with its torch model")
    verify.add_argument("name", help="config name of the training")
    verify.add_argument("onnx_name", help="onnx file in the export folder of the training, such as best_map_320x320.onnx")
    verify.add_argument("image_path", help="image to compare on")
    verify.add_argument("--visualize", action="store_true", help="show the drawn comparison in a window")
    quantize = onnx.add_parser("quantize", help="convert an onnx model to fp16 or int8")
    quantize.add_argument("name", help="config name of the training")
    quantize.add_argument("onnx_name", help="onnx file in the export folder of the training, such as best_map_320x320.onnx")
    quantize.add_argument("--mode", choices=["fp16", "int8_static", "int8_dynamic"], help="fp16, int8_static or int8_dynamic")
    quantize.add_argument("--per-channel", action="store_true", help="quantize the weights per channel")
    quantize.add_argument("--reduce-range", action="store_true", help="use the reduced quantization range")
    inference = onnx.add_parser("inference", help="detect the objects of an image with an onnx model")
    inference.add_argument("name", help="config name of the training")
    inference.add_argument("onnx_name", help="onnx file in the export folder of the training, such as best_map_320x320.onnx")
    inference.add_argument("image_path", help="image to detect the objects of")

    dataset = groups.add_parser("dataset", help="list, download, summarize or draw datasets, engine.dataset").add_subparsers(dest="action", required=True)
    dataset.add_parser("list", help="list the datasets in data/ and the ones that can be downloaded")
    download = dataset.add_parser("download", help="start downloading a dataset as data/<name> in the background")
    download.add_argument("name", help="dataset name, such as openimages")
    download.add_argument("--long-side", type=int, help="shrink the images whose long side is longer than this, in pixels, also of an earlier download")
    dataset.add_parser("stop", help="stop the download of a dataset").add_argument("name", help="dataset name")
    dataset.add_parser("log", help="print the output of a download and follow it").add_argument("name", help="dataset name")
    dataset.add_parser("summary", help="print the classes and the image and label files of every split").add_argument("name", help="dataset name in data/, such as openimages")
    draw = dataset.add_parser("draw", help="draw one image of a dataset with its boxes, or random images in a grid")
    draw.add_argument("name", help="dataset name in data/, such as openimages")
    draw.add_argument("split", help="split directory name, such as train")
    draw.add_argument("out_file", help="image file to write, such as grid.jpg")
    draw.add_argument("--image", help="file name of the image without the suffix, random images when not given")
    draw.add_argument("--num-images", type=int, help="number of random images in the grid")
    draw.add_argument("--seed", type=int, help="seed of the random images, the same seed picks the same images")
    args = parser.parse_args()

    # run the command
    calls = {
        ("train", "start"): lambda: commands.start_training(args.name, args.device),
        ("train", "stop"): lambda: commands.stop_training(args.name),
        ("train", "delete"): lambda: commands.delete_training(args.name),
        ("train", "list"): commands.list_trainings,
        ("train", "log"): lambda: commands.show_log(args.name),
        ("schedule", "save"): lambda: commands.save_schedule(args.name, args.devices, args.configs),
        ("schedule", "start"): lambda: commands.start_schedule(args.name),
        ("schedule", "stop"): lambda: commands.stop_schedule(args.name),
        ("schedule", "delete"): lambda: commands.delete_schedule(args.name),
        ("schedule", "list"): commands.list_schedules,
        ("devices", None): commands.list_devices,
        ("predict", None): lambda: commands.predict(args.name, args.input_path, args.weights, args.num_images, args.seed, args.score_threshold, args.device),
        ("report", None): lambda: commands.report(args.name, args.device),
        ("onnx", "export"): lambda: commands.export_onnx(args.name, args.weights, args.image_size, args.dynamic, args.opset, args.simplify),
        ("onnx", "verify"): lambda: commands.verify_onnx(args.name, args.onnx_name, args.image_path, args.visualize),
        ("onnx", "quantize"): lambda: commands.quantize_onnx(args.name, args.onnx_name, args.mode, args.per_channel, args.reduce_range),
        ("onnx", "inference"): lambda: commands.run_onnx(args.name, args.onnx_name, args.image_path),
        ("dataset", "list"): commands.list_datasets,
        ("dataset", "download"): lambda: commands.download_dataset(args.name, args.long_side),
        ("dataset", "stop"): lambda: commands.stop_download(args.name),
        ("dataset", "log"): lambda: commands.show_download(args.name),
        ("dataset", "summary"): lambda: commands.summarize_dataset(args.name),
        ("dataset", "draw"): lambda: commands.draw_dataset(args.name, args.split, args.out_file, args.image, args.num_images, args.seed)
    }

    # a refused request is shown as its message, without a traceback
    try:
        calls[(args.group, getattr(args, "action", None))]()
    except ValueError as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()
