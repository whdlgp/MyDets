<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img src="assets/logo-light.svg" alt="MyDets" width="320">
</picture>

## Setup

Install [uv](https://docs.astral.sh/uv/).  
`uv sync` with the extra of your device.  

```
uv sync --extra cu132
```

| Device | Extra |
| --- | --- |
| NVIDIA GPU | `cu132` |
| NVIDIA GPU, GTX 10 series or older | `cu126` |
| CPU | `cpu` |

## Usage

Web UI or CLI. Both share `configs/`, `data/` and `runs/`.

Web UI: [docs/webui.md](docs/webui.md)

```
uv run -m webui
```

CLI: [docs/cli.md](docs/cli.md)

```
uv run -m cli train start <config>
```

Inference examples of the exported model by language: [Python](inference_examples/python/README.md), [C++](inference_examples/cpp/README.md)

## Structure

```
MyDets
├─ engine/              training, prediction, export
│  ├─ models/           backbone, neck, head and their interfaces
│  ├─ training/         trainer, optimizer, schedule, EMA
│  ├─ infer/            predictor
│  ├─ export/           ONNX export and quantization
│  ├─ datasets/         downloadable datasets
│  └─ common/           shared by the above
├─ supervisor/          starts, stops and tracks background processes
├─ cli/                 command line
├─ webui/               web UI
├─ inference_examples/  inference examples of the exported model by language
├─ configs/             preset configs
│  └─ user/             your configs
├─ data/                datasets
├─ runs/                one folder per training
├─ schedules/           schedule files
└─ processes/           state and output of background processes
```

## Model

A detector is a backbone, a neck and a head, picked by class name in the config.

```yaml
model:
  backbone: {type: CSPDarknet53TinyLike}
  neck: {type: PAFPNLike}
  head: {type: RTMDetSepNormLike}
```

| Part | Implementations |
| --- | --- |
| Backbone | `CSPDarknet53Tiny`, `CSPDarknet53TinyLike`, `CSPNeXtLike`, `ConvNeXtLike` |
| Neck | `PAFPNLike`, `CSPNeXtPAFPN`, `HybridEncoder`, `MyTinyNeck` |
| Head | `RTMDetSepNormLike`, `DFINEDecoderLike`, `MyTinyHead` |

To add one, subclass `Backbone`, `Neck` or `Head` in `engine/models/base.py` and register it in `engine/models/builder.py`.

## Dataset

```
data/<name>
├─ names.txt        class names, one per line
├─ train
│  ├─ images
│  ├─ labels        one .txt per image
│  └─ ignores       optional, boxes to ignore, as the labels
└─ val
   ├─ images
   ├─ labels
   └─ ignores
```

Label file, one box per line, normalized to 0~1

```
class cx cy w h
```

Copy your dataset into `data/`, or download one

```
uv run -m cli dataset download openimages
```

Check it

```
uv run -m cli dataset summary <name>
```

## Example

Trained on [OpenImagesV7-Unofficial-Curated-Detection](https://huggingface.co/datasets/choygdev/OpenImagesV7-Unofficial-Curated-Detection), 52 classes

| Model | Input | Parameters | mAP50-95 |
| --- | --- | --- | --- |
| `openimages_cspdarknet53tinylike` | 416x416 | 5.0M | 0.391 |
| `openimages_cspnextlike_m` | 512x512 | 23.2M | 0.524 |
| `openimages_cspnextlike_m_deim` | 512x512 | 24.0M | 0.554 |

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/trainings-dark.png">
    <img src="assets/trainings-light.png" alt="Trainings" width="560" align="top">
  </picture>
  <br>
  <sup>Example 1. List of trainings</sup>
</p>

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/monitor-dark.png">
    <img src="assets/monitor-light.png" alt="Monitor" width="560" align="top">
  </picture>
  <br>
  <sup>Example 2. Training in progress</sup>
</p>

## References

| Component | Source |
| --- | --- |
| CSPDarknet53-tiny | [AlexeyAB/darknet `yolov4-tiny.cfg`](https://github.com/AlexeyAB/darknet/blob/master/cfg/yolov4-tiny.cfg) |
| CSP | [CSPNet: A New Backbone that can Enhance Learning Capability of CNN](https://arxiv.org/abs/1911.11929) |
| Mosaic | [YOLOv4: Optimal Speed and Accuracy of Object Detection](https://arxiv.org/abs/2004.10934) |
| PAFPN | [Path Aggregation Network for Instance Segmentation](https://arxiv.org/abs/1803.01534) |
| RTMDet head, CSPNeXt, CSPNeXt-PAFPN | [RTMDet: An Empirical Study of Designing Real-Time Object Detectors](https://arxiv.org/abs/2212.07784) |
| Task-aligned assigner | [TOOD: Task-aligned One-stage Object Detection](https://arxiv.org/abs/2108.07755) |
| HybridEncoder | [DETRs Beat YOLOs on Real-time Object Detection](https://arxiv.org/abs/2304.08069) |
| D-FINE decoder | [D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement](https://arxiv.org/abs/2410.13842) |
| DEIM mosaic, matchability-aware loss, flat cosine schedule | [DEIM: DETR with Improved Matching for Fast Convergence](https://arxiv.org/abs/2412.04234) |
| MyTinyNeck, MyTinyHead | [whdlgp/MyTinyDetector](https://github.com/whdlgp/MyTinyDetector) |
| ConvNeXt | [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545) |
| DropBlock | [DropBlock: A regularization method for convolutional networks](https://arxiv.org/abs/1810.12890) |
| MixUp | [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412) |
| MixUp for detection | [Bag of Freebies for Training Object Detection Neural Networks](https://arxiv.org/abs/1902.04103) |
| IoU crop, zoom out, photometric distortion | [SSD: Single Shot MultiBox Detector](https://arxiv.org/abs/1512.02325) |

## License

[Apache-2.0](LICENSE). Datasets and pretrained weights have their own terms.
