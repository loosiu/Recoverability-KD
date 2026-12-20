# Third-party notices

## RGBTDronePerson evaluation

`engine/cocoeval.py` is adapted from the official QFDet/RGBTDronePerson evaluator at [NNNNerd/mmdet-rgbtdroneperson](https://github.com/NNNNerd/mmdet-rgbtdroneperson/blob/main/mmdet/datasets/evaluation/coco/cocoeval.py). It was copied from the locally available COXNet-release counterpart on 2026-09-30. The copied evaluator modifies the [COCO API `cocoeval.py`](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py), whose header credits Piotr Dollar and Tsung-Yi Lin and identifies the [Simplified BSD license](https://github.com/cocodataset/cocoapi/blob/master/license.txt). The QFDet repository carries the [Apache 2.0 license](https://github.com/NNNNerd/mmdet-rgbtdroneperson/blob/main/LICENSE). Local copies of both licenses are retained as `COCO-BSD-LICENSE.txt` and `QFDet-APACHE-LICENSE.txt`.

The local adaptation adds a provenance module header and changes the evaluation standard lookup to use the `Params` instance, avoiding shared class-level configuration changes. `engine/evaluation.py` supplies the benchmark's three detection categories, three IoU thresholds, 1,000 maximum detections, and tiny-object scale metrics. The [official dataset caller](https://github.com/NNNNerd/mmdet-rgbtdroneperson/blob/main/mmdet/datasets/droneperson.py) overrides the evaluator's standalone default of 200 with `proposal_nums=(100, 300, 1000)`. The separate `uncertain` category is excluded from the scored classes; an `uncertain` attribute on an annotation within a scored category is treated as an ignore flag. Excluded-category boxes are not remapped into person ignore regions. Source annotation files are loaded afresh and never edited.

## RT-DETR

Source: [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR), commit `29320b6fd828f8e0987a71426cf2d961b09dfed7`, `rtdetr_pytorch/src` tree. License: Apache-2.0, copied verbatim to [`RT-DETR-LICENSE`](RT-DETR-LICENSE). Original source notices and copyright text are retained.

The following files were copied into `models/rtdetr/`:

| Vendored file | Original path under `rtdetr_pytorch/src/` | Changes |
| --- | --- | --- |
| `common.py` | `nn/backbone/common.py` | None |
| `presnet.py` | `nn/backbone/presnet.py` | Removed `src.core` registry import and decorator; pretrained loading in `DualStreamRTDETR` is explicit. |
| `hybrid_encoder.py` | `zoo/rtdetr/hybrid_encoder.py` | Removed `src.core` registry import and decorator. |
| `rtdetr_decoder.py` | `zoo/rtdetr/rtdetr_decoder.py` | Removed `src.core` registry import and decorator; changed deprecated `F.sigmoid` to `torch.sigmoid`. |
| `denoising.py` | `zoo/rtdetr/denoising.py` | None |
| `utils.py` | `zoo/rtdetr/utils.py` | None |
| `box_ops.py` | `zoo/rtdetr/box_ops.py` | None |
| `matcher.py` | `zoo/rtdetr/matcher.py` | Removed `src.core` registry import and decorator; changed deprecated `F.sigmoid` to `torch.sigmoid`. |
| `rtdetr_criterion.py` | `zoo/rtdetr/rtdetr_criterion.py` | Replaced `src.misc.dist` import with local shim; removed `src.core` registry import and decorator; changed deprecated `F.sigmoid` to `torch.sigmoid`. |

`distributed.py` and `__init__.py` are local glue, not copies of upstream. The shim calls `torch.distributed` for initialized process groups and returns one process otherwise. No `src` path insertion or upstream package install is used. The official detection decoder, Hungarian matching, VFL/L1/GIoU criterion, auxiliary losses, and denoising logic remain in the vendored files. The dual-stream wrapper is in `models/detector.py` and `models/encoder.py`; `models/losses.py` selects the original detection criterion.

The `engine/training.py` recipe follows the same commit's `configs/rtdetr/include/optimizer.yml` name-based optimizer groups and `src/optim/ema.py` ModelEMA floating-state update/decay warmup (by lyuwenyu; source references the timm/YOLOv5 EMA implementations). Local adaptations support the two backbone names, configurable base-LR scaling, and persistence of decay/warmups/updates. See the retained Apache-2.0 license.

## Related components

TFD/CQD follow [V2I-DETR](https://arxiv.org/abs/2408.14051), with a local Student query-replay adaptation. Reference selection uses external MINIMA/RoMa and DINOv2 source/weights under their respective terms.
