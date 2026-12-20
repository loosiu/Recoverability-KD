# Data and temporal reference selection

Download **RGBTDronePerson** from the authors' [official project page](https://nnnnerd.github.io/RGBTDronePerson/):

- [Google Drive](https://drive.google.com/drive/folders/1Mi3NXQ-YG1iiIWkPbe3GQoDK68dARMN6?usp=sharing)
- [Baidu Netdisk](https://pan.baidu.com/s/10o8WMPPR7MxhpfgXBMNPQQ?pwd=rr7o), extraction code `rr7o`

Download and extract the dataset, including its COCO-format Thermal annotations. Images and GT annotations remain under the dataset authors' terms and are not redistributed here. The preparation script accepts this original archive layout directly:

```text
RGBTDronePerson/
  train_thermal.json
  val_thermal.json
  visible/images/train/00000.jpg ... 04899.jpg
  infrared/images/train/00000.jpg ... 04899.jpg
  visible/images/val/04900.jpg ... 06124.jpg
  infrared/images/val/04900.jpg ... 06124.jpg
```

Original split: 4,900 training and 1,225 validation pairs. Detection labels are in Thermal coordinates. Scored category IDs are 0 person, 1 rider and 2 crowd; category 3 uncertain is excluded by the benchmark evaluator. Original IDs, filenames, boxes, categories and ignore metadata are preserved. Thermal labels must not be overlaid on unregistered RGB as if coordinates were shared.

```bash
python tools/prepare_data.py --raw-root /path/to/RGBTDronePerson --output data/prepared
```

The alternative `train/{visible,thermal}` and `val/{visible,thermal}` layout is also accepted. Preparation creates local image symlinks and annotation copies. Only `has_previous` and `previous_file_name` are added to training image records. Validation JSON is preserved. Use `--copy-images` if symlinks are unsuitable. An existing output directory is rejected to prevent mixing datasets.

## Released reference manifest

[`data/reference_manifest.csv`](../data/reference_manifest.csv) records the exact historical 15% experiment decisions:

| Group | Current images | Reference used |
|---|---:|---|
| Basic support | 3,880 | Yes |
| Additional geometry | 365 | Yes |
| Current only | 655 | No |
| Total | 4,900 | 4,245 reference links |

Every current image remains a training sample. Candidate references are preceding filenames in the **training split only**; no validation image is used as a training reference. Candidate adjacency is not verified acquisition timing. Original video IDs, timestamps and FPS are unavailable, so this release does not infer temporal intervals in seconds or identity-level correspondence accuracy.

## Frozen MINIMA-RoMa screening

The matcher is external [MINIMA](https://github.com/LSXI7/MINIMA) with [RoMa_minima](https://github.com/LSXI7/RoMa_minima) revision `1b807e62b4228f2f3664c348d296c1e1748abfa9`. Its weights and DINOv2 weights are supplied separately. Detector inputs are never replaced with geometrically warped images.

The native-pixel screening operations are in [`reference_selection/native_metrics.py`](../reference_selection/native_metrics.py). In **both directions of a modality**, supported pixels require confidence ≥0.2, reciprocal error ≤3 px, finite/in-bounds maps, ≥64 supported pixels, ≥15% native-image support, and ≥25% occupied cells of an 8×8 grid (≥4 supported pixels/cell). **At least one modality passing bidirectionally suffices** for the final basic-support group. An early matcher status called a one-modality pass “review”; the final evidence-only policy retained it.

If neither modality passes the basic support test, additional geometry may accept a pair: sample at most 16 supported points, one highest-confidence point in each 4×4 cell; fit current→reference homography with RANSAC threshold 3 px, max 3,000 iterations, confidence 0.999; require ≥6 inliers, ≥0.6 inlier ratio and ≥4 occupied 4×4 cells in **each view**. One modality suffices. The 15% area condition is **not required** for this group. Historical geometry uses the native 640×512 canvas. Visual-only candidate links are not retained.

`reference_selection/screen.py` applies this final policy to frozen MINIMA edge JSONs; `reference_selection/match.py` produces those JSONs using explicit external source/weight paths. Use the released manifest to reproduce existing experiments; do not silently regenerate a different split because an external matcher version changed.

```bash
python reference_selection/match.py --raw-root /path/to/RGBTDronePerson \
  --roma-source /path/to/RoMa_minima --minima-weights /path/to/minima_roma.pth \
  --dinov2-weights /path/to/dinov2_vitl14_pretrain.pth --output /path/to/screening
python reference_selection/screen.py --annotations /path/to/RGBTDronePerson/train_thermal.json \
  --edges /path/to/screening/edges --output /path/to/new_manifest.csv
```

The original matcher hashes are recorded in [`reference_selection/weights.json`](../reference_selection/weights.json). Matching needs its own compatible upstream environment; the detector requirements alone do not install MINIMA/RoMa. The public matcher adapter preserves the original operations, but a full new matcher scan has not been run during packaging.

## Evaluation scope

The original 1,225-pair validation split was used for checkpoint selection and threshold exploration as well as reporting. Its measurements are not independent held-out test results. Validation references are absent in the canonical Student evaluation and unnecessary for deployment. A separately constructed Teacher-reference evaluation is a different protocol and should be identified explicitly. No external independent-test performance is claimed by this release.
