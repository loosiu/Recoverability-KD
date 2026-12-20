# RGBTDronePerson

Download the dataset and COCO-format Thermal annotations from the [authors' page](https://nnnnerd.github.io/RGBTDronePerson/): [Google Drive](https://drive.google.com/drive/folders/1Mi3NXQ-YG1iiIWkPbe3GQoDK68dARMN6?usp=sharing) / [Baidu](https://pan.baidu.com/s/10o8WMPPR7MxhpfgXBMNPQQ?pwd=rr7o) (code: `rr7o`). Dataset files are distributed by their authors and are not included here.

## Prepare

Keep the original archive layout:

```text
RGBTDronePerson/
├── train_thermal.json
├── val_thermal.json
├── visible/images/train/
├── visible/images/val/
├── infrared/images/train/
└── infrared/images/val/
```

```bash
python tools/prepare_data.py --raw-root /path/to/RGBTDronePerson --output data/prepared
```

The script creates:

```text
data/prepared/
├── annotations/{train,val}.json
├── train/{visible,thermal}/
└── val/{visible,thermal}/
```

Images are symlinked; use `--copy-images` to copy instead. The alternative raw layout `train/{visible,thermal}` and `val/{visible,thermal}` is also accepted. An existing output directory is rejected.

## Reference pairs

[`reference_manifest.csv`](reference_manifest.csv) preserves the 15% reference-screening configuration: 4,245 of 4,900 training pairs use references; 655 use current information only. Preparation adds reference fields to training image records and preserves detection annotations. Validation uses the original 1,225 current pairs without references. Labels are in Thermal coordinates.

Optional reference selection scripts are in [`tools/reference`](../tools/reference). They require external [MINIMA](https://github.com/LSXI7/MINIMA)/[RoMa](https://github.com/LSXI7/RoMa_minima) source and weights:

```bash
python tools/reference/match.py --raw-root /path/to/RGBTDronePerson \
  --roma-source /path/to/RoMa_minima --minima-weights /path/to/minima_roma.pth \
  --dinov2-weights /path/to/dinov2_vitl14_pretrain.pth --output /path/to/screening
python tools/reference/screen.py --annotations /path/to/RGBTDronePerson/train_thermal.json \
  --edges /path/to/screening/edges --output /path/to/new_manifest.csv
```

Use the supplied manifest to reproduce the released configuration. Consecutive filenames do not establish timestamps or object identities. The original validation split was used for checkpoint and screening-threshold selection; its metrics are not independent-test results.
