#!/usr/bin/env python3
"""Download the original RT-DETR ImageNet ResNet-50-vd backbone."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import hashlib
    import torch
    from detector.vendor.presnet import donwload_url

    dest = ROOT / "weights"
    dest.mkdir(exist_ok=True)
    url = donwload_url[50]
    path = dest / url.rsplit("/", 1)[-1]
    if not path.exists():
        torch.hub.download_url_to_file(url, str(path))
    print(path)
    print("SHA256:", hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
