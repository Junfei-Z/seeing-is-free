#!/usr/bin/env bash
# Download COCO 2017 validation images and annotations into data/coco2017_val/
# as expected by config.py (COCO_DIR / COCO_ANNOTATION / COCO_IMAGE_DIR).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COCO_DIR="${REPO_ROOT}/data/coco2017_val"

mkdir -p "${COCO_DIR}"
cd "${COCO_DIR}"

echo "Downloading COCO 2017 val images (~1 GB) ..."
curl -LO http://images.cocodataset.org/zips/val2017.zip

echo "Downloading COCO 2017 annotations (~250 MB) ..."
curl -LO http://images.cocodataset.org/annotations/annotations_trainval2017.zip

echo "Extracting ..."
unzip -q val2017.zip
unzip -q annotations_trainval2017.zip

# Layout expected by config.py
mv val2017 images

rm -f val2017.zip annotations_trainval2017.zip

echo "Done. Layout:"
echo "  ${COCO_DIR}/images/                              (5000 images)"
echo "  ${COCO_DIR}/annotations/instances_val2017.json"
