#!/usr/bin/env bash
# COCO 2017 instance annotations (train+val, ~250 MB zip). Images are fetched
# per-image later, so only the dog subset is downloaded.
set -euo pipefail
dest="$(dirname "$0")/../data/coco"
mkdir -p "$dest"
cd "$dest"
[ -f annotations/instances_val2017.json ] && { echo "already present"; exit 0; }
curl -fL --retry 3 -o annotations_trainval2017.zip \
  http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -q -o annotations_trainval2017.zip 'annotations/instances_*2017.json'
rm annotations_trainval2017.zip
echo "done"
