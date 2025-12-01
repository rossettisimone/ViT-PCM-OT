#!/bin/bash
# Copyright 2018 The TensorFlow Authors All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
#
# Script to download and preprocess the PASCAL VOC 2012 dataset.
#
# Usage:
#   bash ./download_and_convert_voc2012.sh
#
# The folder structure is assumed to be:
#  + datasets
#     - build_data.py
#     - build_tfrecord.py
#     - download_and_convert_voc2012.sh
#     - parse_voc12.py
#     + voc12
#       + VOCdevkit
#         + VOC2012
#           + JPEGImages
#           + SegmentationClass
#

# Exit immediately if a command exits with a non-zero status.
# set -e

CURRENT_DIR=$(pwd)
WORK_DIR="./voc12"
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
mkdir -p "${WORK_DIR}"

cd "${CURRENT_DIR}"
# Root path for PASCAL VOC 2012 dataset.
PASCAL_ROOT="${WORK_DIR}/VOCdevkit/VOC2012"

# Remove the colormap in the ground truth annotations.

for MODEL in "dino_vitb8" "dino_vitb16" "dino_resnet50" "dino_xcit_medium_24_p16" "mocov3_vitb16" "mocov3_resnet50"
do
  SEG_FOLDER="${CURRENT_DIR}/deep-spectral-segmentation/extract/data/VOC2012/semantic_segmentations/patches/laplacian/${MODEL}/segmaps"

  PSEUDO_SEMANTIC_SEG_FOLDER="${PASCAL_ROOT}/SegmentationClassRawSS/${MODEL}"

  mkdir -p "${PSEUDO_SEMANTIC_SEG_FOLDER}"

  SEG_FOLDER_AUG="${PASCAL_ROOT}/SegmentationClassAug"
  echo "Removing the color map in ground truth annotations..."
  python "${SCRIPT_DIR}/parse_voc12.py" \
    --original_gt_folder="${SEG_FOLDER}" \
    --output_dir="${PSEUDO_SEMANTIC_SEG_FOLDER}"

  # Build TFRecords of the dataset.
  # First, create output directory for storing TFRecords.
  OUTPUT_DIR="${WORK_DIR}/tfrecord"
  mkdir -p "${OUTPUT_DIR}"

  IMAGE_FOLDER="${PASCAL_ROOT}/JPEGImages"
  LIST_FOLDER="${CURRENT_DIR}/deep-spectral-segmentation/extract/data/VOC2012/lists_no_ext"
  SEMANTIC_SEG_FOLDER="${PASCAL_ROOT}/SegmentationClassRaw" # assume already parsed

  echo "Converting PASCAL VOC 2012 dataset..."
  python "${SCRIPT_DIR}/build_tfrecord.py" \
    --image_folder="${IMAGE_FOLDER}" \
    --semantic_segmentation_folder="${SEMANTIC_SEG_FOLDER}" \
    --list_folder="${LIST_FOLDER}" \
    --image_format="jpg" \
    --output_dir="${OUTPUT_DIR}" \
    --pseudo_semantic_segmentation_folder="${PSEUDO_SEMANTIC_SEG_FOLDER}" \
    --additional_tags="${MODEL}"

done

cd "${WORK_DIR}" 
