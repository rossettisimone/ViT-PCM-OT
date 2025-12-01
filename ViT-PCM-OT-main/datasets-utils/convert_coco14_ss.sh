#!/usr/bin/env bash
global_path='.'
data_dir=$global_path

year='2014'

print_usage() {
  printf "Usage: ..."
}
# usage: -y 2014 or 2017
while getopts 'y' flag; do
  case "${flag}" in
    y) year="${OPTARG}" ;;
    *) print_usage
       exit 1 ;;
  esac
done

cd $data_dir

mkdir -p ./coco${year:(-2)}
mkdir -p ./coco${year:(-2)}/tfrecord
mkdir -p ./coco${year:(-2)}/annotss

python build_tfrecord.py --image_folder ./coco${year:(-2)}/rgb --semantic_segmentation_folder ./coco${year:(-2)}/annot --pseudo_semantic_segmentation_folder ./coco${year:(-2)}/annotss --list_folder deep-spectral-segmentation/extract/data/COCO2014/lists_no_ext --output_dir ./coco${year:(-2)}/tfrecord --image_format jpg --label_format png
