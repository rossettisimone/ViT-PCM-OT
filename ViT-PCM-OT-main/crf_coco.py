import os
os.environ["CUDA_VISIBLE_DEVICES"]='-1'
from omegaconf import OmegaConf
IMAGE = 'image'
IMAGE_NAME = 'image_name'
CLASS_LABELS = 'class_label'
PSEUDO_CLASS_LABELS = 'pseudo_class_label'
PSEUDO_SEG_LABELS = 'pseudo_seg_label'
SEG_LABELS = 'seg_label'
ORIGINAL_IMAGE = 'original_image'
ORIGINAL_LABEL = 'original_label'
AFFINE = 'affine'
IMAGE_ET = 'image_et'
AFFINE_ET = 'affine_et'
HEIGHT = 'height'
WIDTH = 'width'
# Test set name.
TEST_SET = 'test'
CONFIG = OmegaConf.load('configs/coco14.yaml')
from os import makedirs
from os.path import join, isfile
out_dir = CONFIG.EXP.OUTPUT_DIR
makedirs(out_dir,exist_ok=True)
out_dir = join(out_dir,CONFIG.EXP.ID)
makedirs(out_dir,exist_ok=True)
out_dir = join(out_dir,CONFIG.EXP.RESULTS_DIR)
makedirs(out_dir,exist_ok=True)
out_dir = join(out_dir,CONFIG.DATASET.SPLIT.TEST)
# GPUs = '-1'
# set_env(gpus=GPUs)

def _fast_hist(label_true, label_pred, n_class):
    mask = (label_true >= 0) & (label_true < n_class)
    hist = np.bincount(
        n_class * label_true[mask].astype(int) + label_pred[mask],
        minlength=n_class ** 2,
    ).reshape(n_class, n_class)
    return hist


def scores(label_trues, label_preds, n_class):
    hist = np.zeros((n_class, n_class))
    for lt, lp in zip(label_trues, label_preds):
        hist += _fast_hist(lt.flatten(), lp.flatten(), n_class)
    acc = np.diag(hist).sum() / hist.sum()
    acc_cls = np.diag(hist) / hist.sum(axis=1)
    acc_cls = np.nanmean(acc_cls)
    iu = np.diag(hist) / (hist.sum(axis=1) + hist.sum(axis=0) - np.diag(hist))
    valid = hist.sum(axis=1) > 0  # added
    mean_iu = np.nanmean(iu[valid])
    freq = hist.sum(axis=1) / hist.sum()
    fwavacc = (freq[freq > 0] * iu[freq > 0]).sum()
    cls_iu = dict(zip(range(n_class), iu))

    return {
        "Pixel Accuracy": acc,
        "Mean Accuracy": acc_cls,
        "Frequency Weighted IoU": fwavacc,
        "Mean IoU": mean_iu,
        "Class IoU": cls_iu,
    }, hist
    
for p in [out_dir,join(out_dir,'preds'),join(out_dir,'segs')]: makedirs(p,exist_ok=True) 
import numpy as np
from typing import Dict
def dict2preds(dictnp: Dict[int,np.ndarray], num_classes: int):
    ''' convert dict back to numpy ''' 
    elem = list(dictnp.values())[0]
    preds = np.zeros((elem.shape[0], elem.shape[1], num_classes),elem.dtype)
    for k, v in dictnp.items():
        preds[...,k] = v
    return preds

from crf import RandomAccessDataset
from PIL import Image
import json
dataset = RandomAccessDataset(CONFIG.IMAGE.SIZE.TEST,1,'datasets/coco14/sets/val.txt','datasets/coco14/rgb','datasets/coco14/annot')
print(f'[INFO]: Output directory {out_dir}')
import joblib
import warnings
# suppress joblib warning (to be understood)
warnings.filterwarnings("ignore")
print('[INFO]: Running CRF post-processing..')
makedirs(join(out_dir,'crf'),exist_ok=True)
# Process per sample
def process(data):
    data = dataset.__get__(data)
    image_name = str(data.get(IMAGE_NAME)[0].decode('UTF-8'))
    label = data.get(ORIGINAL_LABEL)[0] if ORIGINAL_LABEL in data else None
    crf_segs = np.array(Image.open(join(out_dir,'crf',image_name+'.png')))
    return np.reshape(crf_segs,[-1]), np.reshape(label,[-1]), image_name

# CRF in multi-process
results = joblib.Parallel(n_jobs=CONFIG.DATALOADER.NUM_WORKERS, prefer="threads", verbose=20, pre_dispatch="all")([joblib.delayed(process)(i) for i in range(len(dataset))])
seg_preds, labels, image_names = zip(*results)

# Pixel Accuracy, Mean Accuracy, Class IoU, Mean IoU, Freq Weighted IoU
score, hist = scores(labels, seg_preds, n_class=CONFIG.DATASET.NUM_CLASSES)
scoreiou = round(score["Mean IoU"],4)

np.save(join(out_dir,'miou_matrix_crf.npy'),hist)
with open(join(out_dir,f'miou_summary_crf.txt'), "w") as f:
    json.dump(score, f, indent=4, sort_keys=True)
print(f'[INFO]: mIoU {scoreiou}')