from main import set_env
path = 'data/coco14ss1/results/ssval/segs'
path_stat = 'data/coco14ss1/results/ssval/stats'
path_gt = 'datasets/coco14/annot'
path_name = 'datasets/coco14/sets/val.txt'
names = open(path_name).read().splitlines()
from omegaconf import OmegaConf
config_path = 'configs/coco14ss.yaml'
CONFIG = OmegaConf.load(config_path)
GPUs = str(CONFIG.EXP.NUM_GPUS)
set_env(gpus=GPUs)
import joblib
import json
from os.path import join
from PIL import Image
import numpy as np
print('[INFO]: Running parallel processing..')
# Process per sample
def process(index):
    name = names[index]
    pred = np.asarray(Image.open(join(path,name+'.png')))
    segs = np.asarray(Image.open(join(path_gt,name+'.png')))
    return np.reshape(segs,[-1]), np.reshape(pred,[-1])
# CRF in multi-process
results = joblib.Parallel(n_jobs=CONFIG.DATALOADER.NUM_WORKERS*2, backend='threading', verbose=10, pre_dispatch="all")(
    [joblib.delayed(process)(i) for i in range(len(names))]
)

seg_preds, labels = zip(*results)

import tensorflow as tf
from model import MeanIoUWrapper
from tqdm import tqdm
from util import tensor
# Pixel Accuracy, Mean Accuracy, Class IoU, Mean IoU, Freq Weighted IoU
miou = MeanIoUWrapper(num_classes=CONFIG.DATASET.NUM_CLASSES,hung_match=CONFIG.DATASET.PSEUDO_LABELS_RATIO,
    ignore_class=CONFIG.DATASET.IGNORE_LABEL,name='mean_iou')
print('[INFO]: Compute stats after post-processing..')
step=64
for i in tqdm(range(0,len(seg_preds),step)):
    miou.update_state(tf.concat(seg_preds[i:i+step],axis=0),tf.concat(labels[i:i+step],axis=0))
np.save(join(path_stat,'miou_matrix.npy'),miou.total_cm.numpy())
with open(join(path_stat,'miou_summary.txt'), "w") as f:
    json.dump(miou.summary(), f, indent=4, sort_keys=True)
print(f'[INFO]: mIoU {round(float(miou.result().numpy()),4)}')
    
