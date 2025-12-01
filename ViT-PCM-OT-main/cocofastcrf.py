from main import set_env
path = 'data/coco14ss1/results/ssval/segs'
path_stat = 'data/coco14ss1/results/ssval/stats'
path_crf = 'data/coco14ss1/results/ssval/crf'
path_npy = 'data/coco14ss1/results/ssval/preds'
path_gt = 'datasets/coco14/annot'
path_rgb = 'datasets/coco14/rgb'
path_name = 'datasets/coco14/sets/val.txt'
names = open(path_name).read().splitlines()
from omegaconf import OmegaConf
config_path = 'configs/coco14ss.yaml'
CONFIG = OmegaConf.load(config_path)
#GPUs = str(CONFIG.EXP.NUM_GPUS)
#set_env(gpus='-1')
import joblib
import json
from os.path import join
from PIL import Image
import numpy as np
from os import makedirs
from crf import DenseCRF
makedirs(path_crf,exist_ok=True)
# CRF post-processor
postprocessor = DenseCRF(
    iter_max=CONFIG.CRF.ITER_MAX,
    pos_xy_std=CONFIG.CRF.POS_XY_STD,
    pos_w=CONFIG.CRF.POS_W,
    bi_xy_std=CONFIG.CRF.BI_XY_STD,
    bi_rgb_std=CONFIG.CRF.BI_RGB_STD,
    bi_w=CONFIG.CRF.BI_W,
)
from util import resize, dict2preds, create_pascal_label_colormap
palette = create_pascal_label_colormap()
print('[INFO]: Running parallel processing..')
import json
mapping = json.load(open('data/coco14ss1/results/ssval/stats/miou_summary.json'))["Class to Cluster Mapping"]
print(mapping)
map = np.array(list(mapping.values()))
#from skimage.transform import resize
# Process per sample
def process(index):
    name = names[index]
    image = np.array(Image.open(join(path_rgb,name+'.jpg')))
    segs = np.array(Image.open(join(path_gt,name+'.png')))
    h,w,_ = image.shape
    preds = dict2preds(np.load(join(path_npy,name+'.npy'), allow_pickle=True).item(), CONFIG.DATASET.NUM_CLASSES)
    preds = resize(preds,(h,w))
    #preds = np.asarray(Image.fromarray(preds).resize((w,h)))
    preds = np.take(preds,map,axis=-1)
    crf_preds = np.transpose(postprocessor(image, np.transpose(preds,(2,0,1))),(1,2,0)) # h w c -> c h w
    crf_segs = np.argmax(crf_preds, axis=-1).astype(np.uint8)
    pil_seg = Image.fromarray(crf_segs)
    pil_seg.putpalette(palette)
    pil_seg.save(join(path_crf,name+'.png'))
    return np.reshape(segs,[-1]), np.reshape(crf_segs,[-1])
# CRF in multi-process
results = joblib.Parallel(n_jobs=CONFIG.DATALOADER.NUM_WORKERS-2, verbose=20, pre_dispatch="3*n_jobs")(
    [joblib.delayed(process)(i) for i in range(len(names))]
)
#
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
np.save(join(path_stat,'miou_matrix_crf.npy'),miou.total_cm.numpy())
with open(join(path_stat,'miou_summary_crf.txt'), "w") as f:
    json.dump(miou.summary(), f, indent=4, sort_keys=True)
print(f'[INFO]: mIoU {round(float(miou.result().numpy()),4)}')
    
