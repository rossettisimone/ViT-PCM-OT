#%%
import tensorflow as tf
P = [[1.5, 2.5, 0.7],
[2.1, 0.8, 1.2],
[1., 0.15, 1.7],
[2.1, 0.9, 1.5]]

P = tf.convert_to_tensor(P)
# %%
K = tf.exp(P)
# %%
v = tf.ones(tf.shape(P)[1])[...,None]
a = tf.ones(tf.shape(P)[0])[...,None]
b = tf.convert_to_tensor([0.7,0.25,0.05])[...,None]
# %%
for i in range(10):
    u = tf.math.divide(a,(K@v))
    print(u)
    v = tf.math.divide(b,(tf.transpose(K)@u))
    print(v)
# %%
P = tf.linalg.diag(u[:,0]) @ K @ tf.linalg.diag(v[:,0])
# %%



# %%
import json
import os
import numpy as np
vit = dict(np.load('keras_weights/ViT-B_16_imagenet21k+imagenet2012.npz', allow_pickle=True))


with open('vitb16keras.txt', "w") as f:
    json.dump({k:list(v.shape) for k,v in vit.items()}, f, indent=4, sort_keys=True) 

# %%
import numpy as np
import json
vit = dict(np.load('datasets/deep-spectral-segmentation/dino_vitb16.npz', allow_pickle=True))

vit = dict(np.load('dino_vitb16.npz', allow_pickle=True))

with open('dino_vitb16.txt', "w") as f:
    json.dump({k:list(v.shape) for k,v in vit.items()}, f, indent=4, sort_keys=True) 

# %%
vit = dict(np.load('datasets/deep-spectral-segmentation/dino_vitb8.npz', allow_pickle=True))


# %%
import tensorflow as tf
from model import get_model
from omegaconf import OmegaConf

CONFIG = OmegaConf.load('configs/voc12.yaml')
CONFIG.MODEL.NAME='ViT_B8'
model = get_model(CONFIG)
# %%
import tensorflow as tf
@tf.function
def tf_delete(tensor,index,row=True):
    sub = tf.range(tf.shape(tensor)[1])
    if row:
        sub = tf.range(tf.shape(tensor)[0])   
    sub = tf.squeeze(tf.where(tf.not_equal(sub,tf.cast(index,sub.dtype))))
    if row:
        return  tf.gather(tensor,sub,axis=0)
    return tf.transpose(tf.gather(tf.transpose(tensor),sub))
# %%
a = tf.tile(tf.range(10)[None],(10,1))

b = tf_delete(tf_delete(a,4),4,False)
b.shape
# %%
import tensorflow as tf

indices = tf.constant([[4], [3], [1], [7]])
updates = tf.constant([9, 10, 11, 12])
shape = tf.constant([8])
scatter = tf.scatter_nd(indices, updates, shape)
print(scatter)
# %%
import tensorflow as tf
from util import pil2pytorch

a = tf.ones((20,20,3))
b = pil2pytorch(a)
# %%
! pip install transformers
# %%
from huggingface_hub import from_pretrained_keras

model = from_pretrained_keras("probing-vits/vit-dino-base16")

# %%
import numpy as np
weights = dict()
for l in model.weights:
    weights[l.name.split(':')[0]]=l.value().numpy()

np.savez('dino_vitb16.npz',**weights)

# %%
import tensorflow as tf
o=model(tf.random.normal((1,224,224,3)))
# %%
import os
os.environ["CUDA_VISIBLE_DEVICES"]=-1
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
dataset = RandomAccessDataset(
    CONFIG.IMAGE.SIZE.TEST, 
    1, 
    'datasets/coco14/sets/val.txt', 
    'datasets/coco14/rgb', 
    'datasets/coco14/annot'
    )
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
results = joblib.Parallel(n_jobs=CONFIG.DATALOADER.NUM_WORKERS, verbose=1, pre_dispatch="all")(
    [joblib.delayed(process)(i) for i in range(len(dataset))]
)
seg_preds, labels, image_names = zip(*results)

import tensorflow as tf
tf.random.set_seed(1234)
from model import MeanIoUWrapper
# Pixel Accuracy, Mean Accuracy, Class IoU, Mean IoU, Freq Weighted IoU
miou = MeanIoUWrapper(num_classes=CONFIG.DATASET.NUM_CLASSES, \
    hung_match=CONFIG.DATASET.PSEUDO_LABELS_RATIO,
    ignore_class=CONFIG.DATASET.IGNORE_LABEL,name='mean_iou')
print('[INFO]: Compute stats after post-processing..')
miou.update_state(tf.concat(labels,axis=0),tf.concat(seg_preds,axis=0))
np.save(join(out_dir,'miou_matrix_crf.npy'),miou.total_cm.numpy())
with open(join(out_dir,f'miou_summary_crf.txt'), "w") as f:
    json.dump(miou.summary(), f, indent=4, sort_keys=True)
print(f'[INFO]: mIoU {round(float(miou.result().numpy()),4)}')
# %%
import json
# %%
h = json.load(open('hist_target4.json'))
# %%
# %%
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import tensorflow as tf
t = tf.range(len(h)).numpy()

H = tf.convert_to_tensor([i[-1] for i in h])[:,:,-1]
#%%
H /= tf.reduce_sum(H,axis=-1,keepdims=True)
#%%
HH = tf.reduce_sum(- H * tf.math.log(H),axis=-1).numpy()
# %%
import matplotlib.pyplot as plt
import numpy as np
import math
plt.plot(t,HH)
# plt.ylim([2.9, 21*(-1/21*math.log(1/21))])
#%%

path_s = 'datasets/coco14/annot'
path_d = 'datasets/coco14/annot_voc_palette'
path_name = 'datasets/coco14/sets/val.txt'
names = open(path_name).read().splitlines()
from util import create_pascal_label_colormap
palette = create_pascal_label_colormap()
import joblib
from os.path import join
from os import makedirs
makedirs(path_d,exist_ok=True)
from PIL import Image
import numpy as np
#%%
print('[INFO]: Running parallel processing..')
# Process per sample
def process(index):
    name = names[index]
    im = Image.fromarray(np.array(Image.open(join(path_s,name+'.png'))))
    im.putpalette(palette)
    im.save(join(path_d,name+'.png'))
    return None
# CRF in multi-process
results = joblib.Parallel(n_jobs=96, backend='threading', verbose=10, pre_dispatch="all")(
    [joblib.delayed(process)(i) for i in range(len(names))]
)
# %%

path_annot = 'datasets/coco14/annot_voc_palette'
path_name = 'datasets/coco14/sets/val.txt'
path_rgb = 'datasets/coco14/rgb'
path_save_tuple = 'data/coco14ss1/results/ssval/tuple'
path_preds_uss = 'data/coco14ss1/results/ssval/crf'
path_preds_wsss = 'data/coco14-/results/val/crf'
names = open(path_name).read().splitlines()
from util import create_pascal_label_colormap
palette = create_pascal_label_colormap()
import joblib
from os.path import join
from os import makedirs
from PIL import Image
import numpy as np
from model import MeanIoUWrapper
from omegaconf import OmegaConf

CONFIG = OmegaConf.load('configs/coco14ss.yaml')
# miou = MeanIoUWrapper(num_classes=CONFIG.DATASET.NUM_CLASSES, \
#     hung_match=CONFIG.DATASET.PSEUDO_LABELS_RATIO,
#     ignore_class=CONFIG.DATASET.IGNORE_LABEL,name='mean_iou')
#%%
import numpy as np

def _fast_hist(label_true, label_pred, n_class):
    mask = (label_true >= 0) & (label_true < n_class)
    hist = np.bincount(
        n_class * label_true[mask].astype(int) + label_pred[mask],
        minlength=n_class ** 2,
    ).reshape(n_class, n_class)
    return hist

def scores(label_trues, label_preds, n_class):
    np.seterr(divide='ignore', invalid='ignore')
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
    np.seterr(divide='warn', invalid='warn')

    return {
        "Pixel Accuracy": acc,
        "Mean Accuracy": acc_cls,
        "Frequency Weighted IoU": fwavacc,
        "Mean IoU": mean_iu,
        "Class IoU": cls_iu,
    }

#%%
ranges = [(i/100,(i+5)/100) for i in range(50,100,5)]
path_save_tuple_ranges = [join(path_save_tuple,f'{i}-{j}-miou-uss') for i,j in ranges]
for p in [path_save_tuple]+path_save_tuple_ranges: makedirs(p,exist_ok=True) 
path_save_tuple_ranges_dict = {path:[join(path,f'{i}-{j}-miou-wsss') for i,j in ranges] for path in path_save_tuple_ranges}
for p in sum(list(path_save_tuple_ranges_dict.values()),[]): makedirs(p,exist_ok=True) 
im_size = 8
#%%
print('[INFO]: Running parallel processing..')
range_ = np.array(ranges)
import matplotlib.pyplot as plt
# Process per sample
def process(index):
    name = names[index]
    annot = Image.open(join(path_annot,name+'.png'))
    annot_npy = np.array(annot)
    flat_annot = np.reshape(annot_npy,(-1,))
    num_classes = len(np.unique(flat_annot[flat_annot!=255]))
    pred_uss = Image.open(join(path_preds_uss,name+'.png'))
    pred_uss_npy = np.array(pred_uss)
    score_uss = round(scores(np.reshape(annot_npy,(-1,)),np.reshape(pred_uss_npy,(-1,)),CONFIG.DATASET.NUM_CLASSES).get("Mean IoU"),2)
    index_uss = np.where(np.logical_and(score_uss>=range_[:,0],score_uss<range_[:,1]))[0]
    if len(index_uss):
        pred_wsss = Image.open(join(path_preds_wsss,name+'.png'))
        pred_wsss_npy = np.array(pred_wsss)
        score_wsss = round(scores(np.reshape(annot_npy,(-1,)),np.reshape(pred_wsss_npy,(-1,)),CONFIG.DATASET.NUM_CLASSES).get("Mean IoU"),2)
        index_wsss = np.where(np.logical_and(score_wsss>=range_[:,0],score_wsss<range_[:,1]))[0]
        if len(index_wsss):
            rgb = Image.open(join(path_rgb,name+'.jpg'))
            # rgb_npy = np.array(rgb)
            path_key = path_save_tuple_ranges[int(index_uss[0])]
            save_path = join(path_save_tuple_ranges_dict[path_key][int(index_wsss[0])],name+'.png')
            f, ax = plt.subplots(1,4,figsize=(im_size,im_size),frameon=False)
            for a in ax:
                a.tick_params(left = False, right = False , labelleft = False ,
                            labelbottom = False, bottom = False)
            ax[0].imshow(rgb)
            ax[0].axis('off')
            ax[1].imshow(annot)
            ax[1].axis('off')
            ax[2].imshow(pred_wsss)
            ax[2].axis('off')
            ax[3].imshow(pred_uss)
            ax[3].axis('off')
            plt.subplots_adjust(wspace=0.02, hspace=0)
            plt.savefig(save_path,bbox_inches='tight',transparent=True, pad_inches=0, dpi=200)
            plt.close(f)

            return name, score_wsss, score_uss, num_classes
        return None
    return None
# CRF in multi-process
results = joblib.Parallel(n_jobs=96, backend='loky', verbose=10, pre_dispatch="all")(
    [joblib.delayed(process)(i) for i in range(len(names))]
)
results_ = [i for i in results if i!=None]
names, scores_wsss, scores_uss, num_classes = zip(*results_)
# %%
import csv

#%%
path_csv = join(path_save_tuple,'name_scorewsss_scoreuss.csv')
with open(path_csv,'w') as f:
    wr = csv.writer(f)
    wr.writerows(results, delimiter="   ")
# %%





















# %%


path_annot = 'datasets/coco14/annot_voc_palette'
path_name = 'datasets/coco14/sets/val.txt'
path_rgb = 'datasets/coco14/rgb'
path_save_tuple = 'data/coco14ss1/results/ssval/tuple'
path_save_stats = 'data/coco14ss1/results/ssval/stats'
path_preds_uss = 'data/coco14ss1/results/ssval/crf'
path_preds_wsss = 'data/coco14-/results/val/crf'
names = open(path_name).read().splitlines()
from util import create_pascal_label_colormap
palette = create_pascal_label_colormap()
import joblib
from os.path import join
from os import makedirs
from PIL import Image
import numpy as np
from model import MeanIoUWrapper
from omegaconf import OmegaConf
from scipy.optimize import linear_sum_assignment
CONFIG = OmegaConf.load('configs/coco14ss.yaml')
# miou = MeanIoUWrapper(num_classes=CONFIG.DATASET.NUM_CLASSES, \
#     hung_match=CONFIG.DATASET.PSEUDO_LABELS_RATIO,
#     ignore_class=CONFIG.DATASET.IGNORE_LABEL,name='mean_iou')
#%%

# %%


path_annot = 'datasets/voc12/VOCdevkit/VOC2012/SegmentationClass'
path_name = 'datasets/voc12/VOCdevkit/VOC2012/ImageSets/Segmentation/val.txt'
path_rgb = 'datasets/voc12/VOCdevkit/VOC2012/JPEGImages'
path_save_tuple = 'data/voc12/results/val/best'
path_save_stats = 'data/voc12/results/ssval/stats'
path_preds_uss = 'data/voc12/results/ssval/crf'
path_preds_wsss = 'data/voc12/results/val/crf'
names = open(path_name).read().splitlines()
from util import create_pascal_label_colormap
palette = create_pascal_label_colormap()
import joblib
from os.path import join
from os import makedirs
from PIL import Image
import numpy as np
from model import MeanIoUWrapper
from omegaconf import OmegaConf
from scipy.optimize import linear_sum_assignment
CONFIG = OmegaConf.load('configs/voc12ss.yaml')
#%%
import numpy as np

def _fast_hist(label_true, label_pred, n_class):
    mask = (label_true >= 0) & (label_true < n_class)
    hist = np.bincount(
        n_class * label_true[mask].astype(int) + label_pred[mask],
        minlength=n_class ** 2,
    ).reshape(n_class, n_class)
    return hist

def scores(label_trues, label_preds, n_class, summary=False):
    np.seterr(divide='ignore', invalid='ignore')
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
    np.seterr(divide='warn', invalid='warn')
    if summary:
        return {
            "Pixel Accuracy": acc,
            "Mean Accuracy": acc_cls,
            "Frequency Weighted IoU": fwavacc,
            "Mean IoU": mean_iu,
            "Class IoU": cls_iu,
        }
    else:
        return iu

def miou(label_trues, label_preds, n_class):
    np.seterr(divide='ignore', invalid='ignore')
    label_trues, label_preds = np.reshape(label_trues,(-1,)), np.reshape(label_preds,(-1,))
    label_preds = label_preds[label_trues!=255]
    label_trues = label_trues[label_trues!=255]
    label_trues = np.transpose(np.eye(n_class)[label_trues])
    label_preds = np.eye(n_class)[label_preds]
    tp = label_trues @ label_preds
    fp = (1-label_trues) @ label_preds # 21 x 21
    fn = label_trues @ (1-label_preds) # 21 x 21
    return np.nan_to_num(tp/(tp+fp+fn))

im_size = 8
#%%
print('[INFO]: Running parallel processing..')
import matplotlib.pyplot as plt
# Process per sample
def process(index):
    name = names[index]
    annot_npy = np.array(Image.open(join(path_annot,name+'.png')))
    pred_uss_npy = np.array(Image.open(join(path_preds_uss,name+'.png')))
    iou = miou(np.reshape(annot_npy,(-1,)),np.reshape(pred_uss_npy,(-1,)),CONFIG.DATASET.NUM_CLASSES)
    _, match = linear_sum_assignment(-iou)
    valid_classes = np.unique(annot_npy)
    valid_classes = valid_classes[valid_classes!=255]
    pred_uss_npy = np.take(np.eye(CONFIG.DATASET.NUM_CLASSES)[pred_uss_npy],match,axis=-1)
    to_delete = np.delete(np.arange(CONFIG.DATASET.NUM_CLASSES),valid_classes)
    pred_uss_npy[...,to_delete] *= 0
    pred_uss_npy = np.argmax(pred_uss_npy,axis=-1)

    return np.reshape(annot_npy,(-1,)), np.reshape(pred_uss_npy,(-1,))
# CRF in multi-process
results = joblib.Parallel(n_jobs=96, backend='loky', verbose=10, pre_dispatch="all")(
    [joblib.delayed(process)(i) for i in range(len(names))] #len(names)
)
annots, preds = zip(*results)
# %%

summary = scores(annots, preds, CONFIG.DATASET.NUM_CLASSES, summary=True)


#%%
import json

#%%
from os import makedirs
makedirs(path_save_stats,exist_ok=True)
with open(join(path_save_stats,'miou_xy.json'),'w') as f:
    json.dump(summary, f, indent=4)




# %%









# %%


path_annot = 'datasets/coco14/annot_voc_palette'
path_name = 'datasets/coco14/sets/val.txt'
path_rgb = 'datasets/coco14/rgb'
path_save_tuple = 'data/coco14ss1/results/ssval/best'
path_preds_uss = 'data/coco14ss1/results/ssval/crf'
path_preds_wsss = 'data/coco14-/results/val/crf'
from omegaconf import OmegaConf

CONFIG = OmegaConf.load('configs/coco14ss.yaml')

#%%

# path_annot = 'datasets/voc12/VOCdevkit/VOC2012/SegmentationClass'
# path_name = 'datasets/voc12/VOCdevkit/VOC2012/ImageSets/Segmentation/val.txt'
# path_rgb = 'datasets/voc12/VOCdevkit/VOC2012/JPEGImages'
# path_save_tuple = 'data/voc12/results/best_val'
# path_save_stats = 'data/voc12/results/stats'
# path_preds_uss = 'data/voc12/results/ssval/crf'
# path_preds_wsss = 'data/voc12/results/val/crf'
# from omegaconf import OmegaConf

# CONFIG = OmegaConf.load('configs/voc12ss.yaml')

#%%
names = open(path_name).read().splitlines()
from util import create_pascal_label_colormap
palette = create_pascal_label_colormap()
import joblib
from os.path import join
from os import makedirs
from PIL import Image
import numpy as np
from model import MeanIoUWrapper
# miou = MeanIoUWrapper(num_classes=CONFIG.DATASET.NUM_CLASSES, \
#     hung_match=CONFIG.DATASET.PSEUDO_LABELS_RATIO,
#     ignore_class=CONFIG.DATASET.IGNORE_LABEL,name='mean_iou')
#%%
import numpy as np

def _fast_hist(label_true, label_pred, n_class):
    mask = (label_true >= 0) & (label_true < n_class)
    hist = np.bincount(
        n_class * label_true[mask].astype(int) + label_pred[mask],
        minlength=n_class ** 2,
    ).reshape(n_class, n_class)
    return hist

def scores(label_trues, label_preds, n_class):
    np.seterr(divide='ignore', invalid='ignore')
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
    np.seterr(divide='warn', invalid='warn')

    return {
        "Pixel Accuracy": acc,
        "Mean Accuracy": acc_cls,
        "Frequency Weighted IoU": fwavacc,
        "Mean IoU": mean_iu,
        "Class IoU": cls_iu,
    }

#%%
ranges = [(i/100,(i+5)/100) for i in range(70,100,5)]
path_save_tuple_ranges_uss = [join(path_save_tuple,f'{i}-{j}-miou-uss') for i,j in ranges] 
path_save_tuple_ranges_wsss = [join(path_save_tuple,f'{i}-{j}-miou-wsss') for i,j in ranges]
for p in [path_save_tuple]+path_save_tuple_ranges_uss+path_save_tuple_ranges_wsss: makedirs(p,exist_ok=True) 
im_size = 8
#%%
print('[INFO]: Running parallel processing..')
range_ = np.array(ranges)
import matplotlib.pyplot as plt
# Process per sample
def process(index):
    name = names[index]
    annot = Image.open(join(path_annot,name+'.png'))
    annot_npy = np.array(annot)
    flat_annot = np.reshape(annot_npy,(-1,))
    num_classes = len(np.unique(flat_annot[flat_annot!=255]))
    pred_uss = Image.open(join(path_preds_uss,name+'.png'))
    pred_uss_npy = np.array(pred_uss)
    score_uss = round(scores(np.reshape(annot_npy,(-1,)),np.reshape(pred_uss_npy,(-1,)),CONFIG.DATASET.NUM_CLASSES).get("Mean IoU"),2)
    index_uss = np.where(np.logical_and(score_uss>=range_[:,0],score_uss<range_[:,1]))[0]
    pred_wsss = Image.open(join(path_preds_wsss,name+'.png'))
    pred_wsss_npy = np.array(pred_wsss)
    score_wsss = round(scores(np.reshape(annot_npy,(-1,)),np.reshape(pred_wsss_npy,(-1,)),CONFIG.DATASET.NUM_CLASSES).get("Mean IoU"),2)
    index_wsss = np.where(np.logical_and(score_wsss>=range_[:,0],score_wsss<range_[:,1]))[0]
    if len(index_uss) or len(index_wsss):
        rgb = Image.open(join(path_rgb,name+'.jpg'))
    if len(index_uss):
        path_key = join(path_save_tuple_ranges_uss[int(index_uss[0])],str(num_classes))
        makedirs(path_key,exist_ok=True)
        save_path = join(path_key,name+'.png')
        
        f, ax = plt.subplots(1,3,figsize=(im_size,im_size),frameon=False)
        for a in ax:
            a.tick_params(left = False, right = False , labelleft = False ,
                        labelbottom = False, bottom = False)
        ax[0].imshow(rgb)
        ax[0].axis('off')
        ax[1].imshow(annot)
        ax[1].axis('off')
        ax[2].imshow(pred_uss)
        ax[2].axis('off')
        plt.subplots_adjust(wspace=0.02, hspace=0)
        plt.savefig(save_path,bbox_inches='tight',transparent=True, pad_inches=0, dpi=200)
        plt.close(f)

    if len(index_wsss):
        path_key = join(path_save_tuple_ranges_wsss[int(index_wsss[0])],str(num_classes))
        makedirs(path_key,exist_ok=True)
        save_path = join(path_key,name+'.png')

        f, ax = plt.subplots(1,3,figsize=(im_size,im_size),frameon=False)
        for a in ax:
            a.tick_params(left = False, right = False , labelleft = False ,
                        labelbottom = False, bottom = False)
        ax[0].imshow(rgb)
        ax[0].axis('off')
        ax[1].imshow(annot)
        ax[1].axis('off')
        ax[2].imshow(pred_wsss)
        ax[2].axis('off')
        plt.subplots_adjust(wspace=0.02, hspace=0)
        plt.savefig(save_path,bbox_inches='tight',transparent=True, pad_inches=0, dpi=200)
        plt.close(f)
    return None, None
# CRF in multi-process
results = joblib.Parallel(n_jobs=96, backend='loky', verbose=10, pre_dispatch="all")(
    [joblib.delayed(process)(i) for i in range(len(names))]
)
_, _ = zip(*results)
# %%
from omegaconf import OmegaConf
config_path = 'configs/voc12.yaml'
CONFIG = OmegaConf.load(config_path)
GPUs = str(CONFIG.EXP.NUM_GPUS)
from main import set_env
set_env(gpus=GPUs)
import os
import tensorflow as tf
tf.random.set_seed(1234)
from dataloader import DatasetVITPCMDistributed
from model import ViT
val_set = DatasetVITPCMDistributed(CONFIG, 'test', 1).get_dataset()

model = ViT(CONFIG)

it = iter(val_set)
#%%
data = next(it)
image = data.get('image')
#%%
# %%
output, attentions = model(image, training=False)
nh = attentions.shape[1] # number of head
# we keep only the output patch attention
attentions = tf.reshape(attentions[0, :, 0, 1:],(nh, -1))
featmap_size = 60
# if args.threshold is not None:
#     # we keep only a certain percentage of the mass
#     val, idx = torch.sort(attentions)
#     val /= torch.sum(val, dim=1, keepdim=True)
#     cumval = torch.cumsum(val, dim=1)
#     th_attn = cumval > (1 - args.threshold)
#     idx2 = torch.argsort(idx)
#     for head in range(nh):
#         th_attn[head] = th_attn[head][idx2[head]]
#     th_attn = th_attn.reshape(nh, w_featmap, h_featmap).float()
#     # interpolate
#     th_attn = nn.functional.interpolate(th_attn.unsqueeze(0), scale_factor=args.patch_size, mode="nearest")[0].cpu().numpy()


# we keep only a certain percentage of the mass
# val = tf.sort(attentions) 
# idx = tf.argsort(attentions)
# val /= tf.reduce_sum(val, axis=1, keepdims=True)
# cumval = tf.math.cumsum(val, axis=1)
# th_attn = cumval > (1 - 0.3)
# idx2 = tf.argsort(idx)
# th_attn_list = []
# for head in range(nh):
#     th_attn_list.append(tf.gather(th_attn[head],[idx2[head]]))
# attentions = tf.stack(th_attn_list)
attentions = tf.reshape(attentions, (nh, featmap_size, featmap_size))
# interpolate

# %% 
import torch 
vitb16 = torch.hub.load('facebookresearch/dino:main', 'dino_vitb16')
vitb16.eval()
with torch.no_grad():
    im = torch.ones(1,3,384,384)
    out_t = vitb16(im)
#%%
from omegaconf import OmegaConf

from vit_keras import vit
from tensorflow.keras import Model

def ViT(config: OmegaConf, *args, **kwargs):
    vit_builder = dict(ViT_L16=vit.vit_l16,ViT_B16=vit.vit_b16,ViT_S16=vit.vit_s16,ViT_B8=vit.vit_b8)
    print(f'[INFO]: init model from {config.MODEL.PRETRAINED}')
    backbone = vit_builder[config.MODEL.NAME](image_size = config.IMAGE.SIZE.TRAIN,
        pretrained = True, include_top = False, pretrained_top = False,
        weights = config.MODEL.PRETRAINED if config.MODEL.PRETRAINED != None else "imagenet21k+imagenet2012")
    # remove [cls] token
    features = backbone.get_layer('Transformer/encoder_norm').output[:,0]
    return Model(inputs=backbone.input, outputs=features, *args, **kwargs)

from omegaconf import OmegaConf
config_path = 'configs/voc12.yaml'
CONFIG = OmegaConf.load(config_path)
GPUs = str(CONFIG.EXP.NUM_GPUS)
from main import set_env
set_env(gpus=GPUs)
vitb16k = ViT(CONFIG)
import tensorflow as tf
im = tf.ones((1,384,384,3))
out_k = vitb16k(im, training=False)
# %%
import matplotlib.pyplot as plt

plt.imshow(data.get('original_image')[0])
# %%
for i in range(attentions.shape[0]):
    plt.imshow(attentions[i])
    plt.show()

# %%
import numpy as np
# %%
w = np.load('keras_weights_vit_b16.npz',allow_pickle=True)
# %%
for k,v in w.items():
    print(k,v.shape)
# %%
import json
with open('vitb16kerasnew.txt', "w") as f:
    json.dump({k:list(v.shape) for k,v in w.items()}, f, indent=4, sort_keys=True) 

    


# %%
dino_dict =  dict(np.load('keras_weights_vit_b16.npz',allow_pickle=True))
ours_dict = dict(np.load('keras_weights/ViT-B_16_imagenet21k+imagenet2012.npz', allow_pickle=True))

translation = {}
translation['cls'] = 'cls'
translation['conv_projection/bias'] = 'embedding/bias'
translation['conv_projection/kernel'] = 'embedding/kernel'
translation['classification_head/bias'] = 'head/bias'
translation['classification_head/kernel'] = 'head/kernel'
translation['pos_embedding'] = 'Transformer/posembed_input/pos_embedding'
translation['layer_norm/beta'] = 'Transformer/encoder_norm/bias'
translation['layer_norm/gamma'] = 'Transformer/encoder_norm/scale'

for i in range(12):
    translation[f'transformer_block_{i}/attention/query/kernel'] = f'Transformer/encoderblock_{i}/MultiHeadDotProductAttention_1/query/kernel'
    translation[f'transformer_block_{i}/attention/query/bias'] = f'Transformer/encoderblock_{i}/MultiHeadDotProductAttention_1/query/bias'
    translation[f'transformer_block_{i}/attention/key/kernel'] = f'Transformer/encoderblock_{i}/MultiHeadDotProductAttention_1/key/kernel'
    translation[f'transformer_block_{i}/attention/key/bias'] = f'Transformer/encoderblock_{i}/MultiHeadDotProductAttention_1/key/bias'
    translation[f'transformer_block_{i}/attention/value/kernel'] = f'Transformer/encoderblock_{i}/MultiHeadDotProductAttention_1/value/kernel'
    translation[f'transformer_block_{i}/attention/value/bias'] = f'Transformer/encoderblock_{i}/MultiHeadDotProductAttention_1/value/bias'

    translation[f'transformer_block_{i}/output/dense/kernel'] = f'Transformer/encoderblock_{i}/MultiHeadDotProductAttention_1/out/kernel'
    translation[f'transformer_block_{i}/output/dense/bias'] = f'Transformer/encoderblock_{i}/MultiHeadDotProductAttention_1/out/bias'

    translation[f'transformer_block_{i}/dense_0/kernel'] = f'Transformer/encoderblock_{i}/MlpBlock_3/Dense_0/kernel'
    translation[f'transformer_block_{i}/dense_0/bias'] = f'Transformer/encoderblock_{i}/MlpBlock_3/Dense_0/bias'
    translation[f'transformer_block_{i}/dense_1/kernel'] = f'Transformer/encoderblock_{i}/MlpBlock_3/Dense_1/kernel'
    translation[f'transformer_block_{i}/dense_1/bias'] = f'Transformer/encoderblock_{i}/MlpBlock_3/Dense_1/bias'

    translation[f'transformer_block_{i}/layer_norm_0/gamma'] = f'Transformer/encoderblock_{i}/LayerNorm_0/scale'
    translation[f'transformer_block_{i}/layer_norm_0/beta'] = f'Transformer/encoderblock_{i}/LayerNorm_0/bias'
    translation[f'transformer_block_{i}/layer_norm_1/gamma'] = f'Transformer/encoderblock_{i}/LayerNorm_2/scale'
    translation[f'transformer_block_{i}/layer_norm_1/beta'] = f'Transformer/encoderblock_{i}/LayerNorm_2/bias'

print(set(dino_dict.keys()).difference(set(translation.keys())))

print(set(ours_dict.keys()).difference(set(translation.values())))

#%%
import tensorflow as tf
def torch_to_tf_interpolate_pos_encoding(x, target_shape, num_extra_tokens=1):
    M, N, C = target_shape
    N = N - num_extra_tokens
    class_pos_embed = x[:, :num_extra_tokens]
    patch_pos_embed = x[:, num_extra_tokens:]
    # patch_pos_embed = tf.image.resize(patch_pos_embed, (N, C))
    print("1 -", patch_pos_embed.shape)
    new_shape = tf.cast(tf.math.sqrt(tf.cast(N, tf.float32)),tf.int32)
    old_shape = tf.cast(tf.math.sqrt(tf.cast(x.shape[1], tf.float32)),tf.int32)
    patch_pos_embed = tf.image.resize(
        tf.reshape(patch_pos_embed, (M, old_shape, old_shape, C)),
        (new_shape, new_shape),
        method=tf.image.ResizeMethod.BICUBIC,
    )
    
    patch_pos_embed = tf.reshape(patch_pos_embed, (M, N, C))
    print("2 -", patch_pos_embed.shape)
    return tf.concat((class_pos_embed, patch_pos_embed), axis=1)
# %%

new_dict ={}

for k,v in dino_dict.items():
    if k == 'pos_embedding':
        v = torch_to_tf_interpolate_pos_encoding(v, (1, int((384/16)**2)+1, 768))
    new_dict[translation[k]] = v

# %%
np.savez('ViT-B_16_dino_imagenet21k+imagenet2012.npz',**new_dict)
# %%
