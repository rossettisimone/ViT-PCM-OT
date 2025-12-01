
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