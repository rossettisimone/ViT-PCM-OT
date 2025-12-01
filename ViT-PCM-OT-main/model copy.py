#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 12 20:47:01 2021

@author: simone

"""
import os
import numpy as np
import tensorflow as tf
from vit_keras import vit
import tensorflow_addons as tfa
from omegaconf import OmegaConf
from tensorflow.keras import Model
from typing import List, Optional, Tuple
from tensorflow.keras.metrics import MeanIoU
from tensorflow.keras.regularizers import L2
from tensorflow.keras.callbacks import Callback
from tensorflow.keras.layers import Dense, \
    Dropout, GlobalMaxPooling2D, Activation, \
    TimeDistributed, LSTM, Bidirectional, Layer 
from tensorflow.keras.losses import Reduction
from tensorflow.keras.initializers import RandomNormal
from util import resize, ignore_labels, i2p, \
        p2i, flat, iT, affine_patch_level, tensor, \
        apply_affine_transform_batch, revert_affine_transform_batch, \
        extract_nonoverlapping_patches_inverse, extract_nonoverlapping_patches, fix_json_ndarray
from tensorflow.keras.losses import BinaryCrossentropy, CategoricalCrossentropy
from dataloader import IMAGE, IMAGE_CROP, CLASS_LABELS, SEG_LABELS, AFFINE, AFFINE_CROP, PSEUDO_CLASS_LABELS, SAL_LABEL
from tqdm import tqdm
import tensorflow_probability as tfp
from scipy.optimize import linear_sum_assignment

FEATURES_FIFO = 'features_fifo'
FEATURES_T_FIFO = 'features_t_fifo'
LABELS_FIFO = 'labels_fifo'
FIFO_LAST_ELEM = 'fifo_last_elem'
FIFO_MAX_CAPACITY = 'fifo_max_capacity'

def get_model(config: OmegaConf, *args, **kwargs):
    '''
    Return VIT-PCM for WSSS task
    '''
    backbone = ViT(config, name='patch_encoder')
    features = p2i(backbone.output)
    features_hv = HVBiLSTM(hidden_dim=config.MODEL.HIDDEN_SIZE,
        dropout=config.SOLVER.DROPOUT,  \
        name='patch_conditioning', *args, **kwargs)(features)
    output = PC(num_categories=config.DATASET.NUM_CLASSES,
        dropout=config.SOLVER.DROPOUT,  \
        name='patch_classifier', *args, **kwargs)(features_hv)
    model = VITPCM(inputs=backbone.input, outputs=output, \
        config=config, name='vit_pcm', *args, **kwargs)
    if config.MODEL.INIT_MODEL is not None:
        print(f'[INFO]: load model from {config.MODEL.INIT_MODEL}')
        model.load_weights(
            config.MODEL.INIT_MODEL,
            by_name=True,skip_mismatch=True)
    return model

def ViT(config: OmegaConf, *args, **kwargs):
    vit_builder = dict(ViT_L16=vit.vit_l16,ViT_B16=vit.vit_b16,ViT_S16=vit.vit_s16,ViT_B8=vit.vit_b8)
    print(f'[INFO]: init model from {config.MODEL.PRETRAINED}')
    backbone = vit_builder[config.MODEL.NAME](image_size = config.IMAGE.SIZE.TRAIN,
        pretrained = True, include_top = False, pretrained_top = False,
        weights = config.MODEL.PRETRAINED if config.MODEL.PRETRAINED != None else "imagenet21k+imagenet2012")
    # remove [cls] token
    features = backbone.get_layer('Transformer/encoder_norm').output[:,1:]
    return Model(inputs=backbone.input, outputs=features, *args, **kwargs)

class VITPCM(Model):
    '''
    This class implements a Wrapper for the VITPCM for WSSS problem
    '''
    def __init__(self, config: OmegaConf, *args, **kwargs):
        super(VITPCM, self).__init__(*args, **kwargs)
        self.config = config
        num_classes = self.config.DATASET.NUM_CLASSES
        do_hung_match = bool(self.config.DATASET.PSEUDO_LABELS_RATIO) | self.config.DATASET.DO_HUNG_MATCH
        f1_macro = F1ScoreWrapper(
                ignore_class=self.config.DATASET.BACKGROUND_LABEL,
                num_classes=num_classes, hung_match=do_hung_match,
                average='macro', threshold=0.5,name= 'f1_macro')
        f1_micro = F1ScoreWrapper(
            ignore_class=self.config.DATASET.BACKGROUND_LABEL,
            num_classes=num_classes, hung_match=do_hung_match,
            average='micro', threshold=0.5,name= 'f1_micro')
        mean_iou = MeanIoUWrapper(num_classes=num_classes, hung_match=do_hung_match,
            ignore_class=self.config.DATASET.IGNORE_LABEL,name='mean_iou')
        self.metrics_list = [f1_macro, f1_micro, mean_iou]
        
        if self.config.DATASET.PSEUDO_LABELS_RATIO:
            self.metrics_list.append(F1ScoreWrapper(
                ignore_class=self.config.DATASET.BACKGROUND_LABEL,
                num_classes=num_classes, hung_match=self.config.DATASET.PSEUDO_LABELS_RATIO,
                average='micro', threshold=0.5,name= 'f1_micro_pseudo_label'))
            self.metrics_list.append(F1ScoreWrapper(
                ignore_class=self.config.DATASET.BACKGROUND_LABEL,
                num_classes=num_classes, hung_match=self.config.DATASET.PSEUDO_LABELS_RATIO,
                average='macro', threshold=0.5,name= 'f1_macro_pseudo_label'))
        
        self.area_freq_ratio = tf.Variable(
            initial_value=tf.concat([tf.ones((num_classes,))/num_classes],axis=0),
            trainable=False
        )
        
        if self.config.SOLVER.QUEUE.CAPACITY != None:
            out_labels_size = (self.config.DATASET.NUM_CLASSES,)
            out_feat_size = self.config.DATASET.AUGMENTATIONS.SCALE_SIZE//self.config.MODEL.PATCH_SIZE
            out_feat_shape = [out_feat_size,out_feat_size,self.config.MODEL.HIDDEN_SIZE*4]
            capacity = max([self.config.SOLVER.QUEUE.CAPACITY,self.config.SOLVER.BATCH_SIZE.TRAIN])
            self.queue_dict = {
                name: CustomFIFOQueue(capacity=capacity, name=name) for name in [LABELS_FIFO,FEATURES_FIFO,FEATURES_T_FIFO]
            }
            for name, shape in zip([LABELS_FIFO,FEATURES_FIFO,FEATURES_T_FIFO],[out_labels_size,out_feat_shape,out_feat_shape]):
                self.queue_dict[name].build(shape)
        else:
            self.queue_dict = None
        

    def compile(self, optimizer):
        super(VITPCM, self).compile()
        self.optimizer = optimizer

    def train_step(self, data):
        images = data.get(IMAGE)
        class_labels = None 
        with tf.GradientTape() as tape:
            outputs = self(images,training=True)
            record = dict()
            if self.config.SOLVER.LOSS_MCE:
                class_labels = data.get(PSEUDO_CLASS_LABELS if self.config.DATASET.PSEUDO_LABELS_RATIO else CLASS_LABELS)
                record.update(compute_masked_mce_loss(outputs, class_labels))
            if self.config.SOLVER.LOSS_REG:
                record.update(compute_reg_loss(self))
            if self.config.SOLVER.LOSS_SWAP:
                num_crops = int(self.config.DATASET.AUGMENTATIONS.NUM_CROPS)
                sal_label = data.get(SAL_LABEL) if self.config.DATASET.USE_SALIENCY else None
                for crop_num in range(num_crops):
                    # outputs_et = self(data.get(IMAGE_CROP.format(crop_num=crop_num)),training=True)
                    outputs_et = self.merged_step(data.get(IMAGE_CROP.format(crop_num=crop_num)), training=True)     
                    record.update(compute_swap_loss(self, outputs, outputs_et, data.get(AFFINE), \
                        data.get(AFFINE_CROP.format(crop_num=crop_num)), class_labels, \
                        num_crops, self.config.SOLVER.UNIT_AREA, seg_labels=data.get(SEG_LABELS), sal_label=sal_label), num_crops=num_crops)
            record.update(dict(loss=sum(record.values())))
        gradients = tape.gradient(record.get('loss'), self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        record.update(compute_metrics(self.metrics, outputs, \
            data.get(CLASS_LABELS), data.get(SEG_LABELS), \
            data.get(PSEUDO_CLASS_LABELS)))
        record.update(dict(lr=self.optimizer.lr))
        return record

    def test_step(self, data):
        outputs = self(data.get(IMAGE),training=False)
        record = compute_metrics(self.metrics, outputs, \
            data.get(CLASS_LABELS), data.get(SEG_LABELS), \
            data.get(PSEUDO_CLASS_LABELS))
        return record
    
    def infer(self, image, class_labels: Optional[tf.Tensor] = None) -> tf.Tensor:
        preds = self(image,training=False).get('preds')
        return preds if class_labels is None else merge_class_labels(preds, class_labels)

    def merged_step(self, batch, training=True, n=2):
        B = tf.shape(batch)[0]
        D = self.config.DATASET.AUGMENTATIONS.SCALE_SIZE
        merged_batch = extract_nonoverlapping_patches_inverse(
            tf.ones((B//n**2,D*n,D*n,3)),batch[:n**2*B//n**2],size=D)
        return self(merged_batch, training=training)

    @property
    def metrics(self):
        return self.metrics_list

    def warmup(self):
        self.freeze(False)
        self.get_layer('patch_conditioning').trainable = True
        self.get_layer('patch_classifier').trainable = True
        self.show()

    def unfreeze(self):
        n_block = sum([1 for layer in self.layers if 'encoderblock' in layer.name])
        trainables = ['Transformer/encoder_norm'] + [f'Transformer/encoderblock_{i}' \
                for i in range(n_block-self.config.MODEL.NUM_BLOCK_UNFREEZE,n_block)]
        for layer_name in trainables:
            self.get_layer(layer_name).trainable = True
        self.show()
    
    def freeze(self, summary=True):
        for layer in self.layers:
            self.get_layer(layer.name).trainable = False
        self.show()

    def show(self):
        self.summary(expand_nested=True, show_trainable=True)

class HVBiLSTM(Layer):
    '''
    HVBiLSTM for patch conditioning
    '''
    def __init__(self, 
        hidden_dim: int = 384, 
        dropout: float = 0.1, 
        *args, **kwargs):
        super(HVBiLSTM, self).__init__(*args, **kwargs)
        self.drop = Dropout(dropout)
        self.HBiLSTM = TimeDistributed(
            Bidirectional(
                LSTM(hidden_dim,dropout=dropout,
                return_sequences=True,name='lstm_rows'),
                name='bidirection_rows'),
                name='temporal_rows')
        self.VBiLSTM = TimeDistributed(
            Bidirectional(
                LSTM(hidden_dim,dropout=dropout,
                return_sequences=True,name='lstm_cols'),
                name='bidirection_cols'),
                name='temporal_cols')

    def build(self, input_shape):
        self.HBiLSTM.build(input_shape)
        self.VBiLSTM.build(input_shape)

    def call(self, features, training=True):
        features_grid = self.drop(features,training=training) # B x (Gh x Gw) x F -> B x Gh x Gw x F
        features_grid_h = self.HBiLSTM(features_grid) # B x Gh x Gw x F -> B x Gh x Gw x D1
        features_grid_v = iT(self.VBiLSTM(iT(features_grid))) # B x Gh x Gw x F -> B x Gw x Gh x D2
        features_hv = tf.concat([features_grid_h, features_grid_v],axis=-1) # B x Gh x Gw x D
        return features_hv

class PC(Layer):
    '''
    Patch Classifier and Max Pooling
    '''
    def __init__(self,
        num_categories: int = 21,
        dropout: float = 0.1,
        *args,**kwargs):
        super(PC, self).__init__(*args,**kwargs)
        self.drop = Dropout(dropout)
        self.layer = Dense(units=num_categories, 
            kernel_initializer=RandomNormal(mean=0.0, stddev=0.05, seed=None),
            kernel_regularizer=L2(0.01),use_bias=False,activation=None,name='classifier')
        self.softmax = Activation('softmax', name='preds')
        self.pool = GlobalMaxPooling2D(data_format='channels_last',keepdims=False)

    def build(self, input_shape):
        self.layer.build(input_shape)

    def call(self, features, training=True):
        drop = self.drop(features, training=training)
        logits = self.layer(drop)
        preds = self.softmax(logits)
        pooled_preds = self.pool(preds)
        return dict(logits=logits, preds=preds, pooled_preds=pooled_preds, features=features)

def compute_reg_loss(model):
    loss = tf.reduce_mean(model.get_layer('patch_classifier').losses)
    return {f"reg_loss": loss}

def parse_outputs(output, output_t, affine, affine_t, patch_size, scale_size):
    affine_t = affine_patch_level(affine_t, patch_size)
    affine = affine_patch_level(affine, patch_size)
    output = apply_affine_transform_batch(revert_affine_transform_batch(output, affine),affine_t)
    output_t = extract_nonoverlapping_patches(output_t,size=scale_size//patch_size)
    return output, output_t

def compute_cce_loss(outputs, outputs_t, affine, affine_t, labels, patch_size, scale_size):
    preds, preds_t = parse_outputs(outputs.get('preds'), outputs_t.get('preds'), affine, affine_t, patch_size, scale_size)
    cce_loss = CategoricalCrossentropy(reduction=Reduction.NONE,name='cce')
    loss = tf.reduce_mean(cce_loss(y_true=tf.stop_gradient(merge_class_labels(preds, labels)), y_pred=preds_t))
    return {f"cce_loss": loss}

def fast_sinkhorn_knopp(Q, target_dist=None, num_iter=3, epsilon=4e-1, to_kernel=False):
    '''
    Cuturi, M.: Sinkhorn distances: Lightspeed computation of optimal transport. 
    In: Advances in Neural Information Processing Systems (NeurIPS) (2013)
    '''
    Q = tf.transpose(Q)
    if to_kernel:
        Q = tf.exp(- Q / epsilon) 
    else:
        Q **= 1/epsilon
    r = target_dist if tf.is_tensor(target_dist) else \
        tf.ones_like(tf.shape(Q)[0], dtype=tf.float32) / tf.cast(tf.shape(Q)[0],tf.float32) # support also unbalanced distributions
    c = tf.ones_like(tf.shape(Q)[1], dtype=tf.float32) / tf.cast(tf.shape(Q)[1],tf.float32)
    for _ in range(num_iter):
        Q *= tf.expand_dims(tf.math.divide_no_nan(r, tf.reduce_sum(Q, axis=1)), axis=1)
        Q *= tf.expand_dims(tf.math.divide_no_nan(c,tf.reduce_sum(Q, axis=0)), axis=0)
    return tf.transpose(tf.math.divide_no_nan(Q, tf.reduce_sum(Q, axis=0, keepdims=True)))

def fast_sinkhorn_knopp_3D(Q, target_dist=None, num_iter=5, epsilon=4e-1, to_kernel=False):
    '''
    Cuturi, M.: Sinkhorn distances: Lightspeed computation of optimal transport. 
    In: Advances in Neural Information Processing Systems (NeurIPS) (2013)
    '''
    lamb = 1/epsilon
    Q = tf.exp(- Q * lamb) if to_kernel else  Q ** lamb # B x P x K
    Q = tf.transpose(Q / tf.reduce_sum(Q, axis=[1, 2], keepdims=True), perm=[0, 2, 1]) # B x K x P
    r = target_dist if tf.is_tensor(target_dist) else \
        tf.ones((tf.shape(Q)[0], tf.shape(Q)[1]), dtype=tf.float32) / tf.cast(tf.shape(Q)[1],tf.float32) # B x K
    c = tf.ones((tf.shape(Q)[0], tf.shape(Q)[2]), dtype=tf.float32) / tf.cast(tf.shape(Q)[2],tf.float32) # B x P
    for _ in range(num_iter):
        Q *= tf.expand_dims(tf.math.divide_no_nan(r, tf.reduce_sum(Q, axis=2)), axis=2)
        Q *= tf.expand_dims(tf.math.divide_no_nan(c, tf.reduce_sum(Q, axis=1)), axis=1)
    return tf.transpose(tf.math.divide_no_nan(Q, tf.reduce_sum(Q, axis=1, keepdims=True)), perm=[0, 2, 1])

def get_target_dist(area_freq_ratio, image_labels, global_dist=True): #image_labels with one_hot label from class 1 to 20
    
    def get_global_target_dist():
        image_labels_prior = tf.cast(tf.reduce_sum(image_labels, axis=0),tf.float32)
        image_labels_prior = tf.math.divide_no_nan(tf.reduce_sum(image_labels, axis=0),tf.reduce_sum(image_labels_prior)) #estimate frequency of each class in the label masks
        target_dist = area_freq_ratio * image_labels_prior
        return tf.math.divide_no_nan(target_dist,tf.reduce_sum(target_dist))
    
    def get_local_target_dist():
        target_dist = tf.cast(image_labels,tf.float32) * area_freq_ratio[None]
        return tf.math.divide_no_nan(target_dist,tf.reduce_sum(target_dist, axis=-1, keepdims=True)) 

    if global_dist:
        func = get_global_target_dist
    else:
        func = get_local_target_dist
    return func()

def update_queue(queue, vals, mask):
    batch_size = tf.shape(vals)[0]
    queue_size = tf.shape(queue)[0]
    batch_to_keep = tf.minimum(batch_size,queue_size)
    queue_to_keep = tf.maximum(0,queue_size-batch_to_keep)
    queue.assign(tf.concat([vals[:batch_to_keep], queue[:queue_to_keep]],axis=0))
    return queue[:mask]

def update_queue_dict(queue_dict, labels, feat, feat_t):
    # labels = update_queue(queue_dict[LABELS_FIFO],labels,queue_dict[FIFO_LAST_ELEM])
    # feat = update_queue(queue_dict[FEATURES_FIFO],feat,queue_dict[FIFO_LAST_ELEM])
    # feat_t = update_queue(queue_dict[FEATURES_T_FIFO],feat_t,queue_dict[FIFO_LAST_ELEM])
    labels = queue_dict[LABELS_FIFO](labels)
    feat = queue_dict[FEATURES_FIFO](feat)
    feat_t = queue_dict[FEATURES_T_FIFO](feat_t)
    return labels, feat, feat_t

def compute_swap_loss(model, outputs, outputs_t, affine, affine_t, labels, num_crops=1, unit_area='update', seg_labels=None, sal_label=None): #local_global=False, cosine_distance=False
    
    feat, feat_t = parse_outputs(outputs.get('features'), outputs_t.get('features'), affine, affine_t, model.config.MODEL.PATCH_SIZE, model.config.DATASET.AUGMENTATIONS.SCALE_SIZE)
    batch, dim = tf.shape(feat)[0],tf.shape(feat)[1]
    size = batch * dim**2
    if model.queue_dict != None:   
        labels, feat, feat_t = update_queue_dict(model.queue_dict, labels, feat, feat_t)
    
    feat_w = model.get_layer('patch_classifier').layer.kernel
    preds = tf.nn.softmax(tf.matmul(feat,feat_w),axis=-1)
    preds_t = tf.nn.softmax(tf.matmul(feat_t,feat_w),axis=-1)
    mask = tf.cast(tf.tile(labels[:,None,None],(1,dim,dim,1)),preds.dtype) if labels!=None else tf.ones_like(preds)
    target, target_t = tf.identity(preds), tf.identity(preds_t)

    # if local_global:
    #     target, target_t, mask = i2p(target), i2p(target_t), i2p(mask)

    #     target = fast_sinkhorn_knopp_3D(target*mask, get_target_dist(model.area_freq_ratio, labels, False), num_iter=model.config.SOLVER.SINK_ITER, epsilon=model.config.SOLVER.SINK_EPS, to_kernel=False)
    #     target_t = fast_sinkhorn_knopp_3D(target_t*mask, get_target_dist(model.area_freq_ratio, labels, False), num_iter=model.config.SOLVER.SINK_ITER, epsilon=model.config.SOLVER.SINK_EPS, to_kernel=False)
    # if tf.is_tensor(sal_label):
    #     # sal_label = tf.cast(seg_labels>0,tf.float32)
    #     sal_label = resize(apply_affine_transform_batch(revert_affine_transform_batch(sal_label,affine),affine_t), (tf.shape(preds_t)[1],tf.shape(preds_t)[2])) 
    #     sal_label = tf.math.divide_no_nan(sal_label,tf.reduce_max(sal_label,axis=(1,2),keepdims=True))
    #     sal_label = tf.clip_by_value(sal_label,0.,1.)
    #     # pos_sal = flat(tf.tile(tf.reduce_sum(sal_label,axis=(1,2),keepdims=True)>0,(1,dim,dim,1)),keep_axis=-1)
    #     sal_label = flat(sal_label,keep_axis=-1)
    def norm_dist(y,x):
        # if tf.is_tensor(sal_label):
        #     # return tf.concat([(y[...,0:1]+1-sal_label)*0.5,y[...,1:]],axis=-1)*x #y[...,0:1]
        #     return tf.concat([y[...,:1]*(1-sal_label),y[...,1:]],axis=-1)*x
            
        return y*x #tf.math.divide_no_nan(y,tf.math.divide_no_nan(x,tf.reduce_sum(x,axis=-1, keepdims=True)))
    # target_t /= tf.reduce_max(target_t,axis=(1,2),keepdims=True)
    target, target_t, mask = flat(target,keep_axis=-1), flat(target_t,keep_axis=-1), flat(mask, keep_axis=-1)
    
    if unit_area=='opt_batch' and tf.is_tensor(seg_labels):
        seg_labels = tf.squeeze(seg_labels,axis=-1)
        area = tf.cast(tf.reduce_sum(tf.one_hot(seg_labels,depth=tf.shape(labels)[-1],axis=-1),axis=(0,1,2)),tf.float32)
        area = tf.math.divide_no_nan(area,tf.reduce_sum(area))
    elif unit_area=='opt_batch_crop':
        # seg_labels = apply_affine_transform_batch(seg_labels,affine_t)
        seg_labels = apply_affine_transform_batch(revert_affine_transform_batch(tf.one_hot(tf.squeeze(seg_labels,axis=-1),depth=tf.shape(labels)[-1]),affine),affine_t)
        # seg_labels = tf.squeeze(seg_labels,axis=-1)
        # area = tf.cast(tf.reduce_sum(tf.one_hot(seg_labels,depth=tf.shape(labels)[-1],axis=-1),axis=(0,1,2)),tf.float32)
        # area = tf.math.divide_no_nan(area,tf.reduce_sum(area))
        area = tf.cast(tf.reduce_sum(seg_labels,axis=(0,1,2)),tf.float32)
        area /= tf.reduce_sum(area)
    elif labels==None:
        area = model.area_freq_ratio
    else:
        area = get_target_dist(model.area_freq_ratio, labels)
    target = fast_sinkhorn_knopp(norm_dist(target,mask), area, num_iter=model.config.SOLVER.SINK_ITER, epsilon=model.config.SOLVER.SINK_EPS, to_kernel=False)
    target_t = fast_sinkhorn_knopp(norm_dist(target_t,mask), area, num_iter=model.config.SOLVER.SINK_ITER, epsilon=model.config.SOLVER.SINK_EPS, to_kernel=False)
    # targets_t = tf.where(pos_sal,tf.cast(target_t>0.1,tf.float32)*sal_label,target_t)
    
    preds, preds_t = flat(preds,keep_axis=-1), flat(preds_t,keep_axis=-1)

    cce_loss = CategoricalCrossentropy(reduction=Reduction.NONE,from_logits=False,name='cce')
    loss = tf.reduce_mean(cce_loss(y_true=tf.stop_gradient(target[:size]), y_pred=preds_t[:size]))
    loss += tf.reduce_mean(cce_loss(y_true=tf.stop_gradient(target_t[:size]), y_pred=preds[:size]))
    # loss += tf.reduce_mean(tf.keras.losses.MeanSquaredError(reduction='none', name="mean_squared_error")(y_true=tf.stop_gradient(target_t[:size,...,1:]), y_pred=preds[:size,...,1:]))
    loss /= (2 * tf.cast(num_crops,loss.dtype))

    return {f"swap_loss": loss}

def compute_masked_mce_loss(outputs, labels):
    B, C = tf.shape(labels)[0], tf.shape(labels)[1]
    mask = tf.clip_by_value(tf.eye(C,batch_shape=[B],dtype=tf.float32) + tf.cast(labels[:,None],tf.float32), 0., 1.) # B x C x C
    preds = tf.keras.layers.Softmax(axis=-1)(outputs.get('logits')[:,:,:,None],mask[:,None,None])
    indices = tf.argmax(tf.reshape(outputs.get('preds'),(B,-1,C)),axis=1)
    pool_preds = tf.gather(tf.transpose(tf.reshape(preds,(B,-1,C,C)),(0,2,1,3)),indices,batch_dims=2,axis=2)
    pool_preds = tf.linalg.diag_part(pool_preds)
    # pool_preds = outputs.get('pooled_preds')
    bce_loss = BinaryCrossentropy(reduction=Reduction.NONE,name='bce')
    loss = tf.reduce_mean(bce_loss(y_true=labels, y_pred=pool_preds))
    return {f"bce_loss": loss}

def compute_mce_loss(outputs, labels):
    bce_loss = BinaryCrossentropy(reduction=Reduction.NONE,name='bce')
    loss = tf.reduce_mean(bce_loss(y_true=labels, y_pred=outputs.get('pooled_preds')))
    return {f"bce_loss": loss}

def merge_class_labels(preds, labels):
    # incorporate gt class labels observation -> push to 0 absent categories
    preds *= tf.cast(labels[:,None,None],preds.dtype)
    # incorporate gt class labels observation -> push to 1 max prob for each category
    preds = tf.math.divide_no_nan(preds, tf.reduce_max(preds, axis=(1,2), keepdims=True))
    # map again into categorical distribution
    preds = tf.math.divide_no_nan(preds, tf.reduce_sum(preds, axis=-1, keepdims=True))
    return preds

def compute_metrics(metrics, outputs, class_labels, seg_labels, pseudo_class_labels=None):
    '''
    This method permits to compute metrics for nested structure
    '''
    for m in metrics:
        if 'iou' in m.name:
            preds = outputs.get('preds')
            if pseudo_class_labels != None:
                preds = merge_class_labels(preds, pseudo_class_labels)
            else:
                preds = merge_class_labels(preds, class_labels)
            preds = resize(preds,(tf.shape(seg_labels)[1],tf.shape(seg_labels)[2]))
            preds = tf.argmax(preds,axis=-1,output_type=seg_labels.dtype)
            m.update_state(flat(seg_labels), flat(preds))
        elif 'pseudo_label' in m.name and pseudo_class_labels!= None:
            m.update_state(class_labels,pseudo_class_labels)
        else:
            # exclude background
            m.update_state(class_labels,outputs.get('pooled_preds'))
    return {m.name: m.result() for m in metrics}

class ConfusionMatrixCallback(Callback):
    def __init__(self, basedir=''):
        super(ConfusionMatrixCallback, self).__init__()
        self.basedir = os.path.join(basedir,'conf_matrix')
        self.epoch = 0
        os.makedirs(self.basedir, exist_ok = True)
    
    def on_test_begin(self, batch, logs=None):
        self.epoch+=1

    def on_test_end(self, batch, logs=None):
        miou = [m for m in self.model.metrics if 'iou' in m.name][0]
        filepath = os.path.join(self.basedir,\
            f'cm_{self.epoch}_miou_{miou.result().numpy().round(4)}.npy')
        np.save(file=filepath, arr=miou.total_cm.numpy())
        tf.print(f'Saved confusion matrix: {filepath}.')

class MeanIoUWrapper(MeanIoU):
    def __init__(self, hung_match: Optional[bool] = True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hung_match = hung_match
        if self.hung_match:
            # Variable to accumulate the predictions in the confusion matrix.
            self.total_tp_fp_fn = self.add_weight(
                "total_tp_fp_fn",
                shape=(3, self.num_classes, self.num_classes),
                initializer="zeros",
            )
    
    def get_config(self):
        return {
            "num_classes": self.num_classes,
            "name": self.name,
            "dtype": self._dtype,
            "ignore_class": self.ignore_class,
            "sparse_y_true": self.sparse_y_true,
            "sparse_y_pred": self.sparse_y_pred,
            "axis": self.axis,
            "hung_match": self.hung_match
        }
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        """
        perform same steps of the original function but also computes 
        """

        if not self.sparse_y_true:
            y_true = tf.argmax(y_true, axis=self.axis, output_type=self._dtype)
        if not self.sparse_y_pred:
            y_pred = tf.argmax(y_pred, axis=self.axis, output_type=self._dtype)

        # Flatten the input if its rank > 1.
        if y_pred.shape.ndims > 1:
            y_pred = tf.reshape(y_pred, [-1])

        if y_true.shape.ndims > 1:
            y_true = tf.reshape(y_true, [-1])

        if sample_weight is not None:
            sample_weight = tf.cast(sample_weight, self._dtype)
            if sample_weight.shape.ndims > 1:
                sample_weight = tf.reshape(sample_weight, [-1])

        if self.ignore_class is not None:
            ignore_class = tf.cast(self.ignore_class, y_true.dtype)
            valid_mask = tf.not_equal(y_true, ignore_class)
            y_true = y_true[valid_mask]
            y_pred = y_pred[valid_mask]
            if sample_weight is not None:
                sample_weight = sample_weight[valid_mask]

        # Accumulate the prediction to current confusion matrix.
        current_cm = tf.math.confusion_matrix(
            y_true,
            y_pred,
            self.num_classes,
            weights=sample_weight,
            dtype=self._dtype,
        )

        if self.hung_match:
            _ = self.total_tp_fp_fn.assign_add(
                update_tp_fp_fn(y_pred,y_true,self.num_classes)
            )

        return self.total_cm.assign_add(current_cm)

    def result(self):
        total_cm = tf.identity(self.total_cm)
        if self.hung_match:
            _, match = tf_linear_sum_assignment(-tp_fp_fn_to_miou(self.total_tp_fp_fn))
            total_cm = tf.gather(total_cm, match, axis=-1)
        sum_over_row = tf.cast(
            tf.reduce_sum(total_cm, axis=0), dtype=self._dtype
        )
        sum_over_col = tf.cast(
            tf.reduce_sum(total_cm, axis=1), dtype=self._dtype
        )
        true_positives = tf.cast(
            tf.linalg.tensor_diag_part(total_cm), dtype=self._dtype
        )

        # sum_over_row + sum_over_col =
        #     2 * true_positives + false_positives + false_negatives.
        denominator = sum_over_row + sum_over_col - true_positives

        # Only keep the target classes
        true_positives = tf.gather(true_positives, self.target_class_ids)
        denominator = tf.gather(denominator, self.target_class_ids)

        # If the denominator is 0, we need to ignore the class.
        num_valid_entries = tf.reduce_sum(
            tf.cast(tf.not_equal(denominator, 0), dtype=self._dtype)
        )

        iou = tf.math.divide_no_nan(true_positives, denominator)

        return tf.math.divide_no_nan(
            tf.reduce_sum(iou, name="mean_iou"), num_valid_entries
        )

    @fix_json_ndarray
    def summary(self):
        ''' adapted from https://github.com/kazuto1011/deeplab-pytorch/blob/master/libs/utils/metric.py'''
        hist = self.total_cm.numpy()
        match_dict = {}
        if self.hung_match:
            _, match = linear_sum_assignment(-tp_fp_fn_to_miou(self.total_tp_fp_fn))
            hist = np.take(hist, match, axis=-1)
            match_dict["Class to Cluster Mapping"] = dict(zip(range(self.num_classes), match))
        acc = np.diag(hist).sum() / hist.sum()
        acc_cls = np.diag(hist) / hist.sum(axis=1)
        acc_cls = np.nanmean(acc_cls)
        iu = np.diag(hist) / (hist.sum(axis=1) + hist.sum(axis=0) - np.diag(hist))
        valid = hist.sum(axis=1) > 0  # added
        mean_iu = np.nanmean(iu[valid])
        freq = hist.sum(axis=1) / hist.sum()
        fwavacc = (freq[freq > 0] * iu[freq > 0]).sum()
        cls_iu = dict(zip(range(self.num_classes), iu))
        return {
            "Pixel Accuracy": acc,
            "Mean Accuracy": acc_cls,
            "Frequency Weighted IoU": fwavacc,
            "Mean IoU": mean_iu,
            "Class IoU": cls_iu,
            **match_dict
        }
    
    def reset_state(self):
        tf.keras.backend.set_value(
            self.total_cm, np.zeros((self.num_classes, self.num_classes))
        )
        if self.hung_match:
            tf.keras.backend.set_value(
                self.total_tp_fp_fn, np.zeros((3,self.num_classes, self.num_classes))
            )

@tf.function
def update_tp_fp_fn(flat_preds, flat_targets, num_categories):
    tmp_all_gt = tf.transpose(tf.one_hot(flat_targets,num_categories)) # 21 x N
    tmp_pred = tf.one_hot(flat_preds,num_categories) # N x 21
    tp = tmp_all_gt @ tmp_pred # 21 x 21
    fp = (1-tmp_all_gt) @ tmp_pred # 21 x 21
    fn = tmp_all_gt @ (1-tmp_pred) # 21 x 21
    return tf.stack([tp,fp,fn],axis=0) #tf.math.divide_no_nan(tp, tp + fp + fn) # 21 x 21

@tf.function
def tp_fp_fn_to_miou(tp_fp_fn):
    tp, fp, fn = tp_fp_fn[0], tp_fp_fn[1], tp_fp_fn[2]
    return tf.math.divide_no_nan(tp, tp + fp + fn) # 21 x 21

@tf.function
def tf_linear_sum_assignment(cost_matrix):
    return tf.numpy_function(func=linear_sum_assignment,inp=[cost_matrix],Tout=[tf.int64,tf.int64])


class F1ScoreWrapper(tfa.metrics.F1Score):
    def __init__(self, hung_match: bool = False, ignore_class: Optional[int]=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hung_match = hung_match
        self.init_shape = [self.num_classes,self.num_classes]
        if ignore_class != None:
            assert ignore_class >= 0 and ignore_class < self.num_classes, 'ignore_class must be in num_classes range'
        else:
            print('[INFO] Consider all categories.')
        self.ignore_class = ignore_class

        def _zero_wt_init(name):
            return self.add_weight(
                name, shape=self.init_shape, initializer="zeros", dtype=self.dtype
            )

        self.true_positives = _zero_wt_init("true_positives")
        self.false_positives = _zero_wt_init("false_positives")
        self.false_negatives = _zero_wt_init("false_negatives")
        self.weights_intermediate = _zero_wt_init("weights_intermediate")

    def update_state(self, y_true, y_pred, sample_weight=None):
        if self.threshold is None:
            threshold = tf.reduce_max(y_pred, axis=-1, keepdims=True)
            # make sure [0, 0, 0] doesn't become [1, 1, 1]
            # Use abs(x) > eps, instead of x != 0 to check for zero
            y_pred = tf.logical_and(y_pred >= threshold, tf.abs(y_pred) > 1e-12)
        else:
            y_pred = y_pred > self.threshold

        y_true = tf.transpose(tf.cast(y_true, self.dtype))
        y_pred = tf.cast(y_pred, self.dtype)

        def _weighted_dot(y_pred, y_true, sample_weight):
            if sample_weight is not None:
                y_true = tf.math.multiply(y_true, tf.expand_dims(sample_weight, 0))
            return y_true @ y_pred

        self.true_positives.assign_add(_weighted_dot(y_pred, y_true, sample_weight))
        self.false_positives.assign_add(
            _weighted_dot(y_pred, (1 - y_true), sample_weight)
        )
        self.false_negatives.assign_add(
            _weighted_dot((1 - y_pred), y_true, sample_weight)
        )
        self.weights_intermediate.assign_add(_weighted_dot(tf.transpose(y_true), y_true, sample_weight))

    def get_f1_score(self, tp, fp, fn):
        precision = tf.math.divide_no_nan(tp, tp + fp)
        recall = tf.math.divide_no_nan(tp, tp + fn)
        mul_value = precision * recall
        add_value = (tf.math.square(self.beta) * precision) + recall
        mean = tf.math.divide_no_nan(mul_value, add_value)
        f1_score = mean * (1 + tf.math.square(self.beta))
        return f1_score

    def result(self):
        f1_score = self.get_f1_score(self.true_positives, self.false_positives, self.false_negatives)
        match = tf.range(self.num_classes)
        if self.hung_match:
            _, match = tf_linear_sum_assignment(-f1_score)
        
        tp = tf.gather(tf.identity(self.true_positives), match, axis=-1)
        fp = tf.gather(tf.identity(self.false_positives), match, axis=-1)
        fn = tf.gather(tf.identity(self.false_negatives), match, axis=-1)

        if self.ignore_class != None:
            tp = tf_delete(tf_delete(tp,self.ignore_class),match[self.ignore_class],row=False)
            fp = tf_delete(tf_delete(fp,self.ignore_class),match[self.ignore_class],row=False)
            fn = tf_delete(tf_delete(fn,self.ignore_class),match[self.ignore_class],row=False)

        f1_score = self.get_f1_score(
            tf.reduce_sum(tf.linalg.diag_part(tp)[None],axis=self.axis), 
            tf.reduce_sum(tf.linalg.diag_part(fp)[None],axis=self.axis), 
            tf.reduce_sum(tf.linalg.diag_part(fn)[None],axis=self.axis)
            )

        if self.average == "weighted":
            w = tf.gather(tf.identity(self.weights_intermediate), match, axis=-1)
            if self.ignore_class != None:
                w = tf_delete(tf_delete(w,self.ignore_class),match[self.ignore_class],row=False)
            w = tf.math.divide_no_nan(w, tf.reduce_sum(w))
            w = tf.reduce_sum(tf.linalg.diag_part(w)[None],axis=self.axis),
            f1_score = tf.reduce_sum(f1_score * w)

        elif self.average is not None:  # [micro, macro]
            f1_score = tf.reduce_mean(f1_score)

        return f1_score

    def get_config(self):
        """Returns the serializable config of the metric."""

        config = {
            "num_classes": self.num_classes,
            "average": self.average,
            "beta": self.beta,
            "threshold": self.threshold,
            "hung_match": self.hung_match,
            "ignore_class": self.ignore_class
        }

        base_config = super().get_config()
        return {**base_config, **config}

@tf.function
def tf_delete(tensor,index,row=True):
    sub = tf.range(tf.shape(tensor)[1])
    if row:
        sub = tf.range(tf.shape(tensor)[0])   
    sub = tf.squeeze(tf.where(tf.not_equal(sub,tf.cast(index,sub.dtype))))
    if row:
        return  tf.gather(tensor,sub,axis=0)
    return tf.transpose(tf.gather(tf.transpose(tensor),sub))


class F1ScoreWrapperCPU(object):
    def __init__(self, num_classes: int = 2, threshold: float = 0.5, beta: float = 1.0, average: str = 'micro', hung_match: bool = False, ignore_class: Optional[int]=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hung_match = hung_match
        self.num_classes = num_classes
        self.init_shape = [self.num_classes,self.num_classes]
        self.threshold = threshold
        self.average = average
        self.beta = beta
        if ignore_class != None:
            assert ignore_class >= 0 and ignore_class < self.num_classes, 'ignore_class must be in num_classes range'
        else:
            print('[INFO] Consider all categories.')
        self.ignore_class = ignore_class
        self.dtype = tf.float32

        def _zero_wt_init():
            return tf.zeros(shape=self.init_shape, dtype=self.dtype)

        self.true_positives = _zero_wt_init()
        self.false_positives = _zero_wt_init()
        self.false_negatives = _zero_wt_init()
        self.weights_intermediate = _zero_wt_init()

    def update_state(self, y_true, y_pred, sample_weight=None):
        if self.threshold is None:
            threshold = tf.reduce_max(y_pred, axis=-1, keepdims=True)
            # make sure [0, 0, 0] doesn't become [1, 1, 1]
            # Use abs(x) > eps, instead of x != 0 to check for zero
            y_pred = tf.logical_and(y_pred >= threshold, tf.abs(y_pred) > 1e-12)
        else:
            y_pred = y_pred > self.threshold

        y_true = tf.transpose(tf.cast(y_true, self.dtype))
        y_pred = tf.cast(y_pred, self.dtype)

        def _weighted_dot(y_pred, y_true, sample_weight):
            if sample_weight is not None:
                y_true = tf.math.multiply(y_true, tf.expand_dims(sample_weight, 0))
            return y_true @ y_pred

        self.true_positives += _weighted_dot(y_pred, y_true, sample_weight)
        self.false_positives += _weighted_dot(y_pred, (1 - y_true), sample_weight)
        self.false_negatives += _weighted_dot((1 - y_pred), y_true, sample_weight)
        self.weights_intermediate += _weighted_dot(tf.transpose(y_true), y_true, sample_weight)

    def get_f1_score(self, tp, fp, fn):
        precision = tf.math.divide_no_nan(tp, tp + fp)
        recall = tf.math.divide_no_nan(tp, tp + fn)
        mul_value = precision * recall
        add_value = (tf.math.square(self.beta) * precision) + recall
        mean = tf.math.divide_no_nan(mul_value, add_value)
        f1_score = mean * (1 + tf.math.square(self.beta))
        return f1_score

    def result(self):
        f1_score = self.get_f1_score(self.true_positives, self.false_positives, self.false_negatives)
        match = tf.range(self.num_classes)
        if self.hung_match:
            _, match = tf_linear_sum_assignment(-f1_score)
        
        tp = tf.gather(tf.identity(self.true_positives), match, axis=-1)
        fp = tf.gather(tf.identity(self.false_positives), match, axis=-1)
        fn = tf.gather(tf.identity(self.false_negatives), match, axis=-1)

        if self.ignore_class != None:
            tp = tf_delete(tf_delete(tp,self.ignore_class),match[self.ignore_class],row=False)
            fp = tf_delete(tf_delete(fp,self.ignore_class),match[self.ignore_class],row=False)
            fn = tf_delete(tf_delete(fn,self.ignore_class),match[self.ignore_class],row=False)

        f1_score = self.get_f1_score(
            tf.reduce_sum(tf.linalg.diag_part(tp)[None],axis=self.axis), 
            tf.reduce_sum(tf.linalg.diag_part(fp)[None],axis=self.axis), 
            tf.reduce_sum(tf.linalg.diag_part(fn)[None],axis=self.axis)
            )

        if self.average == "weighted":
            w = tf.gather(tf.identity(self.weights_intermediate), match, axis=-1)
            if self.ignore_class != None:
                w = tf_delete(tf_delete(w,self.ignore_class),match[self.ignore_class],row=False)
            w = tf.math.divide_no_nan(w, tf.reduce_sum(w))
            w = tf.reduce_sum(tf.linalg.diag_part(w)[None],axis=self.axis),
            f1_score = tf.reduce_sum(f1_score * w)

        elif self.average is not None:  # [micro, macro]
            f1_score = tf.reduce_mean(f1_score)

        return f1_score

    def get_config(self):
        """Returns the serializable config of the metric."""

        config = {
            "num_classes": self.num_classes,
            "average": self.average,
            "beta": self.beta,
            "threshold": self.threshold,
            "hung_match": self.hung_match,
            "ignore_class": self.ignore_class
        }

        base_config = super().get_config()
        return {**base_config, **config}

# class TensorFIFOQueue():
#     def __init__(self, capacity, tensor_shape, dtype, name='fifo_queue', *args, **kwargs):
#         self.capacity = int(capacity)
#         self.tensor_shape = tensor_shape
#         self.dtype = dtype
#         self.queue = tf.Variable(tf.zeros(tf.concat([tensor([self.capacity],tf.int32),self.tensor_shape],axis=0), self.dtype), trainable=False)
#         self.last_elem_index = 0
#         self.name = name
    
#     def enqueue(self, batch):
#         batch_len, batch_shape = tf.shape(batch)[0], tf.shape(batch)[1:]
#         # if self.tensor_shape is None:
#         #     self.tensor_shape = batch_shape
#         # if self.dtype is None:
#         #     self.dtype = batch.dtype
#         # if not tf.is_tensor(self.queue):
#         #     self.queue = tf.Variable(tf.zeros(tf.concat([tensor([self.capacity],tf.int32),self.tensor_shape],axis=0), self.dtype), trainable=False)
#         tf.debugging.assert_equal(batch_shape, self.tensor_shape, 
#             f'Passed batch has incopatible shape {batch_shape} vs. {self.tensor_shape}')
#         batch_to_keep = tf.minimum(batch_len, self.capacity)
#         queue_to_keep = tf.maximum(0, self.capacity-batch_len)
#         self.queue.assign(tf.concat([batch[:batch_to_keep], self.queue[:queue_to_keep]],axis=0))
#         self.last_elem_index = tf.minimum(self.last_elem_index + batch_len, self.capacity)

#     def dequeue(self, num):
#         pass
    
#     def get_queue(self):
#         return self.queue[:self.last_elem_index]
    
#     def size(self):
#         return self.last_elem_index


class UpdateDistributionTarget(tf.keras.callbacks.Callback):
    def __init__(self,train_dataset,strategy,writer,delta=0.1,sharpen=1,print_every_n_epoch=1,pseudo_labels_ratio=0):

        #sharpen <1 : enforce higher number of uncertain prediction than 

        super().__init__()
        self.train_dataset=train_dataset
        self.delta=delta
        self.sharpen=sharpen
        self.print_every_n_epoch=print_every_n_epoch
        self.strategy=strategy
        self.writer=writer
        self.use_pseudo=pseudo_labels_ratio>0 and pseudo_labels_ratio<100
    
    def on_epoch_begin(self, epoch, logs=None):
        total_pred_area=[]
        total_label_freq=[]
        total_histo_area=[]
        total_histo_freq=[]
        dataset=self.train_dataset.take(len(self.train_dataset))

        @tf.function
        def replica_fn(batch):
            logits=self.model(batch.get(IMAGE), training=False).get('logits')
            preds=tf.nn.softmax(logits/self.sharpen)
            name_labels= PSEUDO_CLASS_LABELS if self.use_pseudo else CLASS_LABELS
            preds_mask=preds*batch.get(name_labels)[:,None,None]
            preds_mask/=tf.reduce_sum(preds_mask,axis=-1,keepdims=True)
            pred_area=tf.reduce_sum(preds_mask,axis=(0,1,2))
            label_freq=tf.cast(tf.reduce_sum(batch.get(name_labels),axis=0),tf.float32)
            histo_area=tf.cast(tf.argmax(flat(preds_mask,keep_axis=-1),axis=-1),tf.float32)
            histo_freq=tf.cast(tf.where(batch.get(name_labels))[:,-1],tf.float32)
            return pred_area, label_freq, histo_area, histo_freq

        distributed_iterator=iter(self.strategy.experimental_distribute_dataset(dataset))
        for batch in tqdm(distributed_iterator,total=len(self.train_dataset),desc='Offline Distribution update'):
            pred_area, label_freq, histo_area, histo_freq = self.strategy.run(replica_fn,args=(batch,))
            total_pred_area.append(self.strategy.reduce("SUM", pred_area, axis=None))
            total_label_freq.append(self.strategy.reduce("SUM", label_freq, axis=None))
            total_histo_area.append(tf.concat(histo_area.values,axis=0))
            total_histo_freq.append(tf.concat(histo_freq.values,axis=0))
        
        total_pred_area = tf.reduce_sum(tf.stack(total_pred_area),axis=0)
        total_label_freq = tf.reduce_sum(tf.stack(total_label_freq),axis=0)
        total_pred_area/=tf.reduce_sum(total_pred_area)
        total_label_freq/=tf.reduce_sum(total_label_freq)
        
        #class normalisation
        area_freq_ratio=tf.math.divide_no_nan(total_pred_area,total_label_freq) # balance the classes 
        #area_freq_ratio**=self.sharpen
        area_freq_ratio/=tf.reduce_sum(area_freq_ratio)

        new_area_freq_ratio = (1-self.delta)*self.model.area_freq_ratio.read_value()+self.delta*area_freq_ratio
        new_area_freq_ratio/=tf.reduce_sum(area_freq_ratio)

        self.model.area_freq_ratio.assign(new_area_freq_ratio)
        bins=tf.shape(new_area_freq_ratio)[0]
        with self.writer.as_default():
            tf.summary.histogram("total_histo_area", tf.concat(total_histo_area,axis=0),buckets=bins,step=epoch)
            tf.summary.histogram("total_histo_freq", tf.concat(total_histo_freq,axis=0),buckets=bins,step=epoch)
            tf.summary.histogram("area_freq_dist", tfp.distributions.Categorical(probs=new_area_freq_ratio).sample(1e5),buckets=bins,step=epoch)

class OptimalDistributionTarget(tf.keras.callbacks.Callback):
    def __init__(self,train_dataset,strategy,delta):
        super().__init__()
        self.train_dataset=train_dataset
        self.strategy=strategy
        self.area_freq_ratio = None
        self.delta = delta
    
    def on_epoch_begin(self, epoch, logs=None):
        total_freq = []
        total_area = []
        if not tf.is_tensor(self.area_freq_ratio):
            dataset=self.train_dataset.take(len(self.train_dataset))

            @tf.function
            def replica_fn(batch):
                freq = tf.reduce_sum(batch.get(CLASS_LABELS),axis=0)
                area = tf.reduce_sum(tf.one_hot(batch.get(SEG_LABELS),tf.shape(batch.get(CLASS_LABELS))[-1]),axis=(0,1,2))
                return freq, area

            distributed_iterator=iter(self.strategy.experimental_distribute_dataset(dataset))
            for batch in tqdm(distributed_iterator,total=len(self.train_dataset),desc='Offline Optimal Distribution update'):
                freq, area = self.strategy.run(replica_fn,args=(batch,))
                total_freq.append(self.strategy.reduce("SUM", freq, axis=None))
                total_area.append(self.strategy.reduce("SUM", area, axis=None))
            
            freq, area = tf.reduce_sum(tf.stack(total_freq),axis=0), tf.reduce_sum(tf.stack(total_area),axis=0)
            freq = tf.math.divide_no_nan(freq, tf.reduce_sum(freq))
            area = tf.math.divide_no_nan(area, tf.reduce_sum(area))
            self.area_freq_ratio = tf.squeeze(area * freq)
        
        new_area_freq_ratio = (1-self.delta)*self.model.area_freq_ratio.read_value()+self.delta*self.area_freq_ratio
        self.model.area_freq_ratio.assign(new_area_freq_ratio)
            
        print(f'[INFO] Epoch: {epoch}, optimal area/freq ratio: {self.model.area_freq_ratio}')

# class F1MultilabelHungarianMatch(tf.keras.callbacks.Callback):
#     def __init__(self,config,train_dataset,strategy):
#         super().__init__()
#         self.config=config
#         self.train_dataset=train_dataset
#         self.strategy=strategy
#         num_classes = self.config.DATASET.NUM_CLASSES
#         self.mapping = None
#         self.f1s = [F1ScoreWrapper(ignore_class=self.config.DATASET.BACKGROUND_LABEL,
#                 num_classes=num_classes, hung_match=self.config.DATASET.PSEUDO_LABELS_RATIO,
#                 average=x, threshold=0.5,name=f'f1_{x}_matching') for x in ['micro','macro']]
#         self.f1_micro, self.f1_macro = 0.

#     def on_epoch_begin(self, epoch, logs=None):
#         if not tf.is_tensor(self.mapping):
#             dataset=self.train_dataset.take(len(self.train_dataset))

#             @tf.function
#             def replica_fn(batch):
#                 gt = batch.get(CLASS_LABELS)
#                 pseudo = batch.get(PSEUDO_CLASS_LABELS)
#                 return gt, pseudo

#             distributed_iterator=iter(self.strategy.experimental_distribute_dataset(dataset))
#             for batch in tqdm(distributed_iterator,total=len(self.train_dataset),desc='Offline Distribution update'):
#                 gt, pseudo = self.strategy.run(replica_fn,args=(batch,))
#                 gt = tf.concat(gt.values,axis=0)
#                 pseudo = tf.concat(pseudo.values,axis=0)
#                 for f1 in self.f1s:
#                     f1.update_state(gt,pseudo)
            
#             f1_score_micro = self.f1s[0].get_f1_score(self.f1.true_positives, self.f1.false_positives, self.f1.false_negatives)
#             _, self.mapping = tf_linear_sum_assignment(-f1_score_micro)
#             self.f1_micro, self.f1_macro = self.f1s[0].result(), self.f1s[1].result()
#             self.model.gt_pseudo_match.assign(self.mapping)

#         print(f'[INFO] Epoch: {epoch}, pseudo gt mapping: {self.model.gt_pseudo_match}, f1_micro: {self.f1_micro}, f1_macro: {self.f1_macro}')
            
        
# def tf_hungarian_match(flat_preds, flat_targets, num_categories, metric='acc', njobs=16, C=None):

#     # perform hungarian matching
#     # print('Using iou as metric')
#     # results = Parallel(n_jobs=n_jobs_hungarian, backend='multiprocessing')(delayed(get_iou)(
#       #   flat_preds, flat_targets, c1, c2) for c2 in range(num_k) for c1 in range(num_k))
#     # results = [[tf_get_iou(flat_preds, flat_targets, c1, c2) for c2 in range(num_categories)] for c1 in range(num_categories)] # This should be a num_kxnum_k matrix, the cost matrix of assigning clusters to classes (cost=iou)
#     results = tf_get_iou(flat_preds, flat_targets, num_categories)
#     # For debugging purposes 
#     # results = tf.convert_to_tensor(C)
#     # print(results)

#     #is the following line really necessary??
#     results = tf.transpose(tf.reshape(results, (num_categories, num_categories))).numpy()
#     # Not sure why not use:
#     match = linear_sum_assignment(-results)
#     # match = linear_sum_assignment(flat_targets.shape[0] - results)
#     res = np.array(list(zip(*match)))  # returns optimal class-cluster assignments

#     # for numpy-objects output
#     # return match

#     # for python-objects output
#     # res = []
#     # for out_c, gt_c in match:
#     #     res.append((out_c, gt_c))

#     return res, results

# def tf_get_iou(flat_preds, flat_targets, c1, c2):
#     tp = 0
#     fn = 0
#     fp = 0
#     tmp_all_gt = tf.equal(flat_preds, c1)
#     tmp_pred = tf.equal(flat_targets, c2)
#     tp += tf.reduce_sum(tf.cast(tmp_all_gt & tmp_pred, tf.int32))
#     fp += tf.reduce_sum(tf.cast(tf.logical_not(tmp_all_gt) & tmp_pred, tf.int32))
#     fn += tf.reduce_sum(tf.cast(tmp_all_gt & tf.logical_not(tmp_pred), tf.int32))
#     jac = float(tp) / max(float(tp + fp + fn), 1e-8)
#     return jac 

# class EvaluateHungarianMIoU(tf.keras.callbacks.Callback):
#     def __init__(self, val_dataset, strategy, writer):
        
#         super().__init__()
#         self.val_dataset = val_dataset
#         self.strategy=strategy
#         self.writer = writer
    
#     def on_epoch_begin(self, epoch, logs=None):
                
#         @tf.function
#         def replica_fn(batch):
#             masks = batch.get(SEG_LABELS)
#             preds = self.model(batch.get(IMAGE), training=False).get("preds")
#             preds = resize(preds, (tf.shape(masks)[1], tf.shape(masks)[2]))
#             preds = tf.argmax(preds, axis=-1, output_type=masks.dtype)
#             flatten_preds = flat(preds, keep_axis=-1)
#             flatten_masks = flat(masks, keep_axis=-1)
#             flatten_preds = ignore_labels(flatten_preds, flatten_masks, self.model.config.DATASET.IGNORE_LABEL)
#             flatten_masks = ignore_labels(flatten_masks, flatten_masks, self.model.config.DATASET.IGNORE_LABEL)

#             return flatten_preds, flatten_masks
        
#         dataset=self.val_dataset.take(len(self.val_dataset))
#         distributed_iterator=iter(self.strategy.experimental_distribute_dataset(dataset))
#         flatten_masks_list = []
#         flatten_preds_list = []
#         for batch in tqdm(distributed_iterator,total=len(self.val_dataset),desc='Offline Distribution update'):
#             # print(len(batch))
#             flatten_preds, flatten_masks = self.strategy.run(replica_fn, args=(batch,))
            
#             flatten_preds_list.append(tf.concat(flatten_preds.values,axis=0))
#             flatten_masks_list.append(tf.concat(flatten_masks.values,axis=0))

#         flatten_preds_list = tf.concat(flatten_preds_list,axis=0)
#         flatten_masks_list = tf.concat(flatten_masks_list,axis=0)

#         optimal_assignment_indices, assignment_cost_matrix = tf_hungarian_match(flatten_preds_list, flatten_masks_list, self.model.config.DATASET.NUM_CLASSES) # returns a list of the type [(0,0), ..., (20,20)]
        
#         mean_ious = tf.gather_nd(assignment_cost_matrix, optimal_assignment_indices)
            
#         validation_mean_iou = tf.reduce_mean(mean_ious)

#         print('validation_mean_iou: ', validation_mean_iou)
    
#         # Log metric to TensorBoard
#         with self.writer.as_default():
#             tf.summary.scalar("Validation set Mean-IoU", validation_mean_iou, step=epoch)


class CustomFIFOQueue(Layer):
    '''
    TensorFIFOQueue: a simple queue to store in GPU memory
    '''
    def __init__(self, 
        capacity: int, 
        *args, 
        **kwargs):
        super(CustomFIFOQueue, self).__init__(*args, **kwargs)
        self.capacity = capacity

    def build(self, input_shape):
        self.queue = self.add_weight(
            shape=[self.capacity]+list(input_shape),
            initializer="zeros",
            trainable=True,
            name='queue'
        )
        self.built=True

    def call(self, batch, training=False):
        batch = tf.cast(batch, self.queue.dtype)
        batch_len = tf.shape(batch)[0]
        batch_to_keep = tf.minimum(batch_len, self.capacity)
        queue_to_keep = self.capacity - batch_to_keep
        self.queue.assign(tf.concat([batch[:batch_to_keep], tf.stop_gradient(self.queue[:queue_to_keep])],axis=0))
        return self.queue


# class FIFOQueue(tf.queue.FIFOQueue):
#     """A queue implementation that dequeues elements in first-in first-out order.
#     See `tf.queue.QueueBase` for a description of the methods on
#     this class.
#     """
#     def __init__(self,*args,**kwargs):
#         super(FIFOQueue, self).__init__(*args, **kwargs)
#         self.capacity=kwargs.get('capacity')
    
#     def update(self, vals):
#         n = tf.shape(vals)[0]
#         _ = tf.cond(tf.greater(self.size() + n, self.capacity), lambda: self.dequeue_many(n), lambda: vals)
#         self.enqueue_many(vals)
#         queue = self.dequeue_many(self.size())
#         self.enqueue_many(queue)
#         return queue
