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
#import tensorflow_addons as tfa
from omegaconf import OmegaConf
from tensorflow.keras import Model
from typing import List, Optional, Tuple
from tensorflow.keras.metrics import MeanIoU
from tensorflow.keras.regularizers import L2
from tensorflow.keras.callbacks import Callback
from tensorflow.keras.layers import Dense, \
    Dropout, GlobalMaxPooling2D, GlobalAveragePooling2D, Activation, Softmax, ReLU, \
    TimeDistributed, LSTM, Bidirectional, Layer
from tensorflow.keras.losses import Reduction
from tensorflow.keras.initializers import RandomNormal
from util import resize, ignore_labels, i2p, \
        p2i, flat, iT, affine_patch_level, tensor, \
        apply_affine_transform_batch, revert_affine_transform_batch, \
        extract_nonoverlapping_patches_inverse, extract_nonoverlapping_patches, fix_json_ndarray
from tensorflow.keras.losses import BinaryCrossentropy, CategoricalCrossentropy, KLDivergence
from dataloader import IMAGE, IMAGE_CROP, CLASS_LABELS, SEG_LABELS, AFFINE, AFFINE_CROP, PSEUDO_CLASS_LABELS, SAL_LABEL
from tqdm import tqdm
#import tensorflow_probability as tfp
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
    back_opt = dict(resnet50=ResNet50,ViT_L16=ViT,ViT_B16=ViT,ViT_S16=ViT,ViT_B8=ViT)
    back_opt.get(config.MODEL.NAME, ViT)
    backbone = back_opt.get(config.MODEL.NAME, ViT)(config, name='patch_encoder')
    features = p2i(backbone.output) if 'vit' in config.MODEL.NAME.lower() else backbone.output
    if config.MODEL.PRELOC == 'HVBiLSTM':
        features = HVBiLSTM(hidden_dim=config.MODEL.HIDDEN_SIZE,
                dropout=config.SOLVER.DROPOUT,  \
                name='patch_pre_classifier', *args, **kwargs)(features)
    elif config.MODEL.PRELOC == 'MLP':
        features = MLP(hidden_dim=config.MODEL.HIDDEN_SIZE,
                dropout=config.SOLVER.DROPOUT,  \
                name='patch_pre_classifier', *args, **kwargs)(features)
    if config.MODEL.LOC == 'PCM':
        output = PC(num_categories=config.DATASET.NUM_CLASSES,
            dropout=config.SOLVER.DROPOUT, \
            name='patch_classifier', *args, **kwargs)(features)
    elif config.MODEL.LOC == 'CAM':
        output = CAM(num_categories=config.DATASET.NUM_CLASSES,
            dropout=config.SOLVER.DROPOUT, \
            name='patch_classifier', *args, **kwargs)(features)
    else:
        raise ValueError('please specify different localisation!')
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

def ResNet50(config: OmegaConf, *args, **kwargs):
    model = tf.keras.applications.resnet50.ResNet50(
        include_top=False,
        weights='imagenet',
        input_tensor=None,
        input_shape=(config.IMAGE.SIZE.TRAIN,config.IMAGE.SIZE.TRAIN,3),
        pooling=None,
    )
    return model


class VITPCM(Model):
    '''
    This class implements a Wrapper for the VITPCM for WSSS problem
    '''
    def __init__(self, config: OmegaConf, *args, **kwargs):
        super(VITPCM, self).__init__(*args, **kwargs)
        self.config = config
        num_classes = self.config.DATASET.NUM_CLASSES
        do_hung_match = bool(self.config.DATASET.PSEUDO_LABELS_RATIO) | self.config.DATASET.DO_HUNG_MATCH
        #f1_macro = F1ScoreWrapper(
        #        ignore_class=self.config.DATASET.BACKGROUND_LABEL,
        #        num_classes=num_classes, hung_match=do_hung_match,
        #        average='macro', threshold=0.5,name= 'f1_macro')
        #f1_micro = F1ScoreWrapper(
        #    ignore_class=self.config.DATASET.BACKGROUND_LABEL,
        #    num_classes=num_classes, hung_match=do_hung_match,
        #    average='micro', threshold=0.5,name= 'f1_micro')
        mean_iou = MeanIoUWrapper(num_classes=num_classes, hung_match=do_hung_match,
            ignore_class=self.config.DATASET.IGNORE_LABEL,name='mean_iou')
        self.metrics_list = [mean_iou] #[f1_macro, f1_micro, mean_iou]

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
            initial_value=tf.ones((num_classes,))/num_classes,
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
        class_labels = data.get(PSEUDO_CLASS_LABELS if self.config.DATASET.PSEUDO_LABELS_RATIO else CLASS_LABELS) if self.config.SOLVER.LOSS_MCE_GLOBAL or self.config.SOLVER.LOSS_MCE_LOCAL or self.config.SOLVER.LOSS_MLE_GLOBAL else None
        with tf.GradientTape() as tape:
            outputs = self(images,training=True)
            record = dict()
            if self.config.SOLVER.LOSS_MLE_GLOBAL:
                record.update(compute_mle_loss(outputs, class_labels))
            if self.config.SOLVER.LOSS_MCE_GLOBAL:
                record.update(compute_mce_loss(outputs, class_labels))
            if self.config.SOLVER.LOSS_REG:
                record.update(compute_reg_loss(self))
            num_crops = int(self.config.DATASET.AUGMENTATIONS.NUM_CROPS)
            for crop_num in range(num_crops):
                if self.config.SOLVER.MERGED_STEP:
                    outputs_et = self.merged_step(data.get(IMAGE_CROP.format(crop_num=crop_num)), training=True)
                else:
                    outputs_et = self(data.get(IMAGE_CROP.format(crop_num=crop_num)),training=True)
                if self.config.SOLVER.LOSS_MCE_LOCAL:
                    record.update(compute_mce_loss(outputs_et, class_labels, num_crops=num_crops, crop_num=crop_num))
                if self.config.SOLVER.LOSS_ET:
                    record.update(compute_et_loss(self, outputs, outputs_et, data.get(AFFINE), \
                            data.get(AFFINE_CROP.format(crop_num=crop_num)), num_crops=num_crops, crop_num=crop_num))   
                if self.config.SOLVER.LOSS_SWAP: 
                    record.update(compute_swap_loss(self, outputs, outputs_et, data.get(AFFINE), \
                            data.get(AFFINE_CROP.format(crop_num=crop_num)), class_labels,
                            num_crops=num_crops, crop_num=crop_num))
            record.update(dict(loss=sum(v for k,v in record.items() if "sk_e" not in k)), num_crops=num_crops)
        gradients = tape.gradient(record.get('loss'), self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        if data.get(CLASS_LABELS) != None:
            record.update(self.compute_metrics(outputs, \
                data.get(CLASS_LABELS), data.get(SEG_LABELS), \
                data.get(PSEUDO_CLASS_LABELS)))
        record.update(dict(lr=self.optimizer.lr))
        return record

    def test_step(self, data):
        outputs = self(data.get(IMAGE),training=False)
        record = self.compute_metrics(outputs, \
            data.get(CLASS_LABELS), data.get(SEG_LABELS), \
            data.get(PSEUDO_CLASS_LABELS))
        return record

    def infer(self, image, class_labels: Optional[tf.Tensor] = None, output_shape: Optional[tf.Tensor] = None, output_dtype: Optional[tf.Tensor] = tf.int32) -> tf.Tensor:
        output = self(image,training=False)
        segs, preds = self.get_layer('patch_classifier').localize(
            output.get('logits'), class_labels, output_shape, output_dtype
            )
        return segs, preds

    def merged_step(self, batch, training=True, n=2):
        B = tf.shape(batch)[0]
        D = self.config.DATASET.AUGMENTATIONS.SCALE_SIZE
        merged_batch = extract_nonoverlapping_patches_inverse(
            tf.ones((B//n**2,D*n,D*n,3)),batch[:n**2*B//n**2],size=D)
        merged_feats = self(merged_batch, training=training).get('features')
        P = self.config.MODEL.PATCH_SIZE
        features = extract_nonoverlapping_patches(merged_feats, size=D//P)
        return self.get_layer('patch_classifier')(features, training=training)
        
    def compute_metrics(self, outputs, class_labels, seg_labels, pseudo_class_labels=None):
        '''
        This method permits to compute metrics for nested structure
        '''
        for m in self.metrics:
            if 'iou' in m.name:
                shape = (tf.shape(seg_labels)[1],tf.shape(seg_labels)[2])
                cls_labels = class_labels if pseudo_class_labels is None or self.config.DATASET.PSEUDO_LABELS_RATIO == 0 else pseudo_class_labels
                segs, _ = self.get_layer('patch_classifier').localize(
                    outputs.get('logits'), cls_labels, shape, seg_labels.dtype
                    )
                m.update_state(flat(seg_labels), flat(segs))
            elif 'pseudo_label' in m.name and pseudo_class_labels!= None:
                m.update_state(class_labels,pseudo_class_labels)
            else:
                # exclude background
                m.update_state(class_labels,outputs.get('pooled_preds'))
        return {m.name: m.result() for m in self.metrics}

    @property
    def metrics(self):
        return self.metrics_list

    def warmup(self):
        self.freeze(False)
        trainables = ['patch_pre_classifier', 'patch_classifier']
        for layer_name in trainables:
            try:
                self.get_layer(layer_name).trainable = True
            except:
                print(f'{layer_name} module not present')
        self.show()

    def unfreeze(self):
        n_block = sum([1 for layer in self.layers if 'encoderblock' in layer.name])
        trainables = ['Transformer/encoder_norm'] + [f'Transformer/encoderblock_{i}' \
                for i in range(n_block-self.config.MODEL.NUM_BLOCK_UNFREEZE,n_block)]
        for layer_name in trainables:
            try:
                self.get_layer(layer_name).trainable = True
            except:
                print(f'{layer_name} module not present')
        self.show()

    def freeze(self, summary=True):
        for layer in self.layers:
            self.get_layer(layer.name).trainable = False
        if summary: self.show()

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
                return_sequences=True,name='lstm_rows',
                activity_regularizer=L2(1e-6)),
                name='bidirection_rows'),
                name='temporal_rows')
        self.VBiLSTM = TimeDistributed(
            Bidirectional(
                LSTM(hidden_dim,dropout=dropout,
                return_sequences=True,name='lstm_cols',
                activity_regularizer=L2(1e-6)),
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


class MLP(Layer):
    '''
    HVBiLSTM for patch conditioning
    '''
    def __init__(self,
        hidden_dim: int = 384,
        dropout: float = 0.1,
        *args, **kwargs):
        super(MLP, self).__init__(*args, **kwargs)
        self.drop = Dropout(dropout)
        self.hidden_dim = hidden_dim
        self.mlp = tf.keras.Sequential([
            tf.keras.layers.Dense(self.hidden_dim*2,activation='relu',kernel_regularizer=L2(1e-4)),
            tf.keras.layers.Dropout(0.05),
            tf.keras.layers.Dense(self.hidden_dim,kernel_regularizer=L2(1e-4)),
        ])

    def build(self, input_shape):
        self.mlp.build(input_shape)

    def call(self, features, training=True):
        return self.mlp(self.drop(features,training=training),training=training) # B x (Gh x Gw) x F -> B x Gh x Gw x F
        

class PC(Layer):
    '''
    Patch Class Mapping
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
        self.softmax = Softmax(axis=-1, name='activation')
        self.pool = GlobalMaxPooling2D(data_format='channels_last',keepdims=False)

    def build(self, input_shape):
        self.layer.build(input_shape)

    def call(self, features, training=True):
        # clustering approach
        drop = self.drop(features, training=training)
        logits = self.layer(drop) # log P_i,j(c)
        # assignments and presence function
        # P_i,j(c) / Z_i,j (Z partition function over c) and  max_i,j P_i,j(c) for each c
        pooled_preds = self.pool(self.softmax(logits)) 
        return dict(features=features, logits=logits, pooled_preds=pooled_preds)
    
    def localize(self, logits, class_labels=None, out_shape=None, out_dtype=tf.int32):
        preds = self.softmax(tf.stop_gradient(logits))
        if tf.is_tensor(class_labels):
            preds *= tf.cast(class_labels[:,None,None],preds.dtype)
            # incorporate gt class labels observation -> push to 1 max prob for each present category
            preds = tf.math.divide_no_nan(preds, tf.reduce_max(preds, axis=(1,2), keepdims=True))
            # map again into categorical distribution
            preds = tf.math.divide_no_nan(preds, tf.reduce_sum(preds, axis=-1, keepdims=True))
        segs = tf.argmax(resize(preds, out_shape) if out_shape is not None else preds, axis=-1, output_type=out_dtype)
        return segs, preds
    
class CAM(Layer):
    '''
    Class Activation Mapping
    '''
    def __init__(self,
        num_categories: int = 21,
        dropout: float = 0.1,
        *args,**kwargs):
        super(CAM, self).__init__(*args,**kwargs)
        self.drop = Dropout(dropout)
        self.layer = Dense(units=num_categories,
            kernel_initializer=RandomNormal(mean=0.0, stddev=0.05, seed=None),
            kernel_regularizer=L2(0.01),use_bias=False,activation=None,name='classifier')
        self.sigmoid = Activation('sigmoid', name='activation')
        self.relu = ReLU(name='threshold')
        self.softmax = Softmax(axis=-1, name='preds')
        self.pool = GlobalAveragePooling2D(data_format='channels_last',keepdims=False)

    def build(self, input_shape):
        self.layer.build(input_shape)

    def call(self, features, training=True):
        drop = self.drop(features, training=training)
        logits = self.layer(drop) # log P
        pooled_preds = self.sigmoid(self.pool(logits)) # sigmoid( avg_i,j F(c) ) for each c
        return dict(features=features, logits=logits, pooled_preds=pooled_preds)

    def localize(self, logits, class_labels=None, out_shape=None, out_dtype=tf.int32):
        preds = self.softmax(tf.stop_gradient(logits))
        if tf.is_tensor(class_labels):
            preds *= tf.cast(class_labels[:,None,None],preds.dtype)
            # incorporate gt class labels observation -> push to 1 max prob for each present category
            preds = tf.math.divide_no_nan(preds, tf.reduce_max(preds, axis=(1,2), keepdims=True))
            # map again into categorical distribution
            preds = tf.math.divide_no_nan(preds, tf.reduce_sum(preds, axis=-1, keepdims=True))
        segs = tf.argmax(resize(preds, out_shape) if out_shape is not None else preds, axis=-1, output_type=out_dtype)
        return segs, preds
    
    # def localize(self, logits, class_labels=None, out_shape=None, out_dtype=tf.int32):
    #     logits = self.relu(tf.stop_gradient(logits))
    #     if tf.is_tensor(class_labels):
    #         logits *= tf.cast(class_labels[:,None,None],logits.dtype)
    #         # incorporate gt class labels observation -> push to 1 max prob for each present category
    #         logits = tf.math.divide_no_nan(logits, tf.reduce_max(logits, axis=(1,2), keepdims=True)) * tf.reduce_max(logits, axis=(1,2,3), keepdims=True)
    #     segs = tf.argmax(resize(logits, out_shape) if out_shape is not None else logits, axis=-1, output_type=out_dtype)
    #     preds = self.softmax(logits)
    #     return segs, preds

def compute_reg_loss(model):
    trainables = ['patch_pre_classifier', 'patch_classifier']
    loss = 0
    for layer_name in trainables:
        if len(model.get_layer(layer_name).losses):
            loss += tf.reduce_mean(model.get_layer(layer_name).losses)
    return {f"reg_loss": loss}

def preprocess_sk(func):
    def inner(cls, Q, M, r):
        non_zero_indices = tf.squeeze(tf.where(tf.greater(r,0)))
        original_shape = tf.cast(tf.shape(tf.transpose(Q)),non_zero_indices.dtype)
        Q = tf.gather(Q,non_zero_indices,axis=1)
        M = tf.gather(M,non_zero_indices,axis=1) if tf.is_tensor(M) else M
        r = tf.gather(r,non_zero_indices,axis=0)
        f2d = lambda x: tf.cast(x, tf.float64)
        d2f = lambda x: tf.cast(x, tf.float32)
        Q, M ,r = f2d(Q), f2d(M), f2d(r)
        Q, e = func(cls, Q, M, r)
        Q, e = d2f(Q), d2f(e)
        Q = tf.transpose(tf.scatter_nd(non_zero_indices[...,None], tf.transpose(Q), original_shape))
        return Q, e
    return inner

class FSKSolver(object):
    def __init__(self, num_iter=3, epsilon=4e-1, to_kernel=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_iter = num_iter
        self.epsilon = epsilon
        self.to_kernel = to_kernel
        tf.debugging.assert_shapes([
            (self.epsilon, ()),
            (self.num_iter, ()),
            (self.to_kernel, ()),
        ])

    @preprocess_sk
    def fast_sinkhorn_knopp(self, Q, M, r): # self, Q, M=None, r=None
        '''
        Cuturi, M.: Sinkhorn distances: Lightspeed computation of optimal transport.
        In: Advances in Neural Information Processing Systems (NeurIPS) (2013)
        '''
        Q = tf.transpose(Q)
        n_r, n_c, dtype = tf.shape(Q)[0], tf.shape(Q)[1], Q.dtype
        M = tf.ones_like(Q) if not tf.is_tensor(M) else tf.transpose(M) 
        Q = M*tf.exp(- Q / self.epsilon) if self.to_kernel else M*Q**(1 / self.epsilon)
        r = tf.ones((n_r, 1), dtype) / tf.cast(n_r, dtype) if not tf.is_tensor(r) else r
        r = tf.cond(tf.equal(tf.rank(r),1), lambda: tf.expand_dims(r, 1), lambda: r)
        c = tf.ones((1, n_c), dtype) / tf.cast(n_c, dtype)
        div = tf.math.divide_no_nan
        rsum = lambda t, a: tf.reduce_sum(t, axis=a, keepdims=True)
        tf.debugging.assert_shapes([
            (Q, ('N','M')),
            (M, ('N','M')),
            (r, ('N','1')),
            (c, ('1','M')),
        ])
        for _ in range(self.num_iter):
            Q *= div(r, rsum(Q, 1))
            Q *= div(c, rsum(Q, 0))
        Q = div(Q, rsum(Q, 0))
        r_hat = div(rsum(Q, 1), rsum(Q, None))
        e = tf.reduce_sum(r * tf.math.log(div(r, r_hat)+1e-5)) # KL div
        Q = tf.transpose(Q)
        return Q, e

def get_target_dist(area_freq_ratio, image_labels, global_dist=True): #image_labels with one_hot label from class 1 to 20
    # image_labels_prior = tf.cast(tf.reduce_sum(image_labels, axis=0),tf.float32)
    image_labels_prior = tf.math.divide_no_nan(tf.reduce_sum(image_labels, axis=0),tf.reduce_sum(image_labels)) #estimate frequency of each class in the label masks
    target_dist = area_freq_ratio * image_labels_prior
    return tf.math.divide_no_nan(target_dist,tf.reduce_sum(target_dist))

def update_queue_dict(queue_dict, labels, feat, feat_t):
    labels = queue_dict[LABELS_FIFO](labels) if labels != None else labels
    feat = queue_dict[FEATURES_FIFO](feat)
    feat_t = queue_dict[FEATURES_T_FIFO](feat_t)
    return labels, feat, feat_t

def compute_swap_loss(model, outputs, outputs_t, affine, affine_t, labels, num_crops=1, crop_num=0):

    affine = affine_patch_level(affine, model.config.MODEL.PATCH_SIZE)
    affine_t = affine_patch_level(affine_t, model.config.MODEL.PATCH_SIZE)

    feat = apply_affine_transform_batch(revert_affine_transform_batch(outputs.get('features'), affine),affine_t)
    feat_t = outputs_t.get('features')

    batch, dim = tf.shape(feat)[0],tf.shape(feat)[1]
    size = batch * dim**2
    if model.queue_dict != None:
        labels, feat, feat_t = update_queue_dict(model.queue_dict, labels, feat, feat_t)

    feat_w = model.get_layer('patch_classifier').layer.kernel
    preds = tf.nn.softmax(tf.matmul(feat,feat_w),axis=-1)
    preds_t = tf.nn.softmax(tf.matmul(feat_t,feat_w),axis=-1)
    mask = tf.cast(tf.tile(labels[:,None,None],(1,dim,dim,1)),preds.dtype) if labels!=None else tf.ones_like(preds)
    # mask = tf.clip_by_value(mask, 1e-4, 1e0)

    target, target_t = tf.identity(preds), tf.identity(preds_t)

    # feat = tf.linalg.normalize(feat, ord=2, axis=-1)[0]
    # feat_t = tf.linalg.normalize(feat_t, ord=2, axis=-1)[0]
    # feat_w = tf.linalg.normalize(feat_w, ord=2, axis=0)[0]

    # target, target_t = -tf.matmul(feat,feat_w), -tf.matmul(feat_t,feat_w)

    target, target_t, mask = flat(target,keep_axis=-1), flat(target_t,keep_axis=-1), flat(mask, keep_axis=-1)
    area_distribution = get_target_dist(model.area_freq_ratio, labels) if labels != None else model.area_freq_ratio

    fsk = FSKSolver(model.config.SOLVER.SINK_ITER, model.config.SOLVER.SINK_EPS, False)
    target, err = fsk.fast_sinkhorn_knopp(target, mask, area_distribution)
    target_t, err_t = fsk.fast_sinkhorn_knopp(target_t, mask, area_distribution)

    # target, target_t, mask = flat(target,keep_axis=-1), flat(target_t,keep_axis=-1), flat(mask, keep_axis=-1)
    # area_distribution = get_target_dist(model.area_freq_ratio, labels) if labels != None else model.area_freq_ratio
    # target, err = fast_sinkhorn_knopp(Q=target, M=mask, r=area_distribution, num_iter=model.config.SOLVER.SINK_ITER, epsilon=model.config.SOLVER.SINK_EPS, to_kernel=False)
    # target_t, err_t = fast_sinkhorn_knopp(Q=target_t, M=mask, r=area_distribution, num_iter=model.config.SOLVER.SINK_ITER, epsilon=model.config.SOLVER.SINK_EPS, to_kernel=False)

    preds, preds_t = flat(preds,keep_axis=-1), flat(preds_t,keep_axis=-1)

    criterion = CategoricalCrossentropy(reduction=Reduction.NONE,from_logits=False,name='cce')
    # criterion = KLDivergence(reduction=Reduction.NONE,name='dkl')
    loss = tf.reduce_mean(criterion(y_true=tf.stop_gradient(target[:size]), y_pred=preds_t[:size]))
    loss += tf.reduce_mean(criterion(y_true=tf.stop_gradient(target_t[:size]), y_pred=preds[:size]))
    loss /= (2 * tf.cast(num_crops,loss.dtype))
    return {f"swap_loss_{crop_num}": loss, f"sk_e_{crop_num}": err, f"sk_e_t_{crop_num}": err_t}

def compute_masked_mce_loss(outputs, labels, num_crops=0, crop_num=0):
    B, C = tf.shape(labels)[0], tf.shape(labels)[1]
    mask = tf.clip_by_value(tf.eye(C,batch_shape=[B],dtype=tf.float32) + tf.cast(labels[:,None],tf.float32), 0., 1.) # B x C x C
    preds = tf.keras.layers.Softmax(axis=-1)(outputs.get('logits')[:,:,:,None],mask[:,None,None])
    indices = tf.argmax(i2p(outputs.get('logits')),axis=1)
    pool_preds = tf.gather(tf.transpose(tf.reshape(preds,(B,-1,C,C)),(0,2,1,3)),indices,batch_dims=2,axis=2)
    pool_preds = tf.linalg.diag_part(pool_preds)
    # pool_preds = outputs.get('pooled_preds')
    bce_loss = BinaryCrossentropy(reduction=Reduction.NONE,name='bce')
    loss = tf.reduce_mean(bce_loss(y_true=labels, y_pred=pool_preds))
    if num_crops:
        loss /= tf.cast(num_crops,loss.dtype)
        return {f"bce_loss_{crop_num}": loss}
    else:
        return {f"bce_loss": loss}

def compute_mce_loss(outputs, labels, num_crops=0, crop_num=0):
    bce_loss = BinaryCrossentropy(reduction=Reduction.NONE,name='bce')
    loss = tf.reduce_mean(bce_loss(y_true=labels, y_pred=outputs.get('pooled_preds')))
    if num_crops:
        loss /= tf.cast(num_crops,loss.dtype)
        return {f"bce_loss_{crop_num}": loss}
    else:
        return {f"bce_loss": loss}
    
def compute_mle_loss(outputs, labels, num_crops=0, crop_num=0):
    from util import entry_stop_gradients
    preds = entry_stop_gradients(outputs.get('pooled_preds'), 1-labels)
    loss = - tf.reduce_mean(
        tf.math.divide_no_nan(
            tf.reduce_sum(labels * tf.math.log(preds + 1e-6),axis=-1), 
            tf.reduce_sum(labels,axis=-1)
            )
        )
    if num_crops:
        loss /= tf.cast(num_crops,loss.dtype)
        return {f"mle_loss_{crop_num}": loss}
    else:
        return {f"mle_loss": loss}

def compute_et_loss(model, outputs, outputs_t, affine, affine_t, num_crops=1, crop_num=0):

    affine = affine_patch_level(affine, model.config.MODEL.PATCH_SIZE)
    affine_t = affine_patch_level(affine_t, model.config.MODEL.PATCH_SIZE)
    
    preds = apply_affine_transform_batch(revert_affine_transform_batch(outputs.get('preds'), affine),affine_t)
    preds_t = outputs_t.get('preds')

    criterion = CategoricalCrossentropy(reduction=Reduction.NONE,from_logits=False,name='cce')
    loss = tf.reduce_mean(criterion(y_true=tf.stop_gradient(preds), y_pred=preds_t))
    if num_crops:
        loss /= tf.cast(num_crops,loss.dtype)
        return {f"et_loss_{crop_num}": loss}
    else:
        return {f"et_loss": loss}
    
# def merge_class_labels(preds, labels):
#     # incorporate gt class labels observation -> push to 0 absent categories
#     preds *= tf.cast(labels[:,None,None],preds.dtype)
#     # incorporate gt class labels observation -> push to 1 max prob for each category
#     preds = tf.math.divide_no_nan(preds, tf.reduce_max(preds, axis=(1,2), keepdims=True))
#     # map again into categorical distribution
#     preds = tf.math.divide_no_nan(preds, tf.reduce_sum(preds, axis=-1, keepdims=True))
#     return preds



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


class F1ScoreWrapper(tf.keras.metrics.F1Score):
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

class UpdateDistributionTarget(tf.keras.callbacks.Callback):
    def __init__(self,train_dataset,strategy,writer,delta=0.1,sharpen=1,print_every_n_epoch=1,pseudo_labels_ratio=0,epsilon=0.05):

        #sharpen <1 : enforce higher number of uncertain prediction than

        super().__init__()
        self.train_dataset=train_dataset
        self.delta=delta
        self.sharpen=sharpen
        self.print_every_n_epoch=print_every_n_epoch
        self.strategy=strategy
        self.writer=writer
        self.use_pseudo=pseudo_labels_ratio>0 and pseudo_labels_ratio<100
        self.stop_criterion=tf.keras.losses.KLDivergence(reduction=Reduction.NONE,name='dkl')
        self.stop_flag = False
        self.epsilon = epsilon
        self.stop_epoch = 0

    def on_epoch_begin(self, epoch, logs=None):
        total_pred_area=[]
        total_label_freq=[]
        total_histo_area=[]
        total_histo_freq=[]
        total_area_gt = []
        dataset=self.train_dataset.take(len(self.train_dataset))

        @tf.function
        def replica_fn(batch):
            logits=self.model(batch.get(IMAGE), training=False).get('logits')
            affine = affine_patch_level(batch.get(AFFINE), self.model.config.MODEL.PATCH_SIZE)
            name_labels= PSEUDO_CLASS_LABELS if self.use_pseudo else CLASS_LABELS
            pred_area=tf.zeros((self.model.config.DATASET.NUM_CLASSES,),logits.dtype)
            histo_area=[]
            area_gt=tf.zeros((self.model.config.DATASET.NUM_CLASSES,),logits.dtype)
            for i in range(self.model.config.DATASET.AUGMENTATIONS.NUM_CROPS):
                affine_t = affine_patch_level(batch.get(AFFINE_CROP.format(crop_num=i)), self.model.config.MODEL.PATCH_SIZE)
                logits = apply_affine_transform_batch(revert_affine_transform_batch(logits, affine),affine_t)
                preds=tf.nn.softmax(logits/self.sharpen)
                preds_mask=preds*batch.get(name_labels)[:,None,None]
                preds_mask/=tf.reduce_sum(preds_mask,axis=-1,keepdims=True)
                pred_area+=tf.reduce_sum(preds_mask,axis=(0,1,2))
                histo_area+=[tf.cast(tf.argmax(flat(preds_mask,keep_axis=-1),axis=-1),tf.float32)]
                seg_gt=apply_affine_transform_batch(revert_affine_transform_batch(tf.one_hot(batch.get(SEG_LABELS)[...,0],self.model.config.DATASET.NUM_CLASSES), batch.get(AFFINE)),batch.get(AFFINE_CROP.format(crop_num=i)))
                area_gt+=tf.reduce_sum(seg_gt,axis=(0,1,2))
            label_freq=tf.cast(tf.reduce_sum(batch.get(name_labels),axis=0),tf.float32)
            histo_freq=tf.cast(tf.where(batch.get(name_labels))[:,-1],tf.float32)
            histo_area = tf.concat(histo_area,axis=0)


            return pred_area, label_freq, histo_area, histo_freq, area_gt

        distributed_iterator=iter(self.strategy.experimental_distribute_dataset(dataset))
        for batch in tqdm(distributed_iterator,total=len(self.train_dataset),desc='Offline Distribution update'):
            pred_area, label_freq, histo_area, histo_freq, area_gt = self.strategy.run(replica_fn,args=(batch,))
            total_pred_area.append(self.strategy.reduce("SUM", pred_area, axis=None))
            total_label_freq.append(self.strategy.reduce("SUM", label_freq, axis=None))
            total_histo_area.append(tf.concat(histo_area.values,axis=0))
            total_histo_freq.append(tf.concat(histo_freq.values,axis=0))
            total_area_gt.append(self.strategy.reduce("SUM", area_gt, axis=None))

        total_pred_area = tf.reduce_sum(tf.stack(total_pred_area),axis=0)
        total_label_freq = tf.reduce_sum(tf.stack(total_label_freq),axis=0)
        total_pred_area/=tf.reduce_sum(total_pred_area)
        total_label_freq/=tf.reduce_sum(total_label_freq)

        total_gt_area = tf.reduce_sum(tf.stack(total_area_gt),axis=0)
        total_gt_area /= tf.reduce_sum(total_gt_area)

        area_freq_ratio_gt=tf.math.divide_no_nan(total_gt_area,total_label_freq) # balance the classes
        area_freq_ratio_gt/=tf.reduce_sum(area_freq_ratio_gt)

        #class normalisation
        area_freq_ratio=tf.math.divide_no_nan(total_pred_area,total_label_freq) # balance the classes
        #area_freq_ratio**=self.sharpen
        area_freq_ratio/=tf.reduce_sum(area_freq_ratio)

        new_area_freq_ratio = (1-self.delta)*self.model.area_freq_ratio.read_value()+self.delta*area_freq_ratio
        new_area_freq_ratio/=tf.reduce_sum(area_freq_ratio)

        area_freq_ratio_speed = tf.squeeze(self.stop_criterion(new_area_freq_ratio,area_freq_ratio))
        area_freq_ratio_speed_dumped_step = tf.squeeze(self.stop_criterion(new_area_freq_ratio,self.model.area_freq_ratio.read_value()))
        area_freq_ratio_pos_wrt_target_dumped_step = tf.squeeze(self.stop_criterion(area_freq_ratio_gt,new_area_freq_ratio)) # slow moving
        area_freq_ratio_pos_wrt_target_step = tf.squeeze(self.stop_criterion(area_freq_ratio_gt,area_freq_ratio))
        area_freq_ratio_pos_wrt_start_dumped_step = tf.squeeze(self.stop_criterion(tf.ones_like(new_area_freq_ratio)/tf.cast((tf.shape(new_area_freq_ratio)[-1]),new_area_freq_ratio.dtype),new_area_freq_ratio))
        area_freq_ratio_pos_wrt_start_step = tf.squeeze(self.stop_criterion(tf.ones_like(new_area_freq_ratio)/tf.cast((tf.shape(new_area_freq_ratio)[-1]),new_area_freq_ratio.dtype),area_freq_ratio))

        if not self.stop_flag:
            self.model.area_freq_ratio.assign(new_area_freq_ratio)
            if area_freq_ratio_speed <= self.epsilon:
                self.stop_flag = True
                self.stop_epoch = epoch
                print('[INFO]: Target distribution stop.')
        else:
            print(f'[INFO]: Target distribution stopped at epoch {self.stop_epoch}.')
        bins=tf.shape(new_area_freq_ratio)[-1]
        with self.writer.as_default():
            tf.summary.histogram("total_histo_area", tf.concat(total_histo_area,axis=0),buckets=bins,step=epoch)
            tf.summary.histogram("total_histo_freq", tf.concat(total_histo_freq,axis=0),buckets=bins,step=epoch)
            # tf.summary.histogram("total_histo_area_gt", tf.concat(total_histo_area_gt,axis=0),buckets=bins,step=epoch)
            #tf.summary.histogram("area_freq_ratio_dist", tfp.distributions.Categorical(probs=new_area_freq_ratio).sample(1e5),buckets=bins,step=epoch)
            #tf.summary.histogram("area_freq_ratio_gt_dist", tfp.distributions.Categorical(probs=area_freq_ratio_gt).sample(1e5),buckets=bins,step=epoch)
            tf.summary.scalar("area_freq_ratio_speed", area_freq_ratio_speed,step=epoch)
            tf.summary.scalar("area_freq_ratio_speed_dumped_step", area_freq_ratio_speed_dumped_step,step=epoch)
            tf.summary.scalar("area_freq_ratio_pos_wrt_target_dumped_step", area_freq_ratio_pos_wrt_target_dumped_step,step=epoch)
            tf.summary.scalar("area_freq_ratio_pos_wrt_target_step", area_freq_ratio_pos_wrt_target_step,step=epoch)
            tf.summary.scalar("area_freq_ratio_pos_wrt_start_dumped_step", area_freq_ratio_pos_wrt_start_dumped_step,step=epoch)
            tf.summary.scalar("area_freq_ratio_pos_wrt_start_step", area_freq_ratio_pos_wrt_start_step,step=epoch)

class OptimalDistributionTarget(tf.keras.callbacks.Callback):
    def __init__(self,train_dataset,strategy,delta,add_noise=False):
        super().__init__()
        self.train_dataset=train_dataset
        self.strategy=strategy
        self.area_freq_ratio = None
        self.delta = delta
        self.add_noise=add_noise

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
            # area = tf.math.divide_no_nan(area, tf.reduce_sum(area))
            area = tf.ones_like(freq)/tf.cast(tf.shape(freq)[-1],freq.dtype)
            area_freq_ratio=tf.math.divide_no_nan(area,freq) # balance the classes
            area_freq_ratio/=tf.reduce_sum(area_freq_ratio)
            self.area_freq_ratio = tf.squeeze(area_freq_ratio)
        
        if self.add_noise:
            area_freq_ratio = self.area_freq_ratio + tf.abs(tf.random.normal(self.area_freq_ratio.shape,mean=0.0,stddev=tf.reduce_min(self.area_freq_ratio),dtype=self.area_freq_ratio.dtype))
            area_freq_ratio /= tf.reduce_sum(area_freq_ratio, keepdims=True)
            self.model.area_freq_ratio.assign(area_freq_ratio)
            print(f'[INFO] Epoch: {epoch}, optimal area/freq ratio: {self.area_freq_ratio}')
            print(f'[INFO] Epoch: {epoch}, noisy area/freq ratio: {self.model.area_freq_ratio}')
        else:
            self.model.area_freq_ratio.assign(self.area_freq_ratio)
            print(f'[INFO] Epoch: {epoch}, optimal area/freq ratio: {self.model.area_freq_ratio}')


class UpdateOptimalDistributionTarget(tf.keras.callbacks.Callback):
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
            area_freq_ratio=tf.math.divide_no_nan(area,freq) # balance the classes
            area_freq_ratio/=tf.reduce_sum(area_freq_ratio)
            self.area_freq_ratio = tf.squeeze(area_freq_ratio)

        new_area_freq_ratio = (1-self.delta)*self.model.area_freq_ratio.read_value()+self.delta*self.area_freq_ratio
        self.model.area_freq_ratio.assign(new_area_freq_ratio)

        print(f'[INFO] Epoch: {epoch}, optimal area/freq ratio: {self.model.area_freq_ratio}')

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
        self.last_elem_index = self.add_weight(
            shape=(),
            initializer="zeros",
            trainable=False,
            name='last_elem_index'
        )
        self.built=True

    def call(self, batch, training=False):
        dtype = batch.dtype
        batch = tf.cast(batch, self.queue.dtype)
        batch_len = tf.shape(batch)[0]
        batch_to_keep = tf.minimum(batch_len, self.capacity)
        queue_to_keep = self.capacity - batch_to_keep
        new_queue = tf.concat([batch[:batch_to_keep], tf.stop_gradient(self.queue[:queue_to_keep])],axis=0)
        self.queue.assign(new_queue)
        self.last_elem_index.assign(tf.cast(tf.minimum(tf.cast(self.last_elem_index,tf.int32) + batch_len, self.capacity),tf.float32))
        return tf.cast(new_queue[:tf.cast(self.last_elem_index,tf.int32)], dtype)
