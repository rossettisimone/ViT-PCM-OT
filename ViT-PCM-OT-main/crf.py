#!/usr/bin/env python
# coding: utf-8
#
# Author: Kazuto Nakashima
# URL:    https://kazuto1011.github.io
# Date:   09 January 2019


import numpy as np
import pydensecrf.densecrf as dcrf
import pydensecrf.utils as utils


class DenseCRF(object):
    def __init__(self, iter_max, pos_w, pos_xy_std, bi_w, bi_xy_std, bi_rgb_std):
        self.iter_max = iter_max
        self.pos_w = pos_w
        self.pos_xy_std = pos_xy_std
        self.bi_w = bi_w
        self.bi_xy_std = bi_xy_std
        self.bi_rgb_std = bi_rgb_std

    def __call__(self, image, probmap):
        C, H, W = probmap.shape

        U = utils.unary_from_softmax(probmap)
        U = np.ascontiguousarray(U)

        image = np.ascontiguousarray(image)

        d = dcrf.DenseCRF2D(W, H, C)
        d.setUnaryEnergy(U)
        d.addPairwiseGaussian(sxy=self.pos_xy_std, compat=self.pos_w)
        d.addPairwiseBilateral(
            sxy=self.bi_xy_std, srgb=self.bi_rgb_std, rgbim=image, compat=self.bi_w
        )

        Q = d.inference(self.iter_max)
        Q = np.array(Q).reshape((C, H, W))

        return Q


from PIL import Image
import numpy as np

def pil_to_vit(image):
    '''
    Normalize in [-1,1], same as:
        tf.keras.applications.imagenet_utils.preprocess_input(
            image, data_format=None, mode="tf")
    '''
    return normalize(image, mean=127.5, std=127.5, dtype=np.float32)

def normalize(image, mean=0.0, std=255.0, dtype=np.float32):
    '''
    for all image in X: image->(image - mean(X))/stdv(image)
    '''
    return (( image - np.array(mean,dtype=image.dtype) ) / np.array(std,dtype=image.dtype)).astype(dtype)

import os
from PIL import Image
from tqdm import tqdm

class RandomAccessExample(object):
    def __init__(
        self,
        image_size,
        image_path,
        annot_path=None
        ):
        self.image_size = image_size
        self.image_path = image_path
        self.annot_path = annot_path
    
    def parse(self):
        pil_image = Image.open(self.image_path)
        original_image = np.array(pil_image).astype(np.uint8)
        height, width, _ = original_image.shape
        image = pil_to_vit(np.array(pil_image.resize((self.image_size,self.image_size))).astype(np.uint8))
        image_name = np.array(self.image_path.split('/')[-1].split('.')[0].encode('UTF-8'))
        output = dict(
                  image=image, 
                  original_image=original_image,
                  height=height, 
                  width=width, 
                  image_name=image_name
                  )
        if not isinstance(self.annot_path,type(None)):
            pil_label = Image.open(self.annot_path)
            original_label = np.array(pil_label).astype(np.uint8)
            label = np.array(pil_label.resize((self.image_size,self.image_size))).astype(np.uint8)
            output['label'] = label
            output['original_label'] = original_label
            
        return {k:np.expand_dims(v,axis=0) for k,v in output.items()}

class RandomAccessDataset(object):
    def __init__(
        self,
        image_size,
        batch_size,
        txt_path,
        image_folder,
        annot_folder=None
        ):
        self.image_size = image_size
        self.batch_size = batch_size
        self.txt_path = txt_path
        self.image_folder = image_folder
        self.annot_folder = annot_folder
        self.image_names = self._read_files()
        self.samples = self._build_samples()
        self.num_samples = len(self.samples)

    def _read_files(self):
        return [line.rstrip('\n') \
          for line in tqdm(open(self.txt_path) \
            .readlines(), desc='Read file.. ')]

    def _build_samples(self):
        return [RandomAccessExample(
                          self.image_size,
                          os.path.join(self.image_folder,f'{name}.jpg'),
                          None if isinstance(self.annot_folder,type(None)) else os.path.join(self.annot_folder,f'{name}.png')) 
                          for name in tqdm(self.image_names, desc='Building data.. ')]

    def __len__(self):
        return self.num_samples

    def collate(self, batch):
        return {k: np.concatenate([dic[k] for dic in batch],axis=0) for k in batch[0] if k not in ['original_image', 'original_label']}

    def generator(self):
        for i in range(0,len(self)//self.batch_size,self.batch_size):
          batch = []
          for j in range(i,i+self.batch_size,1):
            batch.append(self.__get__(j))
          yield self.collate(batch)

    def __get__(self, index):
        if index >= len(self):
          raise IndexError('index out of bounds')
        return self.samples[index].parse()