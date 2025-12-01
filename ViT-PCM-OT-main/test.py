#%% 
import tensorflow as tf
queue = tf.queue.FIFOQueue(
        10,
        [tf.float32],
        (20,),
         name='fifo_queue'
    )
# %%
import numpy as np

array = np.ones((100,20))
for i in range(0,100,2):
    if queue.size() >= 8:
        val = queue.dequeue_many(2)
        print(f'dequeue val {val}')
    queue.enqueue_many(array[i:i+2])
    print(f'enqueue val {i}')
# %%


class TensorFIFOQueue():
    def __init__(self, capacity, tensor_shape=None, dtype=None, name='fifo_queue', *args, **kwargs):
        self.capacity = capacity
        self.tensor_shape = tensor_shape
        self.dtype = dtype
        self.queue = None
        self.last_elem_index = 0
    
    def enqueue(self, batch):
        batch_len, *batch_shape = tf.shape(batch)
        if self.tensor_shape is None:
            self.tensor_shape = batch_shape
        if self.dtype is None:
            self.dtype = batch.dtype
        if not tf.is_tensor(self.queue):
            self.queue = tf.zeros((self.capacity, ) + tuple(self.tensor_shape), self.dtype)
        tf.debugging.assert_equal(batch_shape, self.tensor_shape, 
            f'Passed batch has incopatible shape {batch_shape} vs. {self.tensor_shape}')
        batch_to_keep = min(batch_len, self.capacity)
        queue_to_keep = max(0, self.capacity-batch_len)
        self.queue = tf.concat([batch[:batch_to_keep], self.queue[:queue_to_keep]],axis=0)
        self.last_elem_index = min(self.last_elem_index + batch_len, self.capacity)

    def dequeue(self, num):
        pass
    
    def get_queue(self):
        return self.queue[:self.last_elem_index]
        




        
# %%ù
import tensorflow as tf
# %%
a = tf.keras.layers.Dense(4)
a.build((100,20))
# %%
tf.ones((100,20))@a.kernel
# %%
a=tf.convert_to_tensor([1,2,3,4],tf.float32)[None]
b=tf.convert_to_tensor([6,5,3,2],tf.float32)[...,None]
na=tf.math.l2_normalize(
    a, axis=1
)
nb=tf.math.l2_normalize(
    b, axis=0
)
na@nb == tf.linalg.normalize(
    a@b, ord=2, axis=0
)[0]


# %%
from dataloader import CLASS_LABELS, IMAGE
from omegaconf import OmegaConf
CONFIG = OmegaConf.load('configs/voc12.yaml')
import tensorflow as tf
from model import get_model
from tensorflow.keras.optimizers import Adam
from dataloader import DatasetVITPCMDistributed
CONFIG.MODEL.INIT_MODEL = 'data/voc12---/weights/model.11-0.6978.h5'    
model = get_model(CONFIG)
model.compile(Adam(learning_rate=CONFIG.SOLVER.LR_WARMUP, name='adam'))
model.trainable = False
val_set = iter(DatasetVITPCMDistributed(CONFIG, 'val', 1).get_dataset())
#%%
data=next(val_set)
outputs = model(data.get(IMAGE), training=False)
labels = data.get(CLASS_LABELS)
#%%
B, C = tf.shape(outputs.get('pooled_preds'))
mask = tf.clip_by_value(tf.eye(C,batch_shape=[B],dtype=tf.float32) + tf.cast(labels[:,None],tf.float32), 0., 1.) # B x C x C
preds = tf.exp(outputs.get('logits'))[:,:,:,None] * mask[:,None,None]
preds /= tf.reduce_sum(preds,axis=-1,keepdims=True)
indices = tf.argmax(tf.reshape(outputs.get('preds'),(B,-1,C)),axis=1)
pool_preds = tf.gather(tf.transpose(tf.reshape(preds,(B,-1,C,C)),(0,2,1,3)),indices,batch_dims=2,axis=2)
pool_preds = tf.linalg.diag_part(pool_preds)


# %%
