
import click
from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig

def set_env(gpus: str = '-1', node_per_gpu: int = 3):
    import os
    os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"]=gpus
    os.environ["TF_GPU_THREAD_MODE"]="gpu_private"  
    free_memory_per_phisical_device = []
    import nvidia_smi
    nvidia_smi.nvmlInit()
    for gpu in gpus.split(','):
        try:
            free_memory_per_phisical_device.append(
                nvidia_smi.nvmlDeviceGetMemoryInfo(
                    nvidia_smi.nvmlDeviceGetHandleByIndex(int(gpu))
                ).free/(1024**2))
        except Exception as e:
            print(f'ERROR: {e}')
    nvidia_smi.nvmlShutdown()
    print('FREE MEMORY PER DEVICE:\n\t'+'\n\t'.join([f"GPU:{i} --> FREE MEMORY: {k}" for i,k in enumerate(free_memory_per_phisical_device)]))

    import tensorflow as tf
    print(f'CUDA AVAILABLE: {tf.test.is_gpu_available(cuda_only=True)}')
    print(f'TENSORFLOW VERSION: {tf.__version__}')
    phisical_devices = tf.config.list_physical_devices('GPU')

    if phisical_devices:
        try:
            if node_per_gpu > 1:
                for ind, mem in enumerate(free_memory_per_phisical_device):
                    memory_limit = mem//node_per_gpu
                    tf.config.set_logical_device_configuration(
                        phisical_devices[ind],
                        [
                            tf.config.LogicalDeviceConfiguration(
                                memory_limit=memory_limit
                                )
                            for _ in range(node_per_gpu)
                        ],
                    )
            else:
                for gpu in phisical_devices:
                    tf.config.experimental.set_memory_growth(gpu, True)
            logical_devices = tf.config.experimental.list_logical_devices('GPU')
            print(f'# PHYSICAL GPUs: {len(phisical_devices)}')
            print(f'# LOGICAL GPUs: {len(logical_devices)}')
        except RuntimeError as e:
            print(f'ERROR: {e}') # Memory growth must be set before GPUs have been initialized
    else: 
        print('WARNING: no GPU found!')

@click.group()
@click.pass_context
def main(ctx):
    """
    Training and evaluation
    """
    print("Mode:", ctx.invoked_subcommand)

@main.command()
@click.option(
    "-c",
    "--config-path",
    type=click.File(),
    required=True,
    help="Dataset configuration file in YAML",
)
@click.option(
    "--cuda", 
    is_flag=True,
    help="Enable CUDA if available"
)
def train(config_path: str, cuda: bool = True):
    """
    Training ViT-PCM
    """
    if isinstance(config_path,DictConfig):
        CONFIG = config_path
    else:
        CONFIG = OmegaConf.load(config_path) 
    GPUs = str(CONFIG.EXP.NUM_GPUS) if cuda else '-1'
    set_env(gpus=GPUs, node_per_gpu=CONFIG.EXP.NODE_PER_GPU)
    import os
    import tensorflow as tf
    tf.random.set_seed(1234)
    from util import create_folders
    from tensorflow.keras.optimizers import Adam
    from dataloader import DatasetVITPCMDistributed
    from tensorflow.summary import create_file_writer
    from tensorflow.keras.callbacks import TensorBoard, ModelCheckpoint, EarlyStopping
    from model import get_model, ConfusionMatrixCallback, UpdateDistributionTarget, OptimalDistributionTarget, UpdateOptimalDistributionTarget
    strategy = tf.distribute.MirroredStrategy(tf.config.list_logical_devices('GPU'))
    REPLICAS = strategy.num_replicas_in_sync
    logdir, filepath = create_folders(CONFIG)
    writer = create_file_writer(logdir)
    writer.set_as_default()
    callbacks = TensorBoard(log_dir=logdir, histogram_freq=15, write_graph=False,
        write_images=False, update_freq='batch', profile_batch=(10),
        embeddings_freq=15, embeddings_metadata=None)
    checkpoint = ModelCheckpoint(filepath=filepath, save_weights_only=True,
                                 monitor='val_mean_iou', mode='max',
                                 save_best_only=True, verbose=1)
    confmatrix = ConfusionMatrixCallback(basedir=logdir)
    earlystop = EarlyStopping(monitor='val_mean_iou',patience=20,
        verbose=1,mode='max',restore_best_weights=True)

    with strategy.scope():
        model = get_model(CONFIG)
        model.warmup()
        model.compile(Adam(learning_rate=CONFIG.SOLVER.LR_WARMUP, name='adam'))
        train_set = DatasetVITPCMDistributed(CONFIG, 'train', REPLICAS)
        val_set = DatasetVITPCMDistributed(CONFIG, 'val', REPLICAS, pseudo_gt_mapping=train_set.pseudo_gt_mapping).get_dataset()
        offline_train_set=DatasetVITPCMDistributed(CONFIG, 'train_no_aug', REPLICAS, pseudo_gt_mapping=train_set.pseudo_gt_mapping).get_dataset()
        train_set = train_set.get_dataset()
        # offline_val_set = DatasetVITPCMDistributed(CONFIG, 'val', REPLICAS).get_dataset()
        # hungarian_miou = EvaluateHungarianMIoU(offline_val_set, strategy, writer)
        callbacks_list=[callbacks, checkpoint, confmatrix, earlystop]
        if CONFIG.SOLVER.UNIT_AREA == 'opt_dataset':
            callbacks_list+=[OptimalDistributionTarget(offline_train_set,strategy,CONFIG.SOLVER.DELTA)]
    _ = model.fit(train_set, epochs=CONFIG.SOLVER.EPOCHS_WARMUP, 
        validation_data=val_set,validation_freq=1, max_queue_size=1e10,
        callbacks=callbacks_list,
        use_multiprocessing=False, workers=CONFIG.DATALOADER.NUM_WORKERS)
    
    # CONFIG.SOLVER.BATCH_SIZE.TRAIN=32
    with strategy.scope():
        model.unfreeze()
        model.compile(Adam(learning_rate=CONFIG.SOLVER.LR, name='adam'))
        # train_set = DatasetVITPCMDistributed(CONFIG, 'train', REPLICAS)
        # train_set = train_set.get_dataset()
        callbacks_list=[callbacks, checkpoint, confmatrix, earlystop]
        if CONFIG.SOLVER.UNIT_AREA == 'update':
            callbacks_list+=[UpdateDistributionTarget(offline_train_set,strategy,writer,delta=CONFIG.SOLVER.DELTA,sharpen=CONFIG.SOLVER.SHARPEN,pseudo_labels_ratio=CONFIG.DATASET.PSEUDO_LABELS_RATIO)]
        elif CONFIG.SOLVER.UNIT_AREA == 'opt_update':
            callbacks_list+=[UpdateOptimalDistributionTarget(offline_train_set,strategy,CONFIG.SOLVER.DELTA)]
        elif CONFIG.SOLVER.UNIT_AREA == 'opt_dataset':
            callbacks_list+=[OptimalDistributionTarget(offline_train_set,strategy,CONFIG.SOLVER.DELTA)]
        
    _ = model.fit(train_set, initial_epoch=CONFIG.SOLVER.EPOCHS_WARMUP, epochs=CONFIG.SOLVER.EPOCHS,
        validation_data=val_set,validation_freq=1, max_queue_size=1e10,
        callbacks=callbacks_list,
        use_multiprocessing=False, workers=CONFIG.DATALOADER.NUM_WORKERS)
    # model.evaluate(val_set, batch_size=CONFIG.SOLVER.BATCH_SIZE.VAL*REPLICAS, callbacks=[callbacks])



@main.command()
@click.option(
    "-c",
    "--config-path",
    type=click.File(),
    required=True,
    help="Dataset configuration file in YAML",
)
@click.option(
    "--cuda", 
    is_flag=True,
    help="Enable CUDA if available"
)
def trainwoval(config_path: str, cuda: bool = True):
    """
    Training ViT-PCM
    """
    CONFIG = OmegaConf.load(config_path)
    GPUs = str(CONFIG.EXP.NUM_GPUS) if cuda else '-1'
    set_env(gpus=GPUs)
    import os
    import tensorflow as tf
    tf.random.set_seed(1234)
    from util import create_folders_no_val
    from tensorflow.keras.optimizers import Adam
    from dataloader import DatasetVITPCMDistributed
    from tensorflow.summary import create_file_writer
    from tensorflow.keras.callbacks import TensorBoard, ModelCheckpoint, EarlyStopping
    from model import get_model, ConfusionMatrixCallback, UpdateDistributionTarget, OptimalDistributionTarget
    strategy = tf.distribute.MirroredStrategy(tf.config.list_logical_devices('GPU'))
    REPLICAS = strategy.num_replicas_in_sync
    logdir, filepath = create_folders_no_val(CONFIG)
    writer = create_file_writer(logdir)
    writer.set_as_default()
    callbacks = TensorBoard(log_dir=logdir, histogram_freq=15, write_graph=False,
        write_images=False, update_freq='batch', profile_batch=(10),
        embeddings_freq=15, embeddings_metadata=None)
    checkpoint = ModelCheckpoint(filepath=filepath, save_weights_only=True,
                                 monitor='loss', mode='min',
                                 save_best_only=True, verbose=1)
    earlystop = EarlyStopping(monitor='loss',patience=60,
        verbose=1,mode='min',restore_best_weights=True)

    with strategy.scope():
        model = get_model(CONFIG)
        model.warmup()
        model.compile(Adam(learning_rate=CONFIG.SOLVER.LR_WARMUP, name='adam'))
        train_set = DatasetVITPCMDistributed(CONFIG, 'train', REPLICAS)
        train_set = train_set.get_dataset()
        callbacks_list=[callbacks, checkpoint, earlystop]
    _ = model.fit(train_set, epochs=CONFIG.SOLVER.EPOCHS_WARMUP, 
        validation_data=None,validation_freq=1, max_queue_size=1e10,
        callbacks=callbacks_list,
        use_multiprocessing=False, workers=CONFIG.DATALOADER.NUM_WORKERS)
    
    with strategy.scope():
        model.unfreeze()
        model.compile(Adam(learning_rate=CONFIG.SOLVER.LR, name='adam'))
        # train_set = DatasetVITPCMDistributed(CONFIG, 'train', REPLICAS)
        # train_set = train_set.get_dataset()
        callbacks_list=[callbacks, checkpoint, earlystop]
    _ = model.fit(train_set, initial_epoch=CONFIG.SOLVER.EPOCHS_WARMUP, epochs=CONFIG.SOLVER.EPOCHS,
        validation_data=None,validation_freq=1, max_queue_size=1e10,
        callbacks=callbacks_list,
        use_multiprocessing=False, workers=CONFIG.DATALOADER.NUM_WORKERS)


@main.command()
@click.option(
    "-c",
    "--config-path",
    type=click.File(),
    required=True,
    help="Dataset configuration file in YAML",
)
@click.option(
    "-m",
    "--model-path",
    type=click.STRING,
    required=True,
    help="Model weights path",
)
@click.option(
    "--cuda", 
    is_flag=True,
    help="Enable CUDA if available"
)
def eval(config_path, model_path, cuda=True):
    """
    Fast distributed evaluation of ViT-PCM
    """
    CONFIG = OmegaConf.load(config_path)
    GPUs = str(CONFIG.EXP.NUM_GPUS) if cuda else '-1'
    set_env(gpus=GPUs)
    import tensorflow as tf
    tf.random.set_seed(1234)
    from model import get_model
    from tensorflow.keras.optimizers import Adam
    from dataloader import DatasetVITPCMDistributed
    GPUS = ["GPU:"+str(i) for i in range(len(GPUs.split(',')))]
    strategy = tf.distribute.MirroredStrategy(GPUS)
    REPLICAS = strategy.num_replicas_in_sync
    CONFIG.MODEL.INIT_MODEL = model_path    
    with strategy.scope():
        model = get_model(CONFIG)
        model.compile(Adam(learning_rate=CONFIG.SOLVER.LR_WARMUP, name='adam'))
        model.trainable = False
        model.show()
        val_set = DatasetVITPCMDistributed(CONFIG, 'val', REPLICAS).get_dataset()
    results = model.evaluate(val_set, batch_size=CONFIG.SOLVER.BATCH_SIZE.VAL*REPLICAS, use_multiprocessing=True, workers=CONFIG.DATALOADER.NUM_WORKERS, return_dict=True)
    print(f'[INFO]: Evaluation \n{results}')
    print(f'[INFO]: mIoU \n{model.metrics[-1].summary()}')


@main.command()
@click.option(
    "-c",
    "--config-path",
    type=click.File(),
    required=True,
    help="Dataset configuration file in YAML",
)
@click.option(
    "-m",
    "--model-path",
    type=click.STRING,
    required=True,
    help="Model weights path",
)
@click.option(
    "--crf", 
    is_flag=True,
    help="Run CRF refinement after inference"
)
@click.option(
    "--cuda", 
    is_flag=True,
    help="Enable CUDA if available"
)
def test(config_path, model_path, crf=True, cuda=True):
    """
    Infer and evaluate (if seg labels are present) ViT-PCM on any specified set
    """
    CONFIG = OmegaConf.load(config_path)
    from os import makedirs
    from os.path import join, isfile
    out_dir = CONFIG.EXP.OUTPUT_DIR
    makedirs(out_dir,exist_ok=True)
    out_dir = join(out_dir,CONFIG.EXP.ID)
    makedirs(out_dir,exist_ok=True)
    out_dir = join(out_dir,CONFIG.EXP.RESULTS_DIR)
    makedirs(out_dir,exist_ok=True)
    out_dir = join(out_dir,CONFIG.DATASET.SPLIT.TEST)
    for p in [out_dir,join(out_dir,'preds'),join(out_dir,'segs'),join(out_dir,'stats')]: makedirs(p,exist_ok=True) 
    GPUs = str(CONFIG.EXP.NUM_GPUS) if cuda else '-1'
    set_env(gpus=GPUs, node_per_gpu=CONFIG.EXP.NODE_PER_GPU)
    import tensorflow as tf
    tf.random.set_seed(1234)
    from model import get_model, MeanIoUWrapper, tf_linear_sum_assignment
    CONFIG.MODEL.INIT_MODEL = model_path
    model = get_model(CONFIG)
    model.trainable = False
    model.show()
    from dataloader import DatasetVITPCMDistributed, IMAGE, HEIGHT, WIDTH, IMAGE_NAME, CLASS_LABELS, ORIGINAL_LABEL, ORIGINAL_IMAGE, PSEUDO_CLASS_LABELS
    from util import resize, create_pascal_label_colormap, preds2dict, dict2preds, ignore_labels, tensor
    import numpy as np
    from PIL import Image
    import json
    from tqdm import tqdm
    palette = create_pascal_label_colormap()
    do_hung_match = bool(CONFIG.DATASET.PSEUDO_LABELS_RATIO) | CONFIG.DATASET.DO_HUNG_MATCH
    miou = MeanIoUWrapper(num_classes=CONFIG.DATASET.NUM_CLASSES,hung_match=do_hung_match,
            ignore_class=CONFIG.DATASET.IGNORE_LABEL,name='mean_iou')
    print('[INFO]: Running inference..')
    print(f'[INFO]: Output directory {out_dir}')
    if do_hung_match:
        print(f'[INFO]: We do hungarian matching')
    data_set = DatasetVITPCMDistributed(CONFIG, 'test', 1).get_dataset()
    FORMAT = "{out_dir}/{folder}/{name}.{ext}"
    SEG_SAVE_PATH = FORMAT.format(out_dir=out_dir,folder='segs',name='{name}',ext='png')
    PREDS_SAVE_PATH = FORMAT.format(out_dir=out_dir,folder='preds',name='{name}',ext='npy')
    STATS_SAVE_PATH = FORMAT.format(out_dir=out_dir,folder='stats',name='{name}',ext='{ext}')

    for data in (bar := tqdm(iterable=iter(data_set),total=len(data_set))):

        image_name = str(data.get(IMAGE_NAME).numpy()[0].decode('UTF-8'))
        height, width = data.get(HEIGHT)[0], data.get(WIDTH)[0]
        class_labels = data.get(CLASS_LABELS).numpy()[0] if CLASS_LABELS in data else None
        if do_hung_match:
            class_labels = data.get(PSEUDO_CLASS_LABELS).numpy()[0] if PSEUDO_CLASS_LABELS in data else None
        if isfile(SEG_SAVE_PATH.format(name=image_name)): 
            seg_preds = tf.convert_to_tensor(np.asarray(Image.open(SEG_SAVE_PATH.format(name=image_name))),tf.int32)
        else:
            if isfile(PREDS_SAVE_PATH.format(name=image_name)):
                preds = dict2preds(dict(np.load(PREDS_SAVE_PATH.format(name=image_name),allow_pickle=True).item()), CONFIG.DATASET.NUM_CLASSES)
                print(f'[INFO]: {image_name} already present, skip ..')
                seg_preds = tf.argmax(resize(preds, (height, width)), axis=-1)
            else:
                seg_preds, preds = model.infer(data.get(IMAGE), class_labels[None] if class_labels is not None else None, (height, width))
                np.save(PREDS_SAVE_PATH.format(name=image_name), preds2dict(preds.numpy()[0],class_labels), allow_pickle=True)                
                pil_seg = Image.fromarray(seg_preds.numpy().astype(np.uint8)[0])
                pil_seg.putpalette(palette)
                pil_seg.save(SEG_SAVE_PATH.format(name=image_name))
        if ORIGINAL_LABEL in data:
            seg_label = data.get(ORIGINAL_LABEL)#.numpy().astype(np.uint8)[0]
            miou.update_state(seg_label,seg_preds)
            bar.set_description(f'[INFO]: mIoU {round(float(miou.result().numpy()),4)}')
    if np.any(miou.total_cm.numpy()):
        np.save(STATS_SAVE_PATH.format(name='miou_matrix',ext='npy'),miou.total_cm.numpy())
        with open(STATS_SAVE_PATH.format(name='miou_summary',ext='txt'), "w") as f:
            json.dump(miou.summary(), f, indent=4, sort_keys=True) 

    '''
    TODO bisogna swappare gli assi delle predizioni e risalvare:
    _, match = tf_linear_sum_assignment(-miou.iou_matching_score)
        preds = tf.gather(preds, match, axis=-1)
    '''

    if crf:
        import joblib
        import warnings
        # suppress joblib warning (to be understood)
        warnings.filterwarnings("ignore")
        print('[INFO]: Running CRF post-processing..')
        from crf import DenseCRF
        makedirs(join(out_dir,'crf'),exist_ok=True)
        # CRF post-processor
        postprocessor = DenseCRF(
            iter_max=CONFIG.CRF.ITER_MAX,
            pos_xy_std=CONFIG.CRF.POS_XY_STD,
            pos_w=CONFIG.CRF.POS_W,
            bi_xy_std=CONFIG.CRF.BI_XY_STD,
            bi_rgb_std=CONFIG.CRF.BI_RGB_STD,
            bi_w=CONFIG.CRF.BI_W,
        )
        iterator = data_set.as_numpy_iterator()

        # Process per sample
        def process(data):
            label = data.get(ORIGINAL_LABEL)[0] if ORIGINAL_LABEL in data else None
            image = data.get(ORIGINAL_IMAGE)[0].astype(np.uint8)
            image_name = str(data.get(IMAGE_NAME)[0].decode('UTF-8'))
            if not isfile(PREDS_SAVE_PATH.format(name=image_name)): raise ValueError('[ERROR]: file doesn\'t exist')
            preds = dict2preds(np.load(PREDS_SAVE_PATH.format(name=image_name), allow_pickle=True).item(), CONFIG.DATASET.NUM_CLASSES)
            preds = resize(preds,(data.get(HEIGHT)[0], data.get(WIDTH)[0]))
            crf_preds = np.transpose(postprocessor(image, np.transpose(preds,(2,0,1))),(1,2,0)) # h w c -> c h w
            crf_segs = np.argmax(crf_preds, axis=-1).astype(np.uint8)
            pil_seg = Image.fromarray(crf_segs)
            pil_seg.putpalette(palette)
            pil_seg.save(SEG_SAVE_PATH.format(name=image_name, folder='crf'))
            return tf.reshape(crf_segs,[-1]), tf.reshape(label,[-1]), image_name
        # CRF in multi-process
        results = joblib.Parallel(n_jobs=CONFIG.DATALOADER.NUM_WORKERS, verbose=10, pre_dispatch="3*n_jobs")(
            [joblib.delayed(process)(next(iterator)) for i in range(len(data_set))]
        )
        seg_preds, labels, image_names = zip(*results)

        if not all(isinstance(l,type(None)) for l in labels):
            # Pixel Accuracy, Mean Accuracy, Class IoU, Mean IoU, Freq Weighted IoU
            miou = MeanIoUWrapper(num_classes=CONFIG.DATASET.NUM_CLASSES,hung_match=CONFIG.DATASET.PSEUDO_LABELS_RATIO,
                ignore_class=CONFIG.DATASET.IGNORE_LABEL,name='mean_iou')
            print('[INFO]: Compute stats after post-processing..')
            miou.update_state(tf.concat(labels,axis=0),tf.concat(seg_preds,axis=0))
            np.save(STATS_SAVE_PATH.format(name='crf_total_cm',ext='npy'),miou.total_cm.numpy())
            with open(STATS_SAVE_PATH.format(name='crf_stats',ext='txt'), "w") as f:
                json.dump(miou.summary(), f, indent=4, sort_keys=True)
            print(f'[INFO]: mIoU {round(float(miou.result().numpy()),4)}')
            

@main.command()
@click.option(
    "-c",
    "--config-path",
    type=click.File(),
    required=True,
    help="Dataset configuration file in YAML",
)
def crf(config_path):
    """
    Apply crf on any specified set
    """
    CONFIG = OmegaConf.load(config_path)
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
    from dataloader import DatasetVITPCMDistributed, HEIGHT, WIDTH, IMAGE_NAME, ORIGINAL_LABEL, ORIGINAL_IMAGE
    from util import resize, create_pascal_label_colormap, dict2preds
    from crf import DenseCRF, RandomAccessDataset
    import numpy as np
    from PIL import Image
    import json
    if 'coco' in CONFIG.DATASET.NAME:
        dataset = RandomAccessDataset(
            CONFIG.IMAGE.SIZE.TEST, 
            1, 
            f'datasets/coco14/sets/{CONFIG.DATASET.SPLIT.TEST}.txt', 
            'datasets/coco14/rgb', 
            'datasets/coco14/annot'
            )
    else:
        dataset = RandomAccessDataset(
            CONFIG.IMAGE.SIZE.TEST, 
            1, 
            f'datasets/voc12/VOCdevkit/VOC2012/ImageSets/Segmentation/{CONFIG.DATASET.SPLIT.TEST}.txt', 
            'datasets/voc12/VOCdevkit/VOC2012/JPEGImages', 
            'datasets/voc12/VOCdevkit/VOC2012/SegmentationClass'
            )
        # dataset = DatasetVITPCMDistributed(CONFIG, 'test', 1).get_dataset()#.take(100)
    palette = create_pascal_label_colormap()
    print(f'[INFO]: Output directory {out_dir}')
    import joblib
    import warnings
    # suppress joblib warning (to be understood)
    warnings.filterwarnings("ignore")
    print('[INFO]: Running CRF post-processing..')
    makedirs(join(out_dir,'crf'),exist_ok=True)
    # CRF post-processor
    postprocessor = DenseCRF(
        iter_max=CONFIG.CRF.ITER_MAX,
        pos_xy_std=CONFIG.CRF.POS_XY_STD,
        pos_w=CONFIG.CRF.POS_W,
        bi_xy_std=CONFIG.CRF.BI_XY_STD,
        bi_rgb_std=CONFIG.CRF.BI_RGB_STD,
        bi_w=CONFIG.CRF.BI_W,
    )
    # Process per sample
    def process(data):
        # if 'coco' in CONFIG.DATASET.NAME:
        data = dataset.__get__(data)
        image_name = str(data.get(IMAGE_NAME)[0].decode('UTF-8'))
        label = data.get(ORIGINAL_LABEL)[0] if ORIGINAL_LABEL in data else None
        if isfile(join(out_dir,'crf',image_name+'.png')):
            crf_segs = np.array(Image.open(join(out_dir,'crf',image_name+'.png')))
        else:
            image = data.get(ORIGINAL_IMAGE)[0].astype(np.uint8)
            npy_path = join(out_dir,'preds',image_name+'.npy')
            if not isfile(npy_path): raise ValueError('[ERROR]: file doesn\'t exist')
            preds = dict2preds(np.load(npy_path, allow_pickle=True).item(), CONFIG.DATASET.NUM_CLASSES)
            preds = resize(preds,(data.get(HEIGHT)[0], data.get(WIDTH)[0]))
            crf_preds = np.transpose(postprocessor(image, np.transpose(preds,(2,0,1))),(1,2,0)) # h w c -> c h w
            crf_segs = np.argmax(crf_preds, axis=-1).astype(np.uint8)
            pil_seg = Image.fromarray(crf_segs)
            pil_seg.putpalette(palette)
            pil_seg.save(join(out_dir,'crf',image_name+'.png'))
        return np.reshape(crf_segs,[-1]), np.reshape(label,[-1]), image_name
    # CRF in multi-process
    # if 'coco' in CONFIG.DATASET.NAME:
    results = joblib.Parallel(n_jobs=CONFIG.DATALOADER.NUM_WORKERS-2, verbose=20, pre_dispatch="all")(
        [joblib.delayed(process)(i) for i in range(len(dataset))]
    )
    # else:
    #     iterator = dataset.as_numpy_iterator()
    #     results = joblib.Parallel(n_jobs=CONFIG.DATALOADER.NUM_WORKERS-2, backend='loky', verbose=20, pre_dispatch="all")(
    #         [joblib.delayed(process)(next(iterator)) for i in range(len(dataset))]
    #     )

    seg_preds, labels, image_names = zip(*results)

    if not all(isinstance(l,type(None)) for l in labels):
        import tensorflow as tf
        tf.random.set_seed(1234)
        from model import MeanIoUWrapper
        # Pixel Accuracy, Mean Accuracy, Class IoU, Mean IoU, Freq Weighted IoU
        miou = MeanIoUWrapper(num_classes=CONFIG.DATASET.NUM_CLASSES,hung_match=CONFIG.DATASET.PSEUDO_LABELS_RATIO,
                ignore_class=CONFIG.DATASET.IGNORE_LABEL,name='mean_iou')
        print('[INFO]: Compute stats after post-processing..')
        for p,l in zip(seg_preds, labels):
            miou.update_state(tf.convert_to_tensor(l),tf.convert_to_tensor(p))
        np.save(join(out_dir,'miou_matrix_crf.npy'),miou.total_cm.numpy())
        with open(join(out_dir,f'miou_summary_crf.txt'), "w") as f:
            json.dump(miou.summary(), f, indent=4, sort_keys=True)
        print(f'[INFO]: mIoU {round(float(miou.result().numpy()),4)}')
     

if __name__ == "__main__":
    main()
