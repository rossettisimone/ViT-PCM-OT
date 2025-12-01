
from omegaconf import OmegaConf
import main

for model_name in [  "mocov3_vitb16", "mocov3_resnet50", "dino_vitb8", "dino_vitb16", "dino_resnet50", "dino_xcit_medium_24_p16",]:
    CONFIG = OmegaConf.load('configs/voc12ss.yaml') 
    CONFIG.EXP.ID += '_'+model_name
    CONFIG.DATASET.SPLIT.TRAIN += '-'+model_name
    CONFIG.DATASET.SPLIT.VAL += '-'+model_name
    main.train(CONFIG,True)