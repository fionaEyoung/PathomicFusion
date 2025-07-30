# -*- coding: utf-8 -*-

"""
The data_loaders.py file contains the dataloaders for the unimodal data (omics, path) and multimodal data (pathomic) for the model training and testing. 
The dataloaders are used to load the data in batches for training and testing the model.
"""

# load libraries
import os
import numpy as np
import pandas as pd

from PIL import Image
import cv2
from stain_augmentation.randstainna import RandStainNA
from sklearn import preprocessing
# import albumentations as A

import torch
import torch.nn as nn
from torch.utils.data.dataset import Dataset  
from torchvision import datasets, transforms

# dataloader for unimodal data (omics, path)
class MultimodalDataLoader(Dataset):
    def __init__(self, opt, data, split, mode='omic'):
        self.X_patname = data[split]['x_patname']
        self.X_path = data[split]['x_path']
        self.X_omic = data[split]['x_omic']
        self.y = data[split]['y']
        self.mode = mode
    
        self.augmented_transforms = transforms.Compose(
            [transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            transforms.RandomCrop(opt.input_size_path),
                RandStainNA(
            yaml_file="stain_augmentation/yaml/dataset_LAB_randomFalse_n0.yaml",
            std_hyper=-0.3,
            probability=0.6,
            distribution="normal",
            is_train=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
        )

        self.transforms = transforms.Compose(
            [transforms.ToTensor(),
             transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]
        )

        self.split = split
        self.sample_weights = self.compute_sample_weights(self.y)

    def __getitem__(self, index):
        single_y = torch.tensor(self.y[index]).type(torch.FloatTensor)
        single_patient_id = self.X_patname[index]
        
        if self.mode == "path":
            single_X_path = Image.open(self.X_path[index]).convert('RGB')
            return (self.augmented_transforms(single_X_path), 0, single_y, single_patient_id) if self.split == 'train' else (self.transforms(single_X_path), 0, single_y, single_patient_id)
                    
        if self.mode == "omic":
            single_X_omic = torch.tensor(self.X_omic[index]).type(torch.FloatTensor)
            return(0, single_X_omic, single_y, single_patient_id)
    
        elif self.mode == "pathomic":
            single_X_path = Image.open(self.X_path[index]).convert('RGB')
            single_X_omic = torch.tensor(self.X_omic[index]).type(torch.FloatTensor)
            return (self.transforms(single_X_path), single_X_omic, single_y, single_patient_id)

    def __len__(self):
        return len(self.X_omic)

    def get_labels(self):
        return self.y 

    def compute_sample_weights(self, targets):
        targets = np.array(targets).flatten().astype(int)
        class_counts = np.bincount(targets)  
        class_weights = 1.0 / class_counts   
        weights = [class_weights[int(label)] for label in targets]
        return torch.DoubleTensor(weights) 

# dataloader for multimodal data (pathomic)
class MultimodalFastDataLoader(Dataset):
    def __init__(self, opt, data, split, mode='omic'):
        self.X_patname = data[split]['x_patname']
        self.X_path = data[split]['x_path']
        self.X_omic = data[split]['x_omic']
        self.y = data[split]['y']
        self.mode = mode
        self.uni_embedding = opt.uni_embedding
        self.sample_weights = self.compute_sample_weights(self.y)

    def __getitem__(self, index):
        single_y = torch.tensor(self.y[index]).type(torch.FloatTensor)
        single_patient_id = self.X_patname[index]

        if self.mode == "path":
            single_X_path = torch.tensor(self.X_path[index]).type(torch.FloatTensor).squeeze(0)
            return (single_X_path, 0, single_y, single_patient_id)
        elif self.mode == "omic":
            single_X_omic = torch.tensor(self.X_omic[index]).type(torch.FloatTensor)
            return (0, single_X_omic, single_y, single_patient_id)
        elif self.mode == "pathomic":
            single_X_path = torch.tensor(self.X_path[index]).type(torch.FloatTensor).squeeze(0)
            single_X_omic = torch.tensor(self.X_omic[index]).type(torch.FloatTensor)
            return (single_X_path, single_X_omic, single_y, single_patient_id)
        elif self.mode == 'uni':
            single_X_path = torch.tensor(self.X_path[index]).type(torch.FloatTensor).squeeze(0)
            return (single_X_path, 0, single_y, single_patient_id)

    def __len__(self):
        return len(self.X_path)

    def get_labels(self):
        return self.y

    def compute_sample_weights(self, targets):
        targets = np.array(targets).flatten().astype(int)
        class_counts = np.bincount(targets) 
        class_weights = 1.0 / class_counts   
        weights = [class_weights[int(label)] for label in targets]
        return torch.DoubleTensor(weights) 