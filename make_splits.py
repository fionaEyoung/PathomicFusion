# -*- coding: utf-8 -*-

"""
The make_splits.py contains train and test functions and k-fold cross validation loop.

Example command:

python make_splits.py --mode omic --data_type data_without_methylation --data_option genomics
python make_splits.py --use_vgg_features 1 --exp_name vgg --model_name vgg --include_rnaseq 0
"""

import argparse
from options import parse_gpuids
import os
import pickle
import numpy as np
import pandas as pd
from PIL import Image

import timm
from huggingface_hub import login, hf_hub_download
from networks import define_net
from options import parse_args
from sklearn import preprocessing
import torch
from torchvision import transforms

import re
import h5py

# Compile regex pattern for repeat search
TCGA_FNAME_PATTERN = re.compile(r'TCGA-[\w\-]+DX[1-9]\.(?:\w{4,8}-){4}\w{12}')

opt = parse_args()
device = torch.device('cuda:{}'.format(opt.gpu_ids[0])) if opt.gpu_ids else torch.device('cpu')

# Load the omics csv file 
# all_dataset = pd.read_csv('data/final_data/merged_data.csv')


all_dataset = pd.read_csv('data/%s/%s_data.csv' % (opt.data_type, opt.data_option))

# if opt.exclude_genomics:
#     all_dataset = pd.read_csv('data/genomics_data/genomics_data_1.csv')

# else:
#     all_dataset = pd.read_csv('data/genomics_data/genomics_data_1_{}.csv'.format(opt.include_rnaseq))

all_dataset.set_index(all_dataset.columns[0], inplace=True)


# Load the clinical data
clinical_df = pd.read_csv('data/clinical_data/clinical.tsv', sep='\t')


# Merge the omics and clinical data
all_dataset['case_submitter_id'] = all_dataset.index
clinical_df = clinical_df.drop_duplicates(subset='case_submitter_id')
all_dataset=all_dataset.merge(clinical_df[['case_submitter_id', 'vital_status', 'days_to_death']], how='inner', on='case_submitter_id')

all_dataset['censored'] = np.where(all_dataset['days_to_death']=='\'--',  6570, all_dataset['days_to_death'])
all_dataset['censored'] = all_dataset['censored'].astype(int)
all_dataset.loc[all_dataset['vital_status'] == 'Dead', 'vital_status'] = 1
all_dataset.loc[all_dataset['vital_status'] == 'Alive', 'vital_status'] = 0
all_dataset.index = all_dataset['case_submitter_id']
all_dataset = all_dataset.drop(columns=['days_to_death', 'case_submitter_id'])


# Dictionary mapping a patient id to the list of patches
img_fnames = os.listdir(os.path.join(opt.dataroot, opt.roi_dir))
pat2img = {}
print(opt.roi_dir)
patients = set()

for pat, img_fname in zip([img_fname[:12] for img_fname in img_fnames], img_fnames):
    patients.add(pat)
    if pat not in pat2img.keys(): pat2img[pat] = []
    pat2img[pat].append(img_fname)


# split information for k-fold cross validation
data_dict = {}
data_dict['data_pd'] = all_dataset
data_dict['pat2img'] = pat2img
data_dict['img_fnames'] = img_fnames
cv_splits = {}


# load the k-fold split information
fold_splits = pd.read_csv('data/%s/kfold_split.csv' % opt.data_type)
# if opt.exclude_genomics:
#     fold_splits = pd.read_csv('data/folds/split_df_{}.csv'.format(opt.exclude_genomics))
# else:
#     fold_splits = pd.read_csv('data/folds/split_df_1_{}.csv'.format(opt.include_rnaseq))

fold_splits.columns = ['TCGA ID']+[str(k) for k in range(1, 6)]
fold_splits.index = fold_splits['TCGA ID']
fold_splits = fold_splits.drop(['TCGA ID'], axis=1)
# print(fold_splits.head())


# function to get the embedding of the image (for multimodal model, after training the pathology model)
def getEmbedding(opt, model, device, img_path):
    
    if model is None:
        if opt.use_wsi_embedding:
    
            # extract original TCGA file path with appropriate pattern, from filenames which may look like this
            # 'TCGA-CQ-A4C9-01Z-00-DX1.68D63EBF-7A3E-452C-9119-A7DC7DC2D57C-32916[17931,256,256].png'
            # where everything from TCGA-... to ...57C is the slide filename.
            match = TCGA_FNAME_PATTERN.search(os.path.basename(img_path))
            wsi_fname = match[0] if match else os.path.basename(img_path)[:60]
    
            embedding_path = os.path.join(opt.dataroot, opt.wsi_embeds_dir, f'{wsi_fname}.h5')
    
            # load embedding from h5 file, convert to numpy
            with h5py.File(embedding_path, 'r') as f:
                features = f['features'][:] # Load features as numpy array
    
            return features
            
        # else... 
        return img_path
    else:
        x_path = Image.open(img_path).convert('RGB')

        # path embedding with the pretrained model
        if opt.use_embedding:
            transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
            x_path = torch.unsqueeze(transform(x_path), dim=0)
            features, output = model(x_path=x_path.to(device))

            return features.cpu().detach().numpy()
        
        if opt.uni_embedding:
            transform = transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

            # with torch.inference_mode():
            #     uni_features = model(x_path.to(device))
            # return uni_features.cpu().detach().numpy()

            x_path = transform(x_path).unsqueeze(0)

            model.eval()
            model.to(device)
            with torch.no_grad():
                features = model(x_path.to(device)).squeeze()
            return features.cpu().detach().numpy()


def AlignMultimodalData(opt, model, device, all_dataset, pat_split):
    x_patname, x_omic, x_path, e, t, y = [], [], [], [], [], []

    if opt.mode == 'omic' or opt.use_wsi_embedding:
        for pat_name in pat_split:
            if pat_name not in all_dataset.index: continue
            x_patname.append(pat_name)
            x_omic.append(np.array(all_dataset[all_dataset.index == pat_name].iloc[:,:-3]))
            e.append(int(all_dataset[all_dataset.index==pat_name]['vital_status']))
            t.append(all_dataset[all_dataset.index==pat_name]['censored'])
            y.append(np.array(all_dataset[all_dataset.index == pat_name]['hpv_label']))
            
            if opt.use_wsi_embedding:
                img_fname = pat2img[pat_name][0]
                x_path.append(getEmbedding(opt, model, device, img_fname)) 
            
        return x_patname, x_omic, x_path, e, t, y
    else:
        for pat_name in pat_split:

            # if pat_name not in all_dataset.index: continue

            for img_fname in pat2img[pat_name]:
            
                assert all_dataset[all_dataset.index == pat_name].shape[0] == 1

                x_patname.append(pat_name)
                x_path.append(getEmbedding(opt, model, device, os.path.join(opt.dataroot, opt.roi_dir, img_fname)))
                
                x_omic.append(np.array(all_dataset[all_dataset.index == pat_name].iloc[:,:-3]))
                e.append(int(all_dataset[all_dataset.index==pat_name]['vital_status']))
                t.append(all_dataset[all_dataset.index==pat_name]['censored'])
                y.append(np.array(all_dataset[all_dataset.index == pat_name]['hpv_label']))

        return x_patname, x_omic, x_path, e, t, y


# picklefile containing the split information
for k in fold_splits.columns:
    print('Creating Split %s' % k)

    pat_train = fold_splits.index[fold_splits[k] == 'Train'] 
    pat_test = fold_splits.index[fold_splits[k] == 'Test']

    # dictionary containing patient id for each fold
    cv_splits[int(k)] = {}

    model = None

    # loading pretrained weights for the vgg model
    if opt.use_embedding and not opt.use_wsi_embedding:
        # load_path = os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name, '%s_%s.pt' % (opt.model_name, k))
        load_path = os.path.join(opt.checkpoints_dir, opt.training_method, opt.task, opt.model_name, '%s_%s.pt' % (opt.model_name, k))
        print(load_path)

        model_ckpt = torch.load(load_path, map_location=device)
        model_state_dict = model_ckpt['model_state_dict']
        if hasattr(model_state_dict, '_metadata'): del model_state_dict._metadata
        model = define_net(opt, None)

        if isinstance(model, torch.nn.DataParallel): model = model.module
        print('Loading the model from %s' % load_path)

        # remove prefix 'module.' from the keys as the saved model is trained using multiple GPUs
        model_state_dict = {k.partition('module.')[2]: v for k, v in model_state_dict.items()}
        model.load_state_dict(model_state_dict)
        model.eval()

    if opt.uni_embedding:
        # patch embedder: prov-gigapath or UNI model
        tile_encoder = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)

        
        model = tile_encoder
        # model = timm.create_model(
        # "vit_large_patch16_224",
        # img_size=224,
        # patch_size=16,
        # init_values=1e-5,
        # num_classes=2,
        # dynamic_img_size=True
        # )

        # model_dir = "./assets/ckpts/vit_large_patch16_224.dinov2.uni_mass100k"
        # print('Loading the model from %s' % model_dir)

        # # state_dict = torch.load(os.path.join(model_dir, "pytorch_model.bin"), map_location="cpu")
        # # print(state_dict.keys())
        # model.load_state_dict(torch.load(os.path.join(model_dir, "pytorch_model.bin")), strict=False)
        # model.to(device)
        # model.eval()

    train_x_patname, train_x_omic, train_x_path, train_e, train_t, train_y = AlignMultimodalData(opt, model, device, all_dataset, pat_train)
    test_x_patname, test_x_omic, test_x_path, test_e, test_t, test_y = AlignMultimodalData(opt, model, device, all_dataset, pat_test)

    train_x_omic, train_y = np.array(train_x_omic).squeeze(axis=1), np.array(train_y, dtype=np.float64) 
    test_x_omic, test_y = np.array(test_x_omic).squeeze(axis=1), np.array(test_y, dtype=np.float64)


    # normalise the data
    scaler = preprocessing.StandardScaler().fit(train_x_omic)
    train_x_omic = scaler.transform(train_x_omic)
    test_x_omic = scaler.transform(test_x_omic)

    # align the data in a dictionary format 
    train_data = {'x_patname': train_x_patname,
                  'x_path':np.array(train_x_path),
                  'x_omic':train_x_omic,
                  'e': np.array(train_e, dtype=np.float64),
                  't': np.array(train_t, dtype=np.float64),
                  'y': np.array(train_y, dtype=np.float64)
                  }

    test_data = {'x_patname': test_x_patname,
                 'x_path':np.array(test_x_path),
                 'x_omic':test_x_omic,
                 'e': np.array(test_e, dtype=np.float64),
                 't': np.array(test_t, dtype=np.float64),
                 'y': np.array(test_y, dtype=np.float64)
                 }

    dataset = {'train':train_data, 'test':test_data}
    cv_splits[int(k)] = dataset


    
data_dict['cv_splits'] = cv_splits

# save the pickle file
directory = '%spicklefiles/' % opt.dataroot
if not os.path.exists(directory):
    os.makedirs(directory)

if opt.exclude_genomics:
	data_option = 'transcriptomic'
else:
	if opt.include_rnaseq:
		data_option = 'omic'
	else:
		data_option = 'genomic'

if opt.use_embedding:
    pickle.dump(data_dict, open('%s/picklefiles/%s/%s/hnsc5cv_%s_%s_%s_%d.pkl' % (opt.dataroot, opt.data_type, opt.mode, opt.exp_name,opt.data_option,opt.roi_dir, opt.use_embedding), 'wb'))
else:
    pickle.dump(data_dict, open('%s/picklefiles/%s/%s/hnsc5cv_%s_%s_%d_%d.pkl' % (opt.dataroot, opt.data_type, opt.mode,opt.data_option,opt.roi_dir, opt.use_embedding, opt.uni_embedding), 'wb'))
