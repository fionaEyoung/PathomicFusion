# -*- coding: utf-8 -*-

"""
The train.py contains train and test functions and k-fold cross validation loop.

Example command:

python train.py --exp_name vgg --mode path --model_name vgg --batch_size 32 --lr 0.0005 --reg_type path --weight_decay 6e-4 --act_type none --dropout_rate 0.4 --wandb 1 
"""

# load libraries
import os
import logging
import pandas as pd
import pdb
import numpy as np
import random
from tqdm import tqdm
import pickle
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties
import seaborn as sns
import wandb
import itertools
import statistics

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torchvision
import torchvision.transforms as transforms


from torchsummary import summary
from torch.utils.data import WeightedRandomSampler, Dataset, DataLoader, random_split, SubsetRandomSampler
from torchmetrics.classification import BinaryF1Score
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, accuracy_score, roc_auc_score, f1_score, confusion_matrix, roc_curve, auc, average_precision_score
from sklearn.utils.class_weight import compute_class_weight


from data_loaders import *
from options import parse_args
from networks import define_net, define_reg, define_optimiser, define_scheduler
from utils import unfreeze_unimodal, CoxLoss, CIndex_lifeline, cox_log_rank, accuracy_cox, mixed_collate, count_parameters


torch.cuda.empty_cache()
# torch.cuda.memory_summary(device='cuda')
# font setting for figures
# path = "../Arial.ttf"
# fontManager.addfont(path)
# prop = FontProperties(fname=path)
# sns.set(font=prop.get_name())
sns.despine()
sns.set_style('white')
sns.color_palette('dark')

opt = parse_args()
gpu_ids = opt.gpu_ids
if torch.cuda.device_count() > 1:
  print("Let's use", torch.cuda.device_count(), "GPUs!")

if not os.path.exists(opt.checkpoints_dir): os.makedirs(opt.checkpoints_dir)
if not os.path.exists(os.path.join(opt.checkpoints_dir, opt.exp_name)): os.makedirs(os.path.join(opt.checkpoints_dir, opt.exp_name))
if not os.path.exists(os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name)): os.makedirs(os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name))


def main():
        ## 1. Loading the picklefile
    if opt.exclude_genomics:
        data_option = 'transcriptomic'
    else:
        if opt.include_rnaseq:
            data_option = 'omic'
        else:
            data_option = 'genomic'

    if opt.use_embedding:
        exp_name = '_'.join(opt.exp_name.split('_')[:-1])
        mode = "path"
        data_cv_path = '%s/picklefiles/%s/%s/hnsc5cv_%s_%s_%s_%d.pkl' % (opt.dataroot, opt.data_type, mode, exp_name, opt.data_option, opt.roi_dir, opt.use_embedding)
    else:
        data_cv_path = '%s/picklefiles/%s/%s/hnsc5cv_%s_%s_%d_%d.pkl' % (opt.dataroot, opt.data_type, opt.mode,  opt.data_option, opt.roi_dir, opt.use_embedding, opt.uni_embedding)

    print("Loading %s" % data_cv_path)
    data_cv = pickle.load(open(data_cv_path, 'rb'))
    data_cv_splits = data_cv['cv_splits']


    acc_results, f1_results, auc_results, ap_results, results = [], [], [], [], []
    all_labels = []
    all_preds = []

    # for plotting roc and pr curves
    fprs, tprs, rocs = [], [], []
    precisions, recalls, aps = [], [], []

    # Directory to store metrics
    metrics_dir = './metrics/'
    # os.makedirs(metrics_dir, exist_ok=True)

    plot_metrics = {
            'fpr': [],
            'tpr': [],
            'roc_auc': [],
            'precision': [],
            'recall': [],
            'ap': []
        }

    # k-fold cross validation loop
    for k, data in data_cv_splits.items():
        
        if opt.wandb:
            wandb.init(
            project="HPV",
            name = "{}-{}-{}".format(opt.mode, opt.exp_name, k),
            config={
            "learning_rate": opt.lr,
            "batch_size": opt.batch_size,
            "act_type": opt.act_type,
            "optimiser": opt.optimiser_type,
            "dropout_rate": opt.dropout_rate,
            "weight_decay": opt.weight_decay,
            "lambda_reg": opt.lambda_reg
            }
        )
        best_acc = 0

        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        print('################# Preparing data #################')
        
        # dataloader
        if opt.use_embedding or opt.uni_embedding or opt.use_wsi_embedding:
            custom_data_loader = MultimodalFastDataLoader(opt, data, split='train', mode=opt.mode)
        else:
            custom_data_loader = MultimodalDataLoader(opt, data, split='train', mode=opt.mode)

        # define the training method: weighted random sampler, weighted cost function (both implemented to compare the performance)
        if opt.training_method == 'weighted_random_sampler':
            weighted_sampler = WeightedRandomSampler(weights=custom_data_loader.sample_weights,
                                                num_samples = len(custom_data_loader),
                                                replacement=True)
            train_loader = torch.utils.data.DataLoader(dataset=custom_data_loader, batch_size=opt.batch_size, collate_fn=mixed_collate, sampler = weighted_sampler,  num_workers=4, pin_memory=True)
            criterion = nn.BCEWithLogitsLoss()

        else:
            train_loader = torch.utils.data.DataLoader(dataset=custom_data_loader, batch_size=opt.batch_size, shuffle=True, collate_fn=mixed_collate)
            train_labels = custom_data_loader.get_labels().flatten() 
            class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(train_labels), y=train_labels)
            class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights_tensor[1]) 

        print('################# Model #################')

        model = define_net(opt, k)
        model = nn.DataParallel(model)
        model = model.to(device)
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print('The number of parameters of model is', num_params)

        optimiser = define_optimiser(opt, model)
        scheduler = define_scheduler(opt, optimiser)

        # training loop
        model, optimiser, metric_logger = train(k, model, data, criterion, optimiser, scheduler, train_loader, device)

        # 2.2 Evalutes Model with training and test datasets
        loss_train, acc_train, pred_train, f1_train, ap_train, auc_train, labels, preds, fpr, tpr, roc_auc_train, precision_train, recall_train, ap_train, results_train = test(opt, model, data, 'train', device)
        loss_test, acc_test, pred_test, f1_test, ap_test, auc_test, labels, preds, fpr, tpr, roc_auc, precision, recall, ap, results = test(opt, model, data, 'test', device)

        # 2.3 Saves patch-level predictions
        with open('results/patch_preds/%s/patch_predictions_%d.pkl' % (opt.exp_name, k), 'wb') as f:
            pickle.dump(results, f)
    
        # 2.4 Saves Metrics
        fprs.append(fpr)
        tprs.append(tpr)
        rocs.append(roc_auc)
        precisions.append(precision)
        recalls.append(recall)
        aps.append(ap)
        all_labels.extend(labels)
        all_preds.extend(preds)

        plot_metrics['fpr'].append(fpr.tolist())
        plot_metrics['tpr'].append(tpr.tolist())
        plot_metrics['precision'].append(precision.tolist())
        plot_metrics['recall'].append(recall.tolist())
        plot_metrics['roc_auc'].append(roc_auc)
        plot_metrics['ap'].append(ap)


        print("[Final] Apply model to training set: Loss: %.10f, Acc: %.4f, AP: %.4f, F1: %.4f, AUC: %.4f" % (loss_train, acc_train, ap_train, f1_train, auc_train))
        logging.info("[Final] Apply model to training set: Loss: %.10f, Acc: %.4f, AP: %.4f, F1: %.4f, AUC: %.4f" % (loss_train, acc_train, ap_train, f1_train, auc_train))
        print("[Final] Apply model to testing set: Loss: %.10f, Acc: %.4f, AP: %.4f, F1: %.4f, AUC: %.4f" % (loss_test, acc_test, ap_test, f1_test, auc_test))
        logging.info("[Final] Apply model to testing set: Loss: %.10f, Acc: %.4f, AP: %.4f, F1: %.4f, AUC: %.4f" % (loss_test, acc_test, ap_test, f1_test, auc_test))
        
        acc_results.append(acc_test)
        f1_results.append(f1_test)
        auc_results.append(auc_test)
        ap_results.append(ap_test)

        # 2.5 Saves Model 
        model_state_dict = model.module.state_dict() if len(gpu_ids) > 1 else model.state_dict()
        #model_state_dict = model.cpu().state_dict()

        torch.save({
            'split':k,
            'opt': opt,
            'epoch': opt.niter+opt.niter_decay,
            'data': data,
            'model_state_dict': model_state_dict,
            'optimiser_state_dict': optimiser.state_dict(),
            'metrics': metric_logger}, 
            os.path.join(opt.checkpoints_dir, opt.training_method, opt.task, opt.model_name, '%s_%d.pt' % (opt.model_name, k)))

        print()
        wandb.finish() if opt.wandb else None
        pickle.dump(pred_train, open(os.path.join(opt.checkpoints_dir, opt.training_method, opt.task, opt.model_name, '%s_%dpred_train.pkl' % (opt.model_name, k)), 'wb'))
        pickle.dump(pred_test, open(os.path.join(opt.checkpoints_dir, opt.training_method, opt.task, opt.model_name, '%s_%dpred_test.pkl' % (opt.model_name, k)), 'wb'))

        with open(os.path.join(metrics_dir, '%s_auc_ap.pkl'%opt.exp_name), 'wb') as f:
            pickle.dump(plot_metrics, f)
        plt.figure()

        """
        # plotting roc and pr curves
        for fold in range(len(fprs)):
            plt.plot(fprs[fold], tprs[fold], lw=2, label='Fold %d (AUC = %0.2f)' % (fold, rocs[fold]))
            # sns.lineplot(x=fprs[fold], y=tprs[fold], lw=2, label='Fold %d (AUC = %0.2f)' % (fold, rocs[fold]), ci=None)

        plt.plot([0,1],[0,1],linestyle = '--',lw = 2,color = 'black')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC')
        plt.legend(loc="lower right")
        plt.savefig('results/roc/{}.png'.format(opt.exp_name))
        plt.figure()

        for fold in range(len(precisions)):
            # sns.lineplot(x=recalls[fold], y=precisions[fold], lw=2, label='Fold %d (AP = %0.2f)' % (fold, aps[fold]), ci=None)
            plt.plot(recalls[fold], precisions[fold], lw=2, label='Fold %d (AP = %0.2f)' % (fold, aps[fold]))

        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall curve')
        plt.legend(loc="lower right")
        plt.savefig('results/pr/{}.png'.format(opt.exp_name))
        """

    # 3. Print the results

    print('Split Results (ACC):', acc_results)
    print("Average (ACC):", np.array(acc_results).mean())

    print("Split Results (AP): ", ap_results)
    print("Average (AP):", np.array(ap_results).mean())

    print("Split Results (F1):", f1_results)
    print("Average (F1):", np.array(f1_results).mean())

    print('Split Results (AUC):', auc_results)
    print("Average (AUC):", np.array(auc_results).mean())

    for val, name in zip([acc_results, f1_results, auc_results, ap_results], ["ACC", "F1", "AUC", "AP"]):
        print(name, round(statistics.mean(val), 3), '±', round(statistics.stdev(val), 3))


    pickle.dump(acc_results, open(os.path.join(opt.checkpoints_dir, opt.training_method, opt.task, opt.model_name, '%s_results.pkl' % opt.model_name), 'wb'))
            
# train function
def train(k, model, data, criterion, optimiser, scheduler, train_loader, device):
    cudnn.deterministic = True
    torch.backends.cudnn.deterministic=True 
    torch.cuda.manual_seed_all(2024)
    torch.cuda.manual_seed(2024)
    torch.manual_seed(2024)
    np.random.seed(2024)
    random.seed(2024)

    metric_logger = {'train':{'loss':[], 'acc':[], 'f1': [], 'ap':[], 'auc': []},
                      'test':{'loss':[], 'acc':[], 'f1':[], 'ap': [], 'auc': []}}

    for epoch in tqdm(range(opt.epoch_count, opt.niter + opt.niter_decay + 1)):

        model.train()
        loss_epoch, acc_epoch, f1_epoch, epoch_acc = 0, 0, 0, 0
        labels, scores, preds = [],[], []

        for batch_idx, (x_path, x_omic, y, pat_name) in enumerate(train_loader):
    
            
            x_path = x_path.to(device)
            x_omic = x_omic.to(device)
            y = y.to(device)
            _, pred = model(x_path = x_path, x_omic=x_omic)
            x_path, x_omic = x_path.to('cpu'), x_omic.to('cpu')
            loss_reg = define_reg(opt, model) # regularisation
            loss_bce = criterion(pred, y)

            loss = opt.lambda_bce * loss_bce + opt.lambda_reg * loss_reg
            loss_epoch += loss.item()

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

            score = F.sigmoid(pred)
            pred_label = (score>0.5).to(torch.float32)

            labels.extend(y.cpu().numpy().reshape(-1))
            scores.extend(score.detach().cpu().numpy().reshape(-1))
            preds.extend(pred_label.cpu().numpy().reshape(-1))
        
        scheduler.step()

        loss_epoch /= len(train_loader)
        acc_epoch = accuracy_score(labels, preds)
        f1_epoch = f1_score(labels, preds)
        ap_epoch = average_precision_score(labels, scores)
        auc_epoch = round(roc_auc_score(labels, scores), 4)
    
        cm_epoch = confusion_matrix(labels, preds)

        loss_test, acc_test, pred_test, f1_test, ap_test, auc_test, labels, preds, fpr, tpr, auc_roc_test, precision, recall, ap, results  = test(opt, model, data, 'test', device)

        metric_logger['train']['loss'].append(loss_epoch)
        metric_logger['train']['acc'].append(acc_epoch)
        metric_logger['train']['f1'].append(f1_epoch)
        metric_logger['train']['ap'].append(ap_epoch)
        metric_logger['train']['auc'].append(auc_epoch)

        metric_logger['test']['loss'].append(loss_test)
        metric_logger['test']['acc'].append(acc_test)
        metric_logger['test']['f1'].append(f1_test)
        metric_logger['test']['ap'].append(ap_test)
        metric_logger['test']['auc'].append(auc_test)

        if opt.wandb:
                wandb.log({
                    "train_loss": loss_epoch,
                    "train_acc": acc_epoch,
                    "train_f1": f1_epoch,   
                    "train_ap": ap_epoch,
                    "train_auc": auc_epoch,
                    "val_loss": loss_test,
                    "val_acc": acc_test,
                    "val_f1": f1_test,
                    "val_ap": ap_test,
                    "val_auc": auc_test
                })

        directory = os.path.join(opt.checkpoints_dir, opt.training_method, opt.task, opt.model_name)
        if not os.path.exists(directory): os.makedirs(directory)
        pickle.dump(pred_test, open(os.path.join(opt.checkpoints_dir, opt.training_method, opt.task, opt.model_name, '%s_%d_%d_pred_test.pkl' % (opt.model_name, k, epoch)), 'wb'))


        print('[{:s}]\t\tLoss: {:.4f}, {:s}: {:.4f}, {:s}: {:.4f},  {:s}: {:.4f}'.format('Train', loss_epoch, 'AP', ap_epoch,'f1', f1_epoch, 'AUC', auc_epoch))
        print('[{:s}]\t\tLoss: {:.4f}, {:s}: {:.4f}, {:s}: {:.4f}.  {:s}: {:.4f}\n'.format('Test', loss_test, 'AP', ap_test, 'f1', f1_test,'AUC', auc_test))


    return model, optimiser, metric_logger

# test function
def test(opt, model, data, split, device):
    model.eval()
   
    if opt.use_embedding or opt.uni_embedding or opt.use_wsi_embedding:
        custom_data_loader = MultimodalFastDataLoader(opt, data, split, mode=opt.mode)
    else:
        custom_data_loader = MultimodalDataLoader(opt, data, split, mode=opt.mode)
    
    test_loader = torch.utils.data.DataLoader(dataset=custom_data_loader, batch_size=opt.batch_size, shuffle=False, collate_fn=mixed_collate, num_workers=4, pin_memory=True)
    
    results = {}
    loss_test, acc_test, f1_test = 0, 0, 0
    labels, scores, preds, aucs = [],[], [], []

    if opt.training_method == 'weighted_random_sampler':
        criterion = nn.BCEWithLogitsLoss()
    else: 
        train_labels = custom_data_loader.get_labels().flatten()
        class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(train_labels), y=train_labels)
        class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights_tensor[1])  
    with torch.no_grad():

        for batch_idx, (x_path, x_omic, y, pat_name) in enumerate(test_loader):

            
            _, pred = model(x_path=x_path.to(device), x_omic=x_omic.to(device))
            y = y.to(device)

            loss_reg = define_reg(opt, model)
            loss_bce = criterion(pred, y)
            
            loss = opt.lambda_bce*loss_bce + opt.lambda_reg*loss_reg
            loss_test += loss.data.item()

            score = F.sigmoid(pred)
            pred_label = (score > 0.5).to(torch.float32)

            # saves the patch-level predictions for test set
            if split == "test":
                for i, id in enumerate(pat_name):
                    if id not in results:
                        results[id] = {
                            'patch': [1, 2, 3],
                            'patch_predictions': [],
                            'label': y[i].detach().cpu().item()  
                        }
                    results[id]['patch_predictions'].append(score[i].detach().cpu().item())

            labels.extend(y.detach().cpu().numpy().reshape(-1))
            scores.extend(score.detach().cpu().numpy().reshape(-1))
            preds.extend(pred_label.cpu().numpy().reshape(-1))
    
            pred = pred.argmax(dim=1, keepdim=True)
            probs_np = pred.detach().cpu().numpy()
            probs_all = None
            probs_all = probs_np if probs_all is None else np.concatenate((probs_all, probs_np), axis=0)   # Logging Information

    
    loss_test /= len(test_loader)
    acc_test = accuracy_score(labels, preds)
    f1_test = f1_score(labels, preds)
    auc_test = round(roc_auc_score(labels, scores), 4)
    ap_test = average_precision_score(labels, scores)
    cm_test = confusion_matrix(labels, preds)
    pred_test = [probs_all]
    
    fpr, tpr, thresholds = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)
    aucs.append(roc_auc)
    precision, recall, _ = precision_recall_curve(labels, scores)
    ap = average_precision_score(labels, scores)

    return loss_test, acc_test, pred_test, f1_test, ap_test, auc_test, labels, preds, fpr, tpr, roc_auc, precision , recall, ap, results

if __name__=='__main__':
    main()