# -*- coding: utf-8 -*-

"""
wsi_simple_classifier.py - A very simplified version for training a linear classifier
on whole slide image (WSI) embeddings with no cross-validation.

Example command:
python wsi_simple_classifier.py --use_wsi_embedding 1 --wsi_embeds_dir trident_processed_1083429/20x_512px_0px_overlap/slide_features_titan --mode path --data_type data_without_methylation --data_option transcriptomic --roi_dir roi --batch_size 16 --niter 20 --niter_decay 10

# With WSI!!!
python train.py --exp_name path_unimodal_titan --mode path --data_type data_without_methylation --model_name titan_classifier --use_embedding 1 --use_wsi_embedding --wsi_embeds_dir trident_processed_1083429/20x_512px_0px_overlap/slide_features_titan --batch_size 32 --lr 0.0005 --reg_type path --weight_decay 6e-4 --act_type none --dropout_rate 0.4 --wandb 1 --path_dim 768
"""

# load libraries
import os
import numpy as np
import random
import pickle
import matplotlib.pyplot as plt
import re
from tqdm import tqdm
import h5py
import pandas as pd
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import WeightedRandomSampler, DataLoader, Dataset

from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix
from sklearn.metrics import precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split

from options import parse_args
from utils import mixed_collate

# Parse arguments
opt = parse_args()
TCGA_FNAME_PATTERN = re.compile(r'TCGA-[\w\-]+DX[1-9]\.(?:\w{4,8}-){4}\w{12}')
DTYPE = np.float32

# Define a simple linear classifier for WSI embeddings
class WSILinearClassifier(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=256, dropout_rate=0.5):
        super(WSILinearClassifier, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x):
        return self.classifier(x)

# Simplified dataset class for WSI embeddings
class WSIEmbeddingDataset(Dataset):
    def __init__(self, wsi_embeddings, labels):
        self.embeddings = wsi_embeddings
        self.labels = labels
        
        # Compute sample weights for handling class imbalance
        self.sample_weights = self.compute_sample_weights()
    
    def __len__(self):
        return len(self.embeddings)
    
    def __getitem__(self, idx):
        embedding = torch.tensor(self.embeddings[idx], dtype=torch.float)
        label = torch.tensor(self.labels[idx], dtype=torch.float).unsqueeze(0)
        return embedding, label
    
    def compute_sample_weights(self):
        labels_np = np.array(self.labels).flatten().astype(int)
        class_counts = np.bincount(labels_np)
        class_weights = 1.0 / class_counts
        weights = [class_weights[int(label)] for label in labels_np]
        return torch.DoubleTensor(weights)
    
    def get_labels(self):
        return np.array(self.labels)

def prepare_data(cv_k=1):
    data_cv_path = '%s/picklefiles/%s/%s/hnsc5cv_%s_%s_%s_%d.pkl' % (opt.dataroot, opt.data_type, opt.mode, opt.exp_name, opt.data_option, opt.roi_dir, opt.use_embedding)
    
    with open(data_cv_path, 'rb') as f:
        data_cv = pickle.load(f)
    data_split = data_cv['cv_splits'][cv_k]
    
    patnames = {
        'train':pd.Series(data_split['train']['x_patname']),
        'test':pd.Series(data_split['test']['x_patname'])
    }
    
    train_y = data_split['train']['y'][~patnames['train'].duplicated()].squeeze().astype(DTYPE)
    test_y  = data_split['test' ]['y'][~patnames['test' ].duplicated()].squeeze().astype(DTYPE)
    X = {'train':[], 'test':[]}
    
    # Load WSI embeddings for training and testing
    for split in ['train', 'test']:
        for pat in patnames[split].drop_duplicates():
            img_path = data_cv['pat2img'][pat][0]
            match = TCGA_FNAME_PATTERN.search(os.path.basename(img_path))
            wsi_fname = match[0] if match else os.path.basename(img_path)[:60]
            embedding_path = os.path.join(opt.dataroot, opt.wsi_embeds_dir, f'{wsi_fname}.h5')
            # load embedding from h5 file
            with h5py.File(embedding_path, 'r') as f:
                X[split].append(f['features'][:])
    
    return np.array(X['train'], dtype=DTYPE), train_y, np.array(X['test'], dtype=DTYPE).squeeze(), test_y


def train(model, train_loader, val_loader, criterion, optimizer, scheduler, device, num_epochs):
    """Train the model"""
    best_f1 = 0.0  # Track best F1 score for model selection
    best_model_state = None
    history = {'train_loss': [], 'train_acc': [], 'train_auc': [], 'train_f1': [],
               'train_precision': [], 'train_recall': [],
               'val_loss': [], 'val_acc': [], 'val_auc': [], 'val_f1': [],
               'val_precision': [], 'val_recall': []}
    
    # Start timing for total training
    total_start_time = time.time()
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        epoch_start_time = time.time()  # Time each epoch
        running_loss = 0.0
        train_labels, train_scores = [], []
        
        for batch_idx, (embeddings, labels) in enumerate(train_loader):
            embeddings = embeddings.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(embeddings)
            loss = criterion(outputs, labels)
            
            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            train_labels.extend(labels.cpu().numpy())
            train_scores.extend(F.sigmoid(outputs).detach().cpu().numpy())
        
        train_loss = running_loss / len(train_loader)
        train_labels = np.array(train_labels).flatten()
        train_scores = np.array(train_scores).flatten()
        train_preds = (train_scores > 0.5).astype(int)
        train_acc = accuracy_score(train_labels, train_preds)
        train_auc = roc_auc_score(train_labels, train_scores)
        train_f1 = f1_score(train_labels, train_preds)
        train_precision = precision_score(train_labels, train_preds, zero_division=0)
        train_recall = recall_score(train_labels, train_preds, zero_division=0)
        
        # Validation
        val_metrics = evaluate(model, val_loader, criterion, device)
        val_loss = val_metrics['loss']
        val_acc = val_metrics['accuracy'] 
        val_auc = val_metrics['auc']
        val_f1 = val_metrics['f1']
        val_precision = val_metrics['precision']
        val_recall = val_metrics['recall']
        
        # Update scheduler
        scheduler.step()
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['train_auc'].append(train_auc)
        history['train_f1'].append(train_f1)
        history['train_precision'].append(train_precision)
        history['train_recall'].append(train_recall)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_auc'].append(val_auc)
        history['val_f1'].append(val_f1)
        history['val_precision'].append(val_precision)
        history['val_recall'].append(val_recall)
        
        # Calculate epoch time
        epoch_time = time.time() - epoch_start_time
        
        # Print statistics
        print(f"Epoch {epoch+1}/{num_epochs} - Time: {epoch_time:.2f}s")
        print(f"Train - Loss: {train_loss:.4f}, F1: {train_f1:.4f}, Prec: {train_precision:.4f}, Rec: {train_recall:.4f}")
        print(f"Val   - Loss: {val_loss:.4f}, F1: {val_f1:.4f}, Prec: {val_precision:.4f}, Rec: {val_recall:.4f}")
        # Save best model based on F1 score (better for imbalanced data)
        if epoch == 0 or val_f1 > best_f1:
            best_f1 = val_f1
            best_model_state = model.state_dict().copy()
            print(f"New best model saved! Val F1: {best_f1:.4f}")
        
        print("-" * 60)
    
    # Load best model
    model.load_state_dict(best_model_state)
    
    # Calculate total training time
    total_time = time.time() - total_start_time
    print(f"\nTotal training time: {total_time:.2f}s ({total_time/60:.2f}m)")
    
    return model, history

def evaluate(model, data_loader, criterion, device):
    """Evaluate the model using metrics better suited for imbalanced datasets"""
    model.eval()
    running_loss = 0.0
    all_labels, all_scores = [], []
    
    with torch.no_grad():
        for embeddings, labels in data_loader:
            embeddings = embeddings.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(embeddings)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item()
            all_labels.extend(labels.cpu().numpy())
            all_scores.extend(F.sigmoid(outputs).cpu().numpy())
    
    # Calculate metrics
    loss = running_loss / len(data_loader)
    all_labels = np.array(all_labels).flatten()
    all_scores = np.array(all_scores).flatten()
    all_preds = (all_scores > 0.5).astype(int)
    
    # Create metrics dictionary with emphasis on imbalanced dataset metrics
    metrics = {
        'loss': loss,
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds, zero_division=0),
        'recall': recall_score(all_labels, all_preds, zero_division=0),
        'f1': f1_score(all_labels, all_preds),
    }
    
    # Handle case where all samples are from the same class
    try:
        metrics['auc'] = roc_auc_score(all_labels, all_scores)
    except:
        metrics['auc'] = 0.5  # Default value when ROC AUC is undefined
    
    return metrics

def test_and_plot(model, test_loader, device, save_dir=None):
    """Test the model and generate plots"""
    model.eval()
    all_labels, all_scores, all_preds = [], [], []
    
    with torch.no_grad():
        for embeddings, labels in test_loader:
            embeddings = embeddings.to(device)
            outputs = model(embeddings)
            scores = F.sigmoid(outputs)
            preds = (scores > 0.5).float()
            
            all_labels.extend(labels.cpu().numpy())
            all_scores.extend(scores.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
    
    all_labels = np.array(all_labels).flatten()
    all_scores = np.array(all_scores).flatten()
    all_preds = np.array(all_preds).flatten()
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    
    try:
        auc_score = roc_auc_score(all_labels, all_scores)
        ap_score = average_precision_score(all_labels, all_scores)
        
        # ROC curve
        fpr, tpr, _ = roc_curve(all_labels, all_scores)
        
        # PR curve
        precision, recall, _ = precision_recall_curve(all_labels, all_scores)
    except:
        auc_score = 0.5
        ap_score = sum(all_labels) / len(all_labels)  # Baseline AP
        fpr, tpr = [0, 1], [0, 1]
        precision, recall = [0, 1], [0, 1]

    # Print results
    print("\nTest Results:")
    print(f"F1 Score: {f1:.4f}")  # Primary metric for imbalanced data
    print(f"Precision: {precision_score(all_labels, all_preds, zero_division=0):.4f}")
    print(f"Recall: {recall_score(all_labels, all_preds, zero_division=0):.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"AUC: {auc_score:.4f}")  # Kept for reference
    print(f"AP: {ap_score:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Plot ROC curve
    if save_dir:
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_dir, 'roc_curve.png'))
        plt.close()
    
        # Plot PR curve
        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, color='green', lw=2, label=f'PR curve (AP = {ap_score:.3f})')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_dir, 'pr_curve.png'))
        plt.close()
    
        return {
            'accuracy': accuracy,
            'f1': f1,
            'auc': auc_score,
            'ap': ap_score,
            'confusion_matrix': cm,
            'roc': (fpr, tpr),
            'pr': (precision, recall)
        }

def main():
    """Main function to train and evaluate the WSI classifier"""
    # Set random seeds
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device('cuda' if torch.cuda.is_available() 
        else 'mps' if torch.backends.mps.is_available()
        else 'cpu'
    )
    print(f"Using device: {device}")

    # Create directories
    save_dir = os.path.join(opt.checkpoints_dir, 'wsi_simple')
    os.makedirs(save_dir, exist_ok=True)

    # Prepare data
    print("Preparing data...")
    train_X, train_y, test_X, test_y = prepare_data(cv_k=2)

    # Create datasets and dataloaders
    train_dataset = WSIEmbeddingDataset(train_X, train_y)
    test_dataset = WSIEmbeddingDataset(test_X, test_y)

    # Use weighted sampler for training
    weighted_sampler = WeightedRandomSampler(
        weights=train_dataset.sample_weights,
        num_samples=len(train_dataset),
        replacement=True
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=opt.batch_size,
        sampler=weighted_sampler,
        num_workers=4,
        pin_memory=True
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=opt.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # Determine input dimension from data
    input_dim = train_X.shape[1]
    print(f"WSI embedding dimension: {input_dim}")

    # Create model

    model = WSILinearClassifier(input_dim=input_dim, hidden_dim=256, dropout_rate=opt.dropout_rate)
    model = model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    # Define loss function with class weighting
    print(torch.tensor(len(train_y) / max(1, sum(train_y))).dtype)
    print(type(train_y), train_y.dtype)
    pos_weight = torch.tensor(len(train_y) / max(1, sum(train_y))).to(device=device, dtype=torch.float)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Define optimizer and scheduler
    optimizer = optim.Adam(model.parameters(), lr=opt.lr, weight_decay=opt.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # Train model
    print("\nTraining model...")
    # if os.path.exists(os.path.join(save_dir, 'wsi_model.pt')):
        # model.load_state_dict(torch.load(os.path.join(save_dir, 'wsi_model.pt'))['model_state_dict'], strict=False)
    model, history = train(model, train_loader, test_loader, criterion, optimizer, scheduler, 
                           device, opt.niter + opt.niter_decay)

    # Test and plot final results
    print("\nEvaluating model...")
    results = test_and_plot(model, test_loader, device, save_dir)

    # Save model and results
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'history': history,
        'results': results
    }, os.path.join(save_dir, 'wsi_model.pt'))

    print(f"Model saved to {os.path.join(save_dir, 'wsi_model.pt')}")

    # Plot training history
    plt.figure(figsize=(15, 10))
    plt.subplot(2, 2, 1)
    plt.plot(history['train_loss'], label='Train')
    plt.plot(history['val_loss'], label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Loss')
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 2, 2)
    plt.plot(history['train_f1'], label='Train')
    plt.plot(history['val_f1'], label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.title('F1 Score (better for imbalanced data)')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 3)
    plt.plot(history['train_precision'], label='Train')
    plt.plot(history['val_precision'], label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('Precision')
    plt.legend()
    plt.title('Precision')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 4)
    plt.plot(history['train_recall'], label='Train')
    plt.plot(history['val_recall'], label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('Recall')
    plt.legend()
    plt.title('Recall')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_history.png'))
    plt.close()

if __name__ == '__main__':
    main()