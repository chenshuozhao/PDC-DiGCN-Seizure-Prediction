# training/evaluate.py

import torch
import torch.nn as nn
import h5py
import sys
import numpy as np
import os
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.digcn import DiGCNClassifier
from utils.dataset import EEGGraphDataset


def evaluate_model(model, dataloader, device):
    model.eval()

    all_preds  = []
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for adj, feat, labels in dataloader:
            adj    = adj.to(device)
            feat   = feat.to(device)
            labels = labels.to(device)

            batch_size = adj.size(0)

            for i in range(batch_size):
                output = model(feat[i], adj[i])
                prob   = torch.softmax(output, dim=0)
                pred   = output.argmax(dim=0)

                all_preds.append(pred.cpu().numpy())
                all_labels.append(labels[i].cpu().numpy())
                all_probs.append(prob[1].cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    accuracy  = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall    = recall_score(all_labels, all_preds, zero_division=0)
    f1        = f1_score(all_labels, all_preds, zero_division=0)

    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = 0.0

    cm = confusion_matrix(all_labels, all_preds)

    return accuracy, precision, recall, f1, auc, cm


def load_and_evaluate(model_path, data_path, n_feat=10, n_hid=64, n_class=2,
                      n_layers=3, k_max=2, alpha=0.15, dropout=0.5,
                      batch_size=32, device='cuda'):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    model = DiGCNClassifier(n_feat, n_hid, n_class, n_layers, k_max, alpha, dropout)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    # reuse the scaler saved in the checkpoint to match training-time normalisation
    scaler = checkpoint.get('scaler', None)

    # build a train-split dataset only to obtain the fitted scaler when the
    # checkpoint does not carry one (e.g. older checkpoints)
    if scaler is None:
        train_dataset = EEGGraphDataset(data_path, split='train')
        scaler = train_dataset.get_scaler()
        train_dataset.close()

    test_dataset = EEGGraphDataset(data_path, split='test', scaler=scaler)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    accuracy, precision, recall, f1, auc, cm = evaluate_model(model, test_loader, device)

    print('=' * 80)
    print('Test Results')
    print('=' * 80)
    print(f'Accuracy:  {accuracy:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall:    {recall:.4f}')
    print(f'F1-Score:  {f1:.4f}')
    print(f'AUC:       {auc:.4f}')
    print('=' * 80)
    print('Confusion Matrix:')
    print(cm)
    print('=' * 80)

    test_dataset.close()

    return accuracy, precision, recall, f1, auc, cm


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    load_and_evaluate(
        model_path='../results/models/best_model.pth',
        data_path='../data/Patient_data.h5',
        n_feat=10,
        n_hid=64,
        n_class=2,
        n_layers=3,
        k_max=2,
        alpha=0.15,
        dropout=0.5,
        batch_size=32,
        device=str(device),
    )