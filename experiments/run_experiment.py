# experiments/run_experiment.py

import torch
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.digcn import DiGCNClassifier
from utils.config import get_config
from utils.dataset import EEGGraphDataset
from utils.logger import Logger
from utils.metrics import compute_metrics
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import numpy as np


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for adj, feat, labels in dataloader:
        adj    = adj.to(device)
        feat   = feat.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        batch_size    = adj.size(0)
        batch_loss    = torch.tensor(0.0, device=device)
        batch_correct = 0

        for i in range(batch_size):
            output = model(feat[i], adj[i])
            loss   = criterion(output.unsqueeze(0), labels[i].unsqueeze(0))
            batch_loss    += loss
            batch_correct += (output.argmax(dim=0) == labels[i]).item()

        batch_loss = batch_loss / batch_size
        batch_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += batch_loss.item() * batch_size
        correct    += batch_correct
        total      += batch_size

    return total_loss / total, correct / total


def evaluate_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for adj, feat, labels in dataloader:
            adj    = adj.to(device)
            feat   = feat.to(device)
            labels = labels.to(device)

            batch_size    = adj.size(0)
            batch_loss    = 0.0
            batch_correct = 0

            for i in range(batch_size):
                output = model(feat[i], adj[i])
                loss   = criterion(output.unsqueeze(0), labels[i].unsqueeze(0))
                batch_loss    += loss.item()
                batch_correct += (output.argmax(dim=0) == labels[i]).item()

            total_loss += batch_loss
            correct    += batch_correct
            total      += batch_size

    return total_loss / total, correct / total


def evaluate_full(model, dataloader, device):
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

    accuracy, precision, recall, f1, auc, cm = compute_metrics(all_labels, all_preds, all_probs)

    return accuracy, precision, recall, f1, auc, cm


def run_experiment():
    config = get_config()

    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')

    os.makedirs(config.save_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)

    logger = Logger(config.log_dir)

    logger.log('=' * 80)
    logger.log('DiGCN Experiment Configuration')
    logger.log('=' * 80)
    logger.log(f'Data path: {config.data_path}')
    logger.log(f'Device: {device}')
    logger.log(f'Model: DiGCN')
    logger.log(f'Hidden dimensions: {config.n_hid}')
    logger.log(f'Number of layers: {config.n_layers}')
    logger.log(f'k_max: {config.k_max}')
    logger.log(f'Alpha: {config.alpha}')
    logger.log(f'Dropout: {config.dropout}')
    logger.log(f'Learning rate: {config.lr}')
    logger.log(f'Weight decay: {config.weight_decay}')
    logger.log(f'Max epochs: {config.max_epochs}')
    logger.log(f'Patience: {config.patience}')
    logger.log(f'Batch size: {config.batch_size}')
    logger.log('=' * 80 + '\n')

    # fit scaler on train split and pass it to val/test to ensure consistent
    # feature normalisation across all splits
    train_dataset = EEGGraphDataset(config.data_path, split='train',
                                    train_ratio=config.train_ratio,
                                    val_ratio=config.val_ratio,
                                    seed=config.seed)
    scaler = train_dataset.get_scaler()

    val_dataset  = EEGGraphDataset(config.data_path, split='val',
                                   train_ratio=config.train_ratio,
                                   val_ratio=config.val_ratio,
                                   seed=config.seed,
                                   scaler=scaler)
    test_dataset = EEGGraphDataset(config.data_path, split='test',
                                   train_ratio=config.train_ratio,
                                   val_ratio=config.val_ratio,
                                   seed=config.seed,
                                   scaler=scaler)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=config.batch_size, shuffle=False)
    test_loader  = DataLoader(test_dataset,  batch_size=config.batch_size, shuffle=False)

    model = DiGCNClassifier(config.n_feat, config.n_hid, config.n_class,
                            config.n_layers, config.k_max, config.alpha, config.dropout)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    best_val_acc     = 0.0
    best_epoch       = 0
    patience_counter = 0

    logger.log('Starting training...\n')

    for epoch in range(config.max_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_acc   = evaluate_epoch(model, val_loader, criterion, device)

        logger.log_epoch(epoch, config.max_epochs, train_loss, train_acc, val_loss, val_acc)

        if val_acc > best_val_acc:
            best_val_acc     = val_acc
            best_epoch       = epoch
            patience_counter = 0

            torch.save({
                'epoch':                epoch,
                'model_state_dict':     model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc':              val_acc,
                'config':               config,
                'scaler':               scaler,   # save scaler for consistent inference
            }, os.path.join(config.save_dir, 'best_model.pth'))

            logger.log_best(epoch, val_acc)
        else:
            patience_counter += 1

        if patience_counter >= config.patience:
            logger.log_early_stop(epoch)
            break

    checkpoint = torch.load(os.path.join(config.save_dir, 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])

    accuracy, precision, recall, f1, auc, cm = evaluate_full(model, test_loader, device)

    logger.log_final_results(best_epoch, best_val_acc, accuracy)
    logger.log_evaluation(accuracy, precision, recall, f1, auc, cm)

    train_dataset.close()
    val_dataset.close()
    test_dataset.close()

    return model, accuracy, precision, recall, f1, auc


if __name__ == '__main__':
    run_experiment()