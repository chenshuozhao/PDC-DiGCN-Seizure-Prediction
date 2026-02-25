import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import h5py
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.digcn import DiGCNClassifier


class EEGGraphDataset(Dataset):
    """
    Dataset that loads raw weighted PDC adjacency matrices and node features
    from an h5 file. No thresholding or binarization is applied to the
    adjacency matrix so that the model trains on original PDC edge weights.
    """

    def __init__(self, h5_file_path, split='train', train_ratio=0.6,
                 val_ratio=0.2, seed=42, scaler=None):
        self.h5_file = h5py.File(h5_file_path, 'r')
        self.adjacency = self.h5_file['adjacency']
        self.features   = self.h5_file['features']
        self.labels     = self.h5_file['labels']

        n_samples = len(self.labels)
        np.random.seed(seed)
        indices = np.random.permutation(n_samples)

        train_end = int(train_ratio * n_samples)
        val_end   = train_end + int(val_ratio * n_samples)

        if split == 'train':
            self.indices = indices[:train_end]
        elif split == 'val':
            self.indices = indices[train_end:val_end]
        elif split == 'test':
            self.indices = indices[val_end:]
        else:
            self.indices = indices

        # fit scaler on a subsample of training features
        if split == 'train' and scaler is None:
            sample_size = min(1000, len(self.indices))
            sample_idx  = np.random.choice(self.indices, sample_size, replace=False)
            sample_feat = np.array([self.features[i] for i in sample_idx])
            self.scaler = StandardScaler()
            self.scaler.fit(sample_feat.reshape(-1, sample_feat.shape[-1]))
        else:
            self.scaler = scaler

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]

        # load raw PDC weights — no threshold, no binarization
        adj  = self.adjacency[real_idx].astype(np.float32)
        feat = self.features[real_idx].astype(np.float32)
        label = self.labels[real_idx]

        if self.scaler is not None:
            feat = self.scaler.transform(feat).astype(np.float32)

        return (
            torch.FloatTensor(adj),
            torch.FloatTensor(feat),
            torch.LongTensor([label])[0],
        )

    def get_scaler(self):
        return self.scaler

    def close(self):
        self.h5_file.close()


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

        batch_size = adj.size(0)
        batch_loss = torch.tensor(0.0, device=device)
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


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for adj, feat, labels in dataloader:
            adj    = adj.to(device)
            feat   = feat.to(device)
            labels = labels.to(device)

            batch_size = adj.size(0)
            batch_loss = 0.0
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


def train_model(data_path, save_dir,
                n_feat=10, n_hid=64, n_class=2, n_layers=3,
                k_max=2, alpha=0.15, dropout=0.5,
                lr=0.001, weight_decay=5e-4,
                max_epochs=100, patience=20, batch_size=32,
                device='cuda'):
    """
    Train DiGCNClassifier on raw weighted PDC matrices.

    Args:
        data_path: path to h5 file with 'adjacency', 'features', 'labels'
        save_dir:  directory to save best_model.pth
        remaining: model and training hyperparameters
    """
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # datasets — no adj_threshold passed anywhere
    train_dataset = EEGGraphDataset(data_path, split='train')
    scaler = train_dataset.get_scaler()
    val_dataset  = EEGGraphDataset(data_path, split='val',  scaler=scaler)
    test_dataset = EEGGraphDataset(data_path, split='test', scaler=scaler)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)

    model = DiGCNClassifier(n_feat, n_hid, n_class, n_layers, k_max, alpha, dropout)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=30, verbose=True
    )

    best_val_acc   = 0.0
    best_epoch     = 0
    patience_counter = 0

    for epoch in range(max_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, device)

        scheduler.step(val_acc)

        print(f"Epoch {epoch+1:4d}/{max_epochs} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}   | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch   = epoch
            patience_counter = 0
            torch.save({
                'epoch':               epoch,
                'model_state_dict':    model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc':             val_acc,
                'scaler':              scaler,
            }, os.path.join(save_dir, 'best_model.pth'))
            print(f"  -> Best model saved (val_acc={val_acc:.4f})")
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    # load best and evaluate on test set
    checkpoint = torch.load(os.path.join(save_dir, 'best_model.pth'),
                            map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    print(f"\nBest val accuracy : {best_val_acc:.4f} at epoch {best_epoch+1}")
    print(f"Test accuracy     : {test_acc:.4f}")

    train_dataset.close()
    val_dataset.close()
    test_dataset.close()

    return model, test_acc


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model, test_acc = train_model(
        data_path='../data/Patient_data.h5',
        save_dir='../results/models',
        n_feat=10,
        n_hid=64,
        n_class=2,
        n_layers=3,
        k_max=2,
        alpha=0.15,
        dropout=0.5,
        lr=0.001,
        weight_decay=5e-4,
        max_epochs=100,
        patience=20,
        batch_size=32,
        device=str(device),
    )