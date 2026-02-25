import torch
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from explainer.run_explainer import run_explainer


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    run_explainer(
        model_path='results/models/best_model.pth',
        data_path='data/Patient_data.h5',
        save_dir='results/explanations',
        n_feat=10,
        n_hid=64,
        n_class=2,
        n_layers=3,
        k_max=2,
        alpha=0.15,
        dropout=0.5,
        device=str(device),
        lr=0.01,
        num_epochs=100,
        lambda_size=0.01,
        lambda_entropy=0.05,
        top_k_ratio=0.3,
        hits_max_iter=100,
        hits_tol=1e-6,
    )