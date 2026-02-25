import os
import sys
import torch
import h5py
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.digcn import DiGCNClassifier
from explainer.gnn_explainer import GNNExplainer
from explainer.metrics import evaluate_explanation


def load_model(model_path, n_feat, n_hid, n_class, n_layers, k_max, alpha, dropout, device):
    """
    Load trained DiGCNClassifier from checkpoint.

    Args:
        model_path: path to saved checkpoint (.pth)
        n_feat, n_hid, n_class, n_layers, k_max, alpha, dropout: model hyperparameters
        device: compute device

    Returns:
        model: DiGCNClassifier in eval mode with frozen parameters
    """
    model = DiGCNClassifier(n_feat, n_hid, n_class, n_layers, k_max, alpha, dropout)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def load_raw_data(data_path):
    """
    Load adjacency matrices, node features, and labels directly from h5 file.
    No thresholding or binarization is applied so that GNNExplainer operates
    on the original weighted PDC matrices.

    Args:
        data_path: path to h5 file with keys 'adjacency', 'features', 'labels'

    Returns:
        adjacency: np.ndarray [n_samples, n_nodes, n_nodes], raw PDC weights
        features:  np.ndarray [n_samples, n_nodes, n_feat]
        labels:    np.ndarray [n_samples], integer class labels
    """
    with h5py.File(data_path, 'r') as f:
        adjacency = f['adjacency'][:]   # raw PDC weights, no threshold applied
        features  = f['features'][:]
        labels    = f['labels'][:]
    return adjacency, features, labels


def aggregate_by_class(adjacency, features, labels, class_label):
    """
    Aggregate all windows belonging to class_label into a single representative
    graph by element-wise mean across windows.

    This follows the standard practice in connectivity-based EZ localization:
    compute per-window connectivity matrices then average across the period
    (e.g. Rezaei et al., Scientific Reports 2025; Zhang et al. 2020).

    Args:
        adjacency: raw PDC matrices [n_samples, n_nodes, n_nodes]
        features:  feature matrices [n_samples, n_nodes, n_feat]
        labels:    class labels [n_samples]
        class_label: 0 (interictal) or 1 (preictal)

    Returns:
        mean_adj:  averaged adjacency matrix [n_nodes, n_nodes]
        mean_feat: averaged feature matrix   [n_nodes, n_feat]
        n_windows: number of windows aggregated
    """
    idx = np.where(labels == class_label)[0]
    if len(idx) == 0:
        raise ValueError(f"No samples found for class {class_label}")

    mean_adj  = adjacency[idx].mean(axis=0).astype(np.float32)  # element-wise mean over windows
    mean_feat = features[idx].mean(axis=0).astype(np.float32)

    print(f"  Class {class_label}: aggregated {len(idx)} windows → "
          f"mean_adj shape {mean_adj.shape}, "
          f"non-zero entries: {np.sum(mean_adj > 0)}")

    return mean_adj, mean_feat, len(idx)


def run_explainer(
    model_path,
    data_path,
    save_dir,
    n_feat=10,
    n_hid=64,
    n_class=2,
    n_layers=3,
    k_max=2,
    alpha=0.15,
    dropout=0.5,
    device='cuda',
    lr=0.01,
    num_epochs=300,
    lambda_size=0.01,
    lambda_entropy=0.05,
    top_k_ratio=0.3,
    hits_max_iter=100,
    hits_tol=1e-6,
):
    """
    Main explanation pipeline.

    For each class (interictal=0, preictal=1):
        1. Aggregate all windows by element-wise mean → one representative graph
        2. Run DiGCN forward pass to get predicted class on the aggregated graph
        3. Run GNNExplainer: optimize edge mask → extract A_expl (top 30% edges)
        4. Run HITS on A_expl → hub/authority scores per electrode
        5. Evaluate explanation quality: Fidelity, Sparsity, Contrastivity
        6. Save all results to save_dir

    Args:
        model_path: path to trained model checkpoint
        data_path: path to h5 data file
        save_dir: directory to save explanation results
        n_feat ... dropout: DiGCN architecture hyperparameters
        device: compute device
        lr ... hits_tol: GNNExplainer hyperparameters

    Returns:
        results: dict with keys 'class_0' and 'class_1', each containing
                 explanation outputs for the aggregated representative graph
    """
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # load model
    print("\nLoading model...")
    model = load_model(
        model_path, n_feat, n_hid, n_class, n_layers, k_max, alpha, dropout, device
    )

    # load raw PDC data without any binarization
    print("Loading raw PDC data (no threshold applied)...")
    adjacency, features, labels = load_raw_data(data_path)
    print(f"  Total samples: {len(labels)}, "
          f"class 0: {np.sum(labels == 0)}, class 1: {np.sum(labels == 1)}")

    # initialize explainer
    explainer = GNNExplainer(
        model=model,
        device=str(device),
        lr=lr,
        num_epochs=num_epochs,
        lambda_size=lambda_size,
        lambda_entropy=lambda_entropy,
        top_k_ratio=top_k_ratio,
        hits_max_iter=hits_max_iter,
        hits_tol=hits_tol,
    )

    results = {}

    for class_label in [0, 1]:
        class_name = 'interictal' if class_label == 0 else 'preictal'
        print(f"\n{'='*60}")
        print(f"Processing class {class_label} ({class_name})")
        print(f"{'='*60}")

        # step 1: aggregate windows into one representative graph
        mean_adj, mean_feat, n_windows = aggregate_by_class(
            adjacency, features, labels, class_label
        )

        # convert to tensors on device
        adj_tensor  = torch.FloatTensor(mean_adj).to(device)
        feat_tensor = torch.FloatTensor(mean_feat).to(device)

        # step 2: model prediction on aggregated graph
        with torch.no_grad():
            output = model(feat_tensor, adj_tensor)
            pred_class = output.argmax(dim=0).item()
            pred_prob  = torch.softmax(output, dim=0).cpu().numpy()

        print(f"  Aggregated graph prediction: class {pred_class} "
              f"(prob={pred_prob[pred_class]:.4f})")

        # step 3 & 4: GNNExplainer + HITS (explain target as true class label)
        print(f"  Running GNNExplainer (target class = {class_label})...")
        expl_output = explainer.explain(feat_tensor, adj_tensor, target_class=class_label)

        # step 5: explanation quality metrics
        print("  Computing explanation metrics...")
        metrics = evaluate_explanation(
            model, feat_tensor, adj_tensor,
            expl_output['A_expl'],
            target_class=class_label,
            n_class=n_class,
            device=str(device),
        )

        # compile result for this class
        result = {
            'class_label':  class_label,
            'class_name':   class_name,
            'n_windows':    n_windows,
            'mean_adj':     mean_adj,
            'mean_feat':    mean_feat,
            'pred_class':   pred_class,
            'pred_prob':    pred_prob,
            'graph_mask':   expl_output['graph_mask'],
            'A_expl':       expl_output['A_expl'],
            'hub_scores':   expl_output['hub_scores'],
            'auth_scores':  expl_output['auth_scores'],
            'fidelity':     metrics['fidelity'],
            'prob_full':    metrics['prob_full'],
            'prob_expl':    metrics['prob_expl'],
            'sparsity':     metrics['sparsity'],
            'contrastivity': metrics['contrastivity'],
        }

        results[f'class_{class_label}'] = result

        # print summary
        print(f"\n  Results summary:")
        print(f"    A_expl edges retained: {np.sum(expl_output['A_expl'] > 0)}")
        print(f"    Fidelity:      {metrics['fidelity']:.4f}  "
              f"(prob_full={metrics['prob_full']:.4f}, prob_expl={metrics['prob_expl']:.4f})")
        print(f"    Sparsity:      {metrics['sparsity']:.4f}")
        print(f"    Contrastivity: {metrics['contrastivity']:.4f}")
        print(f"    Top-5 hub electrodes (by hub score):")
        top5_hub = np.argsort(expl_output['hub_scores'])[::-1][:5]
        for rank, node in enumerate(top5_hub, 1):
            print(f"      {rank}. node {node:2d}  hub={expl_output['hub_scores'][node]:.4f}  "
                  f"auth={expl_output['auth_scores'][node]:.4f}")

        # save results for this class
        save_path = os.path.join(save_dir, f'explanation_class{class_label}_{class_name}.npz')
        np.savez(save_path, **{k: v for k, v in result.items()
                               if isinstance(v, (np.ndarray, int, float, str))})
        print(f"\n  Saved to: {save_path}")

    # save combined results
    combined_path = os.path.join(save_dir, 'explanation_results.npz')
    np.savez(combined_path,
             class0_A_expl      = results['class_0']['A_expl'],
             class0_hub_scores  = results['class_0']['hub_scores'],
             class0_auth_scores = results['class_0']['auth_scores'],
             class1_A_expl      = results['class_1']['A_expl'],
             class1_hub_scores  = results['class_1']['hub_scores'],
             class1_auth_scores = results['class_1']['auth_scores'],
             )
    print(f"\nCombined results saved to: {combined_path}")

    return results


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    results = run_explainer(
        model_path='../results/models/best_model.pth',
        data_path='../data/Patient_data.h5',
        save_dir='../results/explanations',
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