import torch
import numpy as np


def compute_fidelity(model, features, adj, A_expl, target_class, device='cuda'):
    """
    Fidelity+: measures how well A_expl alone preserves the model's prediction.

    Fidelity+ = P(y | A_expl) - P(y | G)

    A value close to 0 means the explanation subgraph is sufficient to reproduce
    the original prediction. A positive value means A_expl actually increases
    target-class confidence compared to the full graph.

    Args:
        model: trained DiGCNClassifier (frozen)
        features: node feature matrix [n_nodes, n_feat], torch.Tensor on device
        adj: original weighted PDC adjacency matrix [n_nodes, n_nodes], torch.Tensor on device
        A_expl: explanation adjacency matrix [n_nodes, n_nodes], np.ndarray
        target_class: class index being explained
        device: compute device

    Returns:
        fidelity: scalar float
        prob_full: target-class probability on full graph
        prob_expl: target-class probability on explanation subgraph
    """
    model.eval()
    with torch.no_grad():
        # probability on full original PDC graph
        out_full = model(features, adj)
        prob_full = torch.softmax(out_full, dim=0)[target_class].item()

        # probability on explanation subgraph only
        A_expl_tensor = torch.FloatTensor(A_expl).to(device)
        out_expl = model(features, A_expl_tensor)
        prob_expl = torch.softmax(out_expl, dim=0)[target_class].item()

    fidelity = prob_expl - prob_full

    return fidelity, prob_full, prob_expl


def compute_sparsity(A_expl, adj):
    """
    Sparsity: fraction of edges removed relative to the original graph.

    Sparsity = 1 - |edges in A_expl| / |edges in G|

    A value close to 1 means the explanation is highly sparse (few edges retained).

    Args:
        A_expl: explanation adjacency matrix [n_nodes, n_nodes], np.ndarray
        adj: original weighted PDC adjacency matrix [n_nodes, n_nodes], torch.Tensor

    Returns:
        sparsity: scalar float in [0, 1]
    """
    n_edges_expl = np.sum(A_expl > 0)
    n_edges_orig = np.sum(adj.cpu().numpy() > 0)

    if n_edges_orig == 0:
        return 0.0

    sparsity = 1.0 - (n_edges_expl / n_edges_orig)

    return sparsity


def compute_contrastivity(model, features, A_expl, target_class, n_class=2, device='cuda'):
    """
    Contrastivity: margin between target-class probability and the highest
    competing class probability on the explanation subgraph.

    Contrastivity = P(y | A_expl) - max_{c != y} P(c | A_expl)

    A higher value means the explanation is more discriminative for the target class.

    Args:
        model: trained DiGCNClassifier (frozen)
        features: node feature matrix [n_nodes, n_feat], torch.Tensor on device
        A_expl: explanation adjacency matrix [n_nodes, n_nodes], np.ndarray
        target_class: class index being explained
        n_class: total number of classes
        device: compute device

    Returns:
        contrastivity: scalar float
    """
    model.eval()
    A_expl_tensor = torch.FloatTensor(A_expl).to(device)

    with torch.no_grad():
        out = model(features, A_expl_tensor)
        probs = torch.softmax(out, dim=0)

    target_prob = probs[target_class].item()
    other_probs = [probs[c].item() for c in range(n_class) if c != target_class]
    max_other_prob = max(other_probs) if other_probs else 0.0

    contrastivity = target_prob - max_other_prob

    return contrastivity


def evaluate_explanation(model, features, adj, A_expl, target_class, n_class=2, device='cuda'):
    """
    Compute all three explanation quality metrics for a single sample.

    Args:
        model: trained DiGCNClassifier (frozen)
        features: node feature matrix [n_nodes, n_feat], torch.Tensor on device
        adj: original weighted PDC adjacency matrix [n_nodes, n_nodes], torch.Tensor on device
        A_expl: explanation adjacency matrix [n_nodes, n_nodes], np.ndarray
        target_class: predicted class index to explain
        n_class: total number of classes
        device: compute device

    Returns:
        metrics dict with keys: fidelity, prob_full, prob_expl, sparsity, contrastivity
    """
    fidelity, prob_full, prob_expl = compute_fidelity(
        model, features, adj, A_expl, target_class, device
    )
    sparsity = compute_sparsity(A_expl, adj)
    contrastivity = compute_contrastivity(
        model, features, A_expl, target_class, n_class, device
    )

    return {
        'fidelity': fidelity,
        'prob_full': prob_full,
        'prob_expl': prob_expl,
        'sparsity': sparsity,
        'contrastivity': contrastivity,
    }