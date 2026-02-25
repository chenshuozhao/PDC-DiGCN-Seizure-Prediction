import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class GNNExplainer:
    def __init__(self, model, device='cuda', lr=0.01, num_epochs=300,
                 lambda_size=0.01, lambda_entropy=0.05,
                 top_k_ratio=0.3, hits_max_iter=100, hits_tol=1e-6):
        """
        Args:
            model: trained DiGCNClassifier, kept frozen during explanation
            device: compute device
            lr: learning rate for edge mask optimization
            num_epochs: max optimization epochs
            lambda_size: weight for size regularization loss (λ1 in Eq.12)
            lambda_entropy: weight for entropy regularization loss (λ2 in Eq.12)
            top_k_ratio: fraction of non-zero edges to retain in A_expl (paper: top 30%)
            hits_max_iter: max iterations for HITS algorithm
            hits_tol: convergence tolerance for HITS
        """
        self.model = model
        self.device = device
        self.lr = lr
        self.num_epochs = num_epochs
        self.lambda_size = lambda_size
        self.lambda_entropy = lambda_entropy
        self.top_k_ratio = top_k_ratio
        self.hits_max_iter = hits_max_iter
        self.hits_tol = hits_tol

        # freeze model parameters during explanation
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def optimize_mask(self, features, adj, target_class):
        """
        Optimize edge mask M over the input graph via gradient descent.
        Loss: L = L_pred + λ1 * L_size + λ2 * L_ent  (paper Eq.12)

        L_pred: cross-entropy loss on target class prediction
        L_size: mean of sigmoid mask over all n^2 positions, penalizes large masks
        L_ent:  entropy regularization over all n^2 positions, pushes mask toward 0 or 1

        Args:
            features: node feature matrix [n_nodes, n_feat]
            adj: original weighted PDC adjacency matrix [n_nodes, n_nodes]
            target_class: predicted class index to explain

        Returns:
            best_graph_mask: sigmoid(M) at best loss epoch [n_nodes, n_nodes]
        """
        n_nodes = adj.size(0)

        # initialize mask parameters with small random values so sigmoid(M) ≈ 0.5
        graph_mask = nn.Parameter(
            torch.randn(n_nodes, n_nodes, device=self.device) * 0.1
        )

        optimizer = optim.Adam([graph_mask], lr=self.lr)

        best_loss = float('inf')
        best_graph_mask = None
        no_improve_count = 0
        patience = 50

        for epoch in range(self.num_epochs):
            optimizer.zero_grad()

            sigmoid_mask = torch.sigmoid(graph_mask)

            # apply mask to adjacency: preserve original PDC weights where mask is active
            masked_adj = adj * sigmoid_mask

            output = self.model(features, masked_adj)

            # L_pred: negative log-probability of target class (paper Eq.13)
            probs = torch.softmax(output, dim=0)
            pred_loss = -torch.log(probs[target_class] + 1e-10)

            # L_size: mean over all n^2 positions (paper Eq.14)
            size_loss = torch.sum(sigmoid_mask) / (n_nodes * n_nodes)

            # L_ent: entropy over all n^2 positions, negative sign pushes toward 0/1 (paper Eq.15)
            entropy = (
                sigmoid_mask * torch.log(sigmoid_mask + 1e-10)
                + (1 - sigmoid_mask) * torch.log(1 - sigmoid_mask + 1e-10)
            )
            entropy_loss = -torch.mean(entropy)

            total_loss = (
                pred_loss
                + self.lambda_size * size_loss
                + self.lambda_entropy * entropy_loss
            )

            if epoch % 50 == 0:
                print(
                    f"  Epoch {epoch}: pred={pred_loss.item():.4f}, "
                    f"size={size_loss.item():.4f}, "
                    f"ent={entropy_loss.item():.4f}, "
                    f"total={total_loss.item():.4f}, "
                    f"target_prob={probs[target_class].item():.4f}"
                )

            total_loss.backward()
            optimizer.step()

            # early stopping on best total loss
            if total_loss.item() < best_loss:
                best_loss = total_loss.item()
                best_graph_mask = sigmoid_mask.detach().clone()
                no_improve_count = 0
            else:
                no_improve_count += 1

            if no_improve_count >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

        return best_graph_mask

    def get_explanation_adj(self, graph_mask, adj):
        """
        Compute edge importance scores and threshold to top-k edges.

        Edge importance: e_ij = sigmoid_mask_ij * w_ij  (paper Eq.15)
        Only non-zero entries in the original PDC matrix are considered.
        Retain the top (top_k_ratio * 100)% of edges by importance score.

        Args:
            graph_mask: optimized sigmoid mask [n_nodes, n_nodes], torch.Tensor
            adj: original weighted PDC adjacency matrix [n_nodes, n_nodes], torch.Tensor

        Returns:
            A_expl: explanation adjacency matrix with original PDC weights
                    for retained edges, zeros elsewhere [n_nodes, n_nodes], np.ndarray
        """
        adj_np = adj.cpu().numpy()
        mask_np = graph_mask.cpu().numpy()

        # compute edge importance only for existing edges in original PDC graph
        edge_importance = mask_np * adj_np

        # collect importance scores for non-zero edges
        nonzero_mask = adj_np > 0
        importance_values = edge_importance[nonzero_mask]

        if len(importance_values) == 0:
            return np.zeros_like(adj_np)

        # threshold at top_k_ratio percentile among non-zero edges
        threshold = np.percentile(importance_values, (1 - self.top_k_ratio) * 100)

        # build A_expl: retain original PDC weights for edges above threshold
        A_expl = np.where(edge_importance >= threshold, adj_np, 0.0)

        return A_expl

    def run_hits(self, A_expl):
        """
        Run HITS (Hyperlink-Induced Topic Search) algorithm on explanation subgraph.
        Iterative update until convergence:
            h^(t+1) = A_expl  · a^(t),  then L2-normalize
            a^(t+1) = A_expl^T · h^(t+1), then L2-normalize

        Args:
            A_expl: explanation adjacency matrix [n_nodes, n_nodes], np.ndarray

        Returns:
            hub_scores: hub score per node [n_nodes]
            authority_scores: authority score per node [n_nodes]
        """
        n_nodes = A_expl.shape[0]

        # initialize hub and authority scores uniformly
        h = np.ones(n_nodes)
        a = np.ones(n_nodes)

        for _ in range(self.hits_max_iter):
            h_new = A_expl @ a
            a_new = A_expl.T @ h_new

            # L2 normalization to prevent divergence
            h_norm = np.linalg.norm(h_new)
            a_norm = np.linalg.norm(a_new)

            h_new = h_new / (h_norm + 1e-10)
            a_new = a_new / (a_norm + 1e-10)

            # check convergence
            if np.linalg.norm(h_new - h) < self.hits_tol and \
               np.linalg.norm(a_new - a) < self.hits_tol:
                break

            h, a = h_new, a_new

        return h, a

    def explain(self, features, adj, target_class):
        """
        Full explanation pipeline for a single graph sample.

        Steps:
            1. Optimize edge mask M on original weighted PDC graph
            2. Extract A_expl by thresholding edge importance scores (top 30%)
            3. Run HITS on A_expl to obtain hub/authority scores per electrode

        Args:
            features: node feature matrix [n_nodes, n_feat], torch.Tensor on device
            adj: original weighted PDC adjacency matrix [n_nodes, n_nodes], torch.Tensor on device
            target_class: predicted class index to explain

        Returns:
            result dict with keys:
                graph_mask   - optimized sigmoid mask [n_nodes, n_nodes], np.ndarray
                A_expl       - thresholded explanation adjacency [n_nodes, n_nodes], np.ndarray
                hub_scores   - HITS hub score per node [n_nodes], np.ndarray
                auth_scores  - HITS authority score per node [n_nodes], np.ndarray
        """
        # step 1: optimize edge mask
        graph_mask = self.optimize_mask(features, adj, target_class)

        # step 2: threshold to top-k explanation subgraph
        A_expl = self.get_explanation_adj(graph_mask, adj)

        # step 3: HITS on explanation subgraph to rank electrodes
        hub_scores, auth_scores = self.run_hits(A_expl)

        return {
            'graph_mask': graph_mask.cpu().numpy(),
            'A_expl': A_expl,
            'hub_scores': hub_scores,
            'auth_scores': auth_scores,
        }