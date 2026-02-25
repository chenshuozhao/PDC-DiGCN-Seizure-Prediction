import torch
import torch.nn as nn
import torch.nn.functional as F


class DiGraphConv(nn.Module):
    """
    First-order directed graph convolution layer based on Personalized PageRank.

    Accepts raw weighted PDC adjacency matrices directly.
    Internally builds a row-stochastic transition matrix from the weighted adj,
    then symmetrizes forward and backward propagation operators scaled by the
    stationary distribution (paper Section 3.2).

    Input adj: raw PDC weight matrix [n_nodes, n_nodes], values in [0, 1].
               No binarization or external normalization required.
    """

    def __init__(self, in_features, out_features, alpha=0.15):
        super(DiGraphConv, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha  # PageRank teleport probability
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)

    def _build_transition_matrix(self, adj):
        """
        Build row-stochastic transition matrix P from raw weighted PDC adj.
        Self-loops are added to ensure irreducibility.
        """
        n = adj.size(0)
        device = adj.device
        adj_sl = adj + torch.eye(n, device=device)          # add self-loops
        deg = adj_sl.sum(dim=1)
        deg_inv = torch.where(deg > 0, 1.0 / deg, torch.zeros_like(deg))
        P = torch.diag(deg_inv) @ adj_sl                    # row-stochastic
        return P

    def _build_augmented_transition_matrix(self, P):
        """
        Construct the (n+1) x (n+1) augmented transition matrix P_ppr
        per paper Eq. 6, introducing auxiliary teleport node xi.

        Each of the n channel nodes transitions to xi with probability alpha,
        and xi returns uniformly to all channel nodes with probability 1/n.

        P_ppr = | (1-alpha)*P   alpha*1_{n x 1} |
                | (1/n)*1_{1 x n}      0        |

        This construction guarantees P_ppr is irreducible and aperiodic,
        ensuring a unique left Perron eigenvector (stationary distribution).

        Args:
            P: row-stochastic transition matrix [n, n]

        Returns:
            P_ppr: augmented transition matrix [n+1, n+1]
        """
        n = P.size(0)
        device = P.device

        # top-left block: (1 - alpha) * P  [n, n]
        top_left = (1.0 - self.alpha) * P

        # top-right block: alpha * ones column [n, 1]
        top_right = torch.full((n, 1), self.alpha, device=device)

        # bottom-left block: (1/n) * ones row [1, n]
        bottom_left = torch.full((1, n), 1.0 / n, device=device)

        # bottom-right block: 0 (teleport node has no self-loop)
        bottom_right = torch.zeros(1, 1, device=device)

        # assemble P_ppr [n+1, n+1]
        top_row    = torch.cat([top_left,    top_right],    dim=1)  # [n, n+1]
        bottom_row = torch.cat([bottom_left, bottom_right], dim=1)  # [1, n+1]
        P_ppr = torch.cat([top_row, bottom_row], dim=0)             # [n+1, n+1]

        return P_ppr

    def _pagerank_power_iteration(self, P, max_iter=500, tol=1e-9):
        """
        Compute the Personalized PageRank stationary distribution via power
        iteration on the explicit (n+1) x (n+1) augmented matrix P_ppr
        (paper Eq. 6).

        Iteration: pi^(t+1) = pi^(t) @ P_ppr

        The first n components of the converged left eigenvector (Perron vector)
        are extracted and L1-normalised to yield pi_appr (paper Eq. 6).

        Args:
            P: row-stochastic transition matrix [n, n]
            max_iter: maximum iterations
            tol: L1 convergence tolerance

        Returns:
            pi: stationary distribution over the n channel nodes [n], sums to 1
        """
        n = P.size(0)
        device = P.device

        # construct (n+1) x (n+1) augmented transition matrix (paper Eq. 6)
        P_ppr = self._build_augmented_transition_matrix(P)

        # initialize uniform distribution over all n+1 nodes (including xi)
        pi = torch.full((n + 1,), 1.0 / (n + 1), device=device)

        for _ in range(max_iter):
            pi_new = pi @ P_ppr

            if torch.abs(pi_new - pi).sum() < tol:
                pi = pi_new
                break

            pi = pi_new

        # extract first n components (channel nodes only, excluding xi)
        pi_channel = pi[:n]

        # L1-normalisation per paper: "first n components of this eigenvector,
        # after l1-normalisation, yield the approximate stationary distribution"
        pi_channel = pi_channel / (pi_channel.sum() + 1e-10)

        return pi_channel

    def forward(self, x, adj):
        """
        Args:
            x:   node feature matrix [n_nodes, in_features]
            adj: raw weighted PDC adjacency matrix [n_nodes, n_nodes]

        Returns:
            support: transformed node features [n_nodes, out_features]
        """
        P = self._build_transition_matrix(adj)
        pi = self._pagerank_power_iteration(P)

        pi_sqrt     = torch.sqrt(pi + 1e-10)
        pi_inv_sqrt = 1.0 / pi_sqrt

        # symmetrized forward + backward propagation (paper Eq. 5-6)
        propagate_forward  = torch.diag(pi_sqrt)     @ P @ torch.diag(pi_inv_sqrt)
        propagate_backward = torch.diag(pi_inv_sqrt) @ P.t() @ torch.diag(pi_sqrt)

        support = 0.5 * (propagate_forward + propagate_backward) @ x @ self.weight
        return support


class KthOrderProximity(nn.Module):
    """
    Compute k-th order proximity matrices from raw weighted PDC adj.

    k=0: identity
    k=1: row-normalized transition matrix P
    k>=2: intersection of meeting-path and diffusion-path matrices (paper Eq. 8)

    Input adj: raw PDC weight matrix, no preprocessing needed.
    """

    def __init__(self, k_max):
        super(KthOrderProximity, self).__init__()
        self.k_max = k_max

    def forward(self, adj):
        device = adj.device
        n = adj.size(0)

        # build row-stochastic P from raw weighted adj
        adj_sl = adj + torch.eye(n, device=device)
        deg = adj_sl.sum(dim=1)
        deg_inv = torch.where(deg > 0, 1.0 / deg, torch.zeros_like(deg))
        P = torch.diag(deg_inv) @ adj_sl

        proximity = {0: torch.eye(n, device=device), 1: P}

        for k in range(2, self.k_max + 1):
            P_km1   = torch.linalg.matrix_power(P,    k - 1)
            PT_km1  = torch.linalg.matrix_power(P.t(), k - 1)

            meeting   = P_km1  @ PT_km1   # paths that meet at node i from j
            diffusion = PT_km1 @ P_km1    # diffusion paths

            # intersection: only retain positions where both paths are active
            intersection = torch.where(
                (meeting > 0) & (diffusion > 0),
                (meeting + diffusion) / 2.0,
                torch.zeros_like(meeting)
            )
            proximity[k] = intersection

        return proximity


class InceptionBlock(nn.Module):
    """
    Multi-scale Inception block aggregating 0th, 1st, and k-th order proximities.

    Fuses zero-order (skip), first-order (DiGraphConv), and higher-order
    (k=2..k_max) proximity signals via summation (paper Eq. 9).

    Input adj: raw PDC weight matrix, passed through to DiGraphConv and
               KthOrderProximity without any external normalization.
    """

    def __init__(self, in_features, out_features, k_max, alpha=0.15):
        super(InceptionBlock, self).__init__()
        self.k_max = k_max

        # k=0: skip connection (identity path)
        self.skip_connection = nn.Linear(in_features, out_features)

        # k=1: first-order directed convolution
        self.digraph_conv = DiGraphConv(in_features, out_features, alpha=alpha)

        # k=2..k_max: higher-order proximity projections
        self.kth_convs = nn.ModuleList(
            [nn.Linear(in_features, out_features) for _ in range(2, k_max + 1)]
        )

        self.proximity_builder = KthOrderProximity(k_max)

    def forward(self, x, adj):
        Z_0 = self.skip_connection(x)                       # zero-order
        Z_1 = self.digraph_conv(x, adj)                     # first-order

        proximity = self.proximity_builder(adj)
        Z_list = [Z_0, Z_1]

        for k in range(2, self.k_max + 1):
            P_k = proximity[k]

            # symmetric normalization of k-th proximity matrix
            deg_k = P_k.sum(dim=1)
            deg_k_inv_sqrt = torch.where(
                deg_k > 0,
                1.0 / torch.sqrt(deg_k + 1e-10),
                torch.zeros_like(deg_k)
            )
            P_k_norm = torch.diag(deg_k_inv_sqrt) @ P_k @ torch.diag(deg_k_inv_sqrt)

            theta_k = self.kth_convs[k - 2]
            Z_k = P_k_norm @ x @ theta_k.weight.t() + theta_k.bias
            Z_list.append(Z_k)

        return sum(Z_list)


class DiGCN(nn.Module):
    """
    Stacked DiGCN with n_layers Inception blocks.

    Accepts raw weighted PDC adjacency matrices. All normalization and
    transition matrix construction happens internally per forward pass.
    """

    def __init__(self, n_feat, n_hid, n_out, n_layers=3, k_max=2, alpha=0.15, dropout=0.5):
        super(DiGCN, self).__init__()
        self.n_layers = n_layers
        self.dropout = dropout

        dims = [n_feat] + [n_hid] * (n_layers - 1) + [n_out]
        self.inception_blocks = nn.ModuleList([
            InceptionBlock(dims[i], dims[i + 1], k_max, alpha)
            for i in range(n_layers)
        ])

    def forward(self, x, adj):
        """
        Args:
            x:   node feature matrix [n_nodes, n_feat]
            adj: raw weighted PDC adjacency matrix [n_nodes, n_nodes]
                 values in [0, 1], no binarization applied

        Returns:
            node embeddings [n_nodes, n_out]
        """
        for i, block in enumerate(self.inception_blocks):
            x = block(x, adj)
            if i < self.n_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, self.dropout, training=self.training)
        return x


class DiGCNClassifier(nn.Module):
    """
    Graph-level classifier built on DiGCN backbone.

    Pools node embeddings via mean + max concatenation, then applies a
    linear classification head.

    Args:
        n_feat:   input node feature dimension (10 for EEG PDC dataset)
        n_hid:    hidden embedding dimension
        n_class:  number of output classes (2: interictal / preictal)
        n_layers: number of stacked Inception blocks
        k_max:    maximum proximity order (paper: k=1,2)
        alpha:    PageRank teleport probability (paper: α=0.15)
        dropout:  dropout rate applied between blocks
    """

    def __init__(self, n_feat, n_hid, n_class, n_layers=3, k_max=2, alpha=0.15, dropout=0.5):
        super(DiGCNClassifier, self).__init__()
        self.digcn = DiGCN(n_feat, n_hid, n_hid, n_layers, k_max, alpha, dropout)
        self.classifier = nn.Linear(n_hid * 2, n_class)

    def forward(self, x, adj):
        """
        Args:
            x:   node feature matrix [n_nodes, n_feat]
            adj: raw weighted PDC adjacency matrix [n_nodes, n_nodes]

        Returns:
            logits [n_class]
        """
        node_emb = self.digcn(x, adj)

        # graph-level pooling: mean + max concatenation
        mean_pool = torch.mean(node_emb, dim=0)
        max_pool, _ = torch.max(node_emb, dim=0)
        graph_emb = torch.cat([mean_pool, max_pool], dim=0)

        return self.classifier(graph_emb)