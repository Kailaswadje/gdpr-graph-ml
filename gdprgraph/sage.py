"""GraphSAGE (mean aggregator, full neighbourhood) written from scratch in PyTorch.

Layer:  h_v' = W_self h_v + W_neigh * mean_{u in N(v)} h_u      (then ReLU between layers)
With `use_graph=False` the neighbour term is dropped, which gives an MLP with identical size.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SAGE(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout=0.5, use_graph=True, layers=2):
        super().__init__()
        dims = [in_dim] + [hidden] * (layers - 1) + [out_dim]
        self.self_lin = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(layers)])
        self.neigh_lin = nn.ModuleList([nn.Linear(dims[i], dims[i + 1], bias=False) for i in range(layers)])
        self.dropout = dropout
        self.use_graph = use_graph

    def forward(self, x, a_norm):
        h = x
        for k, (ls, ln) in enumerate(zip(self.self_lin, self.neigh_lin)):
            h = F.dropout(h, self.dropout, self.training)
            out = ls(h)
            if self.use_graph:
                out = out + ln(a_norm @ h)
            h = F.relu(out) if k < len(self.self_lin) - 1 else out
        return h


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_classifier(x, a_norm, y, train_idx, test_idx, use_graph=True, hidden=64, epochs=200,
                     lr=0.01, weight_decay=5e-4, dropout=0.5, seed=0):
    """Train for a fixed number of epochs and report accuracy of the final model on `test_idx`.
    No early stopping or model selection on the test set."""
    set_seed(seed)
    x_t = torch.as_tensor(x, dtype=torch.float32)
    a_t = torch.as_tensor(a_norm, dtype=torch.float32)
    y_t = torch.as_tensor(y, dtype=torch.long)
    model = SAGE(x_t.shape[1], hidden, int(y_t.max()) + 1, dropout, use_graph)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    tr = torch.as_tensor(train_idx, dtype=torch.long)
    te = torch.as_tensor(test_idx, dtype=torch.long)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x_t, a_t)[tr], y_t[tr])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(x_t, a_t).argmax(dim=1)
    return float((pred[te] == y_t[te]).float().mean())


def train_link_predictor(x, a_train_norm, train_pos, n_nodes, use_graph=True, hidden=64, out_dim=32,
                         epochs=200, lr=0.01, weight_decay=5e-4, dropout=0.2, seed=0):
    """Encoder SAGE -> embeddings; score(i, j) = <z_i, z_j>. Message passing uses training edges only.
    Returns the embedding matrix (numpy)."""
    set_seed(seed)
    x_t = torch.as_tensor(x, dtype=torch.float32)
    a_t = torch.as_tensor(a_train_norm, dtype=torch.float32)
    model = SAGE(x_t.shape[1], hidden, out_dim, dropout, use_graph)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    pos = torch.as_tensor(np.array(train_pos), dtype=torch.long)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        z = model(x_t, a_t)
        neg = torch.as_tensor(rng.integers(0, n_nodes, size=(len(pos), 2)), dtype=torch.long)
        s_pos = (z[pos[:, 0]] * z[pos[:, 1]]).sum(1)
        s_neg = (z[neg[:, 0]] * z[neg[:, 1]]).sum(1)
        loss = F.binary_cross_entropy_with_logits(torch.cat([s_pos, s_neg]),
                                                  torch.cat([torch.ones_like(s_pos), torch.zeros_like(s_neg)]))
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return model(x_t, a_t).numpy()
