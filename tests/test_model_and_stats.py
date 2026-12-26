import numpy as np
import torch

from gdprgraph.graph import mean_normalise, symmetric_adjacency, undirected_edge_list
from gdprgraph.sage import SAGE, train_classifier
from gdprgraph.stats import bootstrap_ci, paired_compare
from gdprgraph import text


def test_sage_layer_matches_hand_computation():
    a = mean_normalise(symmetric_adjacency(3, [(0, 1), (1, 2)]))        # path 0-1-2
    x = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
    m = SAGE(2, 2, 2, dropout=0.0, layers=1).eval()
    with torch.no_grad():
        m.self_lin[0].weight.copy_(torch.eye(2)); m.self_lin[0].bias.zero_()
        m.neigh_lin[0].weight.copy_(torch.eye(2))
        out = m(x, torch.as_tensor(a)).numpy()
    expected = np.array([[1., 1.], [1., 1.5], [1., 2.]])               # x + mean of neighbours
    assert np.allclose(out, expected)


def test_mlp_variant_ignores_the_graph():
    x = torch.randn(5, 4)
    a1 = torch.as_tensor(mean_normalise(symmetric_adjacency(5, [(0, 1), (2, 3)])))
    a2 = torch.as_tensor(mean_normalise(symmetric_adjacency(5, [(0, 4), (1, 3)])))
    m = SAGE(4, 8, 3, dropout=0.0, use_graph=False).eval()
    assert torch.allclose(m(x, a1), m(x, a2))


def test_mean_normalise_rows_sum_to_one_or_zero():
    a = mean_normalise(symmetric_adjacency(4, [(0, 1), (0, 2)]))
    assert np.allclose(a.sum(1), [1, 1, 1, 0])


def test_classifier_learns_when_the_graph_carries_the_label():
    # two communities; the feature is pure noise, so only neighbourhood averaging can reveal the label
    rng = np.random.default_rng(0)
    n = 40
    y = np.array([0] * 20 + [1] * 20)
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if y[i] == y[j] and rng.random() < 0.3]
    a = mean_normalise(symmetric_adjacency(n, edges))
    x = rng.normal(size=(n, 8)).astype(np.float32)
    train = list(range(0, 40, 4)); test = [i for i in range(n) if i not in train]
    with_graph = train_classifier(x, a, y, train, test, use_graph=True, epochs=300, seed=0)
    without = train_classifier(x, a, y, train, test, use_graph=False, epochs=300, seed=0)
    assert with_graph > 0.9 and with_graph > without + 0.2


def test_undirected_edge_list_merges_directions():
    assert undirected_edge_list([(2, 1), (1, 2), (0, 3), (3, 3)]) == [(0, 3), (1, 2)]


def test_bootstrap_and_paired_compare():
    mean, lo, hi = bootstrap_ci([1, 2, 3, 4, 5])
    assert lo <= mean <= hi and mean == 3.0
    same = paired_compare([1, 2, 3], [1, 2, 3])
    assert same["mean_diff"] == 0 and same["wilcoxon_p"] == 1.0
    better = paired_compare(np.arange(20) + 1.0, np.arange(20) + 0.0)
    assert better["ci_low"] > 0 and better["wilcoxon_p"] < 0.001


def test_text_cleaning_removes_article_numbers():
    assert "12" not in text.clean("Articles 12 to 22 and 6(1)")
    assert "article" in text.tokenize("Article 12 gives rights")
