"""Predict held-out cross-references (treated as undirected). 20 seeds, 20% of edges held out."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from common import load_gdpr, save, text, mean_normalise
from gdprgraph.graph import symmetric_adjacency, undirected_edge_list
from gdprgraph.sage import train_link_predictor
from gdprgraph.stats import bootstrap_ci, paired_compare

articles, y, chapters, edges, a_full = load_gdpr()
n = len(articles)
und = undirected_edge_list(edges)
edge_set = set(und)
docs = text.node_documents(articles, with_title=True)
tfidf = text.tfidf_matrix(docs)
feats = text.svd_features(tfidf, dim=64)
cos = (tfidf @ tfidf.T).toarray()          # rows are L2-normalised by TfidfVectorizer


def sample_negatives(k, rng):
    out = set()
    while len(out) < k:
        i, j = rng.integers(0, n, 2)
        if i != j and (min(i, j), max(i, j)) not in edge_set:
            out.add((int(min(i, j)), int(max(i, j))))
    return sorted(out)


def metrics(score_fn, pos, neg):
    s = np.array([score_fn(i, j) for i, j in pos + neg])
    lab = np.array([1] * len(pos) + [0] * len(neg))
    return roc_auc_score(lab, s), average_precision_score(lab, s)


names = ["common_neighbours", "adamic_adar", "text_cosine", "mlp_decoder_svd", "graphsage_svd"]
auc = {k: [] for k in names}
ap = {k: [] for k in names}
for seed in range(20):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(und))
    n_test = int(0.2 * len(und))
    test_pos = [und[i] for i in order[:n_test]]
    train_pos = [und[i] for i in order[n_test:]]
    test_neg = sample_negatives(len(test_pos), rng)
    a_tr = symmetric_adjacency(n, train_pos)
    deg = a_tr.sum(1)
    cn = a_tr @ a_tr
    aa = (a_tr / np.log(np.maximum(deg, 2))[None, :]) @ a_tr   # sum over common neighbours w of 1/log(deg(w))
    scorers = {
        "common_neighbours": lambda i, j: cn[i, j],
        "adamic_adar": lambda i, j: aa[i, j],
        "text_cosine": lambda i, j: cos[i, j],
    }
    for k, fn in scorers.items():
        r = metrics(fn, test_pos, test_neg)
        auc[k].append(r[0]); ap[k].append(r[1])
    for k, use_graph in (("mlp_decoder_svd", False), ("graphsage_svd", True)):
        z = train_link_predictor(feats, mean_normalise(a_tr), train_pos, n, use_graph=use_graph, seed=seed)
        r = metrics(lambda i, j: float(z[i] @ z[j]), test_pos, test_neg)
        auc[k].append(r[0]); ap[k].append(r[1])

summary = {}
for k in names:
    m, lo, hi = bootstrap_ci(auc[k]); m2, lo2, hi2 = bootstrap_ci(ap[k])
    summary[k] = {"auc": m, "auc_ci95": [lo, hi], "ap": m2, "ap_ci95": [lo2, hi2]}
comparisons = {
    "graphsage_vs_mlp_decoder_auc": paired_compare(auc["graphsage_svd"], auc["mlp_decoder_svd"]),
    "graphsage_vs_adamic_adar_auc": paired_compare(auc["graphsage_svd"], auc["adamic_adar"]),
    "graphsage_vs_text_cosine_auc": paired_compare(auc["graphsage_svd"], auc["text_cosine"]),
}
save("linkpred.json", {"n_nodes": n, "n_undirected_edges": len(und), "n_seeds": 20,
                       "summary": summary, "comparisons": comparisons, "per_seed_auc": auc, "per_seed_ap": ap})
print(f"Link prediction on {len(und)} undirected cross-references, 20% held out, 20 seeds")
for k, v in summary.items():
    print(f"  {k:18s} AUC {v['auc']:.3f} [{v['auc_ci95'][0]:.3f}, {v['auc_ci95'][1]:.3f}]   AP {v['ap']:.3f} [{v['ap_ci95'][0]:.3f}, {v['ap_ci95'][1]:.3f}]")
for k, v in comparisons.items():
    print(f"  {k:30s} diff {v['mean_diff']:+.3f}  CI [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}]  Wilcoxon p={v['wilcoxon_p']:.3g}")
