"""Predict the chapter of an article. 30 random stratified 50/50 splits; same splits for every model."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit

from common import load_gdpr, save, text, mean_normalise
from gdprgraph.sage import train_classifier
from gdprgraph.stats import bootstrap_ci, paired_compare

articles, y, chapters, edges, a = load_gdpr()
y = np.array(y)
docs = text.node_documents(articles, with_title=True)
tfidf = text.tfidf_matrix(docs)
feats = text.svd_features(tfidf, dim=64)
a_norm = mean_normalise(a)

splits = StratifiedShuffleSplit(n_splits=30, train_size=0.5, random_state=0)
acc = {k: [] for k in ["majority", "logreg_tfidf", "mlp_svd", "graphsage_svd"]}
for s, (tr, te) in enumerate(splits.split(np.zeros(len(y)), y)):
    acc["majority"].append(float((y[te] == np.bincount(y[tr]).argmax()).mean()))
    lr = LogisticRegression(C=10.0, max_iter=2000).fit(tfidf[tr], y[tr])
    acc["logreg_tfidf"].append(float((lr.predict(tfidf[te]) == y[te]).mean()))
    acc["mlp_svd"].append(train_classifier(feats, a_norm, y, tr, te, use_graph=False, seed=s))
    acc["graphsage_svd"].append(train_classifier(feats, a_norm, y, tr, te, use_graph=True, seed=s))

summary = {}
for k, v in acc.items():
    m, lo, hi = bootstrap_ci(v)
    summary[k] = {"mean_accuracy": m, "ci95": [lo, hi]}
comparisons = {
    "graphsage_vs_mlp": paired_compare(acc["graphsage_svd"], acc["mlp_svd"]),
    "graphsage_vs_logreg": paired_compare(acc["graphsage_svd"], acc["logreg_tfidf"]),
    "logreg_vs_mlp": paired_compare(acc["logreg_tfidf"], acc["mlp_svd"]),
}
save("classify.json", {"n_articles": len(y), "n_classes": int(y.max()) + 1, "n_directed_edges": len(edges),
                       "n_splits": 30, "summary": summary, "comparisons": comparisons, "per_split": acc})
print("Chapter classification, test accuracy (30 splits, 95% bootstrap CI)")
for k, v in summary.items():
    print(f"  {k:15s} {v['mean_accuracy']*100:5.1f}%  [{v['ci95'][0]*100:.1f}, {v['ci95'][1]*100:.1f}]")
for k, v in comparisons.items():
    print(f"  {k:22s} diff {v['mean_diff']*100:+.1f} pts  CI [{v['ci_low']*100:+.1f}, {v['ci_high']*100:+.1f}]  Wilcoxon p={v['wilcoxon_p']:.3g}")
