"""Title -> article retrieval. The query is an article's title, the documents are article bodies
(without titles). The task is objective (the right article is known) but it is a proxy task, not
a study of real user questions. Graph smoothing weights are fixed in advance, not tuned."""
import numpy as np
from rank_bm25 import BM25Okapi

from common import load_gdpr, save, text, mean_normalise
from gdprgraph.stats import bootstrap_ci, paired_compare

articles, y, chapters, edges, a = load_gdpr()
n = len(articles)
bodies = text.node_documents(articles, with_title=False)
titles = [t["title"] for t in articles]
bm25 = BM25Okapi([text.tokenize(b) for b in bodies])
tfidf_vec_docs = text.tfidf_matrix(bodies)
from sklearn.feature_extraction.text import TfidfVectorizer
vec = TfidfVectorizer(lowercase=True, stop_words="english", min_df=2, sublinear_tf=True)
doc_mat = vec.fit_transform(bodies)
a_norm = mean_normalise(a)


def expected_rank(scores, true_idx):
    s = scores[true_idx]
    return 1 + (scores > s).sum() + ((scores == s).sum() - 1) / 2.0


def run(score_matrix):
    ranks = np.array([expected_rank(score_matrix[q], q) for q in range(n)])
    return ranks


bm = np.array([bm25.get_scores(text.tokenize(t)) for t in titles])
tf = (vec.transform([text.clean(t) for t in titles]) @ doc_mat.T).toarray()


def smooth(scores, lam):
    s = scores / np.maximum(scores.max(axis=1, keepdims=True), 1e-12)
    return s + lam * (s @ a_norm.T)          # add the mean score of each document's cross-referenced neighbours


systems = {"bm25": bm, "tfidf_cosine": tf}
for lam in (0.1, 0.3, 0.5, 1.0):
    systems[f"bm25_graph_lambda_{lam}"] = smooth(bm, lam)
ranks = {k: run(v) for k, v in systems.items()}
rr = {k: 1.0 / r for k, r in ranks.items()}
summary = {}
for k, r in ranks.items():
    m, lo, hi = bootstrap_ci(rr[k])
    summary[k] = {"mrr": m, "mrr_ci95": [lo, hi], "recall@1": float((r <= 1.5).mean()),
                  "recall@5": float((r <= 5).mean()), "recall@10": float((r <= 10).mean())}
comparisons = {"bm25_vs_tfidf": paired_compare(rr["bm25"], rr["tfidf_cosine"]),
               "graph0.3_vs_bm25": paired_compare(rr["bm25_graph_lambda_0.3"], rr["bm25"])}
save("retrieval.json", {"n_queries": n, "summary": summary, "comparisons": comparisons,
                        "preregistered_lambda": 0.3})
print(f"Title -> article retrieval, {n} queries (graph weight 0.3 fixed in advance; others are sensitivity)")
for k, v in summary.items():
    print(f"  {k:24s} MRR {v['mrr']:.3f} [{v['mrr_ci95'][0]:.3f}, {v['mrr_ci95'][1]:.3f}]  R@1 {v['recall@1']:.2f}  R@5 {v['recall@5']:.2f}  R@10 {v['recall@10']:.2f}")
for k, v in comparisons.items():
    print(f"  {k:20s} MRR diff {v['mean_diff']:+.3f}  CI [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}]  Wilcoxon p={v['wilcoxon_p']:.3g}")
