"""Sanity check: GraphSAGE on the standard Cora split (140 train / 1000 test), 10 seeds, final-epoch accuracy."""
import numpy as np

from common import save, mean_normalise
from gdprgraph import cora
from gdprgraph.sage import train_classifier
from gdprgraph.stats import bootstrap_ci, paired_compare

hashes = cora.fetch()
d = cora.load_cora()
a_norm = mean_normalise(d["adj"])
print(f"Cora: {d['x'].shape[0]} nodes, {int(d['adj'].sum() // 2)} undirected edges, {d['x'].shape[1]} features, "
      f"{len(d['train'])} train / {len(d['test'])} test")
acc = {"mlp": [], "graphsage": []}
for seed in range(10):
    acc["mlp"].append(train_classifier(d["x"], a_norm, d["y"], d["train"], d["test"], use_graph=False, seed=seed))
    acc["graphsage"].append(train_classifier(d["x"], a_norm, d["y"], d["train"], d["test"], use_graph=True, seed=seed))
summary = {}
for k, v in acc.items():
    m, lo, hi = bootstrap_ci(v)
    summary[k] = {"mean_accuracy": m, "ci95": [lo, hi]}
cmp = paired_compare(acc["graphsage"], acc["mlp"])
save("cora.json", {"file_sha256": hashes, "n_seeds": 10, "summary": summary, "graphsage_vs_mlp": cmp, "per_seed": acc})
for k, v in summary.items():
    print(f"  {k:10s} {v['mean_accuracy']*100:.1f}%  [{v['ci95'][0]*100:.1f}, {v['ci95'][1]*100:.1f}]")
print(f"  graphsage - mlp: {cmp['mean_diff']*100:+.1f} pts")
