# gdpr-graph-ml

Text mining and graph neural networks on the real text of the GDPR (Regulation (EU) 2016/679).

The regulation is parsed into 99 articles in 11 chapters. Citations between articles ("Articles 12 to 22",
"point (a) of Article 6(1)") are extracted into a cross-reference graph. On that graph I compare plain text
models with a GraphSAGE that I wrote from scratch in PyTorch, on three tasks, and check the GraphSAGE code
on the standard Cora benchmark. Every comparison uses repeated splits or seeds, bootstrap confidence
intervals and a paired test. Several results are null results, and they are reported as such.

## Data

- GDPR text: `gdpr.json` from the GDPRtEXT project (Pandit et al., licence CC-BY-4.0), downloaded from GitHub.
  A copy is in `data/`; `scripts/fetch_data.py` re-downloads it and checks the SHA-256.
- 99 articles, 11 chapters (I to XI), 15 sections, 322 directed cross-references
  (293 undirected edges). References to other instruments ("Article 29 of Directive 95/46/EC") are not edges.
- Cora (2,708 papers, 5,278 undirected edges), original Planetoid files, checksums pinned in `gdprgraph/cora.py`.

## Method in brief

- **Parsing and cross-references** (`gdprgraph/data.py`, `xref.py`): checked by tests against known provisions
  (for example Art. 83 cites 5, 6, 7, 9, 12 to 22 and 44 to 49; Art. 94 has no edges).
- **Text features:** TF-IDF (stop words removed, sublinear tf); digits are removed first so article numbers
  cannot leak the chapter. For the neural models the TF-IDF matrix is reduced to 64 dimensions with SVD.
  TF-IDF and SVD are fitted on all article texts without labels (transductive, as is usual for node tasks).
- **GraphSAGE** (`gdprgraph/sage.py`): mean aggregator, 2 layers, full neighbourhood (no sampling),
  `h' = W_self h + W_neigh mean(neighbours)`. The same class with the neighbour term switched off is the MLP
  baseline, so the graph is the only difference. A unit test checks the layer against a hand calculation.
- **Hyperparameters were fixed in advance** (hidden 64, dropout 0.5, lr 0.01, weight decay 5e-4, 200 epochs)
  and not tuned. Models are evaluated after the final epoch; there is no early stopping or model selection on
  test data.

## Results

All numbers below come from the runs in `results/*.json` (Windows 11 laptop, Python 3.12, CPU).

### 1. Predict the chapter of an article (11 classes)

30 random stratified splits, 50% of articles for training, same splits for every model.

| Model | Test accuracy | 95% CI |
|---|---|---|
| Majority class | 20.0% | 20.0 to 20.0 |
| Logistic regression on TF-IDF | 55.3% | 53.8 to 56.8 |
| MLP on SVD features (no graph) | 45.5% | 43.4 to 47.6 |
| GraphSAGE on SVD features + cross-references | 56.2% | 53.9 to 58.5 |

- GraphSAGE vs MLP (same inputs, graph added): +10.7 points, CI +8.5 to +12.8, Wilcoxon p = 4.3e-06.
- GraphSAGE vs logistic regression on full TF-IDF: +0.9 points, CI -1.1 to +2.8, p = 0.32 (no difference).

The cross-reference graph clearly helps a model that sees only a compressed 64-dimensional text vector, but a
linear model on the full TF-IDF text does as well as the graph model.

### 2. Predict held-out cross-references (link prediction)

20% of the 293 undirected edges are hidden, 20 seeds. Test pairs are balanced with random non-edges. Message
passing uses only the training edges.

| Method | AUC (95% CI) | AP (95% CI) |
|---|---|---|
| Common neighbours | 0.806 (0.790 to 0.823) | 0.778 (0.759 to 0.796) |
| Adamic-Adar | 0.816 (0.799 to 0.833) | 0.804 (0.783 to 0.825) |
| TF-IDF cosine similarity | 0.834 (0.818 to 0.847) | 0.838 (0.814 to 0.857) |
| MLP encoder, dot-product decoder (no graph) | 0.826 (0.810 to 0.844) | 0.855 (0.835 to 0.874) |
| GraphSAGE encoder, dot-product decoder | 0.818 (0.798 to 0.838) | 0.841 (0.821 to 0.863) |

No difference between GraphSAGE and any baseline is significant (AUC differences vs MLP -0.009, p = 0.23;
vs Adamic-Adar +0.002, p = 0.99; vs text cosine -0.016, p = 0.19). On this small graph the text of two articles
predicts whether one cites the other about as well as anything else I tried.

### 3. Title to article retrieval

The query is an article's title; the documents are the article bodies without titles; 99 queries. This is a
proxy task with a known right answer, not a study of real user questions.

| System | MRR (95% CI) | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|---|
| BM25 | 0.658 (0.578 to 0.737) | 0.56 | 0.77 | 0.80 |
| TF-IDF cosine | 0.657 (0.573 to 0.736) | 0.57 | 0.78 | 0.82 |
| BM25 + graph smoothing, weight 0.3 (fixed in advance) | 0.665 (0.584 to 0.742) | 0.57 | 0.78 | 0.80 |

Weights 0.1, 0.5 and 1.0 are in `results/retrieval.json` as a sensitivity check only. BM25 vs TF-IDF: MRR
difference +0.001 (p = 0.75). Graph smoothing vs BM25: +0.007, CI -0.027 to +0.039 (p = 0.35). Graph smoothing
did not measurably help.

### 4. Sanity check of the GraphSAGE code on Cora

Standard Planetoid split (140 train, 1,000 test), 10 seeds, same fixed hyperparameters.

| Model | Test accuracy | 95% CI |
|---|---|---|
| MLP | 56.1% | 55.3 to 56.9 |
| GraphSAGE | 80.5% | 80.1 to 80.8 |

80.5% is close to the 81.5% reported for GCN on this split (Kipf and Welling, 2017), which is the reason to
trust the implementation. It is a different model, so this is a plausibility check, not a replication.

## Limitations

- **Small data.** 99 nodes and 293 edges give wide intervals and little power; "no significant difference"
  does not mean "no difference".
- **One regulation.** Nothing here says how the results transfer to other legal texts.
- **Proxy tasks.** Chapter classification, title retrieval and cross-reference prediction have known answers
  but are not real compliance questions.
- **Chapter labels and graph are related by construction**, because articles mostly cite nearby articles;
  that is a legitimate signal here, but it limits what the +10.7 points say about other graphs.
- **My GraphSAGE was not compared with a reference library implementation.** It was checked against a hand
  calculation and against Cora.
- **Transductive setting:** test articles' features and edges are visible during training (labels are not).
- Parsing of cross-references uses regular expressions; it was checked on known provisions, not against a
  hand-labelled gold set.

## Reproduce

```powershell
py -3.12 -m venv .venv-gg
.\.venv-gg\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q                     # 11 tests
python experiments/exp_classify.py
python experiments/exp_retrieval.py
python experiments/exp_linkpred.py
python experiments/exp_cora.py          # downloads Cora, several minutes on CPU
```

## Credits

GDPR text structure: GDPRtEXT by Harshvardhan J. Pandit et al., CC-BY-4.0.
Cora: Planetoid files by Z. Yang, W. Cohen and R. Salakhutdinov.
