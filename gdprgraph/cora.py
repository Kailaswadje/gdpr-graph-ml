"""Cora citation benchmark (Planetoid split) loaded from the original Planetoid files on GitHub.
Used only as a sanity check that the GraphSAGE implementation behaves like published GNNs."""
import hashlib
import os
import pickle
import urllib.request

import numpy as np
import scipy.sparse as sp

BASE = "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data/"
NAMES = ["x", "y", "tx", "ty", "allx", "ally", "graph", "test.index"]
EXPECTED_SHA256 = {
    "x": "23cfa55d91c6f624233f5eb7b6e3f141f1bd2b2ae39608a63cf5d084bb27baab",
    "y": "94465c14eb53e04ca262198dcbb2521ee8af60fb3f3d546cd6ca24a511b0e7d1",
    "tx": "b9afbaa4a400df991f6f02ef677e1e44da55ffc04801fd02f9e673987829226a",
    "ty": "41f5ac76596a1699cc33f53084a2419e92961c42bb75f36fc38e616d348532ad",
    "allx": "9419ba2f26f5c35243db64aba110e0f35a04851609e0dc5433450676ca6b8543",
    "ally": "2b998f5cc7fedc86e7f97ca2498f47a1ffc1462c29e2d578b23bf3f62b6e7d71",
    "graph": "58f13302f39dde8852dad6fe6d15b89b077b6d7f837626bce671ef80344b383d",
    "test.index": "297ce89af2b51a6a194181c7dbe1796c6a1cf9cd9349a88383b1b1e227867875"
}

CORA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cora")


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("scipy.sparse.") and not module.startswith("scipy.sparse._"):
            module = "scipy.sparse._" + module.split(".")[-1]
        return super().find_class(module, name)


def _load(name):
    path = os.path.join(CORA_DIR, f"ind.cora.{name}")
    if name == "test.index":
        return [int(line) for line in open(path)]
    with open(path, "rb") as f:
        return _Unpickler(f, encoding="latin1").load()


def sha256_of(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def fetch(expected=EXPECTED_SHA256):
    os.makedirs(CORA_DIR, exist_ok=True)
    got = {}
    for n in NAMES:
        path = os.path.join(CORA_DIR, f"ind.cora.{n}")
        if not os.path.exists(path):
            urllib.request.urlretrieve(BASE + f"ind.cora.{n}", path)
        got[n] = sha256_of(path)
    if expected:
        bad = [n for n in NAMES if expected.get(n) != got[n]]
        if bad:
            raise RuntimeError(f"checksum mismatch for {bad}")
    return got


def load_cora():
    x, y, tx, ty, allx, ally, graph = (_load(n) for n in ["x", "y", "tx", "ty", "allx", "ally", "graph"])
    test_idx = _load("test.index")
    test_range = np.sort(test_idx)
    feats = sp.vstack((allx, tx)).tolil()
    feats[test_idx, :] = feats[test_range, :]
    labels = np.vstack((ally, ty))
    labels[test_idx, :] = labels[test_range, :]
    n = feats.shape[0]
    a = np.zeros((n, n), dtype=np.float32)
    for i, nbrs in graph.items():
        for j in nbrs:
            if i != j:
                a[i, j] = a[j, i] = 1.0
    f = np.asarray(feats.todense(), dtype=np.float32)
    f = f / np.maximum(f.sum(axis=1, keepdims=True), 1.0)
    return {
        "x": f, "adj": a, "y": labels.argmax(1),
        "train": list(range(y.shape[0])),
        "val": list(range(y.shape[0], y.shape[0] + 500)),
        "test": test_range.tolist(),
    }
