"""Text preparation. Digits are removed so article numbers cannot leak the chapter or the graph."""
import re

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS


def clean(text):
    return re.sub(r"\d+", " ", text)


def node_documents(articles, with_title=True):
    return [clean((a["title"] + ". " if with_title else "") + a["text"]) for a in articles]


def tfidf_matrix(docs):
    """TF-IDF fitted on all documents without labels (transductive, label-free)."""
    vec = TfidfVectorizer(lowercase=True, stop_words="english", min_df=2, sublinear_tf=True)
    return vec.fit_transform(docs)


def svd_features(tfidf, dim=64, seed=0):
    dim = min(dim, tfidf.shape[1] - 1, tfidf.shape[0] - 1)
    z = TruncatedSVD(n_components=dim, random_state=seed).fit_transform(tfidf)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    return (z / np.maximum(norms, 1e-12)).astype(np.float32)


def tokenize(text):
    return [t for t in re.findall(r"[a-z]{2,}", clean(text).lower()) if t not in ENGLISH_STOP_WORDS]
