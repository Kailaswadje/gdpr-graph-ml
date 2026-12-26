import json
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gdprgraph.data import parse_gdpr, chapter_labels
from gdprgraph.xref import build_edges
from gdprgraph.graph import symmetric_adjacency, mean_normalise
from gdprgraph import text

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def load_gdpr():
    articles = parse_gdpr()
    y, chapters = chapter_labels(articles)
    edges = build_edges(articles)
    a = symmetric_adjacency(len(articles), edges)
    return articles, y, chapters, edges, a


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=2)
