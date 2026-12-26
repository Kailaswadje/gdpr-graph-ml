import collections

from gdprgraph.data import parse_gdpr, chapter_labels
from gdprgraph.xref import build_edges, extract_refs


def test_structure_matches_the_regulation():
    arts = parse_gdpr()
    assert [a["number"] for a in arts] == list(range(1, 100))      # 99 articles
    y, order = chapter_labels(arts)
    assert order == ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"]
    counts = collections.Counter(a["chapter"] for a in arts)
    assert counts["I"] == 4 and counts["X"] == 2 and counts["IV"] == 20
    assert all(len(a["text"]) > 100 for a in arts)


def test_extract_refs_lists_ranges_and_subparagraphs():
    assert extract_refs("Articles 5, 6, 7 and 9") == [5, 6, 7, 9]
    assert extract_refs("Articles 12 to 22") == list(range(12, 23))
    assert extract_refs("point (a) of Article 6(1), or point (a) of Article 9(2)") == [6, 9]
    assert extract_refs("pursuant to Articles 8, 11, 25 to 39 and 42 and 43") == [8, 11, *range(25, 40), 42, 43]


def test_extract_refs_ignores_other_instruments():
    assert extract_refs("Article 8(1) of the Charter of Fundamental Rights") == []
    assert extract_refs("established by Article 29 of Directive 95/46/EC") == []
    assert extract_refs("Articles 13 and 14 of Directive (EU) 2016/680") == []
    mixed = "Article 9(2)(a) and Articles 12 to 22 and Article 29 of Directive 95/46/EC"
    assert extract_refs(mixed) == [9, *range(12, 23)]


def test_graph_edges_against_known_provisions():
    arts = parse_gdpr()
    edges = build_edges(arts)
    out = collections.defaultdict(set)
    for i, j in edges:
        out[arts[i]["number"]].add(arts[j]["number"])
    assert all(i != j for i, j in edges)
    assert out[17] >= {6, 9, 21}                 # erasure cites consent grounds, special categories, objection
    assert out[83] >= {5, 6, 7, 9} | set(range(12, 23)) | set(range(44, 50))   # fines cite these obligations
    assert out[94] == set()                      # only mentions Directive 95/46/EC
    assert len(edges) == 322
