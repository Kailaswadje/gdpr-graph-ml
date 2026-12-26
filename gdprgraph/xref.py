"""Extract article-to-article cross-references from GDPR text.

A reference such as "Articles 12 to 22", "points (a) of Article 6(1)" or "Articles 5, 6, 7 and 9"
becomes edges from the citing article to each cited article. References to other instruments
("Article 29 of Directive 95/46/EC", "Article 16 of the TFEU") are ignored.
"""
import re

_SUB = r"(?:\(\d+\)|\([a-z]\))*"
_NUM = rf"(\d{{1,3}}){_SUB}"
_HEAD = re.compile(rf"\bArticles?\s+{_NUM}")
_NEXT = re.compile(rf"\s*(?:,\s*(?:and\s+|or\s+)?|\s+and\s+|\s+or\s+|\s+to\s+){_NUM}")
_EXTERNAL = re.compile(
    r"^\W*(?:(?:points?|paragraphs?|subparagraphs?)\s*(?:\([a-z0-9]+\)[\s,]*(?:and\s+|or\s+)?)*\s*)?"
    r"of\s+(?:the\s+)?(?:Charter|Treaty|TFEU|Directive|Regulation\s*\((?:EU|EC|Euratom)\)|"
    r"Council|Decision|Protocol|Convention|Framework|Union\s+law|Member\s+State\s+law)",
    re.IGNORECASE,
)


def extract_refs(text, max_article=99):
    """Return the sorted set of GDPR article numbers cited in `text` (self-reference not removed)."""
    refs = set()
    for m in _HEAD.finditer(text):
        numbers = [int(m.group(1))]
        ranges = []          # True if the number was joined with "to"
        pos = m.end()
        while True:
            n = _NEXT.match(text, pos)
            if not n:
                break
            joiner = text[pos:n.start(1)]
            ranges.append(bool(re.search(r"\bto\b", joiner)))
            numbers.append(int(n.group(1)))
            pos = n.end()
        if _EXTERNAL.match(text[pos:pos + 120]):
            continue
        expanded = [numbers[0]]
        for is_range, num in zip(ranges, numbers[1:]):
            if is_range and num > expanded[-1]:
                expanded.extend(range(expanded[-1] + 1, num + 1))
            else:
                expanded.append(num)
        refs.update(n for n in expanded if 1 <= n <= max_article)
    return sorted(refs)


def build_edges(articles):
    """Directed edges (citing, cited) as 0-based indices into `articles`; no self loops."""
    index = {a["number"]: i for i, a in enumerate(articles)}
    edges = set()
    for i, a in enumerate(articles):
        for n in extract_refs(a["text"], max_article=max(index)):
            j = index.get(n)
            if j is not None and j != i:
                edges.add((i, j))
    return sorted(edges)
