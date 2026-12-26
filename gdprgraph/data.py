"""Load the GDPR text (GDPRtEXT JSON, CC-BY-4.0) and turn it into one record per article."""
import json
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
GDPR_PATH = os.path.join(DATA_DIR, "gdpr.json")


def _collect_text(node):
    """All text under an article node (points, text blocks, sub-points), in reading order."""
    parts = []
    if isinstance(node, dict):
        if node.get("text"):
            parts.append(node["text"])
        for key in ("subpoints", "contents"):
            for child in node.get(key, []) or []:
                parts.extend(_collect_text(child))
    elif isinstance(node, list):
        for child in node:
            parts.extend(_collect_text(child))
    return parts


def _articles_in(node, chapter, section, out):
    for child in node.get("contents", []):
        if child["type"] == "article":
            out.append({
                "number": int(child["number"]),
                "title": child["title"],
                "chapter": chapter,
                "section": section,
                "text": " ".join(_collect_text(child)),
            })
        elif child["type"] == "section":
            _articles_in(child, chapter, child["number"], out)


def parse_gdpr(path=GDPR_PATH):
    """Return a list of article dicts sorted by article number."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    articles = []
    for ch in raw["chapters"]:
        _articles_in(ch, ch["number"], None, articles)
    articles.sort(key=lambda a: a["number"])
    return articles


def chapter_labels(articles):
    """Map chapter numerals (I..XI) to class ids 0..10 in order of appearance."""
    order = []
    for a in articles:
        if a["chapter"] not in order:
            order.append(a["chapter"])
    ids = {c: i for i, c in enumerate(order)}
    return [ids[a["chapter"]] for a in articles], order
