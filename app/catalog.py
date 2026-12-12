import json
import re
from pathlib import Path

from app.config import CATALOG_PATH

ROOT = Path(__file__).resolve().parent.parent

KEY_TO_CODE = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}

# alias (lowercase) -> exact catalog name
ALIASES = {
    "opq32r": "Occupational Personality Questionnaire OPQ32r",
    "opq": "Occupational Personality Questionnaire OPQ32r",
    "g+": "SHL Verify Interactive G+",
    "verify g+": "SHL Verify Interactive G+",
    "gsa": "Global Skills Assessment",
    "dsi": "Dependability and Safety Instrument (DSI)",
}

with open(ROOT / CATALOG_PATH, encoding="utf-8") as f:
    ITEMS = {it["link"]: it for it in json.load(f)}  # url -> item; URL is the identity

_by_name = {it["name"].lower(): url for url, it in ITEMS.items()}
if len(_by_name) != len(ITEMS):
    raise RuntimeError("duplicate catalog names")

# (lowercase phrase, url), longest phrase first so longer names win over aliases/substrings
_PHRASES = {n: u for n, u in _by_name.items()}
for _alias, _name in ALIASES.items():
    if _name.lower() not in _by_name:
        raise RuntimeError(f"alias target missing from catalog: {_name!r}")
    _PHRASES.setdefault(_alias, _by_name[_name.lower()])
_PATTERNS = [
    (re.compile(r"(?<![\w+])" + re.escape(p) + r"(?![\w+])", re.I), u)
    for p, u in sorted(_PHRASES.items(), key=lambda x: -len(x[0]))
]


def test_type(item) -> str:
    return ", ".join(sorted({KEY_TO_CODE[k] for k in item.get("keys", [])}))


def card_text(item) -> str:
    parts = [
        f"Name: {item['name']}",
        f"Test type: {', '.join(item.get('keys', []))}",
    ]
    if item.get("job_levels"):
        parts.append(f"Job levels: {', '.join(item['job_levels'])}")
    if item.get("duration"):
        parts.append(f"Duration: {item['duration']}")
    if item.get("languages"):
        parts.append(f"Languages: {', '.join(item['languages'][:8])}")
    parts.append(f"Description: {item.get('description', '')}")
    return "\n".join(parts)


def find_mentioned(text: str) -> list[str]:
    """URLs of catalog items named in text, in order of appearance; longer names claim their span first."""
    taken: list[tuple[int, int]] = []
    hits: list[tuple[int, str]] = []
    for pat, url in _PATTERNS:
        for m in pat.finditer(text):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            hits.append((m.start(), url))
    out: list[str] = []
    for _, url in sorted(hits):
        if url not in out:
            out.append(url)
    return out


if __name__ == "__main__":
    n = lambda t: [ITEMS[u]["name"] for u in find_mentioned(t)]
    assert n("use the OPQ32r please") == ["Occupational Personality Questionnaire OPQ32r"]
    assert n("OPQ MQ Sales Report") == ["OPQ MQ Sales Report"]
    assert n("drop the opq, keep Verify G+ and gsa") == [
        "Occupational Personality Questionnaire OPQ32r", "SHL Verify Interactive G+", "Global Skills Assessment"]
    assert n("DSI and Global Skills Development Report") == [
        "Dependability and Safety Instrument (DSI)", "Global Skills Development Report"]
    assert test_type(ITEMS[_by_name["global skills assessment"]]) == "C, K"
    print("catalog ok", len(ITEMS))
