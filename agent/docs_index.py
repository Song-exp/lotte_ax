"""Answers method questions from the project documents (docs/에이전트_구조_검토.md 3.5), without embeddings.

The documents are cut into sections. The LLM picks sections from the list of headings (keyword scoring when it
cannot), and the server quotes them as written, together with any correction the review recorded for that place:
the original records are not edited after the review, so a quoted passage may hold a conclusion that was overturned.
"""

import re
from pathlib import Path

from agent.payload import ROOT

DOCS = ROOT / "docs"
REVIEW = "실험_검토기록.md"
REVIEWED = (REVIEW, "본선_분석계획.md", "홈쇼핑_전이_재보정.md")      # written after the review: listed first
ALIASES = {"작업현황": "작업현황.md", "실험결과 기록": "실험결과_기록.md", "소비자 인터뷰 인사이트": "소비자인터뷰_인사이트.md"}
DEFAULT_ORIGINAL = "실험결과_기록.md"       # the review tables name only a chapter when they mean this record
HEADING = re.compile(r"^(#{2,3})\s+(.*)$")
NUMBER = re.compile(r"^(\d+(?:\.\d+)*)")
CHAPTER = re.compile(r"\d+(?:\.\d+)+|\d+(?=장)")
WORD = re.compile(r"[가-힣A-Za-z0-9+]{2,}")
QUOTE_LIMIT = 1500


class Index:
    def __init__(self, folder: Path):
        self.sections = []
        for doc, path in enumerate(sorted(folder.glob("*.md"))):
            current = None
            for line in path.read_text(encoding="utf-8").splitlines():
                match = HEADING.match(line)
                if match:
                    heading = match.group(2).strip()
                    number = NUMBER.match(heading)
                    current = {"id": f"d{doc}s{len(self.sections)}", "file": path.name, "doc": path.stem.replace("_", " "),
                               "heading": heading, "number": number.group(1) if number else None, "lines": []}
                    self.sections.append(current)
                elif current is not None:
                    current["lines"].append(line)
        for section in self.sections:
            section["text"] = "\n".join(section.pop("lines")).strip()
        self.sections = [section for section in self.sections if section["text"]]
        self.by_id = {section["id"]: section for section in self.sections}
        self.corrections = _corrections(folder / REVIEW)
        ordered = sorted(self.sections, key=lambda section: section["file"] not in REVIEWED)
        self.catalog = [f"{section['id']} | {section['doc']} | {section['heading']}" for section in ordered]

    def corrections_for(self, section: dict) -> list[dict]:
        number = section["number"]
        return [{"was": row["was"], "now": row["now"]} for row in self.corrections
                if number and any(file == section["file"] and (number == ref or number.startswith(ref + ".") or ref.startswith(number + "."))
                                  for file, ref in row["places"])]

    def by_keywords(self, query: str, limit: int) -> list[dict]:
        words = WORD.findall(query)
        scored = [(sum(3 * section["heading"].count(word) + section["text"].count(word) for word in words), section)
                  for section in self.sections]
        scored.sort(key=lambda pair: (-pair[0], pair[1]["file"] not in REVIEWED))
        return [section for score, section in scored[:limit] if score > 0]

    def answer(self, query: str, ids: list[str] | None = None, limit: int = 3) -> dict:
        """Up to `limit` sections quoted as written. `ids` are the LLM's picks; unknown ids are dropped."""
        picked = [self.by_id[i] for i in dict.fromkeys(ids or []) if i in self.by_id][:limit]
        how = "llm" if picked else "keyword"
        quotes = [{"id": section["id"], "doc": section["doc"], "heading": section["heading"],
                   "text": section["text"][:QUOTE_LIMIT], "truncated": len(section["text"]) > QUOTE_LIMIT,
                   "corrections": self.corrections_for(section)}
                  for section in picked or self.by_keywords(query, limit)]
        return {"quotes": quotes, "picked_by": how}


def _corrections(review: Path) -> list[dict]:
    """Rows of the review's "고쳐 읽기" tables: where the original says something, and how to read it now."""
    rows, inside = [], False
    if not review.exists():
        return rows
    for line in review.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")] if line.lstrip().startswith("|") else None
        if cells is None:
            inside = False
        elif "고쳐 읽기" in cells and len(cells) == 3:
            inside = True
        elif inside and len(cells) == 3 and not set(cells[0]) <= set("-: "):
            places = []
            for part in cells[0].split(","):
                file = next((name for alias, name in ALIASES.items() if alias in part), DEFAULT_ORIGINAL)
                places += [(file, ref) for ref in CHAPTER.findall(part)]
            rows.append({"places": places, "was": cells[1], "now": cells[2]})
    return rows


_loaded: dict[str, tuple[tuple, Index]] = {}


def load(folder: Path = DOCS) -> Index:
    """The index of `folder`, rebuilt whenever a document changes."""
    stamp = tuple(sorted((path.name, path.stat().st_mtime_ns) for path in folder.glob("*.md")))
    cached = _loaded.get(str(folder))
    if cached is None or cached[0] != stamp:
        cached = _loaded[str(folder)] = (stamp, Index(folder))
    return cached[1]
