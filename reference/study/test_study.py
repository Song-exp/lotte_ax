"""선행연구 스터디 HTML 검사: python -I reference/study/test_study.py"""
import re
import sys
import unittest
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTENT = HERE / "content"
OUT = HERE.parent / "선행연구_스터디.html"

IDS = {"C1": "1", "C2": "1", "C6": "1", "C7": "1",
       "D1": "2", "C3": "2", "R1": "2",
       "P4": "3", "P1": "3", "P2": "3",
       "F1": "4"}
CONCEPT_IDS = ["K0", "K1", "K2", "K3", "K4", "K5", "K6", "K7"]   # ⓪ 기본지식
REQUIRED = ["meta", "problem", "data", "method", "findings", "limits", "links"]
ORDER = ["meta", "problem", "data", "method", "example", "findings", "limits", "links"]
GIST_RE = re.compile(r'<p class="byline">.*?</p>\n<div class="gist"><p class="gist-label">한눈에 — 이 논문은</p>\n<p>(.+?)</p></div>', re.S)
BANNED = ["우리 프로젝트", "편의점", "본선", "연습 데이터", "방법론_확정"]


class Frag(HTMLParser):
    def __init__(self):
        super().__init__()
        self.articles = []
        self.sections = []
        self.cur = None
        self.depth = 0
        self.text = {}
        self.hrefs = {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "article":
            self.articles.append(a)
        if tag == "section" and "data-sec" in a:
            self.cur = a["data-sec"]
            self.sections.append(self.cur)
            self.depth = 0
        elif tag == "section" and self.cur:
            self.depth += 1
        if self.cur and tag == "a" and a.get("href"):
            self.hrefs.setdefault(self.cur, []).append(a["href"])
        if self.cur and tag in ("span", "div") and a.get("data-tex"):
            self.text[self.cur] = self.text.get(self.cur, "") + a["data-tex"]

    def handle_endtag(self, tag):
        if tag == "section" and self.cur:
            if self.depth == 0:
                self.cur = None
            else:
                self.depth -= 1

    def handle_data(self, data):
        if self.cur:
            self.text[self.cur] = self.text.get(self.cur, "") + data


def parse(path):
    p = Frag()
    p.feed(path.read_text(encoding="utf-8"))
    return p


class TestContent(unittest.TestCase):
    def test_content_fragments(self):
        for pid, group in IDS.items():
            with self.subTest(pid=pid):
                f = CONTENT / f"{pid}.html"
                self.assertTrue(f.exists(), f"{f} 없음")
                p = parse(f)
                self.assertEqual(len(p.articles), 1)
                art = p.articles[0]
                self.assertEqual(art.get("data-id"), pid)
                self.assertEqual(art.get("data-group"), group)
                self.assertTrue(art.get("data-title"))
                for s in REQUIRED:
                    self.assertIn(s, p.sections, f"{pid}: {s} 섹션 없음")
                self.assertEqual(p.sections, [s for s in ORDER if s in p.sections],
                                 f"{pid}: 섹션 순서 {p.sections}")
                self.assertEqual(len(p.sections), len(set(p.sections)))
                self.assertGreaterEqual(len(p.hrefs.get("links", [])), 1)
                for sec, txt in p.text.items():
                    if sec == "links":
                        continue
                    for w in BANNED:
                        self.assertNotIn(w, txt, f"{pid}/{sec}: 금지어 '{w}'")

    def test_gist(self):
        # 논문 맨 위(byline 바로 아래)에 '한눈에' 세 문장 내외 정리
        for pid in IDS:
            with self.subTest(pid=pid):
                text = (CONTENT / f"{pid}.html").read_text(encoding="utf-8")
                self.assertEqual(text.count('class="gist"'), 1, f"{pid}: gist 상자")
                m = GIST_RE.search(text)
                self.assertTrue(m, f"{pid}: gist가 byline 바로 아래에 없음")
                n = len(re.findall(r"다\.", m.group(1)))   # 문장 끝 "~다."
                self.assertTrue(2 <= n <= 4, f"{pid}: 문장 수 {n}")
                self.assertLess(text.index('class="gist"'), text.index('data-sec="problem"'))

    def test_details_markup(self):
        # 원문 세부 접는 상자는 정해진 마크업만 쓴다
        for pid in IDS:
            with self.subTest(pid=pid):
                text = (CONTENT / f"{pid}.html").read_text(encoding="utf-8")
                self.assertEqual(text.count("<details"),
                                 text.count('<details class="src-detail"><summary>원문 세부</summary>'),
                                 f"{pid}: details 마크업")
                self.assertEqual(text.count("<details"), text.count("</details>"))


class TestConcepts(unittest.TestCase):
    def test_concept_pages(self):
        for pid in CONCEPT_IDS:
            with self.subTest(pid=pid):
                f = CONTENT / f"{pid}.html"
                self.assertTrue(f.exists(), f"{f} 없음")
                p = parse(f)
                self.assertEqual(len(p.articles), 1)
                art = p.articles[0]
                self.assertEqual(art.get("data-id"), pid)
                self.assertEqual(art.get("data-group"), "0")
                self.assertTrue(art.get("data-title"))
                secs = p.sections
                self.assertEqual(secs[:2], ["meta", "summary"], f"{pid}: {secs[:2]}")
                self.assertEqual(secs[-1], "links")
                body = secs[2:-1]
                self.assertGreaterEqual(len(body), 2, f"{pid}: 개념 절이 2개 미만")
                self.assertTrue(all(s.startswith("c-") for s in body), f"{pid}: {body}")
                self.assertEqual(len(secs), len(set(secs)))
                # 개념이 나오는 논문 페이지로 가는 링크가 있어야 함
                hrefs = sum(p.hrefs.values(), [])
                self.assertTrue(any(re.fullmatch(r"#[A-Z]\d", h) for h in hrefs), f"{pid}: 논문 링크 없음")
                for sec, txt in p.text.items():
                    if sec == "links":
                        continue
                    for w in BANNED:
                        self.assertNotIn(w, txt, f"{pid}/{sec}: 금지어 '{w}'")


class TestBuild(unittest.TestCase):
    def test_build(self):
        sys.path.insert(0, str(HERE))
        import build
        build.build(CONTENT, HERE / "template.html", OUT)
        html = OUT.read_text(encoding="utf-8")
        ids = re.findall(r'<article[^>]*data-id="([A-Z]\d)"', html)
        self.assertEqual(sorted(ids), sorted(list(IDS) + CONCEPT_IDS))
        nav = re.findall(r'<a[^>]*class="nav-item"[^>]*data-target="([A-Z]\d)"', html)
        self.assertEqual(nav[:len(CONCEPT_IDS)], CONCEPT_IDS)   # ⓪이 맨 위
        self.assertEqual(sorted(nav), sorted(list(IDS) + CONCEPT_IDS))
        groups = ["⓪ 기본지식", "① 순수효과 식별", "② 처치 유형", "③ 수익", "④ 기준 수요"]
        pos = [html.find(g) for g in groups]
        self.assertTrue(all(x >= 0 for x in pos), pos)
        self.assertEqual(pos, sorted(pos), "그룹 순서")
        # KaTeX JS는 파일 안에 들어 있어야 함 (CDN이 막혀도 수식이 그려지도록)
        self.assertIn('version:"0.16.22"', html)
        self.assertNotIn("katex.min.js\"></script>", html)
        self.assertNotIn("/*KATEX*/", html)
        self.assertIn('href="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/katex.min.css"', html)
        self.assertIn('"mathml"', html)   # 스타일시트가 없으면 MathML로 그림
        self.assertNotIn("<!--ARTICLES-->", html)
        for el in ('id="anno-add"', 'id="anno-pop"', 'id="anno-pop-body"', 'id="anno-img"', 'id="anno-del"'):
            self.assertIn(el, html)  # 단어 메모 UI
        self.assertNotIn("<!--NAV-->", html)
        self.assertIn("details.src-detail", html)   # 원문 세부 상자 스타일
        self.assertIn("lockSummary", html)          # 편집 중 summary 잠금
        # 원본이 바뀌면 저장본을 덮어쓰지 않고 알리고, 메모를 옮길 수 있어야 함
        for el in ('id="update-bar"', 'id="update-apply"', 'id="update-keep"', 'id="update-undo"'):
            self.assertIn(el, html)
        self.assertIn("base: base", html)           # 자동 저장본에 원본 버전 기록
        self.assertIn("function migrateArticle", html)


if __name__ == "__main__":
    unittest.main(verbosity=1)
