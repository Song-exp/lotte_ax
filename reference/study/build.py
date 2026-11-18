"""조각 11개를 template.html에 끼워 reference/선행연구_스터디.html을 만든다.

실행: python -I reference/study/build.py
"""
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
KATEX_JS = HERE / "vendor" / "katex.min.js"   # KaTeX 0.16.22, MIT

GROUPS = [
    ("0", "⓪ 기본지식", ["K0", "K1", "K2", "K3", "K4", "K5", "K6", "K7"]),
    ("1", "① 순수효과 식별 (DiD)", ["C7", "C2", "C6", "C1"]),
    ("2", "② 처치 유형 · 다중·연속 처치", ["D1", "C3", "R1"]),
    ("3", "③ 수익 · 최적화 · 잠식", ["P4", "P1", "P2"]),
    ("4", "④ 기준 수요 예측", ["F1"]),
]

TEX_RE = re.compile(r'<(span|div) class="(tex[^"]*)" data-tex="([^"]*)">.*?</\1>', re.S)
ART_RE = re.compile(r'<article\s[^>]*data-id="([A-Z]\d)"[^>]*data-title="([^"]*)"')


def normalize_tex(frag: str) -> str:
    """수식 요소의 본문을 data-tex 원문으로 통일한다 (렌더 전 대체 텍스트)."""
    def rep(m):
        tag, cls, tex = m.groups()
        return f'<{tag} class="{cls}" data-tex="{tex}">{html.escape(html.unescape(tex), quote=False)}</{tag}>'
    return TEX_RE.sub(rep, frag)


def build(content_dir: Path, template: Path, out: Path) -> None:
    frags, titles = {}, {}
    for _, _, ids in GROUPS:
        for pid in ids:
            text = (content_dir / f"{pid}.html").read_text(encoding="utf-8").strip()
            m = ART_RE.search(text)
            if not m or m.group(1) != pid:
                raise ValueError(f"{pid}: article data-id 불일치")
            titles[pid] = html.unescape(m.group(2))
            frags[pid] = normalize_tex(text)

    nav = []
    for gid, gtitle, ids in GROUPS:
        nav.append(f'<div class="nav-group" data-group="{gid}"><div class="nav-group-title">{html.escape(gtitle)}</div>')
        for pid in ids:
            nav.append(f'<a class="nav-item" data-target="{pid}" href="#{pid}">'
                       f'<span class="nav-id">{pid}</span><span class="nav-title">{html.escape(titles[pid])}</span></a>')
        nav.append('</div>')

    order = [pid for _, _, ids in GROUPS for pid in ids]
    articles = "\n".join(frags[p] for p in order)
    # "원래대로"용 원본: JSON으로 넣어 본문 article과 섞이지 않게 한다
    originals = json.dumps(frags, ensure_ascii=False).replace("</", "<\\/")

    # KaTeX JS를 파일 안에 넣는다: CDN이 막힌 환경(오프라인·뷰어)에서도 수식이 그려지게
    katex_js = KATEX_JS.read_text(encoding="utf-8").replace("</script", "<\\/script")

    page = template.read_text(encoding="utf-8")
    for marker in ("<!--NAV-->", "<!--ARTICLES-->", "/*ORIGINALS*/", "/*KATEX*/"):
        if page.count(marker) != 1:
            raise ValueError(f"template에 {marker}가 정확히 1개 있어야 함")
    page = (page.replace("<!--NAV-->", "\n".join(nav))
                .replace("/*ORIGINALS*/", originals)
                .replace("<!--ARTICLES-->", articles)
                .replace("/*KATEX*/", katex_js))   # 마지막: KaTeX 본문 안은 다시 치환하지 않음
    out.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    out = HERE.parent / "선행연구_스터디.html"
    build(HERE / "content", HERE / "template.html", out)
    print(f"wrote {out}")
