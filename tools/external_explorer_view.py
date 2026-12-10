"""Render the collected public data with the original raw explorer's offline UI."""

import json
from collections import defaultdict
from html import escape
from pathlib import Path


TEMPLATE = Path(__file__).parent / "eda_preview/eda_preview_template.html"

TOP_LINKS = """<div class="related" aria-label="관련 자료">
<a href="../../processed/homeshop/홈쇼핑_원천데이터_탐색기.html#overview">내부 원천 탐색기</a>
<a href="수집절차_근거보고서.html">수집 절차·근거 보고서</a></div>"""

STYLE = """
.layout>div, .panels>* {min-width:0}
.brand strong {word-break:keep-all}
.related,.entry-links {display:flex;align-items:center;flex-wrap:wrap;gap:6px 16px}
.related a,.entry-links a,.scroll a {color:var(--accent);text-underline-offset:3px}
.entry-links {margin-top:8px;font-size:13px}
.entry-links:empty {display:none}
.coverage-groups {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));padding:4px 16px 15px;gap:14px}
.coverage-groups section {min-width:0}
.coverage-groups h3 {font-size:13px;color:var(--muted);padding:4px 0 6px;border-bottom:1px solid var(--line)}
.coverage-groups ul {list-style:none;margin:0;padding:0}
.coverage-groups a {display:grid;grid-template-columns:8px minmax(0,1fr);gap:7px;align-items:baseline;padding:5px 2px;text-decoration:none;color:var(--ink);border-bottom:1px solid #e9eff2}
.coverage-groups a:focus-visible,.coverage-groups a:hover {background:#edf6f5}
.coverage-groups a::before {content:"";border-radius:50%;width:7px;height:7px;background:#287d78;align-self:start;margin-top:7px}
.coverage-groups a.no-rows::before {border:1px solid #8494a1;background:transparent}
.coverage-groups b {font-size:13px;font-weight:600;display:block;overflow-wrap:anywhere}
.coverage-groups small {display:block;color:var(--muted);font-size:11px;font-variant-numeric:tabular-nums}
.scroll {max-height:430px;overscroll-behavior:contain}
.scroll td.long-cell {min-width:16em;max-width:38em;white-space:normal;overflow-wrap:anywhere;vertical-align:top}
.scroll td.link-cell {min-width:15em;max-width:29em}
.notes p,.card-head p,.heading p,.field,.grain dd {overflow-wrap:anywhere}
.related a:hover,.entry-links a:hover,.scroll a:hover {color:#063f46}
@media(max-width:1150px){.coverage-groups {grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:620px){.coverage-groups {gap:8px 12px;padding:0 12px 12px}.top {gap:6px}.related {font-size:12px}.scroll td.long-cell {min-width:12em;max-width:21em}.coverage-groups a{padding:6px 0}}
@media(max-width:350px){.coverage-groups {grid-template-columns:minmax(0,1fr)}}
"""

CELL_JS = r"""
        const value = row[key];
        const route = key === current.navigation_column
          ? (current.routes?.[value] || value) : undefined;
        if (typeof value === 'string' && value.length > 38) td.classList.add('long-cell');
        if (route && byKey.has(route)) {
          const link = node('a', value); link.href = '#' + route; td.replaceChildren(link);
        } else if (typeof value === 'string' && value.includes('https://')) {
          const parts = value.split(/(https:\/\/[^\s<>"\]]+)/g);
          td.replaceChildren(...parts.map(part => {
            if (!part.startsWith('https://')) return part;
            const link = node('a', part);
            link.href = part; link.target = '_blank'; link.rel = 'noopener noreferrer';
            return link;
          }));
          td.classList.add('long-cell','link-cell');
        }
"""

LINKS_JS = """
    $('entry-links').replaceChildren(...(current.links || []).map(([label, href]) => {
      const link = node('a', label);
      if (typeof href === 'string' && !href.startsWith('//') &&
          (!/^[a-z][a-z0-9+.-]*:/i.test(href) || href.startsWith('https://'))) {
        link.href = href;
        if (href.startsWith('https://')) {
          link.target = '_blank'; link.rel = 'noopener noreferrer';
        }
      }
      return link;
    }));
"""


def _coverage_figure(entries):
    groups = defaultdict(list)
    for entry in entries:
        if entry.get("kind") == "schema":
            groups[entry["group"]].append(entry)
    if not groups:
        return ""
    parts = ['<section class="card chart" data-overview-figure hidden aria-labelledby="coverage-title">',
             '<div class="card-head"><h2 id="coverage-title">테이블별 외부 데이터 확보 현황</h2>',
             '<p>각 테이블의 외부 행 수와 값이 한 번이라도 있는 컬럼 수를 표시했다. 테이블을 선택하면 컬럼별 건수와 실제 행을 볼 수 있다.</p></div>',
             '<div class="coverage-groups">']
    for group, members in groups.items():
        parts.append(f'<section><h3>{escape(group)}</h3><ul>')
        for item in members:
            count = item["row_count"]
            state = "" if count else ' class="no-rows"'
            key, title = escape(item["key"], quote=True), escape(item["title"])
            parts.append(
                f'<li><a href="#{key}" title="{key}"{state}><span><b>{title}</b>'
                f'<small>{count:,}행 · 컬럼 {item["filled"]}/{len(item["schema"])}</small></span></a></li>'
            )
        parts.append('</ul></section>')
    parts.append('</div></section>')
    return "".join(parts)


def render(entries: list) -> str:
    html = TEMPLATE.read_text(encoding="utf-8")
    # Keep the reference explorer unchanged. Fail if its integration points move.
    nav_start = html.index("        if (key === current.navigation_column")
    nav_end = html.index("        tr.append(td);", nav_start)
    html = html[:nav_start] + CELL_JS + html[nav_end:]
    terms_start = html.index("  const terms = ")
    terms_end = html.index("  let current", terms_start)
    html = html[:terms_start] + "  const terms = {}, labels = {};\n" + html[terms_end:]
    changes = [
        ("프로모션 데이터 탐색기", "홈쇼핑 외부 데이터 탐색기"),
        ("프로모션 시뮬레이터", "홈쇼핑 외부 데이터"),
        ("<span>세븐일레븐 · 2025 POS 실습</span>", TOP_LINKS),
        ("<!-- overview-figure -->", _coverage_figure(entries)),
        ('<section class="card notes"', '<!-- external-all-rows -->\n      <section class="card notes"'),
        ("</style>", STYLE + "\n</style>"),
        ('<p id="summary"></p>', '<p id="summary"></p><div class="entry-links" id="entry-links"></div>'),
        ("$('summary').textContent =", LINKS_JS + "    $('summary').textContent ="),
        ("current.key === 'overview' ? '탐색 항목' : '기준 파일 행 수'",
         "current.metric_label || (current.key === 'overview' ? '대응 테이블' : '외부 데이터 행 수')"),
        ("raw ? '집계표 보기' : '원본 행 미리보기'",
         "raw ? (current.view_back_label || '집계표 보기') : (current.view_toggle_label || '실제 행 보기')"),
        ("'조건에 맞는 행이 없습니다.'",
         "(!view.rows.length && view === current.preview) ? '이 테이블의 외부 데이터는 0행입니다.' : '조건에 맞는 행이 없습니다.'"),
        ("if (typeof value === 'number') return",
         "if (typeof value === 'number' && /(?:^|_)(?:id|seq|no|code)$|(?:아이디|코드|번호|키|ID|연도)$/i.test(column || '')) return String(value);\n"
         "    if (typeof value === 'object') return JSON.stringify(value);\n"
         "    if (typeof value === 'number') return"),
        ("EDA에서 볼 것", "해석 기준과 검증 결과"),
        ("예: 2+1, 2025-05", "업체·상품·코드 검색"),
        ("거래·행사·상품 자료에서 개시 사건과 대조군 진단까지 살펴봅니다.", "수집한 자료와 내부 스키마의 대응 범위를 확인한다."),
        ("저장된 EDA 집계 및 진단 결과", "외부 수집 자료를 기준으로 집계했다."),
    ]
    for original, revised in changes:
        if html.count(original) != 1:
            raise ValueError(f"원천 탐색기 템플릿 변경 확인 필요: {original}")
        html = html.replace(original, revised, 1)
    payload = json.dumps(entries, ensure_ascii=False, default=str, allow_nan=False,
                         separators=(",", ":")).replace("<", "\\u003c").replace("&", "\\u0026")
    return html.replace("__EDA_PAYLOAD__", payload, 1)
