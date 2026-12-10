"""Render the collection methods and row-level evidence into an offline HTML report."""

import csv
import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import pyarrow.parquet as pq

from public_collection_evidence import render_evidence

ROOT = Path(__file__).resolve().parents[1] / "data/external/public_202311_202610"
OUT = ROOT / "수집절차_근거보고서.html"
TEMPLATE = Path(__file__).with_name("public_collection_report_template.html")

# Display order groups sources by measurement, independently of filename sorting.
SOURCES = {
    "schedule_archive": ("편성", "LNK 일별 편성표", "공개 일별 표에서 방송사·분 단위 시각·상품·표시가격을 추출했다. 상담·렌탈은 가격 공란으로 보관했다."),
    "schedule_recent": ("편성", "10개 채널 편성 스냅숏", "고정된 Git 커밋의 채널별 월간 JSON에서 방송 시각과 편성 상품을 읽었다. 상품 링크와 원본 배열 위치를 보존했다."),
    "ayaan_schedule": ("편성", "Ayaan Life 편성표", "사이트맵에서 날짜가 있는 편성 글을 찾고 본문에 명시된 채널·상품·일시를 추출했다."),
    "ayaan_developer_schedule": ("편성", "Ayaan Developer 편성표", "식품 등 카테고리별 편성 글의 본문 날짜와 제목 날짜를 대조했다."),
    "mr_gicheon_schedule": ("편성", "미스터 기천 편성표", "잡화·뷰티 등의 판매 상품과 게시 시각을 수집했다. 같은 게시물 안에서 반복되는 동일 표시를 한 번 남겼다."),
    "hmall_rank_schedule": ("편성", "현대홈쇼핑 공개 랭킹", "날짜별 페이지에서 당일 날짜와 채널을 확인한 상품만 추출했다. 랭킹과 구매지수는 원문 값으로 보관했다."),
    "hsmoa_products": ("편성", "홈쇼핑모아 상품 페이지", "페이지에 표시된 과거 방송일·시작·종료 시각을 확인했다. 현재 표시가격과 후기는 별도의 수집 시점 값이다."),
    "recent_reported_sales": ("거래액 추정", "라방바 방송 거래액", "공개 스냅숏에서 회사와 금액이 확인된 방송·상품 시간구간을 추출했다. 원래 금액과 보고서 주소를 보존했다."),
    "home": ("홈쇼핑 발표", "편성 발표·상품 카탈로그", "회사·공급사 보도자료, 회사 발표 인용 기사 및 롯데 B2B 상품 카탈로그에서 방송·상품·행사를 확인했다."),
    "sales_episodes": ("홈쇼핑 발표", "방송 회차별 판매 성과", "회사·공급사 발표 회차 10건과 외부 분석업체의 온라인 방송 추정 2건을 보관했다."),
    "commerce": ("이커머스", "공식 온라인 행사", "기업 뉴스룸에서 행사명과 명시된 적용 기간을 확인했다. 보도일과 행사일을 따로 보관했다."),
    "commerce_extra": ("이커머스", "추가 확인한 온라인 행사", "쿠팡·네이버 행사 원문을 추가 확인하고 기존 데이터와 겹치는 기사 주소를 제외했다."),
    "commerce_public_offers": ("이커머스", "11번가 상품 광고가격", "공식 기사 본문의 상품명과 인접한 단일 가격을 추출했다. 시작가·가격대와 확정 표시액을 구분했다."),
    "commerce_coupon_terms": ("이커머스", "정액 쿠폰 조건", "발급·적용 기간, 최소 구매액 및 할인액이 명시된 조건 한 개를 한 행에 기록했다."),
    "commerce_campaign_metrics": ("이커머스", "행사 성과 발표", "공식 발표에 명시된 기간·대상·지표·숫자·단위와 ‘이상’·‘초과’ 등의 표현을 보존했다."),
    "commerce_press_index": ("이커머스", "공식 보도자료 목록", "11번가·네이버의 기사 제목, 발표일과 링크를 색인화했다. 동일 기사에서 여러 행사·상품·성과가 나올 수 있다."),
    "financial": ("공시·IR", "공시·IR·실적 발표", "기업·사업부·채널 및 회계 기간별로 매출·취급고·거래액을 읽고 원화·달러를 구분했다."),
    "youtube": ("소셜·행사", "공식 유튜브 영상", "공식 채널 영상 표본의 게시일을 원문 또는 검색 색인으로 확인했다. 원문과 색인 확인 경로를 따로 기록했다."),
    "instagram": ("소셜·행사", "쿠팡 공식 인스타그램", "원문 페이지의 Open Graph 메타데이터에서 공식 계정과 표시 날짜를 확인했다."),
    "social_events": ("소셜·행사", "GS SHOP 공식 행사·인스타그램", "공식 이벤트 페이지 4건과 인스타그램 원문 1건에서 참여 조건, 기간, 경품을 확인했다."),
}
COMPANIES = ["롯데홈쇼핑", "CJ온스타일", "GS SHOP", "현대홈쇼핑", "NS홈쇼핑", "쿠팡", "네이버", "11번가"]


def link(url, label):
    external = ' target="_blank" rel="noopener noreferrer"' if url.startswith("https://") else ""
    return f'<a href="{escape(url, quote=True)}"{external}>{escape(label)}</a>'


def table(headers, rows, caption=""):
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join("<tr>"+"".join(f"<td>{v}</td>" for v in row)+"</tr>" for row in rows)
    cap = f'<caption>{escape(caption)}</caption>' if caption else ""
    return f'<div class="table-wrap" tabindex="0"><table>{cap}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def inline_json(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c").replace("&", "\\u0026")


def build():
    summary = json.loads((ROOT/"summary.json").read_text(encoding="utf-8"))
    assert set(SOURCES) == {p.stem for p in ROOT.glob("*.jsonl")}
    source_rows, directory, groups = [], {}, Counter()
    company_rows, company_events, company_social = Counter(), Counter(), Counter()
    estimate_raw = []
    for stem, (group, name, method) in SOURCES.items():
        urls, dates = set(), []
        for line_no, line in enumerate((ROOT/(stem+".jsonl")).open(encoding="utf-8-sig"), 1):
            r = json.loads(line)
            c = "GS SHOP" if r["company"]=="GS샵" else r["company"]
            assert c in COMPANIES
            url = r["source_url"]
            assert url.startswith("https://")
            urls.add(url)
            dates.append(r["date"])
            company_rows[c] += 1
            if stem in ("commerce", "commerce_extra"):
                company_events[c] += 1
            if r["source_type"] in ("official_instagram", "official_youtube_video"):
                company_social[c] += 1
            if url not in directory:
                directory[url] = [set(),set(),0,r.get("title") or r.get("promo_name") or r.get("scope") or name]
            entry = directory[url]
            entry[0].add(stem)
            entry[1].add(c)
            entry[2] += 1
            if stem=="recent_reported_sales":
                estimate_raw.append(r)
        representative = next(iter(sorted(urls)))
        groups[group] += len(dates)
        source_rows.append([f'<strong>{name}</strong><small>{link(stem+".jsonl", stem+".jsonl")}</small>',group,
            f'<b class="num">{len(dates):,}</b>',f'{len(urls):,}', f'{min(dates)}<br>{max(dates)}',method,
            link(representative,"원문 예시 ↗")])
    offers = pq.read_table(ROOT/"schedule_offers.parquet",columns=["company","schedule_date","source_file"]).to_pylist()
    offer_counts = Counter(r["company"] for r in offers)
    year_offers = Counter(r["schedule_date"].year for r in offers)
    year_dates = defaultdict(set)
    for r in offers:
        year_dates[r["schedule_date"].year].add(r["schedule_date"])
    est = pq.read_table(ROOT/"broadcast_sales_estimates.parquet").to_pylist()
    positive = [r for r in est if r["quality"]=="positive_estimate"]
    est_counts = Counter(r["company"] for r in positive)
    methods = Counter(r["link_method"] for r in positive)
    match_count = sum(r["BD_PRGM_ID"] is not None for r in positive)
    assert (sum(company_rows.values()), len(directory), len(offers), len(positive), match_count) == (
        summary["raw_rows"], summary["url_count"], summary["schedule_offers_by_source"],
        summary["positive_estimates"], summary["matched_positive_estimates"])
    src_directory = [[u,sorted(files),sorted(companies),n,title] for u,(files,companies,n,title) in directory.items()]
    archives = sorted({r["source_url"] for r in est})
    estimates = []
    for row in est:
        raw = estimate_raw[row["source_line"]-1]
        assert raw["upstream_report_url"] == row["report_url"]
        estimates.append([row["company"],row["native_channel"],row["broadcast_start"][:16].replace("T"," "),
                          row["item_name"],raw["source_sales_amt"],row["link_method"],
                          row["report_url"],archives.index(row["source_url"]),row["source_line"]])
    eg = next(r for r in positive if r["GOODS_CODE"] and len(r["item_name"])<55)
    eg_raw = estimate_raw[eg["source_line"]-1]
    group_html = "".join(f'<div class="group"><span>{label}</span><i><b style="width:{100*n/max(groups.values()):.3f}%"></b></i><strong>{n:,}</strong></div>'
                         for label,n in groups.most_common())
    company_html = table(["업체","원천 관측행","편성 상품행","양수 거래액 추정행","이커머스 행사","공시·IR 지표","공식 SNS 게시물"],
        [[c, f"{company_rows[c]:,}", f"{offer_counts[c]:,}", f"{est_counts[c]:,}",f"{company_events[c]:,}",
          str(summary["by_company"][c].get("financial",0)),str(company_social[c])] for c in COMPANIES])
    years_html = "".join(f'<div class="year"><b>{y}</b><span>{len(year_dates[y])} / {total}일</span>'
        f'<div class="track"><i style="width:{100*len(year_dates[y])/total:.2f}%"></i></div><small>편성 상품 {year_offers[y]:,}행</small></div>'
        for y,total in [(2023,61),(2024,366),(2025,365),(2026,304)])
    with (ROOT/"schema_coverage.csv").open(encoding="utf-8-sig") as f:
        schema = list(csv.DictReader(f))
    schema_html = table(["테이블","적재 행","전체 컬럼","값이 있는 컬럼"], [
        [link(("data/"+r["table"]+"/"+'2023.parquet') if (ROOT/"data"/r["table"]).is_dir() else "data/"+r["table"]+".parquet",r["table"]),
         f'{int(r["rows"]):,}',r["columns"],"<code>"+escape(r["populated_columns"]).replace(" "," · ")+"</code>" if r["populated_columns"] else "공개 자료 미확보"]
        for r in schema])
    tokens = {
        "GROUPS":group_html, "COMPANIES":company_html, "YEARS":years_html,
        "SOURCE_TABLE":table(["원천 파일","자료군","관측행","고유 URL","관측일 범위","수집 방법과 단위","출처"],source_rows),
        "SCHEMA":schema_html, "EVIDENCE":render_evidence(ROOT),
        "SAMPLE_NAME":escape(eg["item_name"]), "SAMPLE_CHANNEL":escape(eg["native_channel"]),
        "SAMPLE_DATE":eg["broadcast_start"][:16].replace("T"," "), "SAMPLE_VALUE":f'{eg_raw["source_sales_amt"]:,}',
        "SAMPLE_ROW":str(eg["source_line"]), "SAMPLE_URL":link(eg["report_url"],"방송 분석 원문 ↗")+" · "+link(eg["source_url"],"월간 스냅숏 ↗"),
        "TOTAL":f'{summary["raw_rows"]:,}',"URLS":f'{len(directory):,}',"OFFERS":f'{len(offers):,}',
        "EXACT":f'{methods["channel_minute_exact_title"]:,}',"LINKED":f'{match_count:,}',
        "DATA":inline_json(dict(sources=src_directory,estimates=estimates,archives=archives,
                        names={s:info[1] for s,info in SOURCES.items()},companies=COMPANIES))
    }
    result = TEMPLATE.read_text(encoding="utf-8")
    for key,value in tokens.items():
        assert "@@"+key+"@@" in result,key
        result = result.replace("@@"+key+"@@",value)
    OUT.write_text(result, encoding="utf-8")
    print(OUT, OUT.stat().st_size)


if __name__=="__main__":
    build()
