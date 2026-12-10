"""Build external Parquet files in the challenge's original schemas from sourced JSONL."""

import csv
import hashlib
import json
import re
from calendar import monthrange
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pyarrow as pa
import pyarrow.parquet as pq


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "data/external/public_202311_202610"
REFERENCE = next((PROJECT / "data/raw").glob("*/data"))
FIRST, LAST = "2023-11-01", "2026-10-31"
HOUR_ARCHIVES = {"ayaan_schedule", "ayaan_developer_schedule", "mr_gicheon_schedule"}
SCHEDULES = HOUR_ARCHIVES | {"schedule_archive", "schedule_recent", "hsmoa_products", "hmall_rank_schedule"}
COMPANIES = {"롯데홈쇼핑","CJ온스타일","GS SHOP","현대홈쇼핑","NS홈쇼핑","쿠팡","네이버","11번가"}
CHANNEL_ALIASES = {"GSSHOP":"GS SHOP","GS샵":"GS SHOP","GS마이샵":"GS MY SHOP",
                   "NS샵 플러스":"NS샵플러스","CJ온스타일플러스":"CJ온스타일 플러스",
                   "현대홈쇼핑플러스샵":"현대홈쇼핑 플러스샵","롯데OneTV":"롯데원티비"}
KST = timezone(timedelta(hours=9))
CATEGORIES = {
    "가전": ("가전","EL","EL"), "뷰티": ("뷰티","BE","BE"), "BEAUTY": ("뷰티","BE","BE"),
    "스킨케어": ("뷰티","BE","BE"), "여성의류": ("패션","FA","FA"), "언더웨어": ("패션","FA","FA"),
    "FASHION": ("패션","FA","FA"), "LIVING": ("생활","HO","HO"),
    "식품": (None,"FO",None), "GROCERIES": (None,"FO",None),
}


def code(prefix, *parts):
    payload = json.dumps(parts, ensure_ascii=False).encode()
    return prefix + hashlib.sha256(payload).hexdigest()[:20]


def midnight(day, offset=0):
    if day:
        return datetime.fromisoformat(day) + timedelta(days=offset)


def product_identity(r, name):
    if r.get("source_product_id"):
        return "catalog", str(r["source_product_id"])
    if r.get("product_url"):
        u = urlsplit(r["product_url"])
        query = parse_qs(u.query)
        candidate = (query.get("goods_no") or query.get("prdid") or [u.path.rstrip("/").split("/")[-1]])[0]
        if candidate.isdigit():
            return "retailer", candidate
    if r.get("hsmoa_product_id"):
        return "hsmoa", r["hsmoa_product_id"]
    return "title", name


def csv_out(name, rows, keys):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def verify_relations(out):
    catalog = next(REFERENCE.parent.glob("테이블_목록.csv"))
    keys = {}
    with catalog.open(encoding="utf-8-sig") as fp:
        for entry in csv.DictReader(fp):
            location = entry["LOCATION"].removeprefix("data/")
            columns = entry["PRIMARY_KEY"].split(" + ")
            all_keys = set()
            for path in out.glob(location):
                for row in pq.read_table(path, columns=columns).to_pylist():
                    pk = tuple(row[c] for c in columns)
                    if None in pk or pk in all_keys:
                        raise ValueError((path, pk))
                    all_keys.add(pk)
            keys[entry["TABLE"]] = all_keys
    refs = {
        "broadcast_products": [("BD_PRGM_ID","broadcasts"),("GOODS_CODE","products")],
        "broadcast_results": [("BD_PRGM_ID","broadcasts")],
        "broadcasts": [("ELIGIBLE_PROMO_CODE","promotions")],
        "promotion_channels": [("PROMO_CODE","promotions")],
        "promotion_benefits": [("PROMO_CODE","promotions"),("PROMO_TYPE_CODE","promotion_types")],
        "promotion_targets": [("PROMO_CODE","promotions"),("TRG_CODE_VAL","products"),("BD_PRGM_ID","broadcasts")],
        "promotion_gifts": [("PROMO_CODE","promotions"),("PROMO_TYPE_CODE","promotion_types"),("GIFT_CODE","gifts")],
    }
    for name, mappings in refs.items():
        table = pq.read_table(out/f"{name}.parquet", columns=[c for c,_ in mappings])
        for col, parent in mappings:
            unknown = {(v,) for v in table[col].unique().to_pylist() if v is not None} - keys[parent]
            if unknown:
                raise ValueError((name, col, parent, next(iter(unknown))))


def write_report(summary, offers, estimates):
    counts = summary["by_company"]
    tables = summary["schema_tables"]
    size = summary["raw_rows"]
    days = summary["schedule_days"]
    offer_counts = Counter(v["company"] for v in offers)
    accepted = [e for e in estimates if e["quality"] == "positive_estimate"]
    company_estimates = Counter(e["company"] for e in accepted)
    matched = summary["matched_positive_estimates"]
    rows = []
    for c, parts in counts.items():
        rows.append(f"| {c} | {sum(parts.values()):,} | {offer_counts[c]:,} | {company_estimates[c]:,} | "
                    f"{parts.get('financial',0)} | {parts.get('youtube',0)} |")
    years = defaultdict(set)
    year_counts = Counter()
    for offer in offers:
        dt = offer["schedule_date"]
        years[dt.year].add(dt)
        year_counts[dt.year] += 1
    coverage = [f"| `{t}` | {n:,} |" for t,n in tables.items()]
    report = [
        "# 외부 홈쇼핑·이커머스 데이터 수집 결과",
        f"대상 기간은 {FIRST}부터 {LAST}까지다. 8개사에서 원천 관측 {size:,}행을 확보했다. "
        f"원천 URL {summary['url_count']:,}개를 추적할 수 있다. 동일 방송을 복수 출처가 관측한 경우를 포함한다. "
        "게시물, 기업 재무지표, 편성 상품의 단위는 서로 다르다.",
        "## 업체별 수집량",
        "| 업체 | 원천 관측행 | 출처별 편성 상품행 | 양수 방송 거래액 추정행 | 공시·IR 지표 | 유튜브 영상 |\n"
        "|---|---:|---:|---:|---:|---:|\n"+"\n".join(rows),
        f"상품 편성이 한 건 이상 관측된 날짜는 전체 1,096일 중 {days:,}일이다. "
        "지역·시기·채널별로 공개량이 다르며 날짜별 모든 상품을 포함하지 않는다. 자료군별 월간 개수는 [월별 수집표](monthly_coverage.csv)에 있다. "
        "표에 없는 업체·월·자료원 조합의 수집량은 0이다.",
        "| 연도 | 대상 날짜 수 | 편성 확인 날짜 수 | 출처별 편성 상품행 |\n"
        "|---|---:|---:|---:|\n" + "\n".join(
            f"| {y} | {total} | {len(years[y])} | {year_counts[y]:,} |"
            for y,total in [(2023,61),(2024,366),(2025,365),(2026,304)]),
        "업체별 각 월의 대상 날짜 수와 확보 날짜 수는 [편성 날짜 충족도](schedule_days_by_month.csv)에 있다. "
        "2026년 현대홈쇼핑 추가 랭킹 자료는 조회 대상 293일 중 27일에서 상품행을 얻었다. "
        "168일은 본문에 상품이 없었고 98일은 요청 실패였다. [날짜별 조회 기록](hmall_rank_fetch_log.json)",
        "## 어떤 성과를 실제로 읽을 수 있나",
        "11번가는 2023년 11월 1~11일 그랜드 십일절 기간 로보락 S8 Pro Ultra의 누적 결제거래액을 141억 원으로 발표했다. "
        "기간과 상품 범위가 명시되어 있다. [11번가 원문](https://www.11stcorp.com/pr/detail?contentId=1496)",
        "GS샵은 2025년 4월 4일 방송에서 미닉스 6,500대 판매와 주문액 25억 원을 발표했다. "
        f"회사·공급사가 발표한 방송 단위 실적 {summary['company_reported_episodes']}건을 "
        "[발표 실적 통합표](reported_episode_results.parquet)에 모았다. 원천은 [회차 실적](sales_episodes.jsonl)과 [홈쇼핑 발표 자료](home.jsonl)다. "
        "단일 회차, 첫 60분, 30분 동안의 판매 등 원문이 제시한 구간과 단위를 함께 읽어야 한다. [GS샵 발표](https://www.newswire.co.kr/newsRead.php?no=1013565)",
        f"2026년 6월 1일~8월 19일 라방바 자료에서 양수 추정 {len(accepted):,}행을 확보했다. "
        f"독립 보고서 URL {len({e['report_url'] for e in accepted}):,}개이며, 양수 추정 중 {matched:,}행에 외부 편성 ID가 연결된다. "
        "방송 전체 또는 방송 내 상품 시간구간 단위다. 원천은 웹 정보로 추정한 방송 중 거래액으로 쿠폰과 취소를 반영하지 않는다. "
        "0과 음수의 의미를 확인할 수 없어 계산용 금액은 NULL로 두고 원래 숫자는 원천 JSONL에 보존했다. "
        "롯데홈쇼핑에 대해서는 원천 제공자가 별도 정확도 유의를 공지했다. "
        "[추정 방법](https://live.ecomm-data.com/comm/list?post_no=1440) · [제공자 공지](https://live.ecomm-data.com/comm/list?post_no=1200)",
        "## 파일과 조인 방법",
        "- [내부와 동일한 20개 테이블](data/)은 원본과 같은 32개 Parquet 상대 경로, 컬럼 순서, Arrow 타입, 연도 파티션을 쓴다. "
        "검증한 행 수와 값이 있는 컬럼은 [스키마 충족도](schema_coverage.csv)에 있다.\n"
        "- [출처 연결표](source_links.parquet)는 원천 JSONL 한 행을 기준으로 업체·날짜·URL·외부 키를 제공한다. "
        "`source_file`과 1부터 시작하는 `source_line`으로 원문 관측값을 다시 찾는다. 금액이나 수량을 합산하기 전에 분석 단위를 먼저 선택한다.\n"
        "- [편성 상품과 표시가격](schedule_offers.parquet)은 출처·채널·게시 시각·상품·가격 단위로 묶었다. "
        "세 블로그 자료원의 시각은 대부분 정각 표기여서 이 자료만으로 정확한 프로그램 ID를 만들지 않았다. "
        "홈쇼핑모아 페이지의 수집 시점 가격·리뷰는 hsmoa_products.jsonl에 별도 보관한다.\n"
        "- [방송 거래액 추정](broadcast_sales_estimates.parquet)은 `quality=positive_estimate`로 선별한다. "
        "`BD_PRGM_ID`는 같은 회사·세부 채널·시작 분을 확인하고 같은 슬롯에 여러 보고서가 없을 때 붙였다. "
        "`GOODS_CODE`는 그 안에서 상품명이 정확하게 하나의 키와 일치할 때만 붙였다. 방송에 상품이 여럿인 경우 방송 단위 수치를 상품마다 더하면 중복된다.\n"
        "- [공시·IR](financial.jsonl)은 `scope`, `period_start`, `period_end`, `metric`, `unit`을 함께 사용한다. "
        "전사·사업부·개별 채널이 섞여 있고 쿠팡 지표는 달러다. 분기와 해당 분기를 포함한 연간 값이 공존한다. "
        "대상 기간 이후 발표한 과거 실적도 포함하므로 시점 예측에 쓸 때는 발표일을 확인해야 한다.\n"
        "- [이커머스 행사 성과](commerce_campaign_metrics.jsonl)는 판매액·거래건수·시청 등 원래 지표와 이상·초과 한정사를 보존한다. "
        "[이커머스 행사](commerce.jsonl)와 [추가 행사](commerce_extra.jsonl)에는 3개사의 행사 일정이 있다. "
        "행사 시작일을 원문에서 확인하지 못하면 비워 뒀다. [정액 쿠폰 조건](commerce_coupon_terms.jsonl)에는 최소 구매액과 적용 기간, 복수 구매 구간을 남겼다. "
        "[11번가 광고 가격](commerce_public_offers.jsonl)은 정확한 금액과 시작가·가격대가 구별된다.\n"
        "- [유튜브 영상](youtube.jsonl)은 게시일 기준이며 인스타그램 반응과 홈쇼핑모아 리뷰는 조회 당시 값이다. "
        "SNS 반응은 주문수나 일별 방문 세션으로 환산하지 않았다. Google 트렌드는 기간 조회 시 HTTP 429를 반환했고 네이버 데이터랩 공개 양식에서도 주간 브랜드 검색량을 확보하지 못했다.",
        "## 내부 스키마에 적재한 행",
        "| 테이블 | 행 |\n|---|---:|\n"+"\n".join(coverage),
        "외부 키는 내부 합성 키와 독립이다. 방송에는 음수 정수 키를 썼다. 상품은 업체별 고유 상품 번호를 알 때 이를 사용하고 "
        "그 외에는 출처 상품명 전체를 기준으로 외부 키를 생성했다. 동일 상품의 다른 기획 구성·별칭이 각각 남을 수 있다. "
        "가전·뷰티·스킨케어·의류 등 의미가 분명한 출처 분류만 내부 대·중분류로 대응했다. 식품 편성표는 일반식품과 건강식품이 섞일 수 있어 대분류 FO까지만 부여했다. "
        "TV·인터넷 판매 여부 Y는 해당 채널의 판매 편성이나 상품 행사에서 확인했다. "
        "상품그룹 순번 1, 그룹 내 상품 순번, 증정 조건 순번 01은 내보내기를 위해 부여한 키다. "
        "전자상거래 행사의 온라인 판매매체는 EC로 대응시켰다. 날짜만 있는 행사 구간은 KST 달력일 단위로 풀어 종료 다음 날 0시를 배타적 종료로 썼다.",
        "개별 고객 주문, 결제, 환불, 실제 사은품 지급 및 공급사 정산 명세는 공개 자료에서 확보하지 못했다. "
        "해당 테이블은 빈 스키마이고 부분 충족 테이블의 미공개 값은 NULL이다. 회사가 발표한 주문 건수만 방송 실적의 ORDER_COUNT에 실었으며 "
        "주문액, 판매 수량, 세션, 순매출, 공헌이익은 각각의 측정 정의를 유지했다. "
        "보도일·영상 게시일·방송일·정산 기간 말일은 서로 다르다. 10월 공개된 11월 행사 예고는 10월 매출로 계산할 수 없다.",
    ]
    (ROOT/"수집보고서.md").write_text("\n\n".join(report)+"\n", encoding="utf-8")


def build():
    tables = defaultdict(dict)
    links, slots = {}, {}
    assignments = defaultdict(set)
    end_times = defaultdict(set)
    kst_days = defaultdict(set)
    counts, months, urls = Counter(), Counter(), set()
    schedule_offers = {}
    estimates = []
    episode_reports = []
    report_urls = defaultdict(set)
    slot_products = defaultdict(lambda: defaultdict(set))
    campaigns = {}
    conditions = defaultdict(list)
    product_categories = defaultdict(set)
    company_names = {"GS샵": "GS SHOP", "GSSHOP": "GS SHOP"}
    for file in sorted(ROOT.glob("*.jsonl")):
        source = file.stem
        with file.open(encoding="utf-8-sig") as fp:
            for line_no, line in enumerate(fp, 1):
                r = json.loads(line)
                c = company_names.get(r["company"], r["company"])
                day = r["date"]
                if c not in COMPANIES or not FIRST <= day <= LAST or not r["source_url"].startswith("https://"):
                    raise ValueError((file, line_no, day, r["source_url"]))
                url = r["source_url"]
                counts[c, source] += 1
                months[c, day[:7], source] += 1
                urls.add(url)
                row = dict(company=c, date=date.fromisoformat(day), source_file=file.name,
                           source_line=line_no, source_url=url, native_channel=r.get("native_channel"))
                links[source, line_no] = row
                if source == "recent_reported_sales":
                    channel = CHANNEL_ALIASES.get(r["native_channel"],r["native_channel"])
                    slot = (c, channel, r["broadcast_start"], None)
                    report_urls[slot].add(r["upstream_report_url"])
                    estimates.append((slot, row, r))
                if source in SCHEDULES:
                    kst_days[c].add(day)
                # Scope exact name matches by retailer. Official catalog IDs retain their identity.
                product = r.get("product_name") if source in SCHEDULES | {"commerce", "commerce_extra", "commerce_public_offers", "home", "sales_episodes"} else None
                if product:
                    basis, identity = product_identity(r, product)
                    goods = code("XG", c, basis, identity)
                    row["identity_basis"] = basis
                    row["identity_value"] = identity
                    row["GOODS_CODE"] = goods
                    existing = tables["products"].setdefault(goods, dict(GOODS_CODE=goods, GOODS_NAME=product))
                    category = r.get("category_name")
                    if source in HOUR_ARCHIVES:
                        cat = re.fullmatch(r"\d+년\s*\d+월\s*\d+일\s+(.+?)\s+방송(?:\s+편성표)?", r["title"])
                        category = cat[1] if cat else None
                    if category in CATEGORIES:
                        product_categories[goods].add(CATEGORIES[category])
                    if source in SCHEDULES or r.get("medium") == "TV":
                        existing["TV_YN"] = "Y"
                    if source in ("commerce", "commerce_public_offers", "commerce_extra"):
                        existing["INTERNET_YN"] = "Y"
                if source in SCHEDULES and product:
                    # One quoted offer per source, channel, time, name and price.
                    price = r.get("listed_price_krw")
                    key = (url, c, r.get("native_channel"), r.get("broadcast_start"), goods, price)
                    schedule_offers[key] = dict(company=c, schedule_date=row["date"],
                        native_channel=r.get("native_channel"), posted_start=r.get("broadcast_start"),
                        precision="archive_display_time" if source in HOUR_ARCHIVES else r.get("time_precision","minute"),
                        GOODS_CODE=goods, product_name=product, listed_price_krw=price, source_url=url,
                        source_file=file.name, source_line=line_no)
                # An hourly bucket may contain several programmes. Keep it in the source layer.
                clock = r.get("broadcast_start")
                is_slot = source in SCHEDULES - HOUR_ARCHIVES or r.get("observation_kind") == "broadcast"
                if is_slot and (clock or r.get("observation_kind") == "broadcast"):
                    channel = r.get("native_channel") or r.get("medium")
                    channel = CHANNEL_ALIASES.get(channel,channel)
                    slot_key = (c, channel, clock or day, r["title"] if not clock or not channel else None)
                    if slot_key not in slots:
                        token = code("", *slot_key)
                        bd = -(int(token, 16) % 2147483647 + 1)
                        while bd in tables["broadcasts"]:
                            bd = -1 if bd == -2147483647 else bd - 1
                        slots[slot_key] = bd
                    bd = slots[slot_key]
                    row["BD_PRGM_ID"] = bd
                    b = tables["broadcasts"].setdefault(bd, dict(BD_PRGM_ID=bd, BD_DATE=date.fromisoformat(day)))
                    if clock:
                        dt = datetime.fromisoformat(clock)
                        if dt.tzinfo is None or dt.astimezone(KST).date() != b["BD_DATE"]:
                            raise ValueError((slot_key, clock))
                        b["BD_START_DT"] = dt.astimezone(KST).replace(tzinfo=None)
                    if r.get("broadcast_end"):
                        end = datetime.fromisoformat(r["broadcast_end"])
                        if end.tzinfo is not None:
                            end = end.astimezone(KST).replace(tzinfo=None)
                        if end > b["BD_START_DT"]:
                            end_times[bd].add(end)
                    if r.get("live_flag") in ("Y", "N"):
                        b["LIVE_YN"] = r["live_flag"]
                    if c == "롯데홈쇼핑" and channel in ("롯데원티비", "롯데홈쇼핑"):
                        b["CHANNEL"] = {"롯데원티비": "ONETV", "롯데홈쇼핑": "LIVE"}[channel]
                    if product:
                        assignments[bd].add(goods)
                        slot_products[slot_key][product].add(goods)
                    if r.get("reported_count_qualifier") == "as_reported" and r.get("reported_order_count") is not None:
                        tables["broadcast_results"][bd] = dict(BD_PRGM_ID=bd, ORDER_COUNT=r["reported_order_count"])
                    metric_names = ("reported_order_count","reported_order_amount_krw","reported_order_amount_band_krw",
                                    "reported_sales_krw","reported_units")
                    if any(r.get(k) is not None for k in metric_names):
                        extra = ("reported_count_qualifier","reported_amount_qualifier","reported_sales_qualifier",
                                 "reported_unit","reported_units_qualifier","metric_period","notes")
                        episode_reports.append(dict(company=c,date=row["date"],BD_PRGM_ID=bd,
                            title=r["title"],source_url=url,source_type=r["source_type"],
                            **{k:r.get(k) for k in metric_names+extra}))
                campaign = r.get("promo_name")
                if source == "commerce_coupon_terms":
                    conditions[c, campaign, day].append((row, r))
                if not campaign or source not in ("home", "commerce", "commerce_extra", "social_events"):
                    continue
                promo = code("XP", c, url, campaign)
                row["PROMO_CODE"] = promo
                campaigns[c, campaign, day] = promo
                tables["promotions"][promo] = dict(PROMO_CODE=promo, PROMO_NM=campaign,
                    PROMO_START_DT=midnight(r.get("promo_start") or r.get("start_date")),
                    PROMO_END_DT=midnight(r.get("promo_end") or r.get("end_date_inclusive"), 1))
                if source in ("commerce", "commerce_extra"):
                    tables["promotion_channels"][promo, "EC"] = dict(PROMO_CODE=promo, SALE_MEDIA_CODE="EC")
                if row.get("BD_PRGM_ID"):
                    tables["broadcasts"][bd]["ELIGIBLE_PROMO_CODE"] = promo
                if product:
                    # The product is explicitly named as a target in the campaign publication.
                    tables["promotion_targets"][promo, goods] = dict(PROMO_CODE=promo,
                        TRG_SEL_LEVEL_CODE="SK", TRG_CODE_VAL=goods, BD_PRGM_ID=row.get("BD_PRGM_ID"))
                gifts = [r["gift_name"]] if r.get("gift_name") else r.get("gift_choices", [])
                for gift in gifts:
                    gift_id = code("XF", c, gift)
                    tables["gifts"][gift_id] = dict(PROL_GIFT_CODE=gift_id, MODEL_NM=gift)
                    tables["promotion_gifts"][promo, gift_id] = dict(PROMO_CODE=promo, PROMO_TYPE_CODE="GF",
                        COND_NO="01", GIFT_CODE=gift_id)
                    tables["promotion_benefits"][promo, "GF"] = dict(PROMO_CODE=promo, PROMO_TYPE_CODE="GF")
                if r.get("discount_rate_pct") is not None:
                    tables["promotion_benefits"][promo, "DC"] = dict(PROMO_CODE=promo, PROMO_TYPE_CODE="DC",
                        DC_SAVU_RATE=r["discount_rate_pct"])
    for key, tier_list in conditions.items():
        promo = campaigns.get(key)
        if promo:
            for row, _ in tier_list:
                row["PROMO_CODE"] = promo
            # Multiple threshold tiers have no lossless representation in this schema.
            tables["promotion_benefits"].setdefault((promo, "DC"), dict(PROMO_CODE=promo, PROMO_TYPE_CODE="DC"))
    for kind, name in (("GF", "구매 사은품"), ("DC", "즉시 할인")):
        if any(key[1] == kind for key in tables["promotion_benefits"]):
            tables["promotion_types"][kind] = dict(PROMO_TYPE_CODE=kind, PROMO_TYPE_NM=name, PROMO_GRP_CODE=kind)
    for bd, ends in end_times.items():
        if len(ends)==1:
            tables["broadcasts"][bd]["BD_END_DT"] = next(iter(ends))
    for bd, goods_ids in assignments.items():
        for seq, goods in enumerate(sorted(goods_ids), 1):
            tables["broadcast_products"][bd, goods] = dict(BD_PRGM_ID=bd, GOODS_CODE=goods,
                OGDS_CMPL_SEQ=1, GOODS_CMPL_SEQ=seq)
    for goods, classifications in product_categories.items():
        if len(classifications) == 1:
            name, lg, mg = next(iter(classifications))
            tables["products"][goods].update(CATEGORY_NM=name, LGROUP=lg, MGROUP=mg)

    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    answer = {}
    coverage = []
    for entry in sorted(REFERENCE.iterdir()):
        template_files = sorted(entry.glob("*.parquet")) if entry.is_dir() else [entry]
        name = entry.stem
        for template in template_files:
            schema = pq.read_schema(template)
            records = list(tables[name].values())
            if entry.is_dir():
                assert not records, "Order tables require a verified order date partition"
            rel = template.relative_to(REFERENCE)
            path = out / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            result = pa.Table.from_pylist(records, schema=schema)
            pq.write_table(result, path, compression="zstd")
            disk = pq.ParquetFile(path)
            assert disk.schema_arrow.equals(schema) and disk.metadata.num_rows == len(records)
        answer[name] = len(records)
        coverage.append(dict(table=name, rows=len(records), columns=len(schema),
            populated_columns=" ".join(col for col in schema.names if result[col].null_count < len(records))))
    estimate_rows = []
    for slot, row, est in estimates:
        outcome = "no_matching_schedule"
        bd = slots.get(slot)
        goods = None
        if len(report_urls[slot]) > 1:
            bd = None
            outcome = "ambiguous_reports"
        elif bd is not None:
            outcome = "channel_and_minute"
            row["BD_PRGM_ID"] = bd
            matches = slot_products[slot].get(est["item_name"], set())
            if len(matches) == 1:
                goods = next(iter(matches))
                row["GOODS_CODE"] = goods
                outcome = "channel_minute_exact_title"
        estimate_rows.append(dict(company=slot[0],native_channel=slot[1],broadcast_start=slot[2],
            BD_PRGM_ID=bd,GOODS_CODE=goods,link_method=outcome,source_line=row["source_line"],
            item_name=est["item_name"],item_start_hhmm=est["source_item_start_hhmm"],item_end_hhmm=est["source_item_end_hhmm"],
            estimated_gross_transaction_value_krw=est["estimated_gross_transaction_value_krw"],
            quality=est["quality"],report_url=est["upstream_report_url"],source_url=est["source_url"]))
    if estimate_rows:
        pq.write_table(pa.Table.from_pylist(estimate_rows),ROOT/"broadcast_sales_estimates.parquet",compression="zstd")
    if episode_reports:
        pq.write_table(pa.Table.from_pylist(episode_reports),ROOT/"reported_episode_results.parquet",compression="zstd")
    link_schema = pa.schema([("company", pa.string()), ("date", pa.date32()), ("source_file", pa.string()),
        ("source_line", pa.int64()), ("source_url", pa.string()), ("native_channel", pa.string()),
        ("BD_PRGM_ID", pa.int32()), ("GOODS_CODE", pa.string()), ("PROMO_CODE", pa.string()),
        ("identity_basis", pa.string()), ("identity_value", pa.string())])
    pq.write_table(pa.Table.from_pylist(list(links.values()), schema=link_schema), ROOT/"source_links.parquet", compression="zstd")
    offer_schema = pa.schema([("company", pa.string()), ("schedule_date", pa.date32()), ("native_channel", pa.string()),
        ("posted_start", pa.string()), ("precision", pa.string()), ("GOODS_CODE", pa.string()), ("product_name", pa.string()),
        ("listed_price_krw", pa.int64()), ("source_url", pa.string()), ("source_file", pa.string()), ("source_line", pa.int64())])
    pq.write_table(pa.Table.from_pylist(list(schedule_offers.values()), schema=offer_schema),
                   ROOT/"schedule_offers.parquet", compression="zstd")
    verify_relations(out)
    csv_out("schema_coverage.csv", coverage, list(coverage[0]))
    csv_out("monthly_coverage.csv", [dict(company=c, month=m, source=s, rows=n)
        for (c,m,s),n in sorted(months.items())], ["company","month","source","rows"])
    day_counts = []
    for c, dates in sorted(kst_days.items()):
        for year in range(2023,2027):
            for month in range(1,13):
                key = f"{year:04}-{month:02}"
                if FIRST[:7] <= key <= LAST[:7]:
                    day_counts.append(dict(company=c,month=key,period_days=monthrange(year,month)[1],
                        covered_days=sum(d.startswith(key) for d in dates)))
    csv_out("schedule_days_by_month.csv",day_counts,["company","month","period_days","covered_days"])
    summary = dict(period=[FIRST,LAST], raw_rows=len(links), url_count=len(urls), schema_tables=answer,
        schedule_offers_by_source=len(schedule_offers),
        company_reported_episodes=len(episode_reports),
        positive_estimates=sum(e["quality"]=="positive_estimate" for e in estimate_rows),
        matched_positive_estimates=sum(e["quality"]=="positive_estimate" and e["BD_PRGM_ID"] is not None for e in estimate_rows),
        files_checked=sum(1 for _ in out.rglob("*.parquet")),
        schedule_days_by_company={c:len(v) for c,v in sorted(kst_days.items())},
        schedule_days=len(set.union(*kst_days.values())),
        by_company={c:{s:n for (company,s),n in counts.items() if company==c} for c in sorted({c for c,s in counts})})
    (ROOT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    write_report(summary, schedule_offers.values(), estimate_rows)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    build()
