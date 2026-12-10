"""Compare the public collection with the supplied Parquet release and build its HTML explorer."""

import base64
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from build_public_homeshop_panel import HOUR_ARCHIVES, SCHEDULES, code
from eda_preview.build_homeshop_preview import GROUPS, SOURCE as RAW
from external_explorer_scope import scope_entries
from external_explorer_sources import build_sources, source_entries
from external_explorer_view import render


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "data/external/public_202311_202610"
OUTPUT = ROOT / "홈쇼핑_외부수집데이터_탐색기.html"
RAW_EXPLORER = "../../processed/homeshop/홈쇼핑_원천데이터_탐색기.html"
METHOD = "수집절차_근거보고서.html"

NOTES = {
    "broadcasts": "방송일·시작 시각 등으로 식별한 외부 회차다. CHANNEL은 롯데의 채널을 내부 코드로 대응할 수 있는 경우에 채웠다. 다른 업체의 원래 채널명은 편성 상품 통합표에서 볼 수 있다.",
    "broadcast_results": "회사가 회차 주문 건수를 구체적으로 발표한 경우만 적재했다. 주문액·판매수량 발표는 별도 실적표에, 제3자 거래액 추정은 추정표에 보존했다. 이 테이블에서 순주문액·취소·공헌이익을 계산할 수 없다.",
    "broadcast_products": "방송과 상품의 조합을 확인한 행이다. 그룹 순번은 1로 설정하고 상품 순번은 회차 안에서 외부 상품 키를 정렬해 부여했다. 실제 노출 순서·시간과 목표매출은 확보하지 못했다.",
    "broadcast_contracts": "계약 번호·상대방·계약 기간을 함께 특정할 수 있는 방송 계약 명세를 확보하지 못했다.",
    "online_daily_traffic": "일자 × 채널 × 상품 중분류 기준의 방문 세션을 확보하지 못했다. 공개 영상의 조회수나 검색 관심도는 다른 단위다.",
    "products": "업체와 원천 상품번호, 번호가 없으면 상품명 등으로 외부 키를 만들었다. 상품군은 대응이 분명한 경우에만 분류했다. 편성표의 표시가격은 별도로 보관하며 BASE_PRICE는 비어 있다.",
    "promotions": "원문에서 확인한 행사명·적용 기간이다. 날짜 단위 종료일은 다음 날 0시(KST)를 배타적 종료 시각으로 저장했다. 등록 사실만으로 사용 고객이나 할인 비용은 알 수 없다.",
    "promotion_types": "공개 행사에서 확인한 즉시 할인(DC)과 구매 사은품(GF)을 기준 코드로 구성했다.",
    "promotion_benefits": "발표된 할인율 또는 사은품·정액쿠폰을 내부 유형에 매핑했다. 정액쿠폰의 여러 구매 구간과 할인액은 쿠폰 원천 파일에서 조회할 수 있다.",
    "promotion_targets": "행사 자료에 상품이 명시된 경우 외부 상품 키로 연결했다. 일부 행에는 해당 방송 키도 있다.",
    "promotion_channels": "공식 온라인 행사에 EC 판매매체 코드를 부여했다. 내부 사용 여부 플래그는 확보하지 못했다.",
    "promotion_gifts": "행사에 공지된 사은품을 연결하고 조건 번호 01을 부여했다. 실제 주문에 지급된 수량은 확보하지 못했다.",
    "gifts": "공개 행사에서 식별한 사은품명과 외부 사은품 키가 있다. 매입가와 최종 선정 여부는 확보하지 못했다.",
    "orders": "주문번호별 상품·고객·수량·금액·취소·반품 원장을 확보하지 못했다. 발표된 회차 주문 건수로 개별 주문 행을 생성하지 않았다.",
    "order_payments": "결제번호별 결제수단·청구할인·부담액·환불 명세를 확보하지 못했다.",
    "order_promotions": "주문에서 실제 사용한 혜택과 적용 금액을 확보하지 못했다. 공개 행사 조건은 행사 테이블에서 확인할 수 있다.",
    "order_gifts": "주문별 실제 사은품 지급 기록과 수량을 확보하지 못했다. 공개된 사은품 지정 내용은 행사 지정 사은품 테이블에 있다.",
    "customers": "원본 고객 키와 같은 단위로 회원별 연령·가입·구매 이력을 식별할 수 있는 자료를 확보하지 못했다.",
    "supplier_settlements_by_product": "상품·업체별 월 정산 원장을 확보하지 못했다. 공시의 기업·사업부 금액은 집계 단위가 다르다.",
    "supplier_settlement_totals": "월·협력사·하위벤더별 정산 합계를 확보하지 못했다. 공개 회사 실적은 공시·IR 원천 자료에 보관했다.",
}

IDENTIFIERS = {"BD_PRGM_ID", "GOODS_CODE", "PROMO_CODE", "GIFT_CODE", "PROL_GIFT_CODE", "TRG_CODE_VAL", "ELIGIBLE_PROMO_CODE"}
RULE_FIELDS = {"LGROUP", "MGROUP", "CATEGORY_NM", "TV_YN", "INTERNET_YN", "CHANNEL", "PROMO_TYPE_CODE",
               "PROMO_TYPE_NM", "PROMO_GRP_CODE", "TRG_SEL_LEVEL_CODE", "SALE_MEDIA_CODE"}
SEQUENCES = {"OGDS_CMPL_SEQ", "GOODS_CMPL_SEQ", "COND_NO"}


def dictionary(name):
    with (RAW / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def origin(column, populated):
    if not populated:
        return "—"
    if column in IDENTIFIERS:
        return "외부 생성 키·참조"
    if column in RULE_FIELDS:
        return "공개 내용 → 내부 코드"
    if column in SEQUENCES:
        return "생성 순번·조건 번호"
    if column in {"PROMO_START_DT", "PROMO_END_DT"}:
        return "공개 날짜 → 적용 시각"
    return "공개 자료 기재값"


def serial(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=str, separators=(",", ":"))


def representatives(table):
    """Include rare non-NULL fields and rows across the file without changing row values."""
    n = table.num_rows
    if n <= 16:
        return list(range(n))
    indices = set()
    for col in table.columns:
        if 0 < col.null_count < n:
            indices.add(col.is_valid().index(True).as_py())
    for i in range(16):
        if len(indices) >= 16:
            break
        indices.add(i * (n - 1) // 15)
    return sorted(indices)


def profile(name, title, grain, group, meta, definitions):
    raw_files = sorted(RAW.glob(meta["LOCATION"]))
    links = [p.relative_to(RAW).as_posix() for p in raw_files]
    raw_counts = defaultdict(int)
    internal_rows, external_parts = 0, []
    for raw_file, rel in zip(raw_files, links, strict=True):
        raw = pq.ParquetFile(raw_file)
        public = pq.ParquetFile(ROOT / rel)
        if not raw.schema_arrow.equals(public.schema_arrow, check_metadata=True):
            raise ValueError(f"스키마 불일치: {rel}")
        if raw.schema_arrow.names != [d["COLUMN"] for d in definitions]:
            raise ValueError(f"컬럼 사전 순서 불일치: {name}")
        internal_rows += raw.metadata.num_rows
        for batch in raw.iter_batches(batch_size=65536):
            for col_name, col in zip(batch.schema.names, batch.columns, strict=True):
                raw_counts[col_name] += len(col) - col.null_count
        external_parts.append(public.read())
    table = pa.concat_tables(external_parts)
    if (internal_rows, len(raw_files), table.num_columns) != (int(meta["ROWS"]), int(meta["FILES"]), int(meta["COLUMNS"])):
        raise ValueError(f"원본 목록과 파일 불일치: {name}")
    n, w = table.num_rows, table.num_columns
    fields, schema = [], []
    for d, arrow_field, col in zip(definitions, table.schema, table.columns, strict=True):
        k = d["COLUMN"]
        count = n - col.null_count
        state = ("외부 0행" if not n else "전 행 값 있음" if count == n else "일부 행에 값" if count else "전부 NULL")
        fields.append({"컬럼": k, "의미": d["DESCRIPTION_KO"], "외부 상태": state, "외부 값 있는 행": count,
                       "외부 NULL 행": n - count, "외부 충족률": f"{100 * count / n:.2f}%" if n else None,
                       "값의 근거": origin(k, count), "raw 값 있는 행": raw_counts[k], "자료형": str(arrow_field.type),
                       "NULL 허용": "예" if arrow_field.nullable else "아니요", "키": d["KEY"] or None, "연결 대상": d["REFERENCE"] or None})
        desc = d["DESCRIPTION_KO"]
        if d["KEY"]:
            desc += " · 기본키 " + d["KEY"]
        if d["REFERENCE"]:
            desc += " · 연결 " + d["REFERENCE"]
        schema.append([k, str(arrow_field.type), desc])
    full = sum(f["외부 상태"] == "전 행 값 있음" for f in fields)
    filled = sum(f["외부 값 있는 행"] > 0 for f in fields)
    inds = representatives(table)
    sample = table.take(pa.array(inds, type=pa.int64())).to_pylist()
    preview = {
        "table_title": "실제 외부 적재행", "columns": ["파일 행", *table.column_names], "filters": [],
        "rows": [{"파일 행": i + 1, **row} for i, row in zip(inds,sample,strict=True)],
        "table_note": f"외부 {n:,}행 중 실제 {len(inds)}행 · 원래 {w}개 컬럼 전체 · —는 NULL. 파일 행은 1부터 시작한다."
                      if n else "이 테이블은 외부 적재 0행으로, 표시할 실제 행이 없다.",
    }
    page = dict(kind="schema", key=name, title=title, group=group, grain=grain, schema=schema, filled=filled,
                schema_note="원본 컬럼 사전과 실제 Parquet의 이름·순서·자료형을 대조했다.",
                summary=f"외부 {n:,}행 · 값이 있는 컬럼 {filled}/{w}개. {NOTES[name]}",
                source=name, row_count=n, metric_label="외부 적재행", metrics=[["raw 기준행", internal_rows],
                    ["값 있는 컬럼 / 전체", f"{filled} / {w}"], ["전 행에 값 있는 컬럼", full]],
                table_title="컬럼별 값의 범위", table_note="외부 적재행 전체에서 NULL을 직접 셌다. 0은 값으로 센다. 외부 0행인 경우 충족률은 정의되지 않는다.",
                rows=fields, columns=list(fields[0]), filters=["외부 상태", "값의 근거"], search_hint="컬럼명 · 의미 · 코드 검색",
                preview=preview, view_toggle_label="실제 외부 행 보기", view_back_label="컬럼별 집계 보기",
                checks=[["기본키",meta["PRIMARY_KEY"]], ["공개 데이터로 확인되는 범위",NOTES[name]],
                        ["원본과 외부의 관계","raw는 제공된 합성 자료이고 외부는 8개사의 공개 자료다. 방송·상품·행사 키는 외부 자료 안에서 연결한다. 두 데이터의 행 수는 서로 다른 모집단의 규모다."]],
                links=[["원재료 탐색기에서 같은 테이블", RAW_EXPLORER + "#" + name]] +
                      [[("외부 Parquet · " + Path(rel).name), rel] for rel in links])
    inventory = {"테이블": name, "자료": title, "상태": "부분 수집" if filled and filled<w else "외부 0행" if not n else "전체 컬럼에 값",
                 "외부 행": n, "raw 행": internal_rows, "값 있는 컬럼": filled, "전체 컬럼": w, "전 행 값": full,
                 "일부 행 값": filled-full, "외부 값 없는 컬럼": w-filled, "대조 파일": len(links), "한 행의 단위": grain}
    # Compress individually. The browser expands only the requested table.
    packed = base64.b64encode(gzip.compress(serial([c.to_pylist() for c in table.columns]).encode("utf-8"),mtime=0)).decode("ascii") if n else ""
    return page, inventory, packed


def trace_samples(pages):
    """Attach one supporting observation to each example using the panel builder's mapping rules."""
    wanted, references = defaultdict(dict), {}
    for p in pages:
        pk = dict(p["checks"])["기본키"].split(" + ")
        for r in p["preview"]["rows"]:
            k = p["key"]
            if k == "broadcast_products":
                ident = (r["BD_PRGM_ID"], r["GOODS_CODE"])
            else:
                ident = tuple(r[col] for col in pk)
            wanted[k][ident] = r
    links = pq.read_table(ROOT / "source_links.parquet", columns=["source_file","source_line","BD_PRGM_ID","GOODS_CODE","PROMO_CODE"]).to_pylist()
    by_file = defaultdict(list)
    for link in links:
        by_file[link["source_file"]].append(link)
    def retain(table, key):
        if key in wanted[table] and (table,key) not in references:
            references[table,key] = (r["source_url"], f"{file.name} · {line_no}행")
    for filename, group in by_file.items():
        file = ROOT / filename
        source = file.stem
        if source not in SCHEDULES | {"home","sales_episodes","commerce","commerce_extra","commerce_public_offers","social_events","commerce_coupon_terms"}:
            continue
        with file.open(encoding="utf-8-sig") as f:
            for line_no,(line, link) in enumerate(zip(f,group,strict=True),1):
                assert link["source_line"]==line_no
                bd,goods,promo = (link[k] for k in ("BD_PRGM_ID","GOODS_CODE","PROMO_CODE"))
                if not (promo or (bd,) in wanted["broadcast_results"] or (bd,) in wanted["broadcasts"]
                        or (goods,) in wanted["products"] or (bd,goods) in wanted["broadcast_products"]):
                    continue
                r = json.loads(line)
                if goods and r.get("product_name"):
                    retain("products",(goods,))
                if bd and (source in SCHEDULES - HOUR_ARCHIVES or r.get("observation_kind")=="broadcast"):
                    retain("broadcasts",(bd,))
                    if goods:
                        retain("broadcast_products",(bd,goods))
                    if r.get("reported_count_qualifier")=="as_reported" and r.get("reported_order_count") is not None:
                        retain("broadcast_results",(bd,))
                if not promo:
                    continue
                if source != "commerce_coupon_terms":
                    retain("promotions",(promo,))
                if source in {"commerce","commerce_extra"}:
                    retain("promotion_channels",(promo,"EC"))
                if goods:
                    retain("promotion_targets",(promo,"SK",goods))
                for gift in ([r["gift_name"]] if r.get("gift_name") else r.get("gift_choices",[])):
                    g = code("XF", "GS SHOP" if r["company"]=="GS샵" else r["company"],gift)
                    retain("gifts",(g,))
                    retain("promotion_gifts",(promo,"GF","01",g))
                    retain("promotion_benefits",(promo,"GF"))
                    retain("promotion_types",("GF",))
                if r.get("discount_rate_pct") is not None or source == "commerce_coupon_terms":
                    retain("promotion_benefits",(promo,"DC"))
                    retain("promotion_types",("DC",))
    for p in pages:
        k = p["key"]
        if not p["row_count"]:
            continue
        for ident, row in wanted[k].items():
            url, pointer = references[k,ident]
            row["대표 근거 원문"], row["원천 파일·행"] = url, pointer
        p["preview"]["columns"][1:1] = ["대표 근거 원문","원천 파일·행"]
        p["preview"]["table_note"] += " 대표 근거는 이 행을 구성한 원천 중 하나다."


def build():
    manifests = {x["TABLE"]: x for x in dictionary("테이블_목록.csv")}
    defs = defaultdict(list)
    for row in dictionary("컬럼_사전.csv"):
        defs[row["TABLE"]].append(row)
    reference_paths = {p.relative_to(RAW/"data") for p in (RAW/"data").rglob("*.parquet")}
    external_paths = {p.relative_to(ROOT/"data") for p in (ROOT/"data").rglob("*.parquet")}
    if reference_paths != external_paths:
        raise ValueError(f"파일 구성 불일치: {reference_paths ^ external_paths}")
    pages, inventory, compressed = [], [], {}
    for group, specs in GROUPS.items():
        for name,title,grain,_,_ in specs:
            page, item, packed = profile(name,title,grain,group,manifests[name],defs[name])
            pages.append(page)
            inventory.append(item)
            compressed[name] = packed
    assert {p["key"] for p in pages} == set(manifests)
    trace_samples(pages)
    n, files = len(pages), len(reference_paths)
    w, filled, full, with_rows = (sum(i[k] for i in inventory) for k in ("전체 컬럼","값 있는 컬럼","전 행 값","외부 행"))
    covered = sum(bool(p["row_count"]) for p in pages)
    sources = build_sources(ROOT)
    overview = dict(key="overview", title="외부 수집 데이터 커버리지", group="개요", source="raw 대조 · 2023.11.01 – 2026.10.31",
        grain="원재료 raw의 논리 테이블 1개", row_count=f"{n} / {n}",metric_label="구조가 일치한 테이블",
        summary=f"원재료와 같은 형식으로 {n}개 테이블을 만들었다. 공개 자료로 행을 채운 테이블은 {covered}개다. 편성·상품·등록 행사는 비교할 수 있고, 고객별 주문과 수익성 분석에 필요한 값은 확보하지 못했다.",
        metrics=[["외부 행이 있는 테이블",f"{covered} / {n}"],["값이 있는 컬럼", f"{filled} / {w}"], ["원천 관측행",sources["rows"]]],
        schema=[["구조 일치", f"{files}/{files} 파일", "상대 경로·연도 파티션, 컬럼 순서, Arrow 타입, NULL 허용과 스키마 메타데이터를 대조했다."],
                ["값 있는 컬럼",f"{filled/w:.1%}",f"테이블별로 구분해 센 {w}개 중 외부 값이 한 행이라도 있는 컬럼. 외부 생성 키·순번·매핑값도 포함한다."],
                ["값의 밀도",f"전체 행 {full}개 · 일부 행 {filled-full}개",f"나머지 {w-filled}개 컬럼에는 외부 값이 없다. 모든 컬럼에 값이 있는 테이블은 {sum(i['값 있는 컬럼']==i['전체 컬럼'] for i in inventory)}개다. 비어 있는 행·컬럼은 판매량 0을 의미하지 않는다."]],
        schema_note="형식 검증과 실제 값의 범위를 따로 계산했다.",
        rows=inventory, columns=list(inventory[0]),navigation_column="테이블",filters=["상태"],table_title="raw 20개 테이블과 외부 데이터 대조",
        table_note="테이블명을 누르면 컬럼별 실제 건수, 자료형, 원문 근거와 적재행을 볼 수 있다. raw 행 수는 원래 제공된 합성 데이터의 크기다.",
        checks=[["집계 단위",f"원천 {sources['rows']:,}행을 방송·상품·행사로 식별해 내부 형식 {with_rows:,}행에 담았다. 같은 원문이 여러 테이블의 근거가 되고 여러 원천 행이 한 상품으로 묶이므로 두 합계는 1:1 대응하지 않는다."],
                ["판매성과", "방송사·공급사가 회차 실적을 발표한 사례는 17건이며, 원본 ORDER_COUNT 정의로 옮긴 회차는 2건이다. 제3자 양수 거래액 추정 20,643행은 별도 자료로 조회한다. 순매출·공헌이익과 실제 혜택 사용률은 산출할 수 없다."],
                ["편성 기간", "기간 내 1,096일 중 편성 상품을 한 건 이상 확인한 날짜는 811일, 방송 ID로 식별해 broadcasts에 적재한 날짜는 398일이다. 원본 방송에는 주문 기간 시작 전인 2023년 10월의 참조 편성도 포함된다."]],
        links=[["20개 수집 원천과 보조표","#sources"],["업체별 수집 범위","#companies"],["연도별 수집 범위","#years"],["수집 절차와 근거",METHOD]])
    entries = [overview,*scope_entries(ROOT),*pages,*source_entries(ROOT,sources)]
    keys = [e["key"] for e in entries]
    assert len(keys)==len(set(keys)) and {"sources","companies","years"} <= set(keys)
    html = render(entries)
    marker = "<!-- external-all-rows -->"
    assert html.count(marker)==1
    all_rows = (HERE/"external_explorer_rows.html").read_text(encoding="utf-8")
    html = html.replace(marker,all_rows.replace("__EXTERNAL_COLUMN_DATA__",serial(compressed)))
    OUTPUT.write_text(html,encoding="utf-8")
    print(f"{OUTPUT.name}: {n} tables, {w} columns, {with_rows:,} mapped rows, {len(entries)} pages, {OUTPUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    build()
