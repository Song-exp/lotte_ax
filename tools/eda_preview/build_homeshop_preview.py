"""Build the standalone home-shopping raw-data explorer from the supplied release."""

import csv
import json
from html import escape
from os.path import relpath
from pathlib import Path

import polars as pl


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "data/raw/홈쇼핑_AX_Challenge_데이터"
OUTPUT = ROOT / "data/processed/homeshop/홈쇼핑_원천데이터_탐색기.html"

# Navigation order, table name, title, and published row grain.
GROUPS = {
    "방송과 온라인 노출": [
        ("broadcasts", "방송 편성", "방송 프로그램 1회"),
        ("broadcast_results", "방송 전체 실적", "방송 1회의 전체 주문 실적"),
        ("broadcast_products", "방송 편성상품", "방송에 편성된 상품 1종"),
        ("broadcast_contracts", "방송 계약", "협력사와 체결한 방송 계약 1건"),
        ("online_daily_traffic", "온라인 방문 세션", "하루 × 온라인 채널 × 상품 중분류"),
    ],
    "행사와 사은품": [
        ("promotions", "등록 행사", "등록된 캠페인 1건"),
        ("promotion_types", "혜택 유형", "혜택 유형 코드 1개"),
        ("promotion_benefits", "혜택 조건", "행사 × 혜택 유형"),
        ("promotion_targets", "행사 대상", "행사별 적용 대상 상품 또는 중분류"),
        ("promotion_channels", "행사 적용 매체", "행사 × 적용 판매매체"),
        ("promotion_gifts", "행사 지정 사은품", "행사 × 혜택 유형 × 조건 × 사은품"),
        ("gifts", "사은품 목록", "사은품 1종"),
    ],
    "주문 표본": [
        ("orders", "표본 주문", "상품 한 종류를 주문한 표본 주문 1건"),
        ("order_payments", "표본 결제", "표본 주문에 연결된 결제 1건"),
        ("order_promotions", "실제 사용 혜택", "표본 주문행에 적용된 혜택 1건"),
        ("order_gifts", "사은품 지급", "표본 주문행의 사은품 지급 기록"),
    ],
    "상품·회원·정산": [
        ("products", "상품 목록", "판매 상품 1종"),
        ("customers", "회원", "회원 1명"),
        ("supplier_settlements_by_product", "상품별 정산", "정산월 × 협력사·하위벤더 × 상품·단품 × 매입가·판매가"),
        ("supplier_settlement_totals", "협력사 정산 합계", "정산월 × 협력사·하위벤더 × 매입·과세 구분 × 소싱 매체"),
    ],
}


NOTES = {
    "broadcasts": "LIVE 채널에는 생방송(LV)과 재방송(RP)이 함께 있다. ELIGIBLE_PROMO_CODE는 방송 전에 지정된 행사다.",
    "broadcast_results": "순주문 건수는 총주문에서 취소와 반품을 뺀 값이다. 전환율은 주문 건수 합계를 시청 노출 합계로 나눈다. 행사별 합계에는 편성 시간과 상품 구성 차이가 반영된다.",
    "broadcast_products": "예상 판매수량과 목표 매출은 편성 지표다. 실제 주문·순주문액은 방송 전체 실적에서 확인한다.",
    "broadcast_contracts": "계약 기간과 협력사는 BD_CONT_NO로 편성에 연결한다.",
    "online_daily_traffic": "세션은 일·채널·중분류 단위다. 주문마다 연결해 합산하면 분모가 중복된다. 온라인 주문 상세는 약 10% 표본이어서 전체 온라인 전환율은 산출할 수 없다.",
    "promotions": "적용 기간은 시작 시각을 포함하고 종료 시각 직전에 끝난다. 채널별 등록 건수와 고객의 사용 건수는 각각 집계한다.",
    "promotion_types": "DC는 즉시 할인, PT는 구매 적립, GF는 구매 사은품이다. 카드 청구할인 금액은 결제 파일에서 조회한다.",
    "promotion_benefits": "할인·적립률 7은 7%를 뜻한다. 쿠폰 구분 MD는 MD즉석, PL은 플러스, MK는 마케팅이다. 적립·사은품에서는 쿠폰 구분이 비어 있다.",
    "promotion_targets": "SK이면 대상값을 상품코드에, MG이면 상품 중분류에 연결한다.",
    "promotion_channels": "EC와 ETV 주문은 온라인 매출로 귀속된다. 분석에는 주문·편성의 CHANNEL을 사용한다.",
    "promotion_gifts": "행사에 지정된 사은품의 매입가와 필수 지급 여부를 담는다. 실제 지급 기록은 order_gifts에서 조회한다.",
    "gifts": "PROL_GIFT_CODE는 지정 및 지급 테이블의 GIFT_CODE에 연결된다.",
    "orders": "OK는 완료, CN은 취소, RT는 반품이다. 순주문액은 즉시 할인 후 결제액에서 환불액을 차감한다. ETV의 참조 방송은 온라인 판매 상품의 출처다.",
    "order_payments": "CD는 카드, EP는 간편결제, BT는 계좌이체다. 카드 명세서에서 차감하는 청구할인과 결제 시점에 반영하는 즉시 할인을 구분한다.",
    "order_promotions": "이 표는 실제 사용한 행사다. 적용 가능 주문은 orders의 ELIGIBLE_PROMO_CODE로 식별한다.",
    "order_gifts": "제공사는 취소를 제외한 지급 기록을 수록했다. 완료 주문만 분석할 때는 orders의 최종 상태를 추가로 확인한다.",
    "products": "기준 단가는 상품 정보다. 주문 당시 판매 단가는 orders.SALE_UNPR에서 확인한다.",
    "customers": "연령대는 자료 종료 시점 기준이다. 휴면 여부는 마지막 12개월 전체 주문 이력으로 정해진다.",
    "supplier_settlements_by_product": "상품별 정산과 협력사 정산 합계를 비교할 때는 먼저 공통 월·협력사 단위로 집계한다.",
    "supplier_settlement_totals": "배송·반품·수수료는 전체 주문 기반 월 합계다. 같은 금액을 주문행별로 반복 연결하면 합계가 커진다.",
}


def dictionary(name):
    with (SOURCE / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


# Provider guide and column dictionary. Names supplied in master data are loaded
# below. A code that occurs in the data but lacks a definition remains explicit.
MEDIA = {"LT": "LIVE 방송 매체", "OT": "ONETV 방송 매체", "EC": "온라인 매체 (EC·ETV 매출 귀속)"}
STATUS = {"OK": "완료", "CN": "취소", "RT": "반품"}
VALUE_LABELS = {
    "CHANNEL": {"LIVE": "LIVE 방송 채널 (생방송·재방송 포함)", "ONETV": "원티비 방송 채널",
                "EC": "온라인 전용 상품 판매", "ETV": "방송 편성상품의 온라인 판매"},
    "SALE_MEDIA_CODE": MEDIA, "MEDIA_LGRP_CODE": MEDIA,
    "SRCG_MEDIA_CODE": {"TV": "TV 소싱", "EC": "온라인 소싱"},
    "PRGM_TYPE_CODE": {"LV": "생방송", "RP": "재방송"},
    "SPCOT_TYPE_CODE": {"F": "특약", "N": "일반"},
    "PURC_DIV_CODE": {"S": "특약 상품에 대응", "N": "일반 상품에 대응"},
    "ORD_STAT_CODE": STATUS, "SETL_STAT_CODE": STATUS,
    "ORD_ACPT_PATH_CODE": {"AP": "모바일 앱", "AR": "ARS", "CC": "상담원", "WB": "웹"},
    "SETL_DIV_CODE": {"CD": "카드", "EP": "간편결제", "BT": "계좌이체"},
    "COUPON_DIV_CODE": {"MD": "MD즉석 쿠폰", "PL": "플러스 쿠폰", "MK": "마케팅 쿠폰"},
    "TRG_SEL_LEVEL_CODE": {"SK": "상품 단위", "MG": "상품 중분류 단위"},
    "SEX": {"F": "여성", "M": "남성"},
    "STOP_CUST_YN": {"Y": "자료 종료 전 12개월간 주문 없음", "N": "자료 종료 전 12개월간 1회 이상 주문"},
    "CNCL_YN": {"Y": "취소·반품으로 결제 취소", "N": "결제 취소 없음"},
    "LIVE_YN": {"Y": "생방송", "N": "생방송 아님"},
    "ITMD_CODE": {"001": "상품별 단일 옵션"},
    "PROMO_STAT_CODE": {}, "TAXAT_DIV_CODE": {}, "SGROUP": {}, "DGROUP": {}, "LOWR_VNDR_CODE": {},
}
TEXT_CATEGORIES = {
    "CATEGORY_NM": "상품 분류", "REGN_NM": "회원 권역", "PROMO_TYPE_NM": "혜택 유형",
    "PROMO_NM": "행사명", "CARD_BANK_NM": "합성 카드사명", "ENTP_NM": "합성 협력사명", "MODEL_NM": "사은품명",
}


def reference_labels():
    def pairs(source, code, label):
        data = pl.read_parquet(SOURCE / "data" / source, columns=[code, label])
        distinct = data.drop_nulls().unique()
        if distinct[code].n_unique() != distinct.height:
            raise ValueError(f"코드와 명칭이 일대일로 대응하지 않습니다: {code}")
        return dict(distinct.iter_rows())

    middle = pairs("products.parquet", "MGROUP", "CATEGORY_NM")
    vendor = pairs("broadcast_contracts.parquet", "ENTP_CODE", "ENTP_NM")
    gift = pairs("gifts.parquet", "PROL_GIFT_CODE", "MODEL_NM")
    # FO as a medium group denotes general food, while the large group also covers HE.
    middle["FO"] = "일반식품"
    large = {code: label for code, label in middle.items() if code != "HE"}
    large["FO"] = "식품 대분류 (일반식품·건강식품)"
    return {
        **VALUE_LABELS, "MGROUP": middle, "LGROUP": large, "ENTP_CODE": vendor, "CLCO_CODE": vendor,
        "GIFT_CODE": gift, "PROL_GIFT_CODE": gift,
        "PROMO_TYPE_CODE": pairs("promotion_types.parquet", "PROMO_TYPE_CODE", "PROMO_TYPE_NM"),
        "PROMO_GRP_CODE": pairs("promotion_types.parquet", "PROMO_GRP_CODE", "PROMO_TYPE_NM"),
        "CARD_BANK_CODE": pairs("order_payments/*.parquet", "CARD_BANK_CODE", "CARD_BANK_NM"),
    }


def categorical_values(raw, definitions, lookups):
    result = {}
    for field in definitions:
        column = field["COLUMN"]
        if column not in lookups and column not in TEXT_CATEGORIES and column != "AGEB_CODE" and not column.endswith("_YN"):
            continue
        rows = []
        for value in raw[column].unique().sort(nulls_last=True).to_list():
            if value is None:
                meaning = "쿠폰 구분 없음" if column == "COUPON_DIV_CODE" else "원본에 값이 기록되지 않음"
            elif column in lookups:
                meaning = lookups[column].get(value, "제공 자료에 코드별 명칭 미기재")
            elif column == "AGEB_CODE":
                meaning = f"{value}대 (자료 종료 시점)"
            elif column in TEXT_CATEGORIES:
                meaning = f"{TEXT_CATEGORIES[column]} · {value}"
            else:
                meaning = {"Y": "예", "N": "아니요"}.get(value, "제공 자료에 코드별 명칭 미기재")
                meaning = f"{field['DESCRIPTION_KO']} · {meaning}"
            rows.append([value, meaning])
        result[column] = rows
    return result


def build():
    manifest = {r["TABLE"]: r for r in dictionary("테이블_목록.csv")}
    fields = dictionary("컬럼_사전.csv")
    lookups = reference_labels()
    # Keep the campaign and order examples previously discussed together across tables.
    order_ids = ["O0003005002", "O0003005089", "O0003005572"]
    example_orders = pl.read_parquet(SOURCE / manifest["orders"]["LOCATION"]).filter(
        pl.col("ORD_NO").is_in(order_ids)
    )
    example_keys = {}
    for key, names, values in [
        ("ORD_NO", ["orders", "order_promotions", "order_payments"], order_ids),
        ("PROMO_CODE", ["promotions", "promotion_benefits", "promotion_channels", "promotion_targets"],
         example_orders["ELIGIBLE_PROMO_CODE"].drop_nulls().unique().to_list()),
        ("CUST_NO", ["customers"], example_orders["CUST_NO"].unique().to_list()),
        ("GOODS_CODE", ["products"], example_orders["GOODS_CODE"].unique().to_list()),
    ]:
        example_keys.update({table: (key, values) for table in names})

    entries = []
    for group, specs in GROUPS.items():
        for name, title, grain in specs:
            meta = manifest[name]
            paths = sorted(SOURCE.glob(meta["LOCATION"]))
            raw = pl.read_parquet(paths)
            schema = []
            for col in fields:
                if col["TABLE"] == name:
                    desc = col["DESCRIPTION_KO"]
                    if col["KEY"]:
                        desc += f" · 기본키 {col['KEY']}"
                    if col["REFERENCE"]:
                        desc += " · 연결 " + col["REFERENCE"]
                    schema.append([col["COLUMN"], col["PARQUET_TYPE"], desc])
            if (len(paths) != int(meta["FILES"]) or raw.height != int(meta["ROWS"])
                    or raw.columns != [field[0] for field in schema]):
                raise ValueError(f"원천 명세 또는 조인 행 수 확인 필요: {name}")
            pk = meta["PRIMARY_KEY"].split(" + ")
            missing = raw.select(pl.any_horizontal(pl.col(pk).is_null()).sum()).item()
            duplicates = raw.height - raw.select(pk).n_unique()
            n = min(16, raw.height)
            matched = []
            if name in example_keys:
                field, values = example_keys[name]
                matched = raw[field].is_in(values).arg_true().head(n).to_list()
            # Keep complete source rows, then span the rest of the file in file order.
            spaced = [i * (raw.height - 1) // max(1, n - 1) for i in range(n)]
            indices = list(dict.fromkeys(matched + spaced))[:n]
            preview = raw[indices]
            coverage = meta["COVERAGE"]
            sample_note = "파일 순서에서 일정 간격으로 고른 예시입니다."
            if matched:
                sample_note = (f"앞 {len(matched)}행은 예시 행사 P000039101 또는 해당 주문과 연결됩니다. "
                               "나머지는 파일 순서에서 일정 간격으로 골랐습니다.")
            if n == raw.height:
                sample_note = "원본의 모든 행입니다."
            entries.append(dict(
                key=name, group=group, title=title, grain=grain, source=meta["LOCATION"], primary_key=pk,
                categories=categorical_values(raw, (f for f in fields if f["TABLE"] == name), lookups),
                summary=f"{coverage} · {grain}", schema=schema, schema_note="제공사 컬럼 사전 · 자료형, 기본키, 연결 대상",
                row_count=raw.height, metrics=[["컬럼 수", raw.width], ["원천 파일 수", int(meta["FILES"])]],
                checks=[["해석 기준", NOTES[name]], ["기본키", meta["PRIMARY_KEY"]],
                        ["전체 행 검사", f"기본키 누락 {missing:,}행 · 첫 행 이후 중복 {duplicates:,}행"]],
                search_hint="원본 예시에서 값 검색",
                source_files=[{"label": path.name, "href": Path(relpath(path, OUTPUT.parent)).as_posix()}
                              for path in paths],
                preview=dict(table_title="원본 데이터", table_note=sample_note,
                             rows=preview.to_dicts(), columns=raw.columns, filters=[]),
            ))
    if set(e["key"] for e in entries) != set(manifest):
        raise ValueError("누락된 원천 테이블")
    overview = dict(
        key="overview", group="개요", title="홈쇼핑 원천 데이터", source="롯데홈쇼핑 AX Challenge · 합성 데이터",
        summary="주문 · 방송 · 행사를 중심으로 테이블 간 연결과 원본 데이터를 살펴봅니다.",
        grain="제공 테이블 1개", schema=[], row_count=len(entries),
        metrics=[["원천 컬럼", sum(len(e["schema"]) for e in entries)],
                 ["Parquet 파일", sum(len(e["source_files"]) for e in entries)]],
        columns=[], rows=[], filters=[], checks=[], table_title="원천 테이블",
    )
    return [overview, *entries]


def column_catalog(entries):
    meanings = {(row["TABLE"], row["COLUMN"]): row["DESCRIPTION_KO"] for row in dictionary("컬럼_사전.csv")}
    cards = []
    for entry in entries:
        name, title = escape(entry["key"]), escape(entry["title"])
        columns = []
        for column, _, _ in entry["schema"]:
            field = escape(column)
            attrs = ""
            control = ""
            if column in entry["categories"]:
                attrs = f' data-category-table="{name}" data-category-field="{field}"'
                control = (f'<button type="button" class="category-open" aria-haspopup="dialog" '
                           f'aria-label="{field}의 범주값과 의미 보기">범주값</button>')
            columns.append(f"<div><dt{attrs}><code>{field}</code>{control}</dt>"
                           f"<dd>{escape(meanings[entry['key'], column])}</dd></div>")
        cards.append(f'<article><h3><a href="#{name}">{title} <code>{name}</code></a></h3>'
                     f'<dl aria-label="{title} 컬럼명과 의미">{"".join(columns)}</dl></article>')
    template = (HERE / "homeshop_column_catalog.html").read_text(encoding="utf-8")
    return template.replace("<!-- table-cards -->", "\n".join(cards))


if __name__ == "__main__":
    entries = build()
    payload = json.dumps(entries, ensure_ascii=False, default=str, allow_nan=False).replace("<", "\\u003c")
    template = (HERE / "eda_preview_template.html").read_text(encoding="utf-8")
    html = (template.replace("프로모션 데이터 탐색기", "홈쇼핑 원천 데이터 탐색기")
            .replace("프로모션 시뮬레이터", "롯데홈쇼핑")
            .replace("세븐일레븐 · 2025 POS 실습", "AX Challenge · 홈쇼핑 합성 데이터")
            .replace("<!-- overview-figure -->", (HERE / "homeshop_network.html").read_text(encoding="utf-8"), 1)
            .replace("<!-- overview-columns -->", column_catalog(entries[1:]), 1)
            .replace("<!-- explorer-annotations -->", (HERE / "homeshop_annotations.html").read_text(encoding="utf-8"), 1)
            .replace("<!-- category-dictionary -->", (HERE / "homeshop_categories.html").read_text(encoding="utf-8"), 1)
            .replace("__EDA_PAYLOAD__", payload, 1))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(html, encoding="utf-8")
    print(OUTPUT)
