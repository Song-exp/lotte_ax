"""Map each released home-shopping column to its role in broadcast modeling."""

import csv
from collections import defaultdict
from html import escape


# These are table-specific: the same name can denote an offered term, a used
# term, or a monthly settlement. Reject missing or overlapping assignments.
ROLES = {
    "broadcasts": [
        ("BD_PRGM_ID BD_CONT_NO", "회차·계약 연결"),
        ("BD_DATE BD_START_DT LIVE_YN CHANNEL", "편성·달력 입력 또는 매칭 조건"),
        ("PRGM_TYPE_CODE MAIN_TMSL_YN", "장편에서는 채널·생방 여부 또는 시작 시로 재현"),
        ("SPCOT_YN SPCOT_TYPE_CODE", "일반/특약 구분. 모델은 상품 마스터의 대응값 사용"),
        ("PSAL_GOAL_AMT", "기획 후보·목표달성률 분모. 프로모션 결정 전 버전 확인"),
        ("ELIGIBLE_PROMO_CODE", "회차에 등록한 행사 정의"),
        ("BD_END_DT", "관측창·실제 길이·이전 회차 종료 판정"),
        ("VIEWER_CNT", "당회 실적 분모·검증 가중치. 과거 노출로 미래 노출 추정"),
        ("USE_YN", "편성 레코드 상태 점검"),
    ],
    "broadcast_products": [
        ("BD_PRGM_ID GOODS_CODE", "방송·상품 연결과 SKU 매칭"),
        ("SALE_EXPT_CQTY EXPT_CONV_RATE PSAL_GOAL_AMT", "기획 후보. 예상전환율은 기존 EDA 벤치마크. 목표액은 편성표와 중복"),
        ("EXPT_RUN_MTIME", "사용 중인 예정 방송 길이(분)"),
        ("BD_RUNTIME PSAL_QRY_START_TIME PSAL_QRY_CLOS_TIME", "실제 길이·매출 귀속창 검산. 관측분에서 방송 길이·시작·종료로 재현"),
        ("OGDS_CMPL_SEQ GOODS_CMPL_SEQ RUN_YN USE_YN", "단일 대표상품 편성의 순번·상태 확인. 장편 내 변동 없음"),
    ],
    "broadcast_contracts": [
        ("BD_CONT_NO ENTP_NM ENTP_CODE", "계약·업체 연결. 이전 협력사 상품 이력은 전환율 EDA에서 평가"),
        ("CONT_START_DATE CONT_END_DATE", "계약 적용기간. 이 수령본의 연단위 계약에는 수수료 약정률 없음"),
    ],
    "products": [
        ("GOODS_CODE GOODS_NAME", "동일 상품 식별·이름 표시"),
        ("MGROUP CATEGORY_NM BASE_PRICE", "품목·가격 입력, 희소 상품 비교와 상한 산정"),
        ("LGROUP SGROUP DGROUP", "분류 계층 후보. 대분류는 식품을 합치고 소·세분류 코드는 이 자료에서 일대일"),
        ("ENTP_CODE", "협력사 연결. 다른 상품 과거 전환율을 이미 검증"),
        ("SPCOT_YN", "일반/특약. 기존 전환율·주문 모형에 사용"),
        ("LIMIT_SALE_YN FRAME_YN", "특약수수료유형·특약 프로그램 전용 여부. 비용·이익의 추가 후보"),
        ("TV_YN INTERNET_YN MOBILE_YN RETURN_YN", "판매·반품 가능 여부. 분석 대상 장편 상품에서 모두 Y"),
    ],
    "online_daily_traffic": [
        ("DATE CHANNEL MGROUP SESSION_CNT", "EC·ETV 일×품목 이력. 과거 7일/28일 세션 변화는 기존 EDA에서 평가"),
        ("ELIGIBLE_PROMO_CODE", "과거 온라인 행사일과 일반일의 품목 관심도를 나누는 추가 후보"),
    ],
    "promotions": [
        ("PROMO_CODE PROMO_NM", "행사 키·명칭. 이름에 들어간 시즌과 달력 중복 점검"),
        ("PROMO_START_DT PROMO_END_DT", "행사 시간창. 장편 등록 행사는 방송 시간창과 일치"),
        ("PROMO_STAT_CODE AFTR_PROMO_YN", "원천 상태 확인. 각 열 단일값"),
        ("CHANNEL MEDIA_LGRP_CODE PROMO_GRP_CODE", "채널·행사 유형 매핑. 같은 개념의 코드 중복 입력 방지"),
    ],
    "promotion_types": [
        ("PROMO_TYPE_CODE PROMO_TYPE_NM PROMO_GRP_CODE DEL_YN", "유형 코드·명칭·사용 상태 매핑"),
    ],
    "promotion_benefits": [
        ("PROMO_CODE COUPON_NO", "행사·쿠폰 연결"),
        ("PROMO_TYPE_CODE DC_SAVU_RATE MAX_DC_SAVU_AMT", "등록 유형·명목요율·상한. 주문 예측에서 실효율도 파생"),
        ("COUPON_DIV_CODE", "MD·PL·MK 쿠폰 구분. EDA에서 집계, 직접 주문·이익 트리 미사용"),
        ("ESSN_APLC_YN SEL_GIFT_NCNT", "필수 적용 여부·선택 사은품 수. 원천에서 상수 또는 행사 유형으로 결정"),
    ],
    "promotion_targets": [
        ("PROMO_CODE TRG_CODE_VAL BD_PRGM_ID OTV_PRGM_ID", "행사 대상과 직접 귀속 방송 연결"),
        ("TRG_SEL_LEVEL_CODE PROMO_APLC_YN DEL_YN", "대상 범위·상태 검증. 장편 방송 행사는 SKU 단위"),
    ],
    "promotion_channels": [
        ("PROMO_CODE SALE_MEDIA_CODE USE_YN", "적용 매체·상태 검증. 장편에서 매체는 방송 채널에 대응"),
    ],
    "promotion_gifts": [
        ("PROMO_CODE PROMO_TYPE_CODE COND_NO", "등록 행사와 사은품 조건 연결"),
        ("GIFT_CODE PUAMT", "지정 상품·매입가. 가치와 지급 비용을 분리할 입력 후보"),
        ("GIFT_PRVS_ESSN_YN", "지급필수 여부. 원천 전체 Y"),
    ],
    "gifts": [
        ("PROL_GIFT_CODE MODEL_NM OPRI", "사은품 종류·제안가. 본품 대비 제안가와 품목 적합도 후보"),
        ("LAST_SLT_YN", "최종선정 상태. 사은품 마스터 전체 Y"),
    ],
    "broadcast_results": [
        ("BD_PRGM_ID", "전수 실적을 회차에 연결"),
        ("ORDER_COUNT CANCELLED_COUNT RETURNED_COUNT", "총주문·취소·반품과 순주문. 과거 주문 이력은 기존 모형 입력"),
        ("ORD_CQTY APP_ORDER_COUNT", "주문당 수량·앱 주문 비중. 과거 앱 비중은 EDA 후보"),
        ("ORD_AMT NET_SALE_AMT REFUND_AMT FEE_PSAL_AMT", "당회 금액 실적. 과거 확정 실현 수수료율·환불금액률 후보"),
        ("PROMO_ELIGIBLE_COUNT PROMO_USED_COUNT", "적격·사용 건수. 과거 유형별 사용률 및 시나리오 검산"),
        ("CARD_RQT_DC_AMT", "방송 단위 실현 청구할인 분류. 사전 제공 요율은 미관측"),
        ("TCOM_BRDN_AMT CLCO_BRDN_AMT NORS_FEE_AMT", "당사·협력사 부담과 무이자 수수료. 비용 분해와 과거 실현율"),
        ("DRT_SPAMT_COUPON_AMT DRT_SPAMT_SAVEAMT DRT_SPAMT_GIFT_AMT", "완료 주문의 쿠폰·적립·사은품 금액 검산"),
        ("CONTB_TOT_COST_AMT CONTB_PRFT_AMT", "당사 공헌비용·공헌이익. 과거 확정 이익은 이익 모형 입력"),
    ],
    "customers": [
        ("CUST_NO", "표본 고객 연결·관측된 반복구매 구분"),
        ("SEX REGN_NM JOIN_DATE", "표본 구매자 구성·주문 시점 가입 경과일. 과거 집계 후보"),
        ("AGEB_CODE STOP_CUST_YN", "자료 종료 기준 연령대·휴면 여부. 과거 시점 활용에 제약"),
    ],
    "orders": [
        ("ORD_NO ORD_GOODS_SEQ ORD_GOODS_DTL_SEQ ORD_GOODS_DELY_SEQ CUST_NO GOODS_CODE ITMD_CODE", "표본 주문·고객·상품 연결. 단품 옵션은 001"),
        ("CHANNEL SALE_MEDIA_CODE BD_PRGM_ID SOURCE_BD_PRGM_ID ELIGIBLE_PROMO_CODE", "판매 귀속·적격성 확인. ETV 참조 ID는 방송 주문 합산에서 제외"),
        ("ORD_DT ORD_ACPT_PATH_CODE", "방송 중 주문 흐름·접수경로. 사전 모델에는 과거 집계만 후보"),
        ("ORD_STAT_CODE ORD_CQTY SALE_UNPR ORD_AMT DC_AMT SETL_AMT REFUND_AMT NET_SALE_AMT", "표본 단가·주문·결제·환불 대조. 최초 할인과 최종 쿠폰비 구별"),
        ("FEE_PSAL_AMT SPCOT_AMT DRT_SPAMT_COUPON_AMT DRT_SPAMT_SAVEAMT DRT_SPAMT_GIFT_AMT CONTB_TOT_COST_AMT CONTB_PRFT_AMT", "표본 주문별 특약·비용·이익 구성 및 정산 검산"),
    ],
    "order_payments": [
        ("SETL_NO ORD_NO CUST_NO", "표본 주문·결제 연결"),
        ("SETL_DIV_CODE SETL_STAT_CODE CARD_BANK_CODE CARD_BANK_NM", "결제수단·정상완료·실제 카드사. 과거 카드사별 적용액·구성 후보"),
        ("RQT_AMT RICT_AMT RICT_DT REPY_PSBT_AMT CNCL_YN CNCL_DT", "청구·수납·환불과 시각. 카드 비용 원금·환불 추적 검산"),
        ("PAYIN_MON_CNT NORS_YN NORS_FEE_RATE NORS_FEE_AMT", "실제 할부 개월·무이자 비용. 대조군 판정에서 제외"),
        ("CARD_DC_RATE CARD_DC_AMT TCOM_BRDN_AMT CLCO_BRDN_AMT", "실현 요율과 부담액. 과거 조건별 지급단가 추정, 사전 약정과 구분"),
        ("FRST_SETL_YN CVNT_SETL_YN", "최초결제는 상수, 간편결제 여부는 이 원천의 결제수단과 중복"),
    ],
    "order_promotions": [
        ("ORD_NO ORD_GOODS_SEQ ORD_GOODS_DTL_SEQ ORD_GOODS_DELY_SEQ PROMO_APLC_SEQ PROMO_CODE CUST_NO COUPON_NO", "표본 주문·혜택 적용순번 연결"),
        ("PROMO_TYPE_CODE PROMO_GRP_CODE DC_SAVU_AMT DC_SAVU_RATE SALE_MEDIA_CODE COUPON_DIV_CODE", "실제 사용 혜택·할인액·쿠폰 구분. 등록 조건과 대조"),
        ("CLCO_EXCT_REFT_YN", "협력사 정산 반영 여부는 전부 N. 약정 분담률을 뜻하지 않음"),
    ],
    "order_gifts": [
        ("ORD_NO ORD_GOODS_SEQ ORD_GOODS_DTL_SEQ ORD_GOODS_DELY_SEQ GOODS_CODE ITMD_CODE SALE_MEDIA_CODE", "표본 지급 내역을 원 주문에 연결"),
        ("CQTY GIFT_CODE", "실제 지급 수량·종류. 사전 지정과 비교할 결과"),
    ],
    "supplier_settlements_by_product": [
        ("EXCT_DATE CLCO_CODE LOWR_VNDR_CODE GOODS_CODE ITMD_CODE", "상품·업체·월 정산 키. 원천 단품·하위벤더 값의 변동 제한"),
        ("PUAMT SAMT SALE_UNPR", "월 정산 매입가·판매가. 이전 확정월의 계약경제성 검산 후보"),
        ("DELY_CQTY DELY_AMT DELY_SALE_AMT REGD_CQTY REGD_AMT REGD_SALE_AMT FEE_PSAL_YN FEE_PSAL_AMT", "월 정산 배송·반품·수수료. 과거 월 보조지표, 회차 직접 입력 불가"),
    ],
    "supplier_settlement_totals": [
        ("EXCT_DATE CLCO_CODE LOWR_VNDR_CODE PURC_DIV_CODE TAXAT_DIV_CODE SRCG_MEDIA_CODE", "정산 단위·매입/과세·소싱 구분. 집계 연결 기준"),
        ("DELY_CQTY DELY_AMT REGD_CQTY REGD_AMT CNCL_REGD_ACPT_AMT FEE_PSAL_YN FEE_PSAL_AMT SPCOT_AMT", "월·협력사 정산 대조. 해당월·타 채널 금액을 방송별로 반복 연결하지 않음"),
    ],
}


def render_source_audit(source, table):
    with (source / "컬럼_사전.csv").open(encoding="utf-8-sig", newline="") as handle:
        definitions = list(csv.DictReader(handle))
    roles = {}
    for name, groups in ROLES.items():
        for columns, use in groups:
            for column in columns.split():
                key = (name, column)
                if key in roles:
                    raise ValueError(f"Duplicate column role: {key}")
                roles[key] = use
    if set(roles) != {(row["TABLE"], row["COLUMN"]) for row in definitions}:
        raise ValueError("The source dictionary changed. Review column roles before publishing.")
    by_table = defaultdict(list)
    for row in definitions:
        name, column = row["TABLE"], row["COLUMN"]
        by_table[name].append((column, row["DESCRIPTION_KO"], roles[name, column]))
    details = []
    for name in ROLES:
        rows = by_table[name]
        details.append(f'<details><summary>{escape(name)} · {len(rows)}열</summary>'
                       + table(["원천 열", "제공사 설명", "현재 용도·추가 후보"], rows, f"{name} 원천 인자 검토")
                       + "</details>")
    return f"""<section id="source-audit"><h2>원천에는 있지만 모델에서 빠진 인자</h2>
<p>원천 탐색기의 {len(by_table)}개 테이블·{len(roles)}개 열을 편성 직전 시점에 맞춰 점검했습니다. 아래의 추가 후보는 모델 채택 전이며,
검증 범위는 합성자료의 LIVE·ONETV 40·60분 방송입니다. <a href="홈쇼핑_원천데이터_탐색기.html#broadcasts/PSAL_GOAL_AMT">원천 탐색기의 방송 편성 및 매출목표금액</a></p>
<div class="factor-table">{table(["우선 검토할 인자", "현재 반영 수준", "추가로 확인할 질문"], [
    ("판매예상수량·매출목표금액", "방송 패널에 보관. 예상전환율은 벤치마크이며 기획값은 주문·이익 예측 트리 입력에서 제외", "의사결정 전 기본안 버전을 확보해 기획값 추가 전후의 미래 월 오차와 목표달성률을 비교"),
    ("쿠폰 구분 MD·PL·MK", "적격 방송과 요율별 EDA에서 집계. 현 주문·이익 예측은 등록 유형·요율·상한 중심", "같은 5% 중 마케팅팀이 집행할 수 있는 MK의 비교 회차 수와 적용률을 따로 확인"),
    ("특약수수료유형·특약 프로그램 전용", "일반/특약은 사용 중. 세부 조합은 직접 이익 모형 입력에서 제외", "일반과 특약만 나눈 기준에 두 세부 조건을 추가해 미래 수수료매출·공헌이익 오차가 줄어드는지 검증"),
    ("사은품 종류·제안가·지정 매입가", "EDA에서 36개 코드의 제안가·원가 분포를 확인. 주문 예측에는 행사 유형 중심으로 반영", "본품 대비 제안가와 종류는 고객 반응에, 매입가×예상 지급 수량은 비용에 사용"),
    ("이전 확정 회차의 환불금액률·실현 수수료율·주문당 수량", "전수 실적에서 계산 가능. 직접 주문·이익 모델은 주로 과거 주문·이익 평균 사용", "이전 회차 금액 합계의 비율과 유효 회차 수를 넣어 수량 예측→순주문·이익 환산을 검증"),
    ("과거 카드사별 완료 결제액 구성·이용률", "표본 결제 EDA에서 실현 요율·비용 검산. 방송별 사전 제공 요율은 미기록", "적용 가능 카드사별 예상 원금과 당사 분담으로 비용 계산. 표본 없는 회차는 별도 표시"),
    ("과거 온라인 행사와 품목별 관심도", "단순 7일/28일 세션비는 기검증·미채택", "과거 행사일·일반일로 구분했을 때 추가 신호가 있는지 평가"),
], "원천 대비 모델 입력 누락과 검증 우선순위")}</div>
<p>예상 시청 노출(회)을 독립적으로 기록한 필드는 없습니다. 예상노출분은 방송 길이입니다. 판매예상수량과 예상전환율로 역산한 값은
당회 실현 노출을 거의 복원해 방송 전 예상의 독립 근거로 사용할 수 없습니다. 주요시간대는 이 자료의 시작 시각으로 재현됩니다.
편성·상품의 목표액은 중복이며, 같은 SKU 안에서 변하지 않는 특성은 SKU 매칭만으로 일치합니다.</p>
<h3>테이블별 전체 열 대조</h3><div class="factor-table">{''.join(details)}</div></section>"""
