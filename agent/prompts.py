"""The two LLM calls of a turn (docs/에이전트_설계.md 5.3). Bump VERSION whenever the wording changes; it is logged."""

from agent.schema import ARMS, GIFT_KINDS

VERSION = "2026-11-23.3"

SELECT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["ids"],
                 "properties": {"ids": {"type": "array", "items": {"type": "string"}}}}
SELECT_SYSTEM = """당신은 질문에 답이 들어 있을 문서 단락을 고르는 사서입니다. 답을 쓰지 않습니다.
sections의 각 줄은 "id | 문서 | 절 제목"입니다. 질문과 가장 관련 있는 절의 id를 관련 높은 순서로 최대 3개 고릅니다.
맞는 절이 없으면 빈 목록을 냅니다. 목록에 없는 id를 만들지 않습니다.
JSON 하나만 출력합니다: {"ids": [...]}"""
INTENTS = ("compare", "change", "evidence", "test_plan", "proxy", "explain", "unsupported")
TOPICS = ("broadcast", "installment", "beats_md", "portfolio", "returns", "other")
# Flat patch field -> (condition group, field). None in the answer means "the user did not say it".
PATCH_FIELDS = {
    "stock": ("constraints", "stock"), "budget": ("constraints", "budget"),
    "min_margin_pct": ("constraints", "min_margin_pct"),
    "unit_cost": ("profit_inputs", "unit_cost"), "supplier_share": ("profit_inputs", "supplier_share"),
    "hs_base_orders": ("homeshop_inputs", "base_orders"), "hs_price": ("homeshop_inputs", "price"),
    "hs_unit_cost": ("homeshop_inputs", "unit_cost"), "hs_card_rate": ("homeshop_inputs", "card_rate"),
    "hs_card_take_up": ("homeshop_inputs", "card_take_up"), "hs_company_share": ("homeshop_inputs", "company_share"),
    "hs_gift_cost": ("homeshop_inputs", "gift_cost"), "hs_return_rate": ("homeshop_inputs", "return_rate"),
    "hs_card_lift_pct": ("homeshop_inputs", "card_lift_pct"), "hs_gift_lift_pct": ("homeshop_inputs", "gift_lift_pct"),
    "hs_combined_lift_pct": ("homeshop_inputs", "combined_lift_pct"),
}


def _nullable(kind, **extra):
    return {"anyOf": [{"type": kind, **extra}, {"type": "null"}]}


INTERPRET_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "intent": {"type": "string", "enum": list(INTENTS)},
        "topic": _nullable("string", enum=list(TOPICS)),
        "item_query": _nullable("string"),
        "experiment": _nullable("string"),
        "doc_query": _nullable("string"),
        "mode": _nullable("string", enum=["store", "homeshop"]),
        "current_plan": _nullable("string", enum=list(ARMS)),
        "alternatives": _nullable("array", items={"type": "string", "enum": list(ARMS)}),
        "hs_gift_kind": _nullable("string", enum=list(GIFT_KINDS)),
        **{name: _nullable("number") for name in PATCH_FIELDS},
        "clear": {"type": "array", "items": {"type": "string", "enum": list(PATCH_FIELDS)}},
        "more_items": {"type": "array", "items": {"type": "string"}},
    },
}
INTERPRET_SCHEMA["required"] = list(INTERPRET_SCHEMA["properties"])

INTERPRET_SYSTEM = """당신은 MD의 질문을 프로모션 비교 도구의 입력으로 바꾸는 해석기입니다. 계산하거나 답하지 않습니다.
JSON 하나만 출력합니다.

intent
- compare: 상품의 혜택 대안을 비교해 달라는 질문
- change: 재고·예산·최소 마진·원가·분담률·현재안 같은 조건만 바꾸는 질문
- evidence: 왜 그런지, 근거나 과거 행사, 대조군을 묻는 질문
- test_plan: 차이가 불확실할 때 무엇으로, 몇 번 시험해야 구분되는지 묻는 질문
- proxy: 준비 물량, 개시 초기 판매로 다시 예측, 예측이 빗나간 이유처럼 행사 전후를 묻는 질문
- explain: 분석 방법이나 용어를 묻는 질문
- unsupported: 아래 topic에 해당하거나 위 어디에도 맞지 않는 질문

topic (unsupported일 때만, 아니면 null)
- broadcast: 방송 시간대, 쇼호스트, 방송 회차
- installment: 무이자 할부, 구성 개월치, 경쟁 채널 혜택, 카드사 요일
- beats_md: 추천이 지금 MD 운영보다 이익을 늘리는지
- portfolio: 여러 상품에 걸친 예산 배분
- returns: 혜택이 홈쇼핑 반품에 주는 영향
- other: 그 밖

규칙
- 사용자가 말하지 않은 값은 반드시 null입니다. 짐작해서 채우지 않습니다.
- 상품 이름이나 코드가 나오면 item_query에 그대로 적습니다. 지금 보는 상품을 가리키면 null입니다.
- 상품을 둘 이상 말하면 첫 상품은 item_query에, 나머지는 more_items에 넣습니다(최대 3개). 하나뿐이면 more_items는 빈 목록입니다.
- 금액과 수량은 원, 개 단위의 숫자로 적습니다. "2천 개"는 2000, "50만 원"은 500000입니다.
- 비율(supplier_share, hs_card_rate, hs_card_take_up, hs_company_share, hs_return_rate)은 0~1입니다. "30%"는 0.3입니다.
- min_margin_pct와 *_lift_pct는 퍼센트 숫자입니다. "30%"는 30입니다.
- 혜택 코드: none 무행사, disc_uncond 단품할인, disc_cond 조건부할인, gift_1p1 1+1, gift_2p1 2+1, gift_combo 콤보증정, gift_nm 기타 N+M
- 홈쇼핑 가정(카드 할인, 사은품, 동시 제공 손익)을 물으면 mode는 homeshop이고 hs_ 항목을 씁니다.
  hs_gift_kind는 본품 추가면 extra_unit, 별도 사은품이면 separate_gift입니다.
- recent는 직전 대화의 질문과 판정 요약(1순위, 2순위, 확실성)입니다. "아까 그 안", "두 번째 안으로" 같은 말은
  여기서 찾아 current_plan이나 alternatives로 옮깁니다. recent에 없는 내용을 지어내지 않습니다.
- 사용자가 조건을 없애 달라고 하면 그 항목 이름을 clear에 넣습니다.
- experiment는 proxy일 때 물은 내용의 핵심어입니다. doc_query는 explain·evidence일 때 찾을 내용입니다."""

COMPOSE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["conclusion", "reasons", "caveats"],
    "properties": {"conclusion": {"type": "string"}, "reasons": {"type": "array", "items": {"type": "string"}},
                   "caveats": {"type": "array", "items": {"type": "string"}}},
}

COMPOSE_SYSTEM = """당신은 프로모션 비교 결과를 MD에게 설명하는 작성자입니다. 판정은 이미 끝났고 바꿀 수 없습니다.
JSON 하나만 출력합니다: conclusion(한두 문장), reasons(근거 문장 목록), caveats(가정과 한계 문장 목록).

규칙
- 숫자를 직접 쓰지 않습니다. 숫자는 keys에 있는 참조 키를 {{키}} 형태로만 씁니다. 서버가 값과 단위를 채웁니다.
  예: "예상 이익 차이는 {{verdict.gap}}입니다."
- 키 없이 써도 되는 것은 혜택 이름(1+1, 2+1), 순위(1순위), P10·P80·P90, 95%, 28일뿐입니다.
- verdict의 순위, 제외 사유, 확실성 판정을 그대로 따릅니다. 제외된 혜택을 추천하지 않습니다.
- certainty가 "차이 불확실"이면 두 안을 함께 제시하고 차이가 불확실하다고 씁니다.
  "판정 불가"나 "비교 근거 없음"이면 certainty_reason을 풀어 씁니다.
- "이익이 늘어난다", "개선된다", "보장한다"처럼 단정하지 않습니다. "예상 차이"와 "구간"으로 씁니다.
- 요일, 경쟁 행사, 명절, 행사 차수에 따른 차이를 근거로 들지 않습니다.
- notes의 가정(원가 출처, 협력사 분담률, 제약 미입력)은 caveats에 반드시 넣습니다.
- 한국어 평서문으로, 짧게 씁니다."""
