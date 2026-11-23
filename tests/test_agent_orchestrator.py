"""Whole turns with a scripted LLM: what the code decides must not depend on how the LLM words things."""
import json

from agent.llm import LLMError, conform, parse_json
from agent.orchestrator import run_turn
from agent.prompts import INTERPRET_SCHEMA
from agent.schema import ConditionError, new_condition, patched
from tests.test_agent_tools import one_item


class Scripted:
    """Answers LLM calls from a list; an exception in the list is raised instead."""
    name = "scripted"

    def __init__(self, *answers):
        self.answers, self.seen, self.steps = list(answers), [], []

    def generate(self, system, user, schema, step=None):
        self.seen.append(user)
        self.steps.append(step)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return conform(answer, schema)


def read(intent="compare", **fields):
    blank = dict.fromkeys(INTERPRET_SCHEMA["properties"])
    return {**blank, "clear": [], "more_items": [], "intent": intent, **fields}


GOOD = {"conclusion": "범위 안 1순위는 2+1이고 2순위와의 예상 이익 차이는 {{verdict.gap}}입니다. 차이는 불확실합니다.",
        "reasons": ["2+1의 예상 판매는 {{compare.arms.gift_2p1.units}}입니다."], "caveats": ["협력사 분담률은 가정값입니다."]}
BAD = {"conclusion": "2+1이 500원 더 높아 이익이 늘어납니다.", "reasons": [], "caveats": []}


def test_compare_turn_uses_llm_wording_once_it_passes_the_check():
    llm = Scripted(read(item_query="초코 쿠키"), GOOD)
    out = run_turn("초코 쿠키 다음 달 혜택 뭐로 할까?", llm=llm, payload=one_item())
    assert out["type"] == "answer" and not out["answer"]["fallback"] and out["log"]["llm_calls"] == 2
    assert out["answer"]["conclusion"] == "범위 안 1순위는 2+1이고 2순위와의 예상 이익 차이는 +0.1만 원입니다. 차이는 불확실합니다."
    assert out["answer"]["reasons"] == ["2+1의 예상 판매는 150개입니다."]
    assert out["condition"]["item_id"] == "000001" and out["condition"]["version"] == 2
    assert [call["tool"] for call in out["log"]["tool_calls"]] == ["find_item", "get_baseline", "compare_benefits", "check_limits", "plan_test"]
    assert [row["rank"] for row in out["answer"]["table"]] == [None, None, None, 3, 1, None, 2]
    assert "0.5" not in llm.seen[1] and "5000" not in llm.seen[1] and "compare.arms.gift_2p1.gain" in llm.seen[1]


def test_wording_that_fails_the_check_is_replaced_by_the_fixed_answer():
    llm = Scripted(read(item_query="000001"), BAD, BAD, BAD)
    out = run_turn("000001 비교해줘", llm=llm, payload=one_item())
    assert out["answer"]["fallback"] and out["log"]["llm_calls"] == 4
    assert "참조 키 없이 쓴 숫자: 500" in out["log"]["problems"] and "rewrite_because" in llm.seen[-1]
    assert out["answer"]["conclusion"].startswith("비교 가능 범위 안 1순위는 2+1, 2순위는 기타 N+M이고 예상 이익 차이는 +0.1만 원입니다.")
    assert "혜택당" in out["answer"]["conclusion"] and "금액은 예상 차이이며 이익 개선을 보장하지 않습니다." in out["answer"]["caveats"]


def test_llm_failure_after_reading_still_answers():
    out = run_turn("000001", llm=Scripted(read(item_query="000001"), LLMError("시간 초과")), payload=one_item())
    assert out["type"] == "answer" and out["answer"]["fallback"] and out["verdict"]["best"] == "gift_2p1"
    assert run_turn("000001", llm=None, payload=one_item())["type"] == "error"


def test_constraint_change_makes_a_new_version_and_changes_the_verdict():
    condition = patched(new_condition(), {"item_id": "000001"})
    out = run_turn("재고가 160개면?", condition, Scripted(read("change", stock=160), LLMError("off")), one_item())
    assert out["condition"]["version"] == 3 and out["condition"]["source"]["stock"] == "사용자 입력"
    assert (out["verdict"]["status"], out["verdict"]["best"]) == ("single", "gift_nm")
    assert "제약 위반(재고)" in out["answer"]["table"][4]["badges"]
    cleared = run_turn("재고 조건 빼줘", out["condition"], Scripted(read("change", clear=["stock"]), LLMError("off")), one_item())
    assert cleared["condition"]["constraints"]["stock"] is None and cleared["verdict"]["best"] == "gift_2p1"


def test_changing_the_product_drops_the_previous_products_stock_budget_and_cost():
    p = one_item()
    p.model["items"].append({**p.model["items"][0], "id": "000002", "name": "테스트)딸기 우유"})
    p.items["000002"] = p.model["items"][1]
    condition = patched(new_condition(), {"item_id": "000001", "constraints": {"stock": 160, "budget": 20000, "min_margin_pct": 30},
                                          "profit_inputs": {"unit_cost": 700, "supplier_share": .3}})
    out = run_turn("딸기 우유는?", condition, Scripted(read(item_query="딸기 우유"), LLMError("off")), p)
    kept = out["condition"]
    assert kept["item_id"] == "000002" and kept["constraints"]["stock"] is None and kept["constraints"]["budget"] is None
    assert kept["profit_inputs"] == {"unit_cost": None, "supplier_share": .3} and kept["constraints"]["min_margin_pct"] == 30
    assert kept["source"]["stock"] == "상품 변경으로 초기화"
    said = run_turn("딸기 우유 재고 500개면?", condition, Scripted(read(item_query="딸기 우유", stock=500), LLMError("off")), p)
    assert said["condition"]["constraints"]["stock"] == 500 and said["condition"]["source"]["stock"] == "사용자 입력"
    same = run_turn("초코 쿠키 다시", condition, Scripted(read(item_query="초코 쿠키"), LLMError("off")), p)
    assert same["condition"]["constraints"]["stock"] == 160 and same["condition"]["profit_inputs"]["unit_cost"] == 700


def test_payload_is_reread_when_its_files_change_and_survives_a_half_written_file():
    import json, os, tempfile
    from pathlib import Path
    from agent.payload import ANALYSIS_PREFIX, MODEL_PREFIX, load
    source = one_item()
    with tempfile.TemporaryDirectory() as folder:
        model, analysis = Path(folder) / "model-data.js", Path(folder) / "analysis-data.js"

        def write(units, tick):
            source.model["items"][0]["base"][0] = units
            model.write_text(MODEL_PREFIX + json.dumps(source.model, ensure_ascii=False) + ";\n", encoding="utf-8")
            analysis.write_text(ANALYSIS_PREFIX + json.dumps(source.analysis, ensure_ascii=False) + ";\n", encoding="utf-8")
            for path in (model, analysis):
                os.utime(path, ns=(tick, tick))

        write(100.0, 1_000_000_000)
        first = load(folder)
        assert load(folder) is first and first.items["000001"]["base"][0] == 100
        write(120.0, 2_000_000_000)
        second = load(folder)
        assert second is not first and second.items["000001"]["base"][0] == 120 and second.data_version != first.data_version
        model.write_text(MODEL_PREFIX + '{"items": [', encoding="utf-8")
        os.utime(model, ns=(3_000_000_000, 3_000_000_000))
        assert load(folder) is second
        write(130.0, 4_000_000_000)
        assert load(folder).items["000001"]["base"][0] == 130


def test_recent_turns_reach_the_reader_as_labels_and_steps_are_timed():
    history = [{"question": "초코 쿠키 혜택 뭐로 할까?", "intent": "compare", "best": "2+1", "second": "기타 N+M", "certainty": "차이 불확실"}]
    llm = Scripted(read("change", current_plan="gift_nm"), GOOD)
    llm.last_usage = {"input": 100, "output": 20}
    condition = patched(new_condition(), {"item_id": "000001"})
    out = run_turn("아까 그 두 번째 안을 현재안으로 해줘", condition, llm, one_item(), history=history)
    assert json.loads(llm.seen[0])["recent"] == history and llm.steps == ["interpret", "compose"]
    assert out["condition"]["current_plan"] == "gift_nm" and out["answer"]["table"][6]["current"]
    assert out["log"]["tokens"] == {"input": 200, "output": 40} and set(out["log"]["timings"]) == {"interpret", "tools", "compose"}


def test_compose_setting_decides_when_the_llm_words_the_answer():
    p, condition = one_item(), patched(new_condition(), {"item_id": "000001"})
    never = run_turn("비교", condition, Scripted(read()), p, compose="never")
    assert never["answer"]["fallback"] and never["log"]["llm_calls"] == 1 and "compose" not in never["log"]["timings"]
    assert run_turn("비교", condition, Scripted(read()), p, compose="why")["log"]["llm_calls"] == 1
    why = run_turn("왜 그래?", condition, Scripted(read("evidence"), GOOD), p, compose="why")
    assert why["log"]["llm_calls"] == 2 and not why["answer"]["fallback"]


def test_evidence_question_shows_past_events_and_diagnosis():
    p, condition = one_item(), patched(new_condition(), {"item_id": "000001"})
    p.analysis["pretrend_sensitivity"] = [{"arm": "gift_2p1", "outcome": "revenue", "breakdown_Mbar": .7, "sensitive": True}]
    llm = Scripted(read("evidence"), LLMError("off"))
    out = run_turn("왜 2+1이 더 나아?", condition, llm, p)
    assert out["answer"]["evidence"]["history"] == [
        {"start": "2025-03-01", "name": "2+1", "units": "150개", "effect": "+50개", "pred_error": "-6.7%"}]
    assert out["answer"]["evidence"]["diagnosis"] == ["2+1 유형 진단: 순매출 민감도 취약"] and out["answer"]["evidence"]["note"] is None
    assert "evidence.types.gift_2p1.events" in llm.seen[1] and "1453" not in llm.seen[1]
    plain = run_turn("비교", condition, Scripted(read(), LLMError("off")), p)
    assert "evidence" not in plain["answer"]
    p.model["history"].clear()
    assert "분석 행사가 없어" in run_turn("왜?", condition, Scripted(read("evidence"), LLMError("off")), p)["answer"]["evidence"]["note"]


def test_missing_ambiguous_and_unknown_items():
    p = one_item()
    assert run_turn("혜택 뭐로 할까?", llm=Scripted(read()), payload=p)["missing"] == ["item_id"]
    unknown = run_turn("없는상품 비교", llm=Scripted(read(item_query="없는상품")), payload=p)
    assert unknown["type"] == "answer" and "기준수요 근거" in unknown["answer"]["conclusion"] and "verdict" not in unknown
    p.model["items"].append({**p.model["items"][0], "id": "000002", "name": "테스트)초코 파이"})
    many = run_turn("초코", llm=Scripted(read(item_query="초코")), payload=p)
    assert many["type"] == "clarify" and len(many["candidates"]) == 2


def test_invalid_input_and_unsupported_questions_do_not_compute():
    p = one_item()
    bad = run_turn("분담률 500%", llm=Scripted(read("change", supplier_share=5)), payload=p)
    assert bad["type"] == "clarify" and bad["missing"] == ["supplier_share"] and bad["log"]["tool_calls"] == []
    host = run_turn("쇼호스트 바꾸면?", llm=Scripted(read("unsupported", topic="broadcast")), payload=p)
    assert "지원하지 않습니다" in host["answer"]["conclusion"] and "본선 회차 데이터" in host["answer"]["conclusion"]
    assert host["log"]["tool_calls"] == []
    card = run_turn("물량 얼마나 준비해?", llm=Scripted(read("proxy", experiment="매진")), payload=p)
    assert card["answer"]["conclusion"] == "P80으로 잡으면 부족 12%"


def test_homeshop_turn_asks_for_what_is_missing_then_answers():
    p = one_item()
    first = run_turn("카드랑 사은품 중 뭐가 나아?", llm=Scripted(read(mode="homeshop")), payload=p)
    assert first["type"] == "clarify" and first["missing"][:3] == ["base_orders", "price", "unit_cost"] and len(first["missing"]) == 7
    second = run_turn("기준 1000건, 판매가 49000원, 원가 28000원, 카드 5%에 적용률 65%, 회사 부담 60%, 사은품 3200원",
                      first["condition"], Scripted(read(hs_base_orders=1000, hs_price=49000, hs_unit_cost=28000, hs_card_rate=.05,
                                                        hs_card_take_up=.65, hs_company_share=.6, hs_gift_cost=3200)), p)
    assert second["type"] == "clarify" and second["missing"] == ["gift_kind"]
    third = run_turn("별도 사은품이야", second["condition"], Scripted(read(hs_gift_kind="separate_gift")), p)
    assert third["type"] == "answer" and "카드 할인" in third["answer"]["conclusion"] and "-41.4만 원" not in third["answer"]["conclusion"]
    assert third["answer"]["conclusion"].startswith("제약을 충족한 대안 중 1순위는 무행사이고")
    assert "증가율 상태: 편의점 가정" in third["answer"]["caveats"]


def test_condition_rules_and_json_parsing():
    base = new_condition()
    assert patched(base, {}) is not base and patched(base, {})["version"] == 1
    for patch in ({"constraints": {"stock": -1}}, {"mode": "tv"}, {"alternatives": ["gift_9p9"]}, {"unknown": 1},
                  {"constraints": {"color": 1}}, {"profit_inputs": {"unit_cost": "싸게"}}):
        try:
            patched(base, patch)
        except ConditionError:
            continue
        raise AssertionError(f"{patch} must be rejected")
    schema = {"type": "object", "required": ["a"], "additionalProperties": False, "properties": {"a": {"type": "number"}}}
    assert parse_json('```json\n{"a": 1}\n```', schema) == {"a": 1}
    for text in ("not json", '{"a": "x"}', '{"b": 1}', '{"a": 1, "c": 2}'):
        try:
            parse_json(text, schema)
        except LLMError:
            continue
        raise AssertionError(f"{text} must be rejected")
