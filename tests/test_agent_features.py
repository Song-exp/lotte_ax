"""Document answers, several products in one question, wording after the table, and request limits."""
import contextlib
import json
import sqlite3
import tempfile
from pathlib import Path

from agent import docs_index
from agent.llm import LLMError
from agent.orchestrator import run_turn, word_turn
from agent.schema import new_condition, patched
from agent.server import Limiter
from tests.test_agent_orchestrator import BAD, GOOD, Scripted, read
from tests.test_agent_server import Site
from tests.test_agent_tools import one_item

RECORD = """# 실험결과 기록

## 2. 06 주 인과추정

2+1 순매출에서 가짜 개시 효과가 검출된다.

### 2.1 세부 결과

세부 내용이다.

## 3. 기준수요

기준수요는 개시 직전 28일 판매로 잡는다.
"""
REVIEW = """# 실험 검토 기록

## 1. 06 주 효과 추정

검토한 내용이다.

### 1.6 원 기록에서 고쳐 읽을 곳

| 원 기록 | 지금 문구 | 고쳐 읽기 |
| --- | --- | --- |
| 작업현황 3장, 실험결과 기록 2장 | 가짜 행사일 효과 검출 | 이상 신호 없음 |
| 12.4 | 주의 유지 | 주의를 푼다 |
"""


def two_items():
    p = one_item()
    p.model["items"].append({**p.model["items"][0], "id": "000002", "name": "테스트)딸기 우유"})
    p.items["000002"] = p.model["items"][1]
    return p


def test_sections_are_quoted_as_written_with_the_reviews_correction():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "실험결과_기록.md").write_text(RECORD + "\n## 9. 긴 장\n\n" + "가" * 2000, encoding="utf-8")
        (root / "실험_검토기록.md").write_text(REVIEW, encoding="utf-8")
        index = docs_index.Index(root)
        by_heading = {section["heading"]: section for section in index.sections}
        fix = [{"was": "가짜 행사일 효과 검출", "now": "이상 신호 없음"}]
        assert index.corrections_for(by_heading["2. 06 주 인과추정"]) == fix
        assert index.corrections_for(by_heading["2.1 세부 결과"]) == fix and index.corrections_for(by_heading["3. 기준수요"]) == []
        assert index.catalog[0].split(" | ")[1] == "실험 검토기록"            # reviewed documents come first
        picked = index.answer("아무 질문", [by_heading["2. 06 주 인과추정"]["id"], "d9s99"])
        assert picked["picked_by"] == "llm" and len(picked["quotes"]) == 1
        assert picked["quotes"][0]["text"] == "2+1 순매출에서 가짜 개시 효과가 검출된다." and picked["quotes"][0]["corrections"] == fix
        found = index.answer("기준수요는 어떻게 잡았어?")
        assert found["picked_by"] == "keyword" and found["quotes"][0]["heading"] == "3. 기준수요"
        long = index.answer("x", [by_heading["9. 긴 장"]["id"]])["quotes"][0]
        assert long["truncated"] and len(long["text"]) == docs_index.QUOTE_LIMIT
        assert index.answer("zzzz")["quotes"] == []


def test_method_question_is_answered_from_the_documents():
    section = docs_index.load().sections[0]
    llm = Scripted(read("explain", doc_query="기준수요"), {"ids": [section["id"], "d999s999"]})
    out = run_turn("기준수요는 어떻게 잡았어?", llm=llm, payload=one_item())
    assert out["type"] == "answer" and out["intent"] == "explain" and llm.steps == ["interpret", "select"]
    assert [quote["id"] for quote in out["answer"]["quotes"]] == [section["id"]] and out["answer"]["quotes"][0]["text"]
    assert section["id"] in json.loads(llm.seen[1])["sections"][0] or any(section["id"] in line for line in json.loads(llm.seen[1])["sections"])
    fallback = run_turn("대조군이 뭐야?", llm=Scripted(read("explain"), LLMError("off")), payload=one_item())
    assert fallback["type"] == "answer" and fallback["log"]["tool_calls"] == [] and "LLM" not in fallback["answer"]["conclusion"]


def test_further_products_in_one_question_are_each_compared_on_their_own():
    p = two_items()
    condition = patched(new_condition(), {"constraints": {"stock": 160}})
    llm = Scripted(read(item_query="초코 쿠키", more_items=["딸기 우유", "없는상품"]), LLMError("off"))
    out = run_turn("초코 쿠키랑 딸기 우유, 없는상품 비교해줘", condition, llm, p)
    assert out["condition"]["item_id"] == "000001" and out["answer"]["item"] == "테스트)초코 쿠키"
    assert [extra["item"] for extra in out["more"]] == ["테스트)딸기 우유", "없는상품"]
    second, third = out["more"]
    # The first product keeps the stock the user gave; the others start without constraints.
    assert "제약 위반(재고)" in out["answer"]["table"][4]["badges"] and second["answer"]["table"][4]["rank"] == 1
    assert "찾지 못했습니다" in third["answer"]["conclusion"] and "table" in second["answer"]
    assert [call["tool"] for call in out["log"]["tool_calls"]].count("find_item") == 3 and out["log"]["llm_calls"] == 2
    assert "more" not in run_turn("초코 쿠키", None, Scripted(read(item_query="초코 쿠키"), LLMError("off")), p)


def test_table_first_then_wording():
    p = one_item()
    first = run_turn("초코 쿠키 비교", None, Scripted(read(item_query="초코 쿠키")), p, compose="later")
    assert first["wording"] == "pending" and first["answer"]["fallback"] and first["log"]["llm_calls"] == 1
    worded = word_turn("초코 쿠키 비교", first["condition"], "compare", Scripted(GOOD), p)
    assert worded == {"conclusion": "범위 안 1순위는 2+1이고 2순위와의 예상 이익 차이는 +0.1만 원입니다. 차이는 불확실합니다.",
                      "reasons": ["2+1의 예상 판매는 150개입니다."], "caveats": ["협력사 분담률은 가정값입니다."], "fallback": False}
    assert word_turn("초코 쿠키 비교", first["condition"], "compare", Scripted(BAD, BAD, BAD), p) is None
    assert word_turn("x", new_condition(), "compare", Scripted(GOOD), p) is None
    assert "wording" not in run_turn("초코 쿠키 비교", None, Scripted(read(item_query="초코 쿠키"), GOOD), p)

    site = Site(Scripted(read(item_query="초코 쿠키"), GOOD), compose="later")
    try:
        reply = site.call("/api/chat", {"message": "초코 쿠키 비교"})[1]
        assert reply["wording"] == "pending" and reply["answer"]["fallback"]
        later = site.call("/api/wording", {"turn_id": reply["turn_id"]})[1]
        assert later["wording"]["conclusion"].startswith("범위 안 1순위는 2+1") and not later["wording"]["fallback"]
        with contextlib.closing(sqlite3.connect(site.database)) as db:
            stored = json.loads(db.execute("select answer from turns where id = ?", (reply["turn_id"],)).fetchone()[0])
        assert not stored["fallback"] and stored["table"] and stored["conclusion"] == later["wording"]["conclusion"]
        assert site.call("/api/wording", {"turn_id": 999})[0] == 400
    finally:
        site.close()


def test_login_attempts_and_questions_are_limited():
    limiter = Limiter(2, 60)
    assert limiter.add("a") and limiter.add("a") and not limiter.add("a") and limiter.blocked("a") and not limiter.blocked("b")
    site = Site(None, codes=["md-one"], chat_per_minute=2)
    try:
        assert [site.call("/api/login", {"code": "wrong"})[0] for _ in range(5)] == [401] * 5
        assert site.call("/api/login", {"code": "md-one"})[0] == 429            # locked even with the right code
        site.app.login_failures.events.clear()
        session = site.call("/api/login", {"code": "md-one"})[2].split(";")[0]
        statuses = [site.call("/api/chat", {"message": "x"}, cookie=session)[0] for _ in range(3)]
        assert statuses == [200, 200, 429]
    finally:
        site.close()
