"""The evaluation runner: what it counts as a correct reading, and what it reports."""
import json

from agent.evals.run import QUESTIONS, evaluate, mismatches
from agent.llm import LLMError
from agent.prompts import INTENTS, INTERPRET_SCHEMA, TOPICS
from tests.test_agent_orchestrator import read
from tests.test_agent_tools import one_item


class Oracle:
    """Reads a question by the first matching keyword; refuses to word answers."""
    name = "oracle"
    last_usage = {"input": 10, "output": 2}

    def __init__(self, table):
        self.table = table

    def generate(self, system, user, schema, step=None):
        if step != "interpret":
            raise LLMError("no wording")
        question = json.loads(user)["question"]
        return read(**next((fields for key, fields in self.table.items() if key in question), {}))


def test_report_counts_correct_readings_fallbacks_and_tokens():
    cases = [{"id": "a", "question": "{item} 혜택 뭐로 할까?", "expect": {"intent": "compare", "item": True}},
             {"id": "b", "with_item": True, "question": "재고가 2천 개면?", "expect": {"intent": "change", "stock": 2000}},
             {"id": "c", "question": "쇼호스트를 바꾸면?", "expect": {"intent": "unsupported", "topic": "broadcast"}},
             {"id": "d", "with_item": True, "question": "예산 50만 원이면?", "expect": {"intent": "change", "budget": 500000}}]
    llm = Oracle({"혜택 뭐로": {"item_query": "초코 쿠키"}, "재고": {"intent": "change", "stock": 2000},
                  "쇼호스트": {"intent": "unsupported", "topic": "broadcast"}, "예산": {"intent": "change", "budget": 50}})
    report = evaluate(cases, llm, one_item())
    assert [row["read_ok"] for row in report["rows"]] == [True, True, True, False] and report["read_accuracy"] == .75
    assert report["rows"][3]["problems"] == ["budget: 기대 500000, 실제 50"]
    assert [row["fallback"] for row in report["rows"]] == [True, True, None, True] and report["fallback_rate"] == 1
    assert report["model"] == "oracle" and report["cases"] == 4 and report["tokens"] == {"input": 70, "output": 14}
    quiet = evaluate(cases[:1], llm, one_item(), compose="never")
    assert quiet["rows"][0]["llm_calls"] == 1 and quiet["compose"] == "never"


def test_reading_rules_and_the_question_file():
    assert mismatches({"item": False, "alternatives": ["gift_1p1"], "clear": ["stock"], "supplier_share": .3},
                      read(alternatives=["none", "gift_1p1"], clear=["stock", "budget"], supplier_share=.3)) == []
    assert mismatches({"item": True, "current_plan": "gift_2p1"}, read()) == [
        "item: 기대 True, 실제 False", "current_plan: 기대 'gift_2p1', 실제 None"]
    cases = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    assert len(cases) >= 20 and len({case["id"] for case in cases}) == len(cases)
    for case in cases:
        assert set(case["expect"]) <= {*INTERPRET_SCHEMA["properties"], "item"}, case["id"]
        assert case["expect"].get("intent", INTENTS[0]) in INTENTS and case["expect"].get("topic", TOPICS[0]) in TOPICS
