"""The demo chat panel (dist/chat.js) must reach the same verdict as agent/verify.py, and read its example questions."""
import json
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

from agent import tools
from agent.payload import DEFAULT_DIR, load
from agent.verify import judge


def run_engine(cases):
    node = shutil.which("node")
    if node is None:
        import unittest
        raise unittest.SkipTest("node is not installed")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "cases.json"
        path.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
        done = subprocess.run([node, str(Path(__file__).with_name("chat_engine.mjs")), str(DEFAULT_DIR), str(path)],
                              capture_output=True, encoding="utf-8", check=True)
    return json.loads(done.stdout)


def test_demo_verdict_matches_the_agent_and_questions_are_read():
    p = load()
    rng = random.Random(11)
    cases = [{"id": item_id, "stock": None, "budget": None} for item_id in p.items]
    for item_id in rng.sample(sorted(p.items), 400):
        base = p.items[item_id]["base"]
        cases.append({"id": item_id, "stock": round(base[0] * rng.choice([1.3, 2, 4])),
                      "budget": rng.choice([None, round(base[1] * .15), round(base[1] * .6)])})
    name = max((item for item in p.model["items"] if item["decision"]), key=lambda item: item["base"][0])["name"]
    questions = [[name + " 혜택 뭐로 할까?", "store"], ["재고 2천 개면?", "store"], ["예산 50만 원으로 줄이면?", "store"],
                 ["분담률 30%로 바꾸면?", "store"], ["원가 800원이면", "store"], ["현재안은 2+1이야", "store"],
                 ["왜 그런지 근거는?", "store"], ["몇 번 시험해야 구분돼?", "store"], ["쇼호스트 바꾸면?", "store"],
                 ["재고 조건 빼줘", "store"], ["홈쇼핑 카드 할인율 7%, 사은품 원가 5천원이면?", "store"],
                 ["기준 주문 2천 건, 판매가 5만 원, 원가 3만 원", "home"], ["014215", "store"], ["없는상품 비교", "store"]]
    top = max((item for item in p.model["items"] if item["decision"]), key=lambda item: item["base"][0])
    out = run_engine({"judge": cases, "parse": questions,
                      "find": [[name, questions[0][0]], ["014215"], ["없는상품"], [next(iter(p.items.values()))["name"][:2]]]})

    assert len(out["judged"]) == len(cases)
    for case, theirs in zip(cases, out["judged"]):
        compare = tools.compare_benefits(case["id"], payload=p)
        mine = judge(compare, tools.check_limits(case["id"], stock=case["stock"], budget=case["budget"], payload=p))
        assert (theirs["ranked"], theirs["certainty"], theirs["excluded"], theirs["badges"]) == (
            mine["ranked"], mine["certainty"], mine["excluded"], mine["badges"]), case
        assert theirs["reason"] == ("" if "차이" in mine["certainty"] else mine["certainty_reason"]), case
        assert theirs["belowNoPromo"] == mine["best_below_no_promo"]
        if mine["plan_test_lifts"]:
            assert theirs["rounds"] == tools.plan_test(*mine["plan_test_lifts"].values(), payload=p)["required_rounds"]

    first, stock, budget, share, cost, plan, why, rounds, host, clear, home, home_inputs, code, unknown = out["parsed"]
    # A fully typed product name resolves to that one product even when its words also match others.
    assert first["intent"] == "compare" and first["itemQuery"] and out["found"][0] == [top["id"]] and len(out["found"][3]) >= 1
    assert (stock["patch"], stock["intent"], stock["itemQuery"]) == ({"stock": 2000}, "change", None)
    assert budget["patch"] == {"budget": 500000} and share["patch"] == {"sharePct": 30} and cost["patch"] == {"unitCost": 800}
    assert plan["plan"] == "gift_2p1" and plan["intent"] == "change"
    assert why["intent"] == "evidence" and rounds["intent"] == "test_plan"
    assert host["intent"] == "unsupported" and "본선 회차 데이터" in host["unsupported"]
    assert clear["clear"] == ["stock"] and clear["patch"] == {}
    assert home["mode"] == "home" and home["patch"] == {"cardRate": 7, "giftCost": 5000}
    assert home_inputs["patch"] == {"baseline": 2000, "price": 50000, "cost": 30000}
    assert code["itemQuery"] == "014215" and out["found"][1] == ["014215"] and out["found"][2] == []
    assert unknown["itemQuery"] == "없는상품" and unknown["intent"] == "compare"
