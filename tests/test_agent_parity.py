"""The Python tools and the dashboard's JS must give the same numbers (docs/에이전트_설계.md 5.4)."""
import json
import math
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

from agent import tools
from agent.payload import DEFAULT_DIR, load

FIELDS = (("units", "units"), ("revenue", "revenue"), ("benefit", "benefit"), ("profit", "profit"), ("gain", "gain"),
          ("lift", "lift_pct"), ("breakeven", "breakeven_pct"), ("stockNeed", "stock_need"))
HOMESHOP = (("orders", "orders"), ("gross", "gross"), ("benefitCost", "benefit_cost"), ("delta", "delta"), ("margin", "margin_pct"))


def run_dashboard(cases, dist=DEFAULT_DIR):
    node = shutil.which("node")
    if node is None:
        import unittest
        raise unittest.SkipTest("node is not installed")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "cases.json"
        path.write_text(json.dumps(cases), encoding="utf-8")
        script = Path(__file__).with_name("parity_js.mjs")
        done = subprocess.run([node, str(script), str(dist), str(path)], capture_output=True, encoding="utf-8", check=True)
    return json.loads(done.stdout)


def same(a, b):
    return a is None and b is None or (a is not None and b is not None and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6))


def test_store_and_homeshop_numbers_match_the_dashboard():
    p = load()
    rng = random.Random(7)
    store = [{"id": item_id, "cost": None, "share": None} for item_id in p.items]
    for item_id in rng.sample(sorted(p.items), 300):
        store.append({"id": item_id, "cost": rng.choice([None, rng.randint(100, 5000)]), "share": rng.choice([None, 0, 30, 100])})
    homeshop = [{"baseline": rng.randint(50, 5000), "price": rng.randint(9000, 300000), "cost": rng.randint(3000, 150000),
                 "stock": rng.randint(50, 6000), "budget": rng.randint(0, 20_000_000), "minimum": rng.choice([0, 20, 30, 45]),
                 "cardRate": rng.choice([0, 3, 5, 7.5]), "cardUse": rng.choice([0, 40, 65, 100]), "cardShare": rng.choice([0, 50, 60, 100]),
                 "giftCost": rng.randint(0, 20000), "cardLift": rng.uniform(-20, 60), "giftLift": rng.uniform(-20, 150),
                 "combinedLift": rng.uniform(-20, 200)} for _ in range(200)]
    js = run_dashboard({"store": store, "homeshop": homeshop})
    assert len(js["store"]) == len(store) == len(p.items) + 300 and len(js["homeshop"]) == len(homeshop)

    for case, expected in zip(store, js["store"]):
        out = tools.compare_benefits(case["id"], unit_cost=case["cost"],
                                     supplier_share=None if case["share"] is None else case["share"] / 100, payload=p)
        assert [row["arm"] for row in expected["rows"]] == list(out["arms"])
        for row in expected["rows"]:
            mine = out["arms"][row["arm"]]
            assert mine["in_range"] == row["inRange"]
            assert mine["support"] == (None if row["support"] is None else tools.SUPPORT[row["support"]])
            for theirs, ours in FIELDS:
                assert same(row[theirs], mine[ours]), (case, row["arm"], theirs, row[theirs], mine[ours])

    names = {"무행사": "none", "카드 할인": "card", "사은품": "gift", "동시 제공": "both"}
    blockers = {"재고": "재고", "예산": "예산", "이익률": "이익률"}
    for case, expected in zip(homeshop, js["homeshop"]):
        out = tools.simulate_homeshop(
            case["baseline"], case["price"], case["cost"], card_rate=case["cardRate"] / 100, card_take_up=case["cardUse"] / 100,
            company_share=case["cardShare"] / 100, gift_cost=case["giftCost"], card_lift_pct=case["cardLift"],
            gift_lift_pct=case["giftLift"], combined_lift_pct=case["combinedLift"], stock=case["stock"], budget=case["budget"],
            min_margin_pct=case["minimum"], payload=p)
        for row in expected:
            mine = out["arms"][names[row["name"]]]
            for theirs, ours in HOMESHOP:
                assert same(row[theirs], mine[ours]), (case, row["name"], theirs, row[theirs], mine[ours])
            assert [blockers[name] for name in row["blockers"]] == mine["violations"], (case, row["name"])


def test_paid_unit_basis_matches_the_dashboard():
    """With goods per paid unit above 1 (free units recorded as goods), cost and benefit use the recorded quantity."""
    from agent.payload import MODEL_PREFIX, Payload
    source = load()
    with tempfile.TemporaryDirectory() as folder:
        site = Path(folder)
        model = json.loads(json.dumps(source.model))
        model["meta"].update({"unit_basis": "paid", "goods_per_paid": {"gift_1p1": 1.24, "gift_2p1": 1.05, "gift_nm": 1.01},
                              "stock_per_paid": {"gift_1p1": 1.9, "gift_2p1": 1.18, "gift_nm": 1.1}})
        (site / "model-data.js").write_text(MODEL_PREFIX + json.dumps(model, ensure_ascii=False) + ";\n", encoding="utf-8")
        for name in ("analysis-data.js", "compare.js", "app.js"):
            shutil.copy(DEFAULT_DIR / name, site / name)
        p = Payload.from_dir(site)
        rng = random.Random(3)
        store = [{"id": item_id, "cost": rng.choice([None, rng.randint(100, 5000)]), "share": rng.choice([None, 0, 50])}
                 for item_id in rng.sample(sorted(p.items), 400)]
        js = run_dashboard({"store": store, "homeshop": []}, site)
    assert len(js["store"]) == 400
    for case, expected in zip(store, js["store"]):
        out = tools.compare_benefits(case["id"], unit_cost=case["cost"],
                                     supplier_share=None if case["share"] is None else case["share"] / 100, payload=p)
        for row in expected["rows"]:
            for theirs, ours in FIELDS:
                assert same(row[theirs], out["arms"][row["arm"]][ours]), (case, row["arm"], theirs, row[theirs], out["arms"][row["arm"]][ours])
