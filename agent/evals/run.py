"""Runs the evaluation set against the configured LLM (docs/에이전트_구조_검토.md 3.1).

    python -m agent.evals.run [--out results.json] [--compose always|why|never]

Each case is a question with the reading it should get. The report gives how often the question was read
correctly, how often the answer fell back to the fixed template, and time and tokens per turn.
questions.json is a first draft written from the design examples; replace it with questions MDs really ask.
"""

import argparse
import json
import math
import time
from pathlib import Path

from agent.orchestrator import run_turn
from agent.payload import ROOT, Payload, load
from agent.prompts import VERSION
from agent.schema import new_condition, patched

QUESTIONS = Path(__file__).with_name("questions.json")


class _Spy:
    """Passes calls through to the LLM and keeps what the interpret step returned."""

    def __init__(self, llm):
        self._llm, self.parsed = llm, None

    def __getattr__(self, name):
        return getattr(self._llm, name)

    def generate(self, system, user, schema, step=None):
        result = self._llm.generate(system, user, schema, step=step)
        if step == "interpret" and self.parsed is None:
            self.parsed = result
        return result


def mismatches(expect: dict, parsed: dict) -> list[str]:
    """What in the reading differs from the expectation. `item` means "a product was (or was not) named"."""
    problems = []
    for name, want in expect.items():
        got = bool(parsed.get("item_query")) if name == "item" else parsed.get(name)
        if name in ("alternatives", "clear"):
            same = set(want) <= set(got or [])
        elif isinstance(want, (int, float)) and not isinstance(want, bool):
            same = isinstance(got, (int, float)) and not isinstance(got, bool) and math.isclose(got, want, rel_tol=1e-6)
        else:
            same = got == want
        if not same:
            problems.append(f"{name}: 기대 {want!r}, 실제 {got!r}")
    return problems


def evaluate(cases: list[dict], llm, payload: Payload | None = None, compose: str = "always") -> dict:
    p = payload or load()
    ranked = [item for item in p.model["items"] if item["decision"]] or p.model["items"]
    item = max(ranked, key=lambda row: row["base"][0])
    rows = []
    for case in cases:
        question = case["question"].replace("{item}", item["name"])
        condition = patched(new_condition(), {"item_id": item["id"]}) if case.get("with_item") else new_condition()
        spy = _Spy(llm)
        started = time.perf_counter()
        reply = run_turn(question, condition, spy, p, compose=compose)      # every case starts from a fresh condition
        problems = ["질문을 읽지 못함"] if spy.parsed is None else mismatches(case["expect"], spy.parsed)
        rows.append({"id": case["id"], "question": question, "read_ok": not problems, "problems": problems, "type": reply["type"],
                     "fallback": reply["answer"]["fallback"] if "verdict" in reply else None,
                     "seconds": round(time.perf_counter() - started, 2), "llm_calls": reply["log"]["llm_calls"],
                     "tokens": reply["log"]["tokens"], "wording_problems": reply["log"]["problems"]})
    worded = [row for row in rows if row["fallback"] is not None]
    seconds = [row["seconds"] for row in rows]
    return {
        "model": getattr(llm, "name", None), "prompt_version": VERSION, "data_version": p.data_version, "compose": compose,
        "cases": len(rows), "read_accuracy": sum(row["read_ok"] for row in rows) / len(rows) if rows else None,
        "fallback_rate": sum(row["fallback"] for row in worded) / len(worded) if worded else None,
        "seconds_mean": round(sum(seconds) / len(seconds), 2) if seconds else None, "seconds_max": max(seconds, default=None),
        "tokens": {kind: sum(row["tokens"][kind] for row in rows) for kind in ("input", "output")}, "rows": rows}


def main() -> None:
    from agent import llm as llm_module
    from agent.server import read_env

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compose", default="always", choices=("always", "why", "never", "later"))
    args = parser.parse_args()
    read_env(ROOT / ".env")
    report = evaluate(json.loads(QUESTIONS.read_text(encoding="utf-8")), llm_module.from_env(), compose=args.compose)
    for row in report["rows"]:
        if not row["read_ok"]:
            print(f"읽기 오류 {row['id']}: {row['question']}  →  " + "; ".join(row["problems"]))
    percent = lambda value: "—" if value is None else f"{100 * value:.0f}%"     # noqa: E731
    print(f"모델 {report['model']} · 프롬프트 {report['prompt_version']} · 데이터 {report['data_version']}")
    print(f"질문 {report['cases']}개 · 읽기 정답률 {percent(report['read_accuracy'])} · 고정 틀 대체 {percent(report['fallback_rate'])}"
          f" · 평균 {report['seconds_mean']}초, 최대 {report['seconds_max']}초 · 토큰 입력 {report['tokens']['input']:,}, 출력 {report['tokens']['output']:,}")
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
