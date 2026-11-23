"""Runs tests without pytest. The tests are plain functions with asserts, so pytest runs them too.

    python tests/run_agent_tests.py                 # the agent tests (standard library only)
    python tests/run_agent_tests.py analysis        # the analysis tests (needs the analysis environment)
    python tests/run_agent_tests.py test_causal_model test_agent_tools     # chosen files

Exit code 1 if any test fails.
"""
import importlib
import sys
import traceback
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def names(arguments: list[str]) -> list[str]:
    files = sorted(path.stem for path in (ROOT / "tests").glob("test_*.py"))
    if not arguments:
        return [name for name in files if name.startswith("test_agent_")]
    if arguments == ["analysis"]:
        return [name for name in files if not name.startswith("test_agent_")]
    return arguments


def main() -> int:
    passed = failed = skipped = 0
    for name in names(sys.argv[1:]):
        module = importlib.import_module(f"tests.{name}")
        for test in sorted(n for n in dir(module) if n.startswith("test_") and callable(getattr(module, n))):
            try:
                getattr(module, test)()
                passed += 1
            except unittest.SkipTest as reason:
                skipped += 1
                print(f"SKIP {name}.{test}: {reason}")
            except Exception:
                failed += 1
                print(f"FAIL {name}.{test}")
                traceback.print_exc(limit=4)
        # Some test files hold unittest.TestCase classes instead of plain functions; run those too.
        suite = unittest.defaultTestLoader.loadTestsFromModule(module)
        if suite.countTestCases():
            result = unittest.TestResult()
            suite.run(result)
            broken = result.failures + result.errors
            for case, trace in broken:
                print(f"FAIL {case.id()}")
                print(trace)
            for case, reason in result.skipped:
                print(f"SKIP {case.id()}: {reason}")
            failed += len(broken)
            skipped += len(result.skipped)
            passed += result.testsRun - len(broken) - len(result.skipped)
    print(f"passed {passed}, failed {failed}, skipped {skipped}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
