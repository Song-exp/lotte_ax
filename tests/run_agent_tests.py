"""Runs the agent tests without pytest:  python tests/run_agent_tests.py
The tests are plain functions with asserts, so pytest runs them too. Exit code 1 if any test fails."""
import importlib
import sys
import traceback
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    passed = failed = skipped = 0
    for path in sorted((ROOT / "tests").glob("test_agent_*.py")):
        module = importlib.import_module(f"tests.{path.stem}")
        for name in sorted(n for n in dir(module) if n.startswith("test_")):
            try:
                getattr(module, name)()
                passed += 1
            except unittest.SkipTest as reason:
                skipped += 1
                print(f"SKIP {path.stem}.{name}: {reason}")
            except Exception:
                failed += 1
                print(f"FAIL {path.stem}.{name}")
                traceback.print_exc(limit=4)
    print(f"passed {passed}, failed {failed}, skipped {skipped}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
