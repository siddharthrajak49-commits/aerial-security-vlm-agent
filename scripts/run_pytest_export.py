"""Run pytest against tests/test_security_agent.py and export real JSON results."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "export" / "test_results.json"


def main() -> None:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "--tb=short", "tests/test_security_agent.py"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    duration = round(time.perf_counter() - t0, 2)
    tests = []
    for line in proc.stdout.splitlines():
        m = re.match(r"^(tests/[^\s]+::\S+)\s+(PASSED|FAILED|ERROR|SKIPPED)", line.strip())
        if m:
            tests.append({"name": m.group(1), "status": m.group(2)})

    passed = sum(1 for t in tests if t["status"] == "PASSED")
    failed = sum(1 for t in tests if t["status"] in {"FAILED", "ERROR"})
    skipped = sum(1 for t in tests if t["status"] == "SKIPPED")

    payload = {
        "total": len(tests),
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "duration_sec": duration,
        "returncode": proc.returncode,
        "tests": tests,
        "raw_output": proc.stdout[-4000:],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"pytest export: {passed}/{len(tests)} passed, {failed} failed ({duration}s) -> {OUT}")
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()

