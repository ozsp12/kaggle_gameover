#!/usr/bin/env python3
"""Run release QA without modifying the historical experiment."""
import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true", help="Also run the seven archive module checks")
    p.add_argument("--dois", action="store_true", help="Also resolve DOIs online")
    p.add_argument("--output", type=Path, default=ROOT / "build" / "qa")
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    stages = [
        ("regression_tests", ["-m", "unittest", "discover", "-s", "tests", "-v"], True),
        ("scoreboard_replay", ["src/scoreboard.py"], True),
        ("module_audit", ["src/verify.py"], args.full),
        ("doi_resolution", ["paper/references/check_dois.py", "--output", str(out / "doi_audit.csv")], args.dois),
    ]
    results = []
    for label, command, enabled in stages:
        if not enabled:
            results.append({"stage": label, "status": "skipped", "reason": "Not requested"})
            continue
        start = time.monotonic()
        log = out / (label + ".log")
        with log.open("w", encoding="utf-8") as handle:
            try:
                run = subprocess.run([sys.executable, *command], cwd=ROOT,
                                     stdout=handle, stderr=subprocess.STDOUT, timeout=900)
                code, status = run.returncode, "pass" if run.returncode == 0 else "fail"
            except subprocess.TimeoutExpired:
                code, status = None, "timeout"
        results.append({"stage": label, "status": status, "exit_code": code,
                        "seconds": round(time.monotonic() - start, 3),
                        "command": [sys.executable, *command], "log": log.name})
        print(f"{label}: {status} ({log.name})", flush=True)
    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "python": platform.python_version(), "stages": results}
    (out / "qa.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {out / 'qa.json'}")
    return int(any(r["status"] in {"fail", "timeout"} for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
