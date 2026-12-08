"""One-command verification and figure reproduction suite."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also re-run exhaustive Tier 2 flat-universe and Appendix B layout checks.",
    )
    args = parser.parse_args()

    out_dir = ROOT / "results" / "replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {"status": "RUNNING", "python": sys.version, "checks": []}

    commands = [
        ("tests", ["-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"]),
        ("data_integrity", ["scripts/verify_research_data.py"]),
        ("original_frontier", ["scripts/verify_resilient_frontier.py"]),
        ("holdout_frontier", ["scripts/verify_policy_holdout.py"]),
        ("targeted_sensitivity", ["scripts/verify_targeted_sensitivity.py"]),
        ("regulatory_screens", ["scripts/audit_regulatory_applicability.py"]),
        ("manuscript_tables", ["scripts/verify_v7_tables.py"]),
        ("figures", ["scripts/build_figures.py"]),
    ]
    if args.full:
        commands.extend(
            [
                ("availability_table6", ["scripts/verify_resilience.py"]),
                ("joint_stress_table6", ["scripts/verify_resilience.py", "--joint"]),
                (
                    "tier2_cold_audit",
                    ["scripts/verify_frontier_holdout.py", "--split", "validation"],
                ),
                ("tier2_warm_closure", ["scripts/verify_final_certification.py", "--closed"]),
                ("appendix_b_witnesses", ["scripts/verify_layout_witnesses.py"]),
            ]
        )

    for label, cmd_args in commands:
        start = time.perf_counter()
        log = out_dir / f"{label}.log"
        with log.open("wb") as handle:
            run = subprocess.run(
                [sys.executable, "-X", "utf8", *cmd_args],
                cwd=ROOT,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=1800,
            )
        elapsed = time.perf_counter() - start
        record["checks"].append(
            {
                "name": label,
                "exit_code": run.returncode,
                "seconds": round(elapsed, 3),
                "log": log.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
            }
        )
        (out_dir / "audit.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"{label:24s} exit={run.returncode} ({elapsed:.2f}s)", flush=True)
        if run.returncode != 0:
            print(log.read_text(encoding="utf-8", errors="replace"), file=sys.stderr)
            raise SystemExit(run.returncode)

    record["status"] = "PASS"
    (out_dir / "audit.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("All verification checks passed.")


if __name__ == "__main__":
    main()
