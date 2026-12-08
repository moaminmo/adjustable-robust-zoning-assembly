"""Out-of-jurisdiction NYC and Paris cadastral benchmark in isolated worker processes (Table 5)."""

import gc
import json
from pathlib import Path
import subprocess
import sys
import threading
from time import process_time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_implicit as base
from geopolicy.column_generation_anytime import solve_columns
from geopolicy.corner_geometry import CornerRectangleOracle


def worker() -> None:
    """Run one timed solve in a fresh process while sampling RSS at 50 ms intervals."""
    import psutil
    from shapely import from_wkt

    job = json.loads(sys.stdin.read())
    inputs = [
        (record, [from_wkt(g) for g in geometries], tuple(adj))
        for record, geometries, adj in job["inputs"]
    ]
    base.FastRectangleOracle = CornerRectangleOracle
    base.solve_columns = solve_columns
    gc.collect()

    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    rss = [rss0]
    done = threading.Event()

    def monitor() -> None:
        while not done.wait(0.05):
            rss.append(proc.memory_info().rss)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    cpu0 = process_time()
    row = base.run(inputs, job["scenario"], job["protocol"], job["method"])
    cpu = process_time() - cpu0
    rss.append(proc.memory_info().rss)
    done.set()
    thread.join()

    row.update(
        cpu_seconds=cpu,
        rss_start_bytes=rss0,
        sampled_peak_rss_bytes=max(rss),
        sampled_rss_increase_bytes=max(rss) - rss0,
        memory_sample_interval_seconds=0.05,
        isolated_worker=True,
    )
    print(json.dumps(row))


def main() -> None:
    if "--worker" in sys.argv:
        worker()
        return

    p = json.loads((ROOT / "configs" / "implicit_pricing_v6.json").read_text(encoding="utf-8"))
    out = ROOT / "results" / "implicit_pricing_v6"
    base.register = lambda: p
    base.OUT = out

    def run_isolated(inputs, scenario, protocol, method):
        job = {
            "inputs": [(record, [g.wkt for g in gs], adj) for record, gs, adj in inputs],
            "scenario": scenario,
            "protocol": protocol,
            "method": method,
        }
        completed = subprocess.run(
            [sys.executable, str(Path(__file__)), "--worker"],
            input=json.dumps(job),
            capture_output=True,
            text=True,
            check=True,
            cwd=ROOT,
        )
        return json.loads(completed.stdout)

    base.run = run_isolated
    base.main()


if __name__ == "__main__":
    main()
