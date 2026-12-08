"""Rigid equal per-borough ceilings vs. pooled coordination/exposure limits (Table 10)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from geopolicy.resilient_frontier import enumerate_capacity_frontier, solve_capacity
from geopolicy.scenario_cache import PrefixRecourseBank
from targeted_sensitivity import cases, read, write


class EqualAllocationBank(PrefixRecourseBank):
    """Restricts per-area recourse packings to ``q_a <= 2`` and ``d_a <= 4``."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.allocation_options = {}

    def options(self, event, area: int, package: int):
        parent = super().options(event, area, package)
        key = id(parent)
        if key not in self.allocation_options:
            self.allocation_options[key] = [
                v for v in parent if v["coordination"] <= 2 and v["exposed_units"] <= 4
            ]
        return self.allocation_options[key]


def main() -> None:
    out = ROOT / "results" / "equal_allocation_v1"
    protocol = {
        "role": "Equal per-borough allocation comparison against pooled Q = 10, D = 20",
        "global_Q": 10,
        "global_D": 20,
        "local_Q": 2,
        "local_D": 4,
        "policy_budget": 10,
        "rule": "Equal local ceilings (q <= 2, d <= 4) across all five boroughs",
    }
    write(out / "protocol.json", protocol)

    rows = []
    for name in ("relative_small", "relative_middle"):
        data = read(ROOT / "results" / "robust_capacity_v2" / name / "catalogue.json")
        scenarios, stock = cases(data, 100, 10, (0, 1, 1, 2), 4)
        bank = EqualAllocationBank(scenarios, [len(a["ids"]) for a in data["inputs"]], stock, 10)
        result = solve_capacity(bank, 10, 20, initial_policy=(3,) * 5, time_limit=120)
        worst = tuple(result["full_policy_check"]["worst_event"])
        bank.events = tuple(sorted(bank.events, key=lambda e: (e != worst, e)))
        cert = enumerate_capacity_frontier(bank, 20, [10])
        value = cert["frontier"][10]["capacity"]
        assert (
            result["status"] == "OPTIMAL"
            and result["capacity_lower"] == result["capacity_upper"] == value
        )
        check = bank.worst(cert["frontier"][10]["policy"], 20)
        assert check["capacity"] == value
        write(out / f"{name}_certificate.json", cert)
        rows.append(
            {
                "group": name,
                "capacity": value,
                "result": result,
                "full_event_check": check,
            }
        )
        print(name, "equal local allocation:", value, flush=True)

    write(out / "results.json", {"status": "PASS", "protocol": protocol, "rows": rows})


if __name__ == "__main__":
    main()
