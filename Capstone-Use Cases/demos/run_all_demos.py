"""Run all ten use-case demos and print a cross-domain summary.

    python demos/run_all_demos.py            # full output from every demo
    python demos/run_all_demos.py --quiet    # summary table only
    python demos/run_all_demos.py --only 6 7 # just the ground-truth demos

Each demo is also runnable on its own; this only sequences them and gathers the
per-demo result files into one table. A demo that fails a verification check
raises, and the summary records it as FAILED rather than quietly continuing,
because the point of the checks is that they can stop the run.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from _common import OUTPUTS, WIDTH

DEMOS = [
    ("01", "TSP", "demo_01_tsp"),
    ("02", "CVRP", "demo_02_cvrp"),
    ("03", "VRPTW", "demo_03_vrptw"),
    ("04", "Flow shop", "demo_04_flowshop"),
    ("05", "Job shop", "demo_05_jobshop"),
    ("06", "Knapsack", "demo_06_knapsack"),
    ("07", "Bin packing", "demo_07_binpacking"),
    ("08", "QAP", "demo_08_qap"),
    ("09", "Set cover", "demo_09_setcover"),
    ("10", "Max-cut", "demo_10_maxcut"),
]


def run_one(module_name: str, quiet: bool) -> tuple[bool, float, str]:
    started = time.time()
    buffer = io.StringIO()
    try:
        module = importlib.import_module(module_name)
        if quiet:
            with contextlib.redirect_stdout(buffer):
                module.main()
        else:
            module.main()
        return True, time.time() - started, ""
    except Exception as exc:  # a failed check is a real failure, not a warning
        if quiet:
            print(buffer.getvalue()[-1500:])
        traceback.print_exc()
        return False, time.time() - started, f"{type(exc).__name__}: {exc}"


def summarise() -> pd.DataFrame:
    """Fold the per-demo result files into one cross-domain table."""
    rows = []
    for number, label, module in DEMOS:
        path = OUTPUTS / f"{module.replace('demo_', 'demo_')}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        # These instances are small enough that the solvers usually all reach the
        # same answer. Naming a "winner" in that case would be an artefact of row
        # order, so report how many tied instead and let the reader see that the
        # comparison is uninformative at this size. The scaling probe inside each
        # demo is where the solvers actually separate.
        gaps = frame["gap_%"].fillna(0.0)
        tied = frame[gaps <= gaps.min() + 1e-9]
        uphh = frame[frame["solver"] == "uphh"]
        uphh_best = (not uphh.empty) and float(uphh["gap_%"].fillna(0.0).iloc[0]) <= gaps.min() + 1e-9
        rows.append({
            "use case": f"{number} {label}",
            "solvers": len(frame),
            "best objective": float(tied["best"].iloc[0]),
            "reached best": f"{len(tied)}/{len(frame)}"
                            + (" (all tied)" if len(tied) == len(frame) else ""),
            "uphh at best": "yes" if uphh_best else "no",
            "spread %": round(float(gaps.max() - gaps.min()), 2),
            "all feasible": bool(frame["feasible"].all()),
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quiet", action="store_true", help="suppress per-demo output")
    parser.add_argument("--only", nargs="+", default=None, help="run only these use-case numbers")
    args = parser.parse_args(argv)

    selected = [d for d in DEMOS if args.only is None or d[0].lstrip("0") in
                {o.lstrip("0") for o in args.only}]
    if not selected:
        print("no matching demos", file=sys.stderr)
        return 1

    print("=" * WIDTH)
    print("  colimits capstone: running all use-case demos on sample data")
    print("=" * WIDTH)

    outcomes = []
    for number, label, module in selected:
        if args.quiet:
            print(f"  [{number}] {label:<14} ", end="", flush=True)
        ok, seconds, error = run_one(module, args.quiet)
        outcomes.append((number, label, ok, seconds, error))
        if args.quiet:
            print(f"{'ok' if ok else 'FAILED'}   {seconds:>5.1f}s   {error}")

    print()
    print("=" * WIDTH)
    print("  SUMMARY")
    print("=" * WIDTH)
    status = pd.DataFrame(
        [{"use case": f"{n} {l}", "verified": "PASS" if ok else "FAIL", "seconds": round(s, 1)}
         for n, l, ok, s, _ in outcomes]
    )
    with pd.option_context("display.width", 200):
        print(status.to_string(index=False))

    table = summarise()
    if not table.empty:
        print()
        with pd.option_context("display.width", 220, "display.float_format", "{:,.3f}".format):
            print(table.to_string(index=False))
        OUTPUTS.mkdir(parents=True, exist_ok=True)
        combined = OUTPUTS / "summary.csv"
        table.to_csv(combined, index=False)
        print(f"\n  combined summary written to demos/outputs/{combined.name}")

    failures = [n for n, _, ok, _, _ in outcomes if not ok]
    print()
    if failures:
        print(f"  {len(failures)} demo(s) FAILED verification: {', '.join(failures)}")
        return 1
    print(f"  all {len(outcomes)} demos passed every verification check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
