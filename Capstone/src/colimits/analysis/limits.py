"""Where the limits are: turning raw runs into findings.

A results table says which algorithm won. This module answers the actual
research question, which is a different and harder one: at what point does each
algorithm stop being able to do the job, and what is it about the instance that
causes it.

Four analyses, each targeting a distinct sense of "limit".

**Scaling.** Fit gap against instance size per (solver, family) and report the
size at which the gap crosses a chosen threshold. That crossing point is the
headline number: "iterated local search holds under two percent up to n = 800 on
uniform TSP and degrades thereafter".

**Domination.** Per instance, how often each solver is best, and by how much it
trails when it is not. Frequency and magnitude answer different questions; a
solver that is rarely best but never far behind is the safer default.

**Performance profiles.** The Dolan-More profile, standard in optimisation
benchmarking, plots the fraction of instances on which a solver is within a
factor of the best. It is the fairest single-picture summary because it does not
let one badly scaled domain dominate the aggregate.

**Convergence.** Split the anytime traces into how much was achieved in the
first tenth of the budget versus the last half. Separates algorithms that are
fast-then-stuck from ones that are slow-then-steady, which is the difference
that matters when deciding what to run in production.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "summarise",
    "scaling_limits",
    "domination_matrix",
    "performance_profile",
    "convergence_summary",
    "ablation_table",
    "headline_findings",
]

GAP_COL = "gap_to_reference_pct"


def _gap(frame: pd.DataFrame) -> pd.Series:
    if GAP_COL in frame.columns:
        return pd.to_numeric(frame[GAP_COL], errors="coerce")
    return pd.to_numeric(frame.get("gap_percent"), errors="coerce")


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean, median and spread of the gap for each (domain, solver)."""
    work = frame.copy()
    work["gap"] = _gap(work)
    grouped = work.groupby(["domain", "solver"], sort=False).agg(
        runs=("gap", "size"),
        mean_gap=("gap", "mean"),
        median_gap=("gap", "median"),
        std_gap=("gap", "std"),
        worst_gap=("gap", "max"),
        mean_seconds=("seconds", "mean"),
        mean_evaluations=("evaluations", "mean"),
        feasible_rate=("feasible", "mean"),
    )
    return grouped.reset_index().sort_values(["domain", "mean_gap"])


def scaling_limits(frame: pd.DataFrame, threshold: float = 2.0) -> pd.DataFrame:
    """Largest instance size at which each solver still meets a gap threshold.

    The estimate is deliberately conservative: it reports the largest size whose
    *mean* gap is under the threshold **and** for which every smaller tested size
    also passed. A solver that squeaks under the bar at one size after failing at
    a smaller one has not demonstrated it holds up to that size, and reporting
    the raw maximum would flatter it.
    """
    work = frame.copy()
    work["gap"] = _gap(work)
    if "x_size" in work.columns:
        work["size"] = pd.to_numeric(work["x_size"], errors="coerce")
    elif "size" not in work.columns:
        return pd.DataFrame(columns=["domain", "solver", "threshold_pct", "max_size_within", "status"])

    rows = []
    for (domain, solver), group in work.groupby(["domain", "solver"], sort=False):
        by_size = group.groupby("size")["gap"].mean().sort_index()
        passing_prefix = None
        for size, gap in by_size.items():
            if pd.isna(gap) or gap > threshold:
                break
            passing_prefix = size
        if passing_prefix is None:
            status = "fails at smallest tested size"
        elif passing_prefix == by_size.index.max():
            status = "holds across all tested sizes"
        else:
            status = "degrades beyond this size"
        rows.append(
            {
                "domain": domain,
                "solver": solver,
                "threshold_pct": threshold,
                "max_size_within": passing_prefix,
                "largest_tested": by_size.index.max(),
                "gap_at_largest": by_size.iloc[-1],
                "status": status,
            }
        )
    return pd.DataFrame(rows).sort_values(["domain", "solver"])


def domination_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """How often each solver is best on an instance, and its typical shortfall."""
    work = frame.copy()
    work["gap"] = _gap(work)
    per_instance = work.groupby(["domain", "instance", "solver"], sort=False)["gap"].mean().reset_index()
    best = per_instance.groupby(["domain", "instance"])["gap"].transform("min")
    per_instance["is_best"] = np.isclose(per_instance["gap"], best, atol=1e-9)
    per_instance["shortfall"] = per_instance["gap"] - best

    out = per_instance.groupby(["domain", "solver"], sort=False).agg(
        instances=("instance", "nunique"),
        win_rate=("is_best", "mean"),
        mean_shortfall=("shortfall", "mean"),
        worst_shortfall=("shortfall", "max"),
    )
    return out.reset_index().sort_values(["domain", "win_rate"], ascending=[True, False])


def performance_profile(frame: pd.DataFrame, taus: np.ndarray | None = None) -> pd.DataFrame:
    """Dolan-More performance profile over all instances.

    ``rho(tau)`` is the fraction of instances on which a solver's objective is
    within a factor ``tau`` of the best achieved. ``rho(1)`` is the win rate;
    the value at large ``tau`` is the reliability, meaning the fraction of
    instances the solver did not badly fail. Reading both ends of the curve is
    how the profile avoids the trap of rewarding a solver that wins narrowly on
    many instances while collapsing on a few.
    """
    if taus is None:
        taus = np.geomspace(1.0, 4.0, 40)
    work = frame.copy()
    is_max = work["domain"].isin({"knapsack", "maxcut"})
    obj = pd.to_numeric(work["objective"], errors="coerce")
    # Convert to a common "lower is better" scale before taking ratios.
    work["cost"] = np.where(is_max, -obj, obj)
    shift = work.groupby("instance")["cost"].transform("min")
    work["cost"] = work["cost"] - shift + 1.0

    per = work.groupby(["instance", "solver"], sort=False)["cost"].mean().reset_index()
    best = per.groupby("instance")["cost"].transform("min")
    per["ratio"] = per["cost"] / best.replace(0, np.nan)

    rows = []
    n_instances = per["instance"].nunique()
    for solver, group in per.groupby("solver", sort=False):
        for tau in taus:
            rows.append(
                {
                    "solver": solver,
                    "tau": float(tau),
                    "rho": float((group["ratio"] <= tau).sum()) / max(1, n_instances),
                }
            )
    return pd.DataFrame(rows)


def convergence_summary(traces: pd.DataFrame, results: pd.DataFrame | None = None) -> pd.DataFrame:
    """Share of total improvement achieved early versus late in the budget.

    Normalised within each run, so domains with wildly different objective
    scales contribute equally. ``early_share`` near 1 means the run was
    effectively finished in the first tenth of its budget, which is a limit of a
    completely different kind from converging slowly but steadily.
    """
    if traces is None or traces.empty:
        return pd.DataFrame(columns=["solver", "early_share", "late_share", "runs"])

    rows = []
    for (solver, instance, seed), group in traces.groupby(["solver", "instance", "seed"], sort=False):
        group = group.sort_values("seconds")
        if len(group) < 2:
            continue
        start, end = float(group["best"].iloc[0]), float(group["best"].iloc[-1])
        total = start - end
        if abs(total) < 1e-12:
            continue
        horizon = float(group["seconds"].iloc[-1]) or 1.0
        at_10 = group[group["seconds"] <= 0.1 * horizon]["best"].min()
        at_50 = group[group["seconds"] <= 0.5 * horizon]["best"].min()
        at_10 = start if pd.isna(at_10) else float(at_10)
        at_50 = start if pd.isna(at_50) else float(at_50)
        rows.append(
            {
                "solver": solver,
                "instance": instance,
                "seed": seed,
                "early_share": (start - at_10) / total,
                "mid_share": (at_10 - at_50) / total,
                "late_share": (at_50 - end) / total,
            }
        )
    if not rows:
        return pd.DataFrame(columns=["solver", "early_share", "late_share", "runs"])
    frame = pd.DataFrame(rows)
    return (
        frame.groupby("solver", sort=False)
        .agg(runs=("seed", "size"), early_share=("early_share", "mean"), mid_share=("mid_share", "mean"), late_share=("late_share", "mean"))
        .reset_index()
        .sort_values("late_share", ascending=False)
    )


def ablation_table(frame: pd.DataFrame, base: str = "uphh") -> pd.DataFrame:
    """Cost of disabling each component of the unified algorithm.

    A positive ``gap_delta`` means the ablated variant is worse than the full
    method, so the removed component was earning its place. A negative value is
    equally informative and should be reported rather than buried: it means the
    component is not pulling its weight on the domains tested.
    """
    work = frame.copy()
    work["gap"] = _gap(work)
    variants = [s for s in work["solver"].unique() if str(s).startswith("uphh")]
    if base not in variants:
        return pd.DataFrame(columns=["variant", "domains", "mean_gap", "gap_delta_vs_base"])

    per_domain = work[work["solver"].isin(variants)].groupby(["solver", "domain"])["gap"].mean().unstack()
    if base not in per_domain.index:
        return pd.DataFrame(columns=["variant", "domains", "mean_gap", "gap_delta_vs_base"])
    base_row = per_domain.loc[base]

    rows = []
    for variant in per_domain.index:
        diff = per_domain.loc[variant] - base_row
        rows.append(
            {
                "variant": variant,
                "domains": int(per_domain.loc[variant].notna().sum()),
                "mean_gap": float(per_domain.loc[variant].mean()),
                "gap_delta_vs_base": float(diff.mean()),
                "worst_domain": str(diff.idxmax()) if diff.notna().any() else "",
                "worst_domain_delta": float(diff.max()) if diff.notna().any() else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("mean_gap")


def headline_findings(frame: pd.DataFrame, threshold: float = 2.0) -> list[str]:
    """Plain-language statements the results actually support.

    Written to be pasteable into the report and, more importantly, to be
    falsifiable: every sentence names the domain, the number, and the comparison
    it rests on, so a reader can check it against the tables.
    """
    findings: list[str] = []
    work = frame.copy()
    work["gap"] = _gap(work)

    dom = domination_matrix(work)
    overall = work.groupby("solver")["gap"].mean().sort_values()
    if not overall.empty:
        winner = overall.index[0]
        findings.append(
            f"Across all domains the lowest mean gap to reference is {winner} at {overall.iloc[0]:.2f}%, "
            f"against a field mean of {overall.mean():.2f}%."
        )

    uphh_rows = work[work["solver"] == "uphh"]
    if not uphh_rows.empty:
        per_domain = work.groupby(["domain", "solver"])["gap"].mean().reset_index()
        wins, losses = [], []
        for domain, group in per_domain.groupby("domain"):
            ranked = group.sort_values("gap")
            if ranked.empty or "uphh" not in set(ranked["solver"]):
                continue
            position = int(np.where(ranked["solver"].values == "uphh")[0][0]) + 1
            best_specialist = ranked[ranked["solver"] != "uphh"].iloc[0]
            uphh_gap = float(ranked[ranked["solver"] == "uphh"]["gap"].iloc[0])
            delta = uphh_gap - float(best_specialist["gap"])
            (wins if delta <= 0 else losses).append((domain, position, delta, best_specialist["solver"]))
        if wins:
            names = ", ".join(f"{d} (beats {s} by {-x:.2f} pts)" for d, _, x, s in wins)
            findings.append(f"The unified hyper-heuristic matches or beats the best baseline on: {names}.")
        if losses:
            worst = max(losses, key=lambda t: t[2])
            findings.append(
                f"Its largest shortfall is on {worst[0]}, trailing {worst[3]} by {worst[2]:.2f} percentage points; "
                f"this is the clearest evidence that domain knowledge still buys real performance."
            )

    limits = scaling_limits(work, threshold)
    degrading = limits[limits["status"] == "degrades beyond this size"]
    if not degrading.empty:
        example = degrading.sort_values("max_size_within").iloc[0]
        findings.append(
            f"Scaling limit example: on {example['domain']}, {example['solver']} stays within {threshold:.0f}% "
            f"only up to n={example['max_size_within']:.0f}, reaching {example['gap_at_largest']:.2f}% "
            f"at n={example['largest_tested']:.0f}."
        )

    if "reference_kind" in work.columns:
        proven = (work["reference_kind"] == "valid_bound").mean()
        findings.append(
            f"{100 * proven:.0f}% of runs are measured against a valid bound rather than a best-found value; "
            f"gaps on the remainder are lower bounds on the true gap."
        )

    if not dom.empty:
        # Aggregate across domains before asking who never won. Per-(domain,
        # solver) rows would flag any solver that lost a single domain, which is
        # every solver in a ten-domain study and therefore says nothing.
        overall_wins = dom.groupby("solver").apply(
            lambda g: float((g["win_rate"] * g["instances"]).sum()), include_groups=False
        )
        never_best = sorted(str(s) for s, w in overall_wins.items() if w == 0)
        if never_best:
            findings.append(
                f"Never best on any instance in the whole experiment: {', '.join(never_best)}."
            )
        champion = overall_wins.idxmax()
        findings.append(
            f"Most instance wins: {champion} ({int(overall_wins.max())} of "
            f"{int(dom['instances'].groupby(dom['domain']).first().sum())} instances)."
        )
    return findings
