# Where are the limits of state-of-the-art algorithms for combinatorial optimisation?

MSc Business Analytics capstone (UCD Smurfit, project IT6). A reproducible study
across **ten combinatorial optimisation problems in four families**, comparing
domain-specific state-of-the-art algorithms against **one unified hyper-heuristic
that solves all ten without knowing which problem it is looking at**.

The research question is not "which algorithm wins". It is: *at what instance
size, and under what structural conditions, does each approach stop working, and
how much of state-of-the-art performance is search strategy rather than domain
knowledge?*

![Architecture](docs/architecture.png)

The diagram reads bottom-up: instances build domains, domains expose typed
heuristics, the barrier hides everything else, solvers act through it, and the
runner turns that into evidence. Source is
[`docs/architecture.excalidraw`](docs/architecture.excalidraw) (editable at
[excalidraw.com](https://excalidraw.com)); the PNG and SVG are regenerated from
it by `tools/make_architecture_diagram.py` and `tools/render_diagram.py`, so the
picture cannot drift from the description without someone noticing.

---

## The two things that make this a study rather than a bake-off

**A strict domain barrier.** Every solver reaches its problem through the HyFlex
protocol: it can ask how many low-level heuristics exist, what type each one is,
and what objective value results from applying one. It cannot see a distance
matrix, a capacity, or a due date. A solver written above that barrier is by
construction a solver for all ten problems rather than ten separate solvers, so
any performance difference measures the search strategy and nothing else.

**Ground truth wherever it exists.** Knapsack is solved to proven optimality by
dynamic programming; bin packing has an exact material bound; every other domain
carries a valid analytic bound. Gaps are reported against a proven optimum or a
valid bound where one exists and against the best value found otherwise, with
the distinction recorded per row. A gap measured against "whatever the best
heuristic happened to find" is not evidence about limits, and the results say
which kind each number is.

---

## The problems

| Family | Problems | Encoding | Why it is in the study |
|---|---|---|---|
| Routing | TSP, CVRP, VRPTW | permutation, route set | A ladder of constraint tightness at fixed structure |
| Scheduling | Flow shop, Job shop | permutation | Isolates neutrality: PFSP has none, JSSP has large plateaus |
| Packing | 0/1 Knapsack, Bin packing | binary, grouping | Ground truth: proven optima and exact bounds |
| Assignment and covering | QAP, Set cover, Max-cut | permutation, binary | The known-hard cases: ruggedness, tight constraints, many optima |

Ten problems, four encodings. That collapse is what makes a single unified
algorithm possible at all: an operator written for a permutation works unchanged
on the TSP, the flow shop, the job shop and the QAP, because at the level of the
encoding those problems are the same object under different objectives.

## The algorithms

Nine baselines, each the standard representative of its family and each running
on all ten domains through the same barrier: random search, multi-start descent,
simulated annealing, tabu search, iterated local search, iterated greedy, a
memetic genetic algorithm, GRASP, and adaptive large neighbourhood search.
Reference solvers (knapsack DP, CP-SAT models, analytic bounds) break the
barrier deliberately and are labelled as such.

**UPHH**, the unified portfolio hyper-heuristic, is the contribution. Five ideas:

1. **Compound arms.** The unit of choice is the *pair* (perturbation, local
   search), plus pure-intensification and recombination arms, rather than an
   individual heuristic with a hardcoded "always descend afterwards" rule.
2. **Context-conditioned selection.** A separate bandit per discretised search
   state, with a hierarchical fallback to a pooled bandit until a context has
   enough observations to be trusted.
3. **Cost-normalised credit.** Rewards are improvement per unit of budget
   consumed. Without this the expensive operators dominate the credit table
   while eating the entire budget.
4. **An acceptance portfolio.** The acceptance criterion is itself bandit-selected
   each segment, from strict descent through late acceptance to Metropolis.
5. **Elites with structured restarts.** Restarts resume from an elite with a
   heavy kick rather than from scratch, preserving structure while escaping.

Every one of these can be switched off by a flag, which is what makes the
ablation table a measurement rather than an assertion.

---

## Demos: every use case, runnable

`demos/` holds one self-contained script per use case. Each loads a small
instance from a **real benchmark file format**, runs a solver panel under
identical budgets, prints the actual solution, and verifies it.

```bash
python demos/run_all_demos.py            # all ten  (about 7 minutes)
python demos/run_all_demos.py --quiet    # summary table only
python demos/run_all_demos.py --only 6 7 # just the two with proven optima
python demos/demo_01_tsp.py              # or any one on its own
```

Sample data covers TSPLIB, CVRPLIB, Solomon, Taillard, QAPLIB, OR-Library,
G-set and Falkenauer formats, so swapping in a real downloaded instance is a
one-line change. Use cases 06 (knapsack) and 07 (bin packing) carry a **proven
optimum**, which lets those demos assert that no solver ever exceeds it. See
[`demos/README.md`](demos/README.md), and
`demos/outputs/transcript.txt` for a captured run.

---

## Install and run

```bash
pip install -e ".[dev,analysis]"
pytest                       # 154 tests, including the cross-domain invariants
colimits list                # available solvers and instance families
```

A small experiment:

```bash
colimits run \
  --solvers ils sa alns uphh \
  --instances "tsp:n=200,seed=1" "qap:n=40,seed=1" "knapsack:n=500,seed=1" \
  --repetitions 5 --seconds 10 --out results --tag demo

colimits analyse results/demo_results.csv --out results/analysis
```

Instance specs are `family:key=value,...`. Sizes, structure, capacity tightness,
time-window width and value correlation are all sweepable, because instance
*structure* turns out to determine where an algorithm fails at least as much as
instance size does.

Real benchmark instances load alongside generated ones and are interchangeable
everywhere downstream:

```python
from colimits.instances.loaders import load_tsplib, load_qaplib, load_solomon
domain = load_tsplib("data/pr1002.tsp", best_known=259045)
```

TSPLIB, CVRPLIB, Solomon, Taillard, QAPLIB, OR-Library and G-set formats are
parsed from plain text with no third-party dependency.

---

## Layout

```
src/colimits/
  core/         RNG, budget accounting, encodings, the domain barrier
  ops/          Low-level heuristics per encoding, shared across problems
  problems/     The ten domains
  instances/    Seeded generators and benchmark-format loaders
  algorithms/   Nine baselines, exact solvers, analytic bounds
  hyper/        Credit assignment, acceptance criteria, landscape probing, UPHH
  bench/        Registry, experiment runner, CLI
  analysis/     Scaling limits, domination, performance profiles, ablations
tests/          Cross-domain invariants, parametrised over all ten domains
docs/           Architecture decision records and the research design
```

## Reproducibility

Every stochastic decision flows through a seeded generator. Runs are bounded by
both wall-clock time and objective evaluations, and both are reported: the first
is what practitioners care about, the second is machine independent and is the
currency for any claim meant to survive different hardware. Results bundles
carry the full configuration, the command line, and the environment.

## What the tests are actually for

Two invariants in `tests/test_domains.py` each caught a real defect during
development, and both are the kind that would have quietly invalidated results
rather than crashing:

- `test_delta_evaluation_matches_full_evaluation` caught local searches that
  wrote an exact objective *and* reported a delta, which the barrier then applied
  on top. The double-counting produced knapsack solutions scoring **above the
  proven dynamic-programming optimum**.
- `test_operators_preserve_feasibility` caught a bin-packing swap whose
  feasibility check ran after the items had already moved, and a knapsack
  exchange whose rollback restored two bits but not the items that repair had
  dropped.

Both are parametrised over all ten domains, because a property holding on nine
and failing silently on the tenth would invalidate every cross-domain comparison
in the results.

The general lesson, recorded because it generalises well beyond this repository:
**an optimiser with a bug in its objective accounting does not fail loudly, it
wins.** Every incremental-evaluation scheme needs an independent oracle, and the
cheapest useful oracle is a domain small enough to solve exactly. That is the
main reason the packing family is in the study at all.

---

## Results so far

819 runs: 13 solver configurations over 21 instances spanning all ten domains,
three seeds each, three seconds and a shared evaluation budget per run. Mean
percentage gap to reference, lower is better.

| Domain | hillclimb | sa | tabu | ils | ig | ga | grasp | alns | **uphh** |
|---|---|---|---|---|---|---|---|---|---|
| TSP | 3.44 | 12.59 | 9.66 | **2.04** | 3.24 | 10.16 | 7.93 | 2.18 | 2.48 |
| CVRP | 1.71 | 2.81 | 1.60 | 1.39 | **1.31** | 1.90 | 19.87 | 1.67 | 1.45 |
| VRPTW | 2.21 | 5.50 | 5.69 | 2.96 | 2.72 | 27.18 | 3.29 | **1.99** | 3.08 |
| Flow shop | 0.02 | 0.06 | 0.06 | 0.04 | 0.04 | **0.00** | 0.02 | 0.06 | 0.04 |
| Job shop | 4.52 | 4.00 | 12.44 | 9.32 | 9.87 | 8.36 | **3.88** | 10.32 | 6.61 |
| Knapsack | **0.00** | 0.18 | **0.00** | **0.00** | **0.00** | **0.00** | **0.00** | **0.00** | **0.00** |
| Bin packing | 2.72 | 2.52 | 2.31 | 2.21 | **1.90** | 8.07 | 2.42 | 2.21 | **1.90** |
| QAP | **0.76** | 0.98 | 1.88 | 1.90 | 3.12 | 1.72 | 0.91 | 3.34 | 1.18 |
| Set cover | 3.53 | **0.41** | 2.96 | 3.21 | 3.04 | 1.44 | 3.29 | 2.23 | 2.55 |
| Max-cut | 4.66 | 8.94 | 5.25 | 4.92 | 4.95 | 5.33 | 4.09 | **2.96** | 3.75 |
| **Mean gap** | 2.36 | 3.80 | 4.19 | 2.80 | 3.02 | 6.42 | 4.57 | 2.70 | **2.30** |
| **Mean rank** | 4.40 | 6.30 | 6.25 | 4.35 | 4.45 | 6.10 | 5.15 | 4.45 | **3.55** |
| **Worst domain** | **4.66** | 12.59 | 12.44 | 9.32 | 9.87 | 27.18 | 19.87 | 10.32 | 6.61 |

The unified algorithm has the best mean gap and the best mean rank, and it is
the only method never worse than fifth in any single domain. It wins few domains
outright. What it does is avoid the catastrophe every specialist has: GRASP is
excellent on the job shop and falls apart on the CVRP, simulated annealing is
the best method on set cover and the worst on the TSP. A portfolio method buys
insurance rather than peak performance, and the premium is measurable at roughly
half a percentage point behind the best specialist where a specialist is strong.

The ablation is partly unflattering and is reported that way. Stripping UPHH
back to a textbook selection hyper-heuristic gives a marginally *better* mean
(2.277 against 2.303) while being 0.81 points worse on max-cut. The components
that clearly earn their place are the landscape probe and the discounted bandit;
context conditioning is within noise at three-second budgets.

Caveats worth reading before quoting any of this: three seconds is short by the
standards of the routing literature, 702 of the 819 runs are measured against a
best-found reference rather than a proven optimum (which understates true gaps),
and the barrier handicaps the specialists more than it handicaps the unified
method. See `docs/RESEARCH_DESIGN.md` for the full threats-to-validity section.

---

## Documents

- [`docs/architecture.excalidraw`](docs/architecture.excalidraw) — editable architecture diagram
- [`docs/RESEARCH_DESIGN.md`](docs/RESEARCH_DESIGN.md) — experimental design, references, threats to validity
- [`docs/ADR-0001-domain-barrier.md`](docs/ADR-0001-domain-barrier.md) — why the barrier, and what it costs
- [`docs/ADR-0002-unified-algorithm.md`](docs/ADR-0002-unified-algorithm.md) — UPHH design and alternatives considered
- [`docs/ADR-0003-evaluation-accounting.md`](docs/ADR-0003-evaluation-accounting.md) — budgets, delta evaluation, and the bug that inflated results
- `docs/Capstone_IT6_Implementation_Report.docx` — written report

---

## Licence

MIT. See [LICENSE](LICENSE).
