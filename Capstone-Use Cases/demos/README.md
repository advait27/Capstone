# Demos: the ten use cases, end to end on sample data

One runnable script per use case. Each loads a small instance **from a real
benchmark file format**, runs a panel of solvers under identical budgets,
compares the answers against the best available reference, prints the actual
solution, and then verifies it.

```bash
pip install -e ".[dev,analysis]"

python demos/run_all_demos.py            # all ten, full output  (about 7 minutes)
python demos/run_all_demos.py --quiet    # summary table only
python demos/run_all_demos.py --only 6 7 # just the two with proven optima

python demos/demo_01_tsp.py              # or run any one on its own
```

Every demo is standalone: it can be run directly, read on its own, and copied
out as a starting point for a new experiment.

## The ten

| # | Use case | Sample data | Format | Encoding |
|---|---|---|---|---|
| 01 | Travelling salesman | 20 cities | TSPLIB `EUC_2D` | permutation |
| 02 | Capacitated vehicle routing | 16 customers | CVRPLIB | route set |
| 03 | Vehicle routing with time windows | 15 customers | Solomon | route set |
| 04 | Permutation flow shop | 12 jobs x 5 machines | Taillard | permutation |
| 05 | Job shop | 6 jobs x 6 machines | machine/duration pairs | permutation with repetition |
| 06 | 0/1 knapsack | 30 items, strongly correlated | plain text | binary |
| 07 | Bin packing | 24 items, Falkenauer triplet | Falkenauer | grouping |
| 08 | Quadratic assignment | 12 facilities | QAPLIB | permutation |
| 09 | Weighted set cover | 30 elements, 60 sets | OR-Library `scp` | binary with repair |
| 10 | Maximum cut | 25 vertices, 62 edges | G-set | binary |

The instances are committed. `data/make_sample_data.py` regenerates them from
fixed seeds if you want them larger or differently structured, and swapping in a
real downloaded instance (`pr76.tsp`, `tai20_5.txt`, `nug12.dat`) is a one-line
change in the demo, because the loaders are the same ones the main study uses.

## What each demo shows

**The instance.** Size, structure, the constraint that makes it interesting,
and the best reference available.

**A constructive start.** Nearest neighbour for the TSP, Clarke-Wright savings
for the CVRP, NEH for the flow shop, first-fit decreasing for bin packing, and
so on. Worth seeing on its own: on the TSP the constructive heuristic is already
half the distance of a random tour, and everything the metaheuristics do
afterwards is a much smaller refinement on top of that.

**A solver comparison** over the same seeds and the same dual budget, with the
reference tier stated. Gaps are exact where a proven optimum exists and
labelled as estimates where it does not.

**A scaling probe.** This is the part that speaks to the actual research
question. The sample instances are small enough that the solvers usually all
find the same answer, which demonstrates correctness and nothing else. The probe
re-runs a short panel at increasing n so you can watch the point where the
choice of algorithm starts to matter.

**The actual solution**, not just its objective: the routes with their loads,
the arrival times against their windows, the bin contents, the chosen items, the
facility assignment, the partition.

**Verification.** Every demo ends with assertions, and a failed assertion stops
the run. This is not decoration. Two real defects in this project were found by
exactly these checks, and both had inflated results *silently* while every
feasibility test passed. A demo that prints a number without checking that the
number describes a valid solution cannot tell success from a bug.

## The two demos with ground truth

Use cases 06 and 07 are the most useful in the set, and not because they are
hard. They are the opposite.

**Knapsack** is solvable to proven optimality by dynamic programming, so the
demo can assert that no solver ever exceeds the optimum. That check is what
caught a delta-evaluation bug that had produced knapsack values *above* the
proven optimum while every feasibility check passed.

**Bin packing** uses a Falkenauer triplet instance, where items were constructed
in threes summing exactly to the bin capacity. A perfect packing exists and uses
exactly n/3 bins. The demo finds it, and prints every bin at exactly 1000/1000.

Everywhere else in the study the reference is a bound or a best-found value, so
a small reported gap could in principle be hiding an error. These two are the
calibration.

## Outputs

`demos/outputs/` holds one CSV per demo plus a combined `summary.csv` and a
captured `transcript.txt` of a full run, so the results can be inspected without
running anything.

## A note on reading the numbers

On instances this small most solvers reach the same answer, and the summary
reports that as a tie rather than picking an arbitrary winner. That is the
honest result at this size. Real separation between algorithms lives in the
scaling probes and in the main experiment under `results/`, which covers 819
runs at larger sizes.
