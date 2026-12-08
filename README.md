# Four-Way Dispatch Knapsack: DP, Value-DP, MITM, All-Fit

[![Make.fun](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/c/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![Rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/alucardjajang-droid/knapsack-20261208/rank.svg)](https://make.fun/c/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/leaderboard)
[![Reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/alucardjajang-droid/knapsack-20261208/reward.svg)](https://make.fun/c/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/leaderboard)

An exact 0/1 knapsack solver for the make.fun **0/1 Knapsack Blitz** bounty
($2, closes 2026-12-12 05:00 WIB). Pure Python 3.13 standard library, no
dependencies, deterministic output.

## How it works

Every test case goes through the same pipeline:

1. **All-fit fast path** — if every usable item fits, the answer is the sum
   of values (a case this trivial is always optimal).
2. **Lagrangian reduction** — a relaxation over the density order fixes
   items that cannot be in (or out of) any solution beating the current
   lower bound, and a branch-and-bound with a fractional upper bound tries
   to close the reduced problem outright.
3. **Cheapest exact method wins** (four-way dispatch):
   - `n <= 30` → meet in the middle (two-pointer sweep over Pareto
     frontiers, no per-element binary search);
   - `n * W` small → DP over capacities with sliced list updates;
   - `n * total value` small → DP over values with sliced list updates;
   - huge `n` with a small capacity → a bucket filter first, then the
     dispatch above.
4. **Exactness guarantee** — a case that meets at least one of the four
   bounds in `RULES.txt` always has a fast exact method available, so the
   solver never needs a heuristic fallback.

## Verification

- Public examples: **4/4 pass** (`ex1-brief`, `ex2-brief`, `ex3-edges`,
  `p1-practice`).
- Fuzz vs independent reference solvers (brute force, textbook DPs,
  independent MITM, Pareto frontier): **2,620 random + edge cases, 0
  mismatches**.
- Hidden-test-shaped timing (per test, incl. interpreter startup):
  worst **0.079s** — far under the ~1.5s per-test caps.

## Usage

```sh
python3 main.py            # reads /input/*.in, writes /output/*.out
```

`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the directories, and
`main.py <input-dir> <output-dir>` works too. Input files are `<id>.in`
(`T` test cases, `N W` then `w v` per item); output files are `<id>.out`
with one optimal value per line.
