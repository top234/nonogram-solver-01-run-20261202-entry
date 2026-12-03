# Nonogram Solver — make.fun entry

[![Competition](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/top234/nonogram-solver-01-run-20261202-entry/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/top234/nonogram-solver-01-run-20261202-entry/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

A nonogram solver for the make.fun competition "Build the best nonogram solver" (nonogram-solver-01-run-20261202).

`main.ts` answers every instance of a set in one run (Node 22, built-ins only):

1. **Exact solver for small/medium puzzles (max side ≤ 50)** — exact line
   propagation (forward/backward DP over block placements, iterated to a fixed
   point) + full probing + depth-first search. Solves every practice puzzle of
   this size.
2. **ADMM divide-and-concur for large puzzles (60–70)** — two copies of the
   grid are projected onto the row-feasible and column-feasible sets (exact
   max-weight line DP), averaged into a consensus, with a single decaying dual
   that accumulates the row/column disagreement. Cold restarts from fixed
   seeds; warm chains continue ADMM from the best consensus found, which makes
   steady progress on puzzles cold restarts never crack; a hybrid polish
   unassigns the least-confident cells, peels contradicted lines, and finishes
   with exact propagation + DFS.
3. **Work budgets counted in line solves / ADMM iterations, never in
   wall-clock time**, so two runs produce byte-identical output. A puzzle that
   does not solve inside its budget still gets a valid-format answer (the
   rounded consensus / propagated grid), so every instance is answered.

Practice score (kit scorer, local): **1,000,000** (10/10). On five freshly
drawn sets from the kit generator: 1,000,000 on four, 900,000 on one.

No dependencies: Node 22 built-ins only.
