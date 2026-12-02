# Nonogram Solver — make.fun entry

[![Competition](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/top234/nonogram-solver-01-run-20261202-entry/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/top234/nonogram-solver-01-run-20261202-entry/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

A nonogram solver for the make.fun competition "Build the best nonogram solver" (nonogram-solver-01-run-20261202).

`main.ts` answers every instance of a set in one run:

1. **Exact phase** — full line propagation: each row and column clue is solved
   exactly with a forward/backward automaton DP whose state sets are BigInt
   bitmasks, iterated to a fixed point, followed by probing and a deterministic
   depth-first search with a fixed work budget (counted in line solves, never
   in wall-clock time, so two runs produce byte-identical output).
2. **Annealing phase** — for large random puzzles that barely yield to line
   propagation, a deterministic simulated annealing over row gap vectors
   (every row always satisfies its clue; the cost is the columns' run-sequence
   mismatch), with fixed-seed PRNG streams and fixed iteration budgets.

No dependencies: Node 22 built-ins only.
