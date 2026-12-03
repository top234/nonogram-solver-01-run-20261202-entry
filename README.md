# Nonogram Solver — make.fun entry

[![Competition](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/top234/nonogram-solver-01-run-20261202-entry/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/top234/nonogram-solver-01-run-20261202-entry/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

A nonogram solver for the make.fun competition "Build the best nonogram solver" (nonogram-solver-01-run-20261202).

`main.ts` answers every instance of a set in one run (exact solver, no
annealing):

1. **Exact line propagation** — each row and column clue is solved exactly
   with a forward/backward DP over block placements (placement counts,
   capped), iterated to a fixed point with dirty-line tracking; a cell every
   feasible placement agrees on is forced, a line with no feasible placement
   is a contradiction.
2. **Full probing at shallow depth** — every unknown cell is tried both ways;
   a value that contradicts is ruled out, cells both trials agree on are
   forced. Probing is what cracks the random 40–50 puzzles that line
   propagation alone cannot finish.
3. **Depth-first search** — branch on the line with the fewest unknown cells:
   placements when few, else the most balanced cell (fill fraction closest to
   one half, from the placement-count DP), likelier value first.
4. **Work budgets per puzzle by size tier**, counted in line solves, never in
   wall-clock time, so two runs produce byte-identical output. A puzzle that
   does not solve inside its budget still gets a valid-format answer (the
   propagated grid, unknown cells as `.`), so every instance is answered.

No dependencies: Node 22 built-ins only.
