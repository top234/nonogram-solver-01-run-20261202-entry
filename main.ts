// Deep Probe Nonogram Solver v2 — exact nonogram solver for make.fun.
// One program answers 10 instances in a single run (node /bot/main.ts, Node 22).
//
// Method (deterministic: work is counted in line solves, never in wall-clock time,
// so two runs write byte-identical output):
//   1. Exact line propagation: every row/column clue is solved exactly with a
//      forward/backward DP over block placements (counts, capped). A cell every
//      feasible placement agrees on is forced; a line with no feasible placement
//      is a contradiction. Iterated to a fixed point with dirty-line tracking.
//   2. Full probing at shallow depth: every unknown cell is tried both ways
//      (each trial propagates from the cell's row and column); a value that
//      contradicts is ruled out, cells both trials agree on are forced.
//      Probing is what cracks the random 40-50 puzzles that line propagation
//      alone cannot finish (it forces only ~2% of cells at the root, but the
//      forcing compounds with depth).
//   3. Depth-first search: branch on the line with the fewest unknown cells;
//      if its placement count is small (<= 64) branch over its placements,
//      otherwise branch on its most balanced cell (fill fraction closest to
//      one half, from the placement-count DP), likelier value first.
//   4. Work budgets per puzzle by size tier (counted in line solves). A puzzle
//      that does not solve inside its budget still gets a valid-format answer
//      (the propagated grid, unknown cells as '.'), so every instance is
//      answered and the entry passes the gate.
//
// No dependencies: Node 22 built-ins only. No network, no clock, no randomness.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const CAP = 1e9;
const MAXN = 80;
const MAXK = 45;
const COUNT_CAP = 64;

// Pooled scratch buffers (single-threaded; every call below is sequential).
const _noE = new Int32Array(MAXN + 1);
const _F = new Float64Array((MAXN + 1) * MAXK);
const _G = new Float64Array((MAXN + 1) * MAXK);
const _E = new Float64Array((MAXN + 2) * MAXK);
const _H = new Float64Array((MAXN + 2) * MAXK);
const _chA = new Int32Array(MAXN * MAXN);
const _chB = new Int32Array(MAXN * MAXN);
const _ch0 = new Int32Array(MAXN * MAXN);

// One line solved exactly (light version: forced cells only, no fill counts).
// line: Int8Array(n) of -1/0/1 (unknown/empty/filled). Returns null on
// contradiction, else Int8Array(n) of forced values (-1 where undecided).
function solveLineLight(line, clue) {
  const n = line.length, k = clue.length, K = k + 1;
  const F = _F, G = _G, E = _E, H = _H;
  _noE[0] = 0;
  for (let i = 0; i < n; i++) _noE[i + 1] = _noE[i] + (line[i] === 0 ? 1 : 0);
  const noEmpty = (a, b) => _noE[b] - _noE[a] === 0;
  F[0] = 1; G[0] = 1;
  for (let j = 1; j <= k; j++) { F[j] = 0; G[j] = 0; }
  for (let i = 1; i <= n; i++) {
    const ce = line[i - 1] !== 1 ? 1 : 0;
    const iK = i * K, mK = (i - 1) * K;
    for (let j = 0; j <= k; j++) F[iK + j] = ce ? G[mK + j] : 0;
    for (let j = 0; j <= k; j++) {
      let v = F[iK + j];
      if (j >= 1) {
        const len = clue[j - 1], s = i - len;
        if (s >= 0 && noEmpty(s, i) && (s === 0 || line[s - 1] !== 1)) v += F[s * K + (j - 1)];
      }
      G[iK + j] = v;
    }
  }
  if (G[n * K + k] === 0) return null;
  E[n * K + k] = 1; H[n * K + k] = 1;
  E[(n + 1) * K + k] = 1; H[(n + 1) * K + k] = 1;
  for (let j = 0; j < k; j++) { E[n * K + j] = 0; H[n * K + j] = 0; E[(n + 1) * K + j] = 0; H[(n + 1) * K + j] = 0; }
  for (let i = n - 1; i >= 0; i--) {
    const iK = i * K, pK = (i + 1) * K;
    for (let j = k; j >= 0; j--) {
      E[iK + j] = line[i] !== 1 ? H[pK + j] : 0;
      let v = E[iK + j];
      if (j < k) {
        const len = clue[j], en = i + len;
        if (en <= n && noEmpty(i, en) && (en === n || line[en] !== 1)) v += E[en * K + (j + 1)];
      }
      H[iK + j] = v;
    }
  }
  const out = new Int8Array(n).fill(-1);
  for (let c = 0; c < n; c++) {
    if (line[c] !== -1) { out[c] = line[c]; continue; }
    let canE = false, canF = false;
    for (let j = 0; j <= k; j++) if (G[c * K + j] > 0 && H[(c + 1) * K + j] > 0) { canE = true; break; }
    outer: for (let j = 0; j < k; j++) {
      const len = clue[j];
      const s0 = c - len + 1 > 0 ? c - len + 1 : 0;
      for (let s = s0; s <= c; s++) {
        if (s + len > n) continue;
        if (!noEmpty(s, s + len)) continue;
        if (s > 0 && line[s - 1] === 1) continue;
        if (F[s * K + j] === 0) continue;
        const en = s + len;
        const right = en === n ? (j === k - 1 ? 1 : 0) : E[en * K + (j + 1)];
        if (right === 0) continue;
        canF = true; break outer;
      }
    }
    if (!canE && !canF) return null;
    out[c] = canF && !canE ? 1 : !canF && canE ? 0 : -1;
  }
  return out;
}

// Full line solve: also returns the placement count and per-cell fill counts
// (used only for branch decisions). Returns null on contradiction.
function solveLineFull(line, clue) {
  const n = line.length, k = clue.length, K = k + 1;
  const F = _F, G = _G, E = _E, H = _H;
  _noE[0] = 0;
  for (let i = 0; i < n; i++) _noE[i + 1] = _noE[i] + (line[i] === 0 ? 1 : 0);
  const noEmpty = (a, b) => _noE[b] - _noE[a] === 0;
  F[0] = 1; G[0] = 1;
  for (let j = 1; j <= k; j++) { F[j] = 0; G[j] = 0; }
  for (let i = 1; i <= n; i++) {
    const ce = line[i - 1] !== 1 ? 1 : 0;
    const iK = i * K, mK = (i - 1) * K;
    for (let j = 0; j <= k; j++) F[iK + j] = ce ? G[mK + j] : 0;
    for (let j = 0; j <= k; j++) {
      let v = F[iK + j];
      if (j >= 1) {
        const len = clue[j - 1], s = i - len;
        if (s >= 0 && noEmpty(s, i) && (s === 0 || line[s - 1] !== 1)) {
          v += F[s * K + (j - 1)];
          if (v > CAP) v = CAP;
        }
      }
      G[iK + j] = v > CAP ? CAP : v;
    }
  }
  if (G[n * K + k] === 0) return null;
  E[n * K + k] = 1; H[n * K + k] = 1;
  E[(n + 1) * K + k] = 1; H[(n + 1) * K + k] = 1;
  for (let j = 0; j < k; j++) { E[n * K + j] = 0; H[n * K + j] = 0; E[(n + 1) * K + j] = 0; H[(n + 1) * K + j] = 0; }
  for (let i = n - 1; i >= 0; i--) {
    const iK = i * K, pK = (i + 1) * K;
    for (let j = k; j >= 0; j--) {
      E[iK + j] = line[i] !== 1 ? H[pK + j] : 0;
      let v = E[iK + j];
      if (j < k) {
        const len = clue[j], en = i + len;
        if (en <= n && noEmpty(i, en) && (en === n || line[en] !== 1)) {
          v += E[en * K + (j + 1)];
          if (v > CAP) v = CAP;
        }
      }
      H[iK + j] = v > CAP ? CAP : v;
    }
  }
  const out = new Int8Array(n).fill(-1);
  const fillCnt = new Float64Array(n);
  for (let c = 0; c < n; c++) {
    if (line[c] !== -1) { out[c] = line[c]; continue; }
    let canE = false;
    for (let j = 0; j <= k; j++) if (G[c * K + j] > 0 && H[(c + 1) * K + j] > 0) { canE = true; break; }
    let fc = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const s0 = c - len + 1 > 0 ? c - len + 1 : 0;
      for (let s = s0; s <= c; s++) {
        if (s + len > n) continue;
        if (!noEmpty(s, s + len)) continue;
        if (s > 0 && line[s - 1] === 1) continue;
        const left = F[s * K + j];
        if (left === 0) continue;
        const en = s + len;
        const right = en === n ? (j === k - 1 ? 1 : 0) : E[en * K + (j + 1)];
        if (right === 0) continue;
        fc += left * right;
        if (fc > CAP) fc = CAP;
      }
    }
    fillCnt[c] = fc;
    const canF = fc > 0;
    if (!canE && !canF) return null;
    out[c] = canF && !canE ? 1 : !canF && canE ? 0 : -1;
  }
  return { out, total: G[n * K + k], fillCnt };
}

// Placement count of a line, capped. Cheap (no fill counts).
function countPlacements(line, clue, cap) {
  const n = line.length, k = clue.length, K = k + 1;
  const F = _F, G = _G;
  _noE[0] = 0;
  for (let i = 0; i < n; i++) _noE[i + 1] = _noE[i] + (line[i] === 0 ? 1 : 0);
  const noEmpty = (a, b) => _noE[b] - _noE[a] === 0;
  F[0] = 1; G[0] = 1;
  for (let j = 1; j <= k; j++) { F[j] = 0; G[j] = 0; }
  for (let i = 1; i <= n; i++) {
    const ce = line[i - 1] !== 1 ? 1 : 0;
    const iK = i * K, mK = (i - 1) * K;
    for (let j = 0; j <= k; j++) F[iK + j] = ce ? G[mK + j] : 0;
    for (let j = 0; j <= k; j++) {
      let v = F[iK + j];
      if (j >= 1) {
        const len = clue[j - 1], s = i - len;
        if (s >= 0 && noEmpty(s, i) && (s === 0 || line[s - 1] !== 1)) {
          v += F[s * K + (j - 1)];
          if (v > cap) v = cap;
        }
      }
      G[iK + j] = v > cap ? cap : v;
    }
  }
  return G[n * K + k];
}

// Enumerate all placements of a line (0/1 arrays), up to `limit`.
function enumPlacements(line, clue, limit) {
  const n = line.length, k = clue.length;
  const res = [];
  const cur = new Int8Array(n).fill(0);
  const rec = (j, pos) => {
    if (res.length >= limit) return;
    if (j === k) {
      for (let i = pos; i < n; i++) if (line[i] === 1) return;
      res.push(cur.slice());
      return;
    }
    const len = clue[j];
    let rest = 0;
    for (let t = j + 1; t < k; t++) rest += clue[t] + 1;
    for (let s = pos; s + len + rest <= n; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) if (line[i] === 1) { ok = false; break; }
      if (!ok) break;
      if (s > 0 && line[s - 1] === 1) continue;
      let ok2 = true;
      for (let i = s; i < s + len; i++) if (line[i] === 0) { ok2 = false; break; }
      if (ok2 && (s + len === n || line[s + len] !== 1)) {
        for (let i = s; i < s + len; i++) cur[i] = 1;
        rec(j + 1, s + len + 1);
        for (let i = s; i < s + len; i++) cur[i] = 0;
        if (res.length >= limit) return;
      }
    }
  };
  rec(0, 0);
  return res;
}

function verify(p, grid) {
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === 1) run++;
      else if (run) { out.push(run); run = 0; }
    }
    if (run) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.H; y++) {
    const row = [];
    for (let x = 0; x < p.W; x++) row.push(grid[y * p.W + x]);
    if (!same(clueOf(row), p.rows[y])) return false;
  }
  for (let x = 0; x < p.W; x++) {
    const col = [];
    for (let y = 0; y < p.H; y++) col.push(grid[y * p.W + x]);
    if (!same(clueOf(col), p.cols[x])) return false;
  }
  return true;
}

// Line propagation to a fixed point, from the dirty lines given (-2 = all).
// Returns {status: 'solved'|'stuck'|'contradiction', nCh}. `changed` (optional
// Int32Array) records the indices set during this call.
function propagate(p, grid, stats, initRow, initCol, changed) {
  const { W, H } = p;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (initRow === -2) { rowDirty.fill(1); colDirty.fill(1); }
  else {
    if (initRow >= 0) rowDirty[initRow] = 1;
    if (initCol >= 0) colDirty[initCol] = 1;
  }
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  let nCh = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
      stats.lineSolves++;
      const out = solveLineLight(rowBuf, p.rows[y]);
      if (!out) return { status: 'contradiction', nCh };
      for (let x = 0; x < W; x++) {
        if (out[x] !== -1 && out[x] !== rowBuf[x]) {
          grid[y * W + x] = out[x];
          if (changed) changed[nCh++] = y * W + x;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      stats.lineSolves++;
      const out = solveLineLight(colBuf, p.cols[x]);
      if (!out) return { status: 'contradiction', nCh };
      for (let y = 0; y < H; y++) {
        if (out[y] !== -1 && out[y] !== colBuf[y]) {
          grid[y * W + x] = out[y];
          if (changed) changed[nCh++] = y * W + x;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return { status: 'stuck', nCh };
  return { status: verify(p, grid) ? 'solved' : 'contradiction', nCh };
}

// Full probing: every unknown cell tried both ways; a value that contradicts
// is ruled out, cells both trials agree on are forced. Repeats until a full
// pass moves nothing. Stops early when the work budget is exceeded.
function probe(p, grid, budget, stats) {
  let r = propagate(p, grid, stats, -2, -2, _ch0);
  if (r.status !== 'stuck') return r.status;
  const chA = _chA, chB = _chB;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== -1) continue;
      if (stats.lineSolves > budget) return 'stuck';
      const y = (cell / p.W) | 0, x = cell % p.W;
      const gA = grid.slice();
      gA[cell] = 1;
      const a = propagate(p, gA, stats, y, x, chA);
      if (a.status === 'solved') { grid.set(gA); return 'solved'; }
      const gB = grid.slice();
      gB[cell] = 0;
      const b = propagate(p, gB, stats, y, x, chB);
      if (stats.lineSolves > budget) return 'stuck';
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(gB); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(gB);
        const rr = propagate(p, grid, stats, -2, -2, _ch0);
        if (rr.status !== 'stuck') return rr.status;
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(gA);
        const rr = propagate(p, grid, stats, -2, -2, _ch0);
        if (rr.status !== 'stuck') return rr.status;
        changed = true;
      } else {
        // Cells both trials agree on (only cells either trial changed can agree).
        const seen = new Set();
        for (let i = 0; i < a.nCh; i++) seen.add(chA[i]);
        for (let i = 0; i < b.nCh; i++) seen.add(chB[i]);
        for (const i of seen) {
          if (grid[i] === -1 && gA[i] !== -1 && gA[i] === gB[i]) { grid[i] = gA[i]; changed = true; }
        }
        if (changed) {
          const rr = propagate(p, grid, stats, -2, -2, _ch0);
          if (rr.status !== 'stuck') return rr.status;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// The line with the fewest unknown cells, with its unknown cell indices.
function branchLine(p, grid) {
  const { W, H } = p;
  let best = null;
  for (let y = 0; y < H; y++) {
    let n = 0;
    const cells = [];
    for (let x = 0; x < W; x++) if (grid[y * W + x] === -1) { n++; cells.push(y * W + x); }
    if (n > 0 && (!best || n < best.n)) best = { isRow: true, idx: y, n, cells };
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    const cells = [];
    for (let y = 0; y < H; y++) if (grid[y * W + x] === -1) { n++; cells.push(y * W + x); }
    if (n > 0 && (!best || n < best.n)) best = { isRow: false, idx: x, n, cells };
  }
  return best;
}

// Branch choice on the most constrained line: placements when few, else the
// most balanced cell (fill fraction closest to one half), likelier value first.
function chooseBranch(p, grid, stats) {
  const bl = branchLine(p, grid);
  if (!bl) return null;
  const { W, H } = p;
  const n = bl.isRow ? W : H;
  const buf = new Int8Array(n);
  const clue = bl.isRow ? p.rows[bl.idx] : p.cols[bl.idx];
  if (bl.isRow) for (let x = 0; x < W; x++) buf[x] = grid[bl.idx * W + x];
  else for (let y = 0; y < H; y++) buf[y] = grid[y * W + bl.idx];
  const total = countPlacements(buf, clue, COUNT_CAP + 1);
  if (total > 0 && total <= COUNT_CAP) {
    const pls = enumPlacements(buf, clue, COUNT_CAP + 1);
    if (pls.length === total) return { kind: 'place', isRow: bl.isRow, idx: bl.idx, placements: pls };
  }
  stats.lineSolves++;
  const r = solveLineFull(buf, clue);
  if (!r) return null;
  let bc = -1, bd = Infinity, bfrac = 0.5;
  for (let c = 0; c < n; c++) {
    if (buf[c] !== -1) continue;
    const frac = r.fillCnt[c] / r.total;
    const d = Math.abs(frac - 0.5);
    if (d < bd) { bd = d; bc = c; bfrac = frac; }
  }
  const cell = bl.isRow ? bl.idx * W + bc : bc * W + bl.idx;
  return { kind: 'cell', cell, order: bfrac >= 0.5 ? [1, 0] : [0, 1] };
}

// Depth-first search with full probing at depth <= PROBE_DEPTH, plain
// propagation deeper. `budget` counts line solves for this puzzle.
const PROBE_DEPTH = 1;
function solvePuzzle(p, budget) {
  const stats = { lineSolves: 0, nodes: 0 };
  let out = false;
  const visit = (grid, depth) => {
    if (out) return null;
    stats.nodes++;
    const g = grid.slice();
    if (depth <= PROBE_DEPTH) {
      const st = probe(p, g, budget, stats);
      if (stats.lineSolves > budget) { out = true; return null; }
      if (st === 'contradiction') return null;
      if (st === 'solved') return g;
    } else {
      const r = propagate(p, g, stats, -2, -2, _ch0);
      if (stats.lineSolves > budget) { out = true; return null; }
      if (r.status === 'contradiction') return null;
      if (r.status === 'solved') return g;
    }
    const br = chooseBranch(p, g, stats);
    if (!br) return null;
    if (br.kind === 'place') {
      for (const pl of br.placements) {
        const gg = g.slice();
        if (br.isRow) { for (let x = 0; x < p.W; x++) gg[br.idx * p.W + x] = pl[x]; }
        else { for (let y = 0; y < p.H; y++) gg[y * p.W + br.idx] = pl[y]; }
        const res = visit(gg, depth + 1);
        if (res) return res;
        if (out) return null;
      }
      return null;
    }
    for (const v of br.order) {
      const gg = g.slice();
      gg[br.cell] = v;
      const res = visit(gg, depth + 1);
      if (res) return res;
      if (out) return null;
    }
    return null;
  };
  const sol = visit(new Int8Array(p.W * p.H).fill(-1), 0);
  return { sol, stats, budgetOut: out };
}

// Work budget (line solves) for one puzzle, by its larger side.
function budgetFor(maxSide) {
  if (maxSide <= 30) return 30000;
  if (maxSide <= 50) return 300000;
  return 120000;
}

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const rows = lines.slice(1, 1 + H).map((l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number)));
  const cols = lines.slice(1 + H, 1 + H + W).map((l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number)));
  return { W, H, rows, cols };
}

function main() {
  const inputDir = '/input';
  const outputDir = '/output';
  for (let k = 1; k <= 10; k++) {
    const id = 'i' + String(k).padStart(3, '0');
    const p = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    const budget = budgetFor(Math.max(p.W, p.H));
    const { sol } = solvePuzzle(p, budget);
    let grid;
    if (sol) {
      grid = sol;
    } else {
      // Best effort: one bounded propagation, unknown cells as empty.
      grid = new Int8Array(p.W * p.H).fill(-1);
      const stats = { lineSolves: 0 };
      propagate(p, grid, stats, -2, -2, _ch0);
      for (let i = 0; i < grid.length; i++) if (grid[i] === -1) grid[i] = 0;
    }
    const outDir = join(outputDir, id);
    mkdirSync(outDir, { recursive: true });
    const lines = [];
    for (let y = 0; y < p.H; y++) {
      let s = '';
      for (let x = 0; x < p.W; x++) s += grid[y * p.W + x] === 1 ? '#' : '.';
      lines.push(s);
    }
    writeFileSync(join(outDir, 'solution.txt'), lines.join('\n') + '\n', 'utf8');
  }
}

main();
