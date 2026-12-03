// Deep Probe Nonogram Solver v3.1 — exact + ADMM nonogram solver for make.fun.
// One program answers 10 instances in a single run (node /bot/main.ts, Node 22).
//
// Method (deterministic: work is counted in line solves / ADMM iterations, never
// in wall-clock time, so two runs write byte-identical output):
//   1. Small/medium puzzles (max side <= 50): v2 exact solver — line propagation
//      DP + full probing + DFS.
//   2. Large puzzles (60-70): ADMM divide-and-concur. Two copies of the grid are
//      projected onto the row-feasible and column-feasible sets (exact max-weight
//      line DP), averaged into a consensus z, with a single decaying dual d:
//      u=P_rows(z-d), v=P_cols(z+d), z=(u+v)/2, d=0.99*(d+(u-v)/2).
//      Phase A: cold restarts from fixed seeds. Phase B: warm chains — continue
//      ADMM from the best consensus found, which makes steady progress on puzzles
//      cold restarts never crack. Phase C: hybrid polish — unassign the least
//      confident cells, peel contradicted lines, finish with exact DFS.
//   3. A puzzle that does not solve inside its budget still gets a valid-format
//      answer, so every instance is answered and the entry passes the gate.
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

// ---------- v3.1 additions: ADMM divide-and-concur + warm chain + polish2 ----------
// Max-weight line projection DP (pooled scratch). w[i] = gain for filling cell i.
const _pjF = new Float64Array((MAXN + 1) * (MAXK + 1));
const _pjCh = new Int8Array((MAXN + 1) * (MAXK + 1));
const _pjPs = new Float64Array(MAXN + 1);
const _pjW = new Float64Array(MAXN);
const _pjPat = new Int8Array(MAXN);
function projectLine(wIn, clue, out) {
  const n = wIn.length, k = clue.length, KK = k + 1;
  const F = _pjF, ch = _pjCh, ps = _pjPs;
  for (let i = 0; i < n; i++) ps[i + 1] = ps[i] + wIn[i];
  F[0] = 0;
  for (let j = 1; j <= k; j++) F[j] = -Infinity;
  for (let i = 1; i <= n; i++) {
    const iK = i * KK, mK = (i - 1) * KK;
    for (let j = 0; j <= k; j++) {
      let best = F[mK + j];
      let c = 0;
      if (j >= 1) {
        const len = clue[j - 1], s = i - len;
        if (s >= 0) {
          const prev = s === 0 ? (j - 1 === 0 ? 0 : -Infinity) : F[(s - 1) * KK + (j - 1)];
          if (prev > -Infinity) {
            const v = prev + (ps[i] - ps[s]);
            if (v > best) { best = v; c = 1; }
          }
        }
      }
      F[iK + j] = best;
      ch[iK + j] = c;
    }
  }
  for (let i = 0; i < n; i++) out[i] = 0;
  let i = n, j = k;
  while (i > 0 && j > 0) {
    if (ch[i * KK + j] === 1) {
      const len = clue[j - 1];
      for (let t = i - len; t < i; t++) out[t] = 1;
      i = i - len - 1; j--;
    } else i--;
  }
  return out;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// One ADMM run (divide-and-concur, single decaying dual).
// u = P_rows(z-d), v = P_cols(z+d); z=(u+v)/2; d=0.99*(d+(u-v)/2).
// `cap` is a shared {n} counter of ADMM iterations left across the whole set.
// `initZ` warm-starts z (plus initNoise perturbation). Returns
// {sol, bestZ, bestD, iters}.
function admmRun(p, seed, cap, maxIter, initZ, initNoise) {
  const { W, H } = p;
  const N = W * H;
  const z = new Float64Array(N), d = new Float64Array(N);
  const binU = new Int8Array(N), binV = new Int8Array(N);
  const wL = _pjW, pat = _pjPat;
  const GAMMA = 0.99, RHO = 1;
  const rnd = mulberry32(seed >>> 0);
  for (let i = 0; i < N; i++) {
    z[i] = initZ ? initZ[i] + (rnd() - 0.5) * initNoise : 0.5 + (rnd() - 0.5) * 0.5;
    d[i] = 0;
  }
  let bestD = N, bestZ = null, it = 0;
  for (; it < maxIter && cap.n > 0; it++) {
    cap.n--;
    for (let y = 0; y < H; y++) {
      const base = y * W;
      for (let xx = 0; xx < W; xx++) wL[xx] = 2 * (z[base + xx] - d[base + xx]) - 1;
      projectLine(wL.subarray(0, W), p.rows[y], pat.subarray(0, W));
      for (let xx = 0; xx < W; xx++) binU[base + xx] = pat[xx];
    }
    for (let xx = 0; xx < W; xx++) {
      for (let y = 0; y < H; y++) wL[y] = 2 * (z[y * W + xx] + d[y * W + xx]) - 1;
      projectLine(wL.subarray(0, H), p.cols[xx], pat.subarray(0, H));
      for (let y = 0; y < H; y++) binV[y * W + xx] = pat[y];
    }
    let dis = 0;
    for (let i = 0; i < N; i++) {
      if (binU[i] !== binV[i]) dis++;
      z[i] = (binU[i] + binV[i]) / 2;
      d[i] = GAMMA * (d[i] + RHO * (binU[i] - binV[i]) / 2);
    }
    if (dis < bestD) { bestD = dis; bestZ = z.slice(); }
    if (dis === 0 && verify(p, binU)) return { sol: binU.slice(), bestZ, bestD, iters: it + 1 };
    if (it % 100 === 99) {
      const g = new Int8Array(N);
      for (let i = 0; i < N; i++) g[i] = z[i] >= 0.5 ? 1 : 0;
      if (verify(p, g)) return { sol: g, bestZ, bestD, iters: it + 1 };
    }
  }
  return { sol: null, bestZ, bestD, iters: it };
}

// Polish v2: from ADMM's best consensus, unassign the K least-confident cells,
// propagate; on contradiction unassign the 8 least-confident cells of the
// contradicted line; then exact DFS from the partial grid.
function findContradictedLine(p, grid) {
  const { W, H } = p;
  const rowBuf = new Int8Array(W), colBuf = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    if (!solveLineLight(rowBuf, p.rows[y])) return { isRow: true, idx: y };
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
    if (!solveLineLight(colBuf, p.cols[x])) return { isRow: false, idx: x };
  }
  return null;
}
function polish2(p, bestZ, K, budget) {
  const { W, H } = p;
  const N = W * H;
  const idx = new Array(N);
  for (let i = 0; i < N; i++) idx[i] = i;
  idx.sort((a, b) => Math.abs(bestZ[a] - 0.5) - Math.abs(bestZ[b] - 0.5));
  const grid = new Int8Array(N);
  for (let i = 0; i < N; i++) grid[i] = bestZ[i] >= 0.5 ? 1 : 0;
  for (let t = 0; t < Math.min(K, N); t++) grid[idx[t]] = -1;
  const stats = { lineSolves: 0, nodes: 0 };
  const ch0 = new Int32Array(N);
  let peels = 0;
  for (;;) {
    const g = grid.slice();
    const r = propagate(p, g, stats, -2, -2, ch0);
    if (r.status === 'solved') return { sol: g, stats, peels };
    if (r.status === 'stuck') { grid.set(g); break; }
    const bad = findContradictedLine(p, g);
    if (!bad || peels >= 20) return { sol: null, stats, peels };
    peels++;
    const cells = [];
    if (bad.isRow) { for (let x = 0; x < W; x++) cells.push(bad.idx * W + x); }
    else { for (let y = 0; y < H; y++) cells.push(y * W + bad.idx); }
    cells.sort((a, b) => Math.abs(bestZ[a] - 0.5) - Math.abs(bestZ[b] - 0.5));
    for (let t = 0; t < Math.min(8, cells.length); t++) grid[cells[t]] = -1;
  }
  let out = false;
  const visit = (g) => {
    if (out) return null;
    stats.nodes++;
    const gg = g.slice();
    const st = probe(p, gg, budget, stats);
    if (stats.lineSolves > budget) { out = true; return null; }
    if (st === 'contradiction') return null;
    if (st === 'solved') return gg;
    const br = chooseBranch(p, gg, stats);
    if (!br) return null;
    if (br.kind === 'place') {
      for (const pl of br.placements) {
        const g2 = gg.slice();
        if (br.isRow) { for (let xx = 0; xx < W; xx++) g2[br.idx * W + xx] = pl[xx]; }
        else { for (let y = 0; y < H; y++) g2[y * W + br.idx] = pl[y]; }
        const res = visit(g2);
        if (res) return res;
        if (out) return null;
      }
      return null;
    }
    for (const v of br.order) {
      const g2 = gg.slice();
      g2[br.cell] = v;
      const res = visit(g2);
      if (res) return res;
      if (out) return null;
    }
    return null;
  };
  const sol = visit(grid);
  return { sol, stats, peels, budgetOut: out };
}

const COLD_RESTARTS = 4;
const COLD_MAX_ITER = 2000;
const WARM_LINKS = 3;
const WARM_MAX_ITER = 3000;
const ADMM_GLOBAL_CAP = 22000;

function main() {
  const inputDir = '/input';
  const outputDir = '/output';
  const cap = { n: ADMM_GLOBAL_CAP };
  const puzzles = [];
  for (let k = 1; k <= 10; k++) {
    const id = 'i' + String(k).padStart(3, '0');
    const p = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    puzzles.push({ id, p });
  }
  const grids = new Array(10).fill(null);
  const bigState = []; // {k, p, bestZ, bestD} for unsolved big puzzles
  for (let k = 0; k < 10; k++) {
    const { id, p } = puzzles[k];
    const maxSide = Math.max(p.W, p.H);
    let sol = null;
    if (maxSide <= 50) {
      const r = solvePuzzle(p, budgetFor(maxSide));
      sol = r.sol;
    }
    if (sol) { grids[k] = sol; continue; }
    // Phase A: cold ADMM restarts.
    let bestZ = null, bestD = p.W * p.H + 1;
    for (let rs = 0; rs < COLD_RESTARTS && cap.n > 0; rs++) {
      const r = admmRun(p, (k + 1) * 100003 + rs * 7919 + 17, cap, COLD_MAX_ITER, null, 0);
      if (r.bestD < bestD) { bestD = r.bestD; bestZ = r.bestZ; }
      if (r.sol) { sol = r.sol; break; }
    }
    if (sol) { grids[k] = sol; continue; }
    bigState.push({ k, p, bestZ, bestD });
  }
  // Phase B: warm chains for unsolved big puzzles, most promising first.
  bigState.sort((a, b) => a.bestD - b.bestD);
  for (const st of bigState) {
    if (grids[st.k]) continue;
    let cur = st.bestZ, sol = null;
    for (let link = 0; link < WARM_LINKS && cap.n > 0; link++) {
      const r = admmRun(st.p, (st.k + 1) * 99991 + link * 104729 + 5, cap, WARM_MAX_ITER, cur, 0.3);
      if (r.sol) { sol = r.sol; break; }
      if (r.bestD < st.bestD) { st.bestD = r.bestD; st.bestZ = r.bestZ; }
      cur = r.bestZ || cur;
    }
    if (sol) grids[st.k] = sol;
  }
  // Phase C: polish2 on the best consensus of still-unsolved big puzzles.
  for (const st of bigState) {
    if (grids[st.k] || !st.bestZ) continue;
    for (const K of [80, 200]) {
      const pr = polish2(st.p, st.bestZ, K, 40000);
      if (pr.sol) { grids[st.k] = pr.sol; break; }
    }
  }
  // Fallback outputs (valid format, best effort).
  for (let k = 0; k < 10; k++) {
    const { id, p } = puzzles[k];
    let grid = grids[k];
    if (!grid) {
      const st = bigState.find((s) => s.k === k);
      if (st && st.bestZ) {
        grid = new Int8Array(p.W * p.H);
        for (let i = 0; i < grid.length; i++) grid[i] = st.bestZ[i] >= 0.5 ? 1 : 0;
      } else {
        grid = new Int8Array(p.W * p.H).fill(-1);
        const stats = { lineSolves: 0 };
        propagate(p, grid, stats, -2, -2, _ch0);
        for (let i = 0; i < grid.length; i++) if (grid[i] === -1) grid[i] = 0;
      }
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
