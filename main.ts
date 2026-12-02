// Nonogram solver: full line propagation plus deterministic depth-first search.
// Each line is solved exactly with a forward/backward automaton DP whose state
// sets are BigInt bitmasks: a state is (blocks fully placed, open run length).
// The search budget is counted in line solves, never in wall-clock time, so two
// runs on the same input always produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? process.env.OUTPUT_DIR ?? '/output';

// Cell states: 0 = unknown, 1 = filled, 2 = empty.

interface Line {
  nStates: number;
  fillMask: bigint;      // states that may place a filled cell next
  stayMask: bigint;      // states (j, 0) that stay put on an empty cell
  jumps: Array<[bigint, bigint]>; // (j, clue[j]) --empty--> (j + 1, 0): from-bit, to-bit
  acceptMask: bigint;
  validMask: bigint;
}

function buildLine(clue: number[]): Line {
  const k = clue.length;
  const maxRun = Math.max(1, ...clue);
  const stride = maxRun + 1;
  const nStates = (k + 1) * stride;
  let fillMask = 0n, stayMask = 0n, acceptMask = 0n, validMask = 0n;
  const jumps: Array<[bigint, bigint]> = [];
  for (let j = 0; j <= k; j++) {
    stayMask |= 1n << BigInt(j * stride);
    validMask |= 1n << BigInt(j * stride);
    if (j < k) {
      for (let r = 0; r < clue[j]!; r++) fillMask |= 1n << BigInt(j * stride + r);
      for (let r = 1; r <= clue[j]!; r++) validMask |= 1n << BigInt(j * stride + r);
      jumps.push([1n << BigInt(j * stride + clue[j]!), 1n << BigInt((j + 1) * stride)]);
    }
  }
  acceptMask |= 1n << BigInt(k * stride);
  if (k > 0) acceptMask |= 1n << BigInt((k - 1) * stride + clue[k - 1]!);
  return { nStates, fillMask, stayMask, jumps, acceptMask, validMask };
}

function emptySucc(line: Line, x: bigint): bigint {
  let out = x & line.stayMask;
  for (const [from, to] of line.jumps) if (x & from) out |= to;
  return out;
}
function emptyPred(line: Line, x: bigint): bigint {
  let out = x & line.stayMask;
  for (const [from, to] of line.jumps) if (x & to) out |= from;
  return out;
}

// Solve one line against current cell states.
// Returns -1 contradiction, 0 no change, 1 changed; forced cells written back.
function solveLine(line: Line, cells: Uint8Array, n: number): number {
  const fwd: bigint[] = new Array(n + 1);
  let cur = 1n;
  fwd[0] = cur;
  for (let i = 0; i < n; i++) {
    const st = cells[i]!;
    let nxt = 0n;
    if (st !== 1) nxt |= emptySucc(line, cur);
    if (st !== 2) nxt |= (cur & line.fillMask) << 1n;
    cur = nxt & line.validMask;
    fwd[i + 1] = cur;
    if (cur === 0n) return -1;
  }
  if ((cur & line.acceptMask) === 0n) return -1;
  const bwd: bigint[] = new Array(n + 1);
  let b = line.acceptMask;
  bwd[n] = b;
  for (let i = n - 1; i >= 0; i--) {
    const st = cells[i]!;
    let prev = 0n;
    if (st !== 1) prev |= emptyPred(line, b);
    if (st !== 2) prev |= (b >> 1n) & line.fillMask;
    b = prev & line.validMask;
    bwd[i] = b;
    if (b === 0n) return -1;
  }
  let changed = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== 0) continue;
    const fi = fwd[i]!, bi = bwd[i + 1]!;
    const canFill = ((fi & line.fillMask) << 1n & bi) !== 0n;
    const canEmpty = (emptySucc(line, fi) & bi) !== 0n;
    if (!canFill && !canEmpty) return -1;
    if (canFill && !canEmpty) { cells[i] = 1; changed = 1; }
    else if (canEmpty && !canFill) { cells[i] = 2; changed = 1; }
  }
  return changed;
}

interface Puzzle {
  w: number; h: number;
  rowClues: number[][]; colClues: number[][];
  rowLines: Line[]; colLines: Line[];
}

function propagate(p: Puzzle, grid: Uint8Array, work: { count: number }, seedRows?: number[], seedCols?: number[]): boolean {
  const { w, h } = p;
  const rowDirty = new Uint8Array(h);
  const colDirty = new Uint8Array(w);
  if (seedRows && seedCols) {
    for (const r of seedRows) rowDirty[r] = 1;
    for (const c of seedCols) colDirty[c] = 1;
  } else {
    rowDirty.fill(1);
    colDirty.fill(1);
  }
  const rowCells = new Uint8Array(w);
  const colCells = new Uint8Array(h);
  for (;;) {
    let progressed = false;
    for (let r = 0; r < h; r++) {
      if (!rowDirty[r]) continue;
      rowDirty[r] = 0; progressed = true;
      for (let c = 0; c < w; c++) rowCells[c] = grid[r * w + c]!;
      work.count++;
      const res = solveLine(p.rowLines[r]!, rowCells, w);
      if (res < 0) return false;
      if (res > 0) for (let c = 0; c < w; c++) {
        if (rowCells[c] !== grid[r * w + c]) { grid[r * w + c] = rowCells[c]!; colDirty[c] = 1; }
      }
    }
    for (let c = 0; c < w; c++) {
      if (!colDirty[c]) continue;
      colDirty[c] = 0; progressed = true;
      for (let r = 0; r < h; r++) colCells[r] = grid[r * w + c]!;
      work.count++;
      const res = solveLine(p.colLines[c]!, colCells, h);
      if (res < 0) return false;
      if (res > 0) for (let r = 0; r < h; r++) {
        if (colCells[r] !== grid[r * w + c]) { grid[r * w + c] = colCells[r]!; rowDirty[r] = 1; }
      }
    }
    if (!progressed) return true;
  }
}

// Probing: for each unknown cell (most constrained first), tentatively set one
// value and propagate; a contradiction proves the opposite value. Forced
// values are applied to the real grid. Returns false on contradiction.
function probe(p: Puzzle, grid: Uint8Array, work: { count: number }, budget: number): boolean {
  const { w, h } = p;
  for (;;) {
    if (work.count > budget) return true;
    const rowUnk = new Int32Array(h);
    const colUnk = new Int32Array(w);
    const cells: number[] = [];
    for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) {
      if (grid[r * w + c] === 0) { rowUnk[r]++; colUnk[c]++; cells.push(r * w + c); }
    }
    if (cells.length === 0) return true;
    cells.sort((a, b) => (rowUnk[(a / w) | 0]! + colUnk[a % w]!) - (rowUnk[(b / w) | 0]! + colUnk[b % w]!));
    let forced = false;
    for (const idx of cells) {
      if (grid[idx] !== 0) continue;
      if (work.count > budget) return true;
      const r = (idx / w) | 0, c = idx % w;
      let contraFill = false, contraEmpty = false;
      const trial = grid.slice();
      trial[idx] = 1;
      if (!propagate(p, trial, work, [r], [c])) contraFill = true;
      if (!contraFill) {
        const trial2 = grid.slice();
        trial2[idx] = 2;
        if (!propagate(p, trial2, work, [r], [c])) contraEmpty = true;
      }
      if (contraFill && contraEmpty) return false;
      if (contraFill || contraEmpty) {
        grid[idx] = contraFill ? 2 : 1;
        if (!propagate(p, grid, work, [r], [c])) return false;
        forced = true;
        break; // rescan with updated unknown counts
      }
    }
    if (!forced) return true;
  }
}

// --- Phase 2: deterministic simulated annealing over row gap vectors. ---
// Every row always satisfies its row clue exactly; the cost is the mismatch of
// the columns' run sequences against their clues. Fixed-seed PRNG streams and
// fixed iteration budgets keep the run byte-identical between executions.

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface SAPuzzle {
  w: number; h: number;
  rowClues: number[][]; colClues: number[][];
}

function colCost(col: Uint8Array, h: number, target: number[]): number {
  let cost = 0, ti = 0, run = 0;
  const nt = target.length;
  for (let r = 0; r <= h; r++) {
    const v = r < h ? col[r]! : 0;
    if (v === 1) run++;
    else if (run > 0) {
      if (ti < nt) cost += Math.abs(run - target[ti]!);
      else cost += 2 * run;
      ti++; run = 0;
    }
  }
  for (; ti < nt; ti++) cost += 2 * target[ti]!;
  return cost;
}

function snapshot(colCells: Uint8Array[], w: number, h: number): Uint8Array {
  const g = new Uint8Array(w * h);
  for (let c = 0; c < w; c++) for (let r = 0; r < h; r++) if (colCells[c]![r]) g[r * w + c] = 1;
  return g;
}

function saSolve(p: SAPuzzle, iters: number, seed: number): Uint8Array | null {
  const { w, h } = p;
  const rowClues = p.rowClues, colClues = p.colClues;
  const colCells: Uint8Array[] = [];
  for (let c = 0; c < w; c++) colCells.push(new Uint8Array(h));
  let globalBest = Infinity;
  let globalGaps: Int32Array[] | null = null;

  for (let restart = 0; restart < 4 && globalBest > 0; restart++) {
    const rnd = mulberry32((seed + restart * 0x9e3779b9) >>> 0);
    const gaps: Int32Array[] = [];
    const starts: Int32Array[] = [];
    for (let r = 0; r < h; r++) {
      const clue = rowClues[r]!;
      const k = clue.length;
      const filled = clue.reduce((a, b) => a + b, 0);
      const slack = w - filled - Math.max(0, k - 1);
      const g = new Int32Array(k + 1);
      for (let i = 1; i < k; i++) g[i] = 1;
      let rest = slack;
      while (rest > 0) { g[(rnd() * (k + 1)) | 0]!++; rest--; }
      gaps.push(g);
      starts.push(new Int32Array(k));
    }
    const layoutRow = (r: number): void => {
      const clue = rowClues[r]!, g = gaps[r]!, st = starts[r]!;
      let pos = g[0]!;
      for (let i = 0; i < clue.length; i++) { st[i] = pos; pos += clue[i]! + g[i + 1]!; }
    };
    for (let c = 0; c < w; c++) colCells[c]!.fill(0);
    for (let r = 0; r < h; r++) {
      layoutRow(r);
      const clue = rowClues[r]!, st = starts[r]!;
      for (let i = 0; i < clue.length; i++) for (let x = 0; x < clue[i]!; x++) colCells[st[i]! + x]![r] = 1;
    }
    const costs = new Float64Array(w);
    let total = 0;
    for (let c = 0; c < w; c++) { costs[c] = colCost(colCells[c]!, h, colClues[c]!); total += costs[c]!; }
    if (total === 0) return snapshot(colCells, w, h);
    let bestGaps = gaps.map((g) => g.slice());
    let bestTotal = total;
    const t0 = 2.4, t1 = 0.02;
    const flips: number[] = [];
    for (let it = 0; it < iters; it++) {
      if (total === 0) break;
      const temp = t0 * Math.pow(t1 / t0, it / iters);
      const r = (rnd() * h) | 0;
      const clue = rowClues[r]!;
      const k = clue.length;
      if (k === 0) continue;
      const g = gaps[r]!, st = starts[r]!;
      flips.length = 0;
      let applyGaps: (() => void) | null = null;
      if (rnd() < 0.18) {
        // Block jump: shift one block by d cells (1..4, at most its length).
        const bi = (rnd() * k) | 0;
        const len = clue[bi]!;
        const d = 1 + ((rnd() * Math.min(4, len)) | 0);
        if (rnd() < 0.5) { // shift right: gap before grows, gap after shrinks
          if (g[bi + 1]! < d) continue;
          for (let x = 0; x < d; x++) { flips.push(st[bi]! + x); flips.push(st[bi]! + len + x); }
          applyGaps = () => { g[bi]! += d; g[bi + 1]! -= d; };
        } else { // shift left
          if (g[bi]! < d) continue;
          for (let x = 0; x < d; x++) { flips.push(st[bi]! + len - 1 - x); flips.push(st[bi]! - 1 - x); }
          applyGaps = () => { g[bi]! -= d; g[bi + 1]! += d; };
        }
      } else {
        // Unit gap move: one unit from gap a to gap b; blocks between shift.
        const a = (rnd() * (k + 1)) | 0;
        const b = (rnd() * (k + 1)) | 0;
        if (a === b) continue;
        const minA = a === 0 || a === k ? 0 : 1;
        if (g[a]! <= minA) continue;
        const lo = Math.min(a, b), hi = Math.max(a, b);
        if (a < b) { flips.push(st[lo]! - 1); flips.push(st[hi - 1]! + clue[hi - 1]! - 1); }
        else { flips.push(st[lo]!); flips.push(st[hi - 1]! + clue[hi - 1]!); }
        applyGaps = () => { g[a]!--; g[b]!++; };
      }
      let valid = flips.length > 0;
      for (const c of flips) if (c < 0 || c >= w) { valid = false; break; }
      if (!valid) continue;
      const cols = [...new Set(flips)];
      let oldCost = 0;
      for (const c of cols) oldCost += costs[c]!;
      for (const c of flips) colCells[c]![r] ^= 1;
      let newCost = 0;
      for (const c of cols) newCost += colCost(colCells[c]!, h, colClues[c]!);
      const delta = newCost - oldCost;
      if (delta <= 0 || rnd() < Math.exp(-delta / temp)) {
        applyGaps!();
        layoutRow(r);
        for (const c of cols) costs[c] = colCost(colCells[c]!, h, colClues[c]!);
        total += delta;
        if (total < bestTotal) { bestTotal = total; bestGaps = gaps.map((x) => x.slice()); }
      } else {
        for (const c of flips) colCells[c]![r] ^= 1;
      }
    }
    if (bestTotal < globalBest) { globalBest = bestTotal; globalGaps = bestGaps; }
  }
  if (globalBest !== 0 || !globalGaps) return null;
  for (let c = 0; c < w; c++) colCells[c]!.fill(0);
  for (let r = 0; r < h; r++) {
    const clue = rowClues[r]!, g = globalGaps[r]!;
    let pos = g[0]!;
    for (let i = 0; i < clue.length; i++) {
      for (let x = 0; x < clue[i]!; x++) colCells[pos + x]![r] = 1;
      pos += clue[i]! + g[i + 1]!;
    }
  }
  return snapshot(colCells, w, h);
}

function solvePuzzle(p: Puzzle, budget: number): Uint8Array {
  const { w, h } = p;
  const work = { count: 0 };
  let best = new Uint8Array(w * h);
  let bestUnknowns = w * h;
  const stack: Array<{ g: Uint8Array; sr?: number[]; sc?: number[] }> = [{ g: new Uint8Array(w * h) }];
  while (stack.length > 0) {
    const { g, sr, sc } = stack.pop()!;
    if (work.count > budget) break;
    if (!propagate(p, g, work, sr, sc)) continue;
    if (!probe(p, g, work, budget)) continue;
    let unknowns = 0;
    for (let i = 0; i < g.length; i++) if (g[i] === 0) unknowns++;
    if (unknowns < bestUnknowns) { best = g.slice(); bestUnknowns = unknowns; }
    if (unknowns === 0) return g;
    const rowUnk = new Int32Array(h);
    const colUnk = new Int32Array(w);
    for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) if (g[r * w + c] === 0) { rowUnk[r]++; colUnk[c]++; }
    let pick = -1, pickScore = Infinity;
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== 0) continue;
      const score = rowUnk[(i / w) | 0]! + colUnk[i % w]!;
      if (score < pickScore) { pickScore = score; pick = i; }
    }
    if (pick < 0) return g;
    const pr = (pick / w) | 0, pc = pick % w;
    const gEmpty = g.slice(); gEmpty[pick] = 2;
    const gFill = g.slice(); gFill[pick] = 1;
    stack.push({ g: gEmpty, sr: [pr], sc: [pc] });
    stack.push({ g: gFill, sr: [pr], sc: [pc] });
  }
  return best;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number).filter((x) => x > 0);
  };
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  const rowLines: Line[] = [];
  for (let r = 0; r < h; r++) { const cl = clue(lines[1 + r]); rowClues.push(cl); rowLines.push(buildLine(cl)); }
  const colLines: Line[] = [];
  for (let c = 0; c < w; c++) { const cl = clue(lines[1 + h + c]); colClues.push(cl); colLines.push(buildLine(cl)); }
  return { w, h, rowClues, colClues, rowLines, colLines };
}

function main(): void {
  let ids: string[] = [];
  try { ids = readdirSync(INPUT_DIR).sort(); } catch { return; }
  for (const id of ids) {
    let text: string;
    try { text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'); } catch { continue; }
    const p = parsePuzzle(text);
    // Deterministic work budget in line solves, scaled by area and capped so
    // the whole set stays well inside the wall on a slower machine. Large
    // random puzzles barely yield to line propagation, so their exact budget
    // is small and the annealing phase below does the heavy lifting.
    const area = p.w * p.h;
    const budget = area > 2500 ? 15000 : Math.min(120000, 8000 + area * 12);
    let solved = solvePuzzle(p, budget);
    let unknowns = 0;
    for (const v of solved) if (v === 0) unknowns++;
    if (unknowns > 0) {
      let seed = (p.w * 1000003 + p.h * 9176) >>> 0;
      for (const cl of p.rowClues) for (const x of cl) seed = (Math.imul(seed, 31) + x) >>> 0;
      const iters = Math.min(700000, 60000 + area * 90);
      const sa = saSolve(p, iters, seed);
      if (sa) solved = sa;
    }
    const rows: string[] = [];
    for (let r = 0; r < p.h; r++) {
      let line = '';
      for (let c = 0; c < p.w; c++) line += solved[r * p.w + c] === 1 ? '#' : '.';
      rows.push(line);
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

main();
