// Nonogram solver v3: exact line solving (forward/backward DP over block
// placements), line-solution caching, probing at the root node only, and
// depth-first search — plus, for puzzles that search cannot crack, a
// belief-propagation (loopy BP over soft row/column DP) guided DFS.
// Deterministic: every budget is a count (line solves, BP iterations, DFS
// nodes), never the clock, so two runs write identical bytes. Written for
// make.fun nonogram-solver-01-run-20261202.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// Line-solution cache (Wolter/pbnsolve "line solution caching"): results of
// solveLine keyed by clue id + the FULL known-cell state of the line, so a hit
// can only return the result for exactly this line state. Enabled only during
// search (see setupCache). Count-based clear-and-double cap, so it is
// deterministic and memory cannot balloon: cap starts at 32k entries, doubles
// on each clear up to 256k, then clears at the cap. Work is counted only on
// cache misses (real DP executions); a hit is free, so the cache extends how
// far the same work budget reaches instead of only saving wall time.
let lineCache: Map<string, { ok: boolean; out: Int8Array | null }> | null = null;
let cacheCap = 32768;
const CACHE_MAX = 262144;
let lastHit = false;
// Clue ids for the puzzle under search: rows and columns whose clue and length
// match share one id, so the cache is shared across identical lines.
let rowClueId: number[] = [], colClueId: number[] = [];

function setupCache(p: Puzzle): void {
  const clueId = new Map<string, number>();
  const idFor = (clue: number[], len: number): number => {
    const sig = len + ':' + clue.join(',');
    let id = clueId.get(sig);
    if (id === undefined) { id = clueId.size; clueId.set(sig, id); }
    return id;
  };
  rowClueId = p.rows.map((c) => idFor(c, p.width));
  colClueId = p.cols.map((c) => idFor(c, p.height));
  lineCache = new Map();
  cacheCap = 32768;
}

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!, height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// Solve one line exactly: `line` holds UNKNOWN/FILLED/EMPTY cells, `clue` the block
// lengths. Writes every cell all fitting placements agree on into `out`.
// Returns false when no placement fits the line at all.
// `keyPrefix` is the line's clue id (or null to bypass the cache): when the
// cache is on, the key is clue id + the full line state, so a hit is exact.
function solveLine(line: Int8Array, clue: number[], out: Int8Array, keyPrefix: string | null = null): boolean {
  let key = '';
  if (lineCache && keyPrefix !== null) {
    key = keyPrefix;
    for (let i = 0; i < line.length; i++) key += '012'[line[i]!]!;
    const hit = lineCache.get(key);
    if (hit) { lastHit = true; if (hit.out) out.set(hit.out); return hit.ok; }
    lastHit = false;
  } else {
    lastHit = false;
  }
  const store = (ok: boolean): boolean => {
    if (lineCache && keyPrefix !== null) {
      if (lineCache.size >= cacheCap) { lineCache.clear(); cacheCap = Math.min(cacheCap * 2, CACHE_MAX); }
      lineCache.set(key, { ok, out: ok ? out.slice() : null });
    }
    return ok;
  };
  const L = line.length, k = clue.length;
  const emptyBefore = new Int32Array(L + 1), filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number) => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number) => filledBefore[b]! - filledBefore[a]! === 0;
  // fwd[j][i]: blocks 0..j-1 fit inside [0, i).
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        ok = j === 1 ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return store(false);
  // bwd[j][i]: blocks j..k-1 fit inside [i, L).
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        ok = j === k - 1 ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++; fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0, e = canEmpty[c] === 1;
    if (!f && !e) return store(false);
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return store(true);
}

function lineClue(cells: ArrayLike<number>): number[] {
  const out: number[] = [];
  let n = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) n++;
    else if (n > 0) { out.push(n); n = 0; }
  }
  if (n > 0) out.push(n);
  return out;
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const same = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.height; y++) {
    if (!same(lineClue(grid.subarray(y * p.width, (y + 1) * p.width)), p.rows[y]!)) return false;
  }
  for (let x = 0; x < p.width; x++) {
    const col = Array.from({ length: p.height }, (_, y) => grid[y * p.width + x]!);
    if (!same(lineClue(col), p.cols[x]!)) return false;
  }
  return true;
}

// Line solving to a fixed point on `grid` (changed in place). Work counts real
// DP executions only (cache hits are free — see the cache note above).
function lineSolve(p: Puzzle, grid: Int8Array, budget: number, dirtyRows?: Uint8Array, dirtyCols?: Uint8Array): { status: 'solved' | 'stuck' | 'contradiction'; work: number } {
  const { width: W, height: H, rows, cols } = p;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]!; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (!solveLine(rowBuf, rows[y]!, rowOut, rowClueId[y]! + '|')) return { status: 'contradiction', work };
      if (!lastHit && ++work > budget) return { status: 'stuck', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]!; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]!; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (!solveLine(colBuf, cols[x]!, colOut, colClueId[x]! + '|')) return { status: 'contradiction', work };
      if (!lastHit && ++work > budget) return { status: 'stuck', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]!; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(p, grid) ? 'solved' : 'contradiction', work };
}

// One cell tried on a copy, line-solving only the lines it touches.
function trial(p: Puzzle, grid: Int8Array, cell: number, value: number, budget: number) {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = p;
  const dr = new Uint8Array(H), dc = new Uint8Array(W);
  dr[((cell / W) | 0)] = 1; dc[cell % W] = 1;
  const r = lineSolve(p, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

// Probing: line-solve, then try every unknown cell both ways; a value that
// contradicts is ruled out, cells both trials agree on are kept. Repeats to a
// fixed point.
function probe(p: Puzzle, grid: Int8Array, budget: number): { status: 'solved' | 'stuck' | 'contradiction'; work: number } {
  let work = 0;
  let r = lineSolve(p, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(p, grid, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') { grid.set(a.grid); return { status: 'solved', work }; }
      const b = trial(p, grid, cell, EMPTY, budget - work);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return { status: 'solved', work }; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]!; changed = true; }
        }
        if (changed) {
          r = lineSolve(p, grid, budget - work);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

function branchCell(p: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = p;
  let best = -1, bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

// Depth-first search for one solution, within a work budget.
// Probing runs ONLY at the root node (depth 0): once a guess has been made,
// deep nodes do line solving + DFS only (picross-solver PERF.md benchmark
// conclusion — re-probing every node costs more than it buys, Karate excepted).
// The line cache is on for the whole search, root probing included: that is
// where the same lines are re-solved across trials, so that is where the
// cache pays (pbnsolve enables it after the first guess; here every puzzle in
// the set needs search by construction, so there is no trivial case to skip).
function search(p: Puzzle, budget: number): { solution: Int8Array | null; partial: Int8Array; work: number } {
  setupCache(p);
  let work = 0, out = false;
  let solution: Int8Array | null = null;
  const visit = (grid: Int8Array, depth: number, dirtyRow: number, dirtyCol: number): void => {
    if (out || solution) return;
    let r: { status: 'solved' | 'stuck' | 'contradiction'; work: number };
    if (depth === 0) {
      r = probe(p, grid, budget - work);
    } else {
      const dr = new Uint8Array(p.height), dc = new Uint8Array(p.width);
      dr[dirtyRow] = 1; dc[dirtyCol] = 1;
      r = lineSolve(p, grid, budget - work, dr, dc);
    }
    work += r.work;
    if (work > budget) { out = true; return; }
    if (r.status === 'contradiction') return;
    if (r.status === 'solved') { solution = grid; return; }
    const cell = branchCell(p, grid);
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      visit(g, depth + 1, (cell / p.width) | 0, cell % p.width);
      if (out || solution) return;
    }
  };
  visit(new Int8Array(p.width * p.height), 0, -1, -1);
  // Keep the best partial grid for a valid (if scoreless) answer on failure.
  const pg = new Int8Array(p.width * p.height);
  lineSolve(p, pg, budget);
  lineCache = null;
  return { solution, partial: pg, work };
}

// ---- Belief propagation over soft line DP (for puzzles search cannot crack) ----
// A row/column factor is a soft constraint: each cell carries a prior log-odds
// (FILLED vs EMPTY) from the other direction's messages, and forward-backward
// DP over the block placements returns the posterior log-odds per cell.
// Messages are extrinsic (posterior minus prior) with 0.5 damping; beliefs
// polarize strongly on the 60-70 tier where hard propagation finds almost
// nothing, so they order the DFS guesses. Fixed iteration count: deterministic.
const NEG = -1e9;
function lse(a: number, b: number): number {
  if (a <= NEG) return b;
  if (b <= NEG) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

function softLine(a: Float64Array, clue: number[]): Float64Array {
  const L = a.length, k = clue.length;
  const pre = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) pre[i + 1] = pre[i]! + a[i]!;
  const blockW = (s: number, e: number) => pre[e]! - pre[s]!;
  const F = new Float64Array((k + 1) * (L + 1)).fill(NEG);
  for (let i = 0; i <= L; i++) F[i] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let v = F[j * (L + 1) + i - 1]!;
      const s = i - len;
      if (s >= 0) {
        const before = j === 1 ? F[s]! : s >= 1 ? F[(j - 1) * (L + 1) + s - 1]! : NEG;
        if (before > NEG) v = lse(v, before + blockW(s, i));
      }
      F[j * (L + 1) + i] = v;
    }
  }
  const B = new Float64Array((k + 1) * (L + 2)).fill(NEG);
  for (let i = 0; i <= L; i++) B[k * (L + 2) + i] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let v = B[j * (L + 2) + i + 1]!;
      const e = i + len;
      if (e <= L) {
        const after = j === k - 1 ? B[k * (L + 2) + e]! : e < L ? B[(j + 1) * (L + 2) + e + 1]! : NEG;
        if (after > NEG) v = lse(v, after + blockW(i, e));
      }
      B[j * (L + 2) + i] = v;
    }
  }
  const post = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    let le = NEG;
    for (let j = 0; j <= k; j++) {
      const f = F[j * (L + 1) + c]!, b = B[j * (L + 2) + c + 1]!;
      if (f > NEG && b > NEG) le = lse(le, f + b);
    }
    let lf = NEG;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = Math.max(0, c - len + 1); s <= c && s + len <= L; s++) {
        const e = s + len;
        const before = j === 0 ? F[s]! : s >= 1 ? F[j * (L + 1) + s - 1]! : NEG;
        const after = j === k - 1 ? B[k * (L + 2) + e]! : e < L ? B[(j + 1) * (L + 2) + e + 1]! : NEG;
        if (before > NEG && after > NEG) lf = lse(lf, before + blockW(s, e) + after);
      }
    }
    let v = lf - le;
    if (v > 30) v = 30;
    if (v < -30) v = -30;
    post[c] = v;
  }
  return post;
}

function bpBeliefs(p: Puzzle, iters: number): Float64Array {
  const { width: W, height: H } = p;
  let rowMsg = new Float64Array(W * H), colMsg = new Float64Array(W * H);
  for (let it = 0; it < iters; it++) {
    const newRow = new Float64Array(W * H);
    for (let y = 0; y < H; y++) {
      const prior = new Float64Array(W);
      for (let x = 0; x < W; x++) prior[x] = colMsg[y * W + x]!;
      const post = softLine(prior, p.rows[y]!);
      for (let x = 0; x < W; x++) {
        let m = post[x]! - prior[x]!;
        if (m > 20) m = 20;
        if (m < -20) m = -20;
        newRow[y * W + x] = m;
      }
    }
    const newCol = new Float64Array(W * H);
    for (let x = 0; x < W; x++) {
      const prior = new Float64Array(H);
      for (let y = 0; y < H; y++) prior[y] = newRow[y * W + x]!;
      const post = softLine(prior, p.cols[x]!);
      for (let y = 0; y < H; y++) {
        let m = post[y]! - prior[y]!;
        if (m > 20) m = 20;
        if (m < -20) m = -20;
        newCol[y * W + x] = m;
      }
    }
    for (let i = 0; i < W * H; i++) {
      newRow[i] = 0.5 * newRow[i]! + 0.5 * rowMsg[i]!;
      newCol[i] = 0.5 * newCol[i]! + 0.5 * colMsg[i]!;
    }
    rowMsg = newRow; colMsg = newCol;
  }
  const belief = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) belief[i] = rowMsg[i]! + colMsg[i]!;
  return belief;
}

// DFS ordered by BP belief: branch on the most polarized unfixed cell,
// believed value first, exact line solving at every node. Bounded by a node
// count (never the clock), so it is deterministic.
function bpDfs(p: Puzzle, belief: Float64Array, maxNodes: number): Int8Array | null {
  setupCache(p);
  const { width: W, height: H } = p;
  let nodes = 0, out = false;
  let solution: Int8Array | null = null;
  const dfs = (grid: Int8Array, dirtyRow: number, dirtyCol: number): void => {
    if (out || solution) return;
    if (++nodes > maxNodes) { out = true; return; }
    let r: { status: 'solved' | 'stuck' | 'contradiction'; work: number };
    if (dirtyRow < 0) {
      r = lineSolve(p, grid, 50000);
    } else {
      const dr = new Uint8Array(H), dc = new Uint8Array(W);
      dr[dirtyRow] = 1; dc[dirtyCol] = 1;
      r = lineSolve(p, grid, 50000, dr, dc);
    }
    if (r.status === 'contradiction') return;
    if (r.status === 'solved') { solution = grid; return; }
    let best = -1, bestAbs = -1;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const ab = Math.abs(belief[i]!);
      if (ab > bestAbs) { bestAbs = ab; best = i; }
    }
    if (best < 0) return;
    const first = belief[best]! >= 0 ? FILLED : EMPTY;
    for (const v of [first, first === FILLED ? EMPTY : FILLED]) {
      const g = grid.slice();
      g[best] = v;
      dfs(g, (best / W) | 0, best % W);
      if (out || solution) return;
    }
  };
  dfs(new Int8Array(W * H), -1, -1);
  lineCache = null;
  return solution;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// Work budget in line solves, per puzzle, for the exact solver. The 60-70 tier
// gets only a cheap lottery ticket there; the budget goes to the tiers the
// exact solver actually cracks, and BP + guided DFS takes over the big tier.
const budgetFor = (p: Puzzle) => (p.width * p.height <= 2500 ? 100000 : 12000);
const BP_ITERS = 60;
const BP_MAX_NODES = 3000;
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { solution, partial } = search(puzzle, budgetFor(puzzle));
  let grid = solution ?? partial;
  if (!solution) {
    const belief = bpBeliefs(puzzle, BP_ITERS);
    const bpSol = bpDfs(puzzle, belief, BP_MAX_NODES);
    if (bpSol) grid = bpSol;
  }
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
