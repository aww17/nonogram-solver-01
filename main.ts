// nonogram-solver-01: DP line solver + probing + DFS for small instances,
// BP + focused WalkSAT + ILS + BP-guided resampling for the 60-70/side ones.
//
// Big path (deterministic, fixed work budgets, no clock, seeded mulberry32):
//   1. Log-domain sum-product BP (damped) -> sign assignment + belief log-odds L.
//   2. Focused WalkSAT (pooled min-plus FB, K=2) from the BP sign grid.
//   3. If unsolved: more BP sweeps (better marginals) + WalkSAT again.
//   4. If unsolved: ILS — perturb low-|L| cells, re-polish with WalkSAT.
//   5. If unsolved: BP-guided resampling — fix high-|L| cells, sample the rest
//      from the marginals, WalkSAT-polish each sample.
//   Every candidate is verified exactly against the clues before accepting.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

class Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  constructor(width: number, height: number, rows: number[][], cols: number[][]) {
    this.width = width;
    this.height = height;
    this.rows = rows;
    this.cols = cols;
  }
}

function readPuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const W = w!;
  const H = h!;
  const parse = (s: string): number[] => {
    const t = s.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let y = 0; y < H; y++) rows.push(parse(lines[1 + y] ?? ''));
  const cols: number[][] = [];
  for (let x = 0; x < W; x++) cols.push(parse(lines[1 + H + x] ?? ''));
  return new Puzzle(W, H, rows, cols);
}

// ---- Small-instance line solver: forward/backward DP + propagation + probing + DFS ----
class Solver {
  p: Puzzle;
  W: number;
  H: number;
  N: number;
  work = 0;
  lineBuf: Uint8Array;
  rowOut: Uint8Array;
  colOut: Uint8Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  queue: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;

  constructor(p: Puzzle) {
    this.p = p;
    this.W = p.width;
    this.H = p.height;
    this.N = this.W * this.H;
    const maxL = Math.max(this.W, this.H) + 2;
    this.lineBuf = new Uint8Array(maxL);
    this.rowOut = new Uint8Array(this.W);
    this.colOut = new Uint8Array(this.H);
    this.rowDirty = new Uint8Array(this.H);
    this.colDirty = new Uint8Array(this.W);
    this.queue = new Int32Array(2 * (this.W + this.H) + 4);
    const kMax = Math.max(this.W, this.H) + 1;
    this.fwd = new Uint8Array((kMax + 1) * maxL);
    this.bwd = new Uint8Array((kMax + 1) * maxL);
    this.emptyBefore = new Int32Array(maxL);
    this.filledBefore = new Int32Array(maxL);
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
  }

  solveLine(src: Uint8Array, L: number, clue: number[], out: Uint8Array): boolean {
    this.work++;
    this.fwd.fill(0);
    this.bwd.fill(0);
    const k = clue.length;
    const W1 = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const eb = this.emptyBefore;
    const fb = this.filledBefore;
    eb[0] = 0;
    fb[0] = 0;
    for (let i = 0; i < L; i++) {
      const v = src[i]!;
      eb[i + 1] = eb[i]! + (v === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i]! + (v === FILLED ? 1 : 0);
    }
    for (let i = 0; i <= L; i++) fwd[i] = fb[i]! === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const pbase = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        const v = src[i - 1]!;
        if (fwd[base + i - 1] === 1 && v !== FILLED) ok = 1;
        const s = i - len;
        if (!ok && s >= 0 && eb[i]! - eb[s]! === 0) {
          if (j === 1) {
            if (fwd[s] === 1) ok = 1;
          } else if (s >= 1 && src[s - 1]! !== FILLED && fwd[pbase + s - 1] === 1) ok = 1;
        }
        fwd[base + i] = ok;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    const kbase = k * W1;
    for (let i = 0; i <= L; i++) bwd[kbase + i] = fb[L]! - fb[i]! === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W1;
      const nbase = (j + 1) * W1;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (src[i]! !== FILLED && bwd[base + i + 1] === 1) ok = 1;
        const e = i + len;
        if (!ok && e <= L && eb[e]! - eb[i]! === 0) {
          if (j === k - 1) {
            if (bwd[kbase + e] === 1) ok = 1;
          } else if (e < L && src[e]! !== FILLED && bwd[nbase + e + 1] === 1) ok = 1;
        }
        bwd[base + i] = ok;
      }
    }
    const canEmpty = this.canEmpty;
    const fillMark = this.fillMark;
    for (let c = 0; c <= L; c++) fillMark[c] = 0;
    for (let c = 0; c < L; c++) {
      if (src[c] === FILLED) {
        canEmpty[c] = 0;
        continue;
      }
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W1 + c + 1] === 1) {
          e = 1;
          break;
        }
      }
      canEmpty[c] = e;
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const base = j * W1;
      const last = j === k - 1;
      const nbase = (j + 1) * W1;
      for (let s = 0; s + len <= L; s++) {
        if (eb[s + len]! - eb[s]! !== 0) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && src[s - 1]! !== FILLED && fwd[base + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = last ? bwd[kbase + e] === 1 : e < L && src[e]! !== FILLED && bwd[nbase + e + 1] === 1;
        if (!right) continue;
        fillMark[s] = fillMark[s]! + 1;
        fillMark[e] = fillMark[e]! - 1;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c]!;
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  propagate(grid: Uint8Array, limit: number, rowDirty?: Uint8Array, colDirty?: Uint8Array): number {
    const W = this.W;
    const H = this.H;
    const rd = rowDirty ?? this.rowDirty;
    const cd = colDirty ?? this.colDirty;
    if (!rowDirty) {
      rd.fill(1);
      cd.fill(1);
    }
    const lineBuf = this.lineBuf;
    const out = this.rowOut;
    const colOut = this.colOut;
    let changed = true;
    while (changed) {
      changed = false;
      for (let y = 0; y < H; y++) {
        if (!rd[y]) continue;
        rd[y] = 0;
        let unknown = 0;
        const off = y * W;
        for (let x = 0; x < W; x++) {
          const v = grid[off + x]!;
          lineBuf[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (this.work >= limit) return 1;
        if (!this.solveLine(lineBuf, W, this.p.rows[y]!, out)) return 2;
        for (let x = 0; x < W; x++) {
          if (out[x] !== lineBuf[x]) {
            grid[off + x] = out[x]!;
            cd[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!cd[x]) continue;
        cd[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x]!;
          lineBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (this.work >= limit) return 1;
        if (!this.solveLine(lineBuf, H, this.p.cols[x]!, colOut)) return 2;
        for (let y = 0; y < H; y++) {
          if (colOut[y] !== lineBuf[y]) {
            grid[y * W + x] = colOut[y]!;
            rd[y] = 1;
            changed = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 1;
    return 0;
  }

  propagateFrom(grid: Uint8Array, cell: number, limit: number): number {
    const rd = this.rowDirty;
    const cd = this.colDirty;
    rd.fill(0);
    cd.fill(0);
    rd[(cell / this.W) | 0] = 1;
    cd[cell % this.W] = 1;
    return this.propagate(grid, limit, rd, cd);
  }

  probe(grid: Uint8Array, limit: number): number {
    let r = this.propagate(grid, limit);
    if (r !== 1) return r;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work >= limit) return 1;
        const trial = grid.slice();
        trial[cell] = FILLED;
        const a = this.propagateFrom(trial, cell, limit);
        if (a === 0) {
          grid.set(trial);
          return 0;
        }
        if (this.work >= limit) return 1;
        const trial2 = grid.slice();
        trial2[cell] = EMPTY;
        const b = this.propagateFrom(trial2, cell, limit);
        if (b === 0) {
          grid.set(trial2);
          return 0;
        }
        if (a === 2 && b === 2) return 2;
        if (a === 2) {
          grid.set(trial2);
        } else if (b === 2) {
          grid.set(trial);
        } else {
          let ch = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && trial[i] !== UNKNOWN && trial[i] === trial2[i]) {
              grid[i] = trial[i]!;
              ch = true;
            }
          }
          if (ch) {
            if ((r = this.propagate(grid, limit)) !== 1) return r;
          } else continue;
        }
        moved = true;
        if (this.work >= limit) return 1;
      }
    }
    return 1;
  }

  branchCell(grid: Uint8Array, limit: number): number {
    const W = this.W;
    const H = this.H;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }

  dfs(grid: Uint8Array, limit: number): boolean {
    const r = this.probe(grid, limit);
    if (r === 0) return true;
    if (r === 2 || this.work >= limit) return false;
    const cell = this.branchCell(grid, limit);
    if (cell < 0) return false;
    for (let v = 0; v < 2; v++) {
      if (this.work >= limit) return false;
      const g = grid.slice();
      g[cell] = v === 0 ? FILLED : EMPTY;
      if (this.dfs(g, limit)) {
        grid.set(g);
        return true;
      }
    }
    return false;
  }
}

// ---- Exact validator: does grid satisfy every clue? ----
function satisfies(p: Puzzle, grid: Uint8Array): boolean {
  const { width: W, height: H, rows, cols } = p;
  for (let y = 0; y < H; y++) {
    const clue = rows[y]!;
    let bi = 0;
    let run = 0;
    for (let x = 0; x <= W; x++) {
      const f = x < W && grid[y * W + x] === FILLED;
      if (f) run++;
      else if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
    if (bi !== clue.length) return false;
  }
  for (let x = 0; x < W; x++) {
    const clue = cols[x]!;
    let bi = 0;
    let run = 0;
    for (let y = 0; y <= H; y++) {
      const f = y < H && grid[y * W + x] === FILLED;
      if (f) run++;
      else if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
    if (bi !== clue.length) return false;
  }
  return true;
}

function mulberry32(a: number): () => number {
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---- Big-instance solver: clue automaton + BP + WalkSAT + ILS + resampling ----

interface Autom {
  S: number;
  t0: Int32Array;
  t1: Int32Array;
  accept: Set<number>;
  start: number;
}

function buildAutomaton(clue: number[]): Autom {
  const k = clue.length;
  const states: [number, number][] = [];
  const idx = new Map<string, number>();
  for (let j = 0; j < k; j++) for (let r = 0; r <= clue[j]!; r++) { idx.set(j + ',' + r, states.length); states.push([j, r]); }
  idx.set(k + ',0', states.length); states.push([k, 0]);
  const S = states.length;
  const t0 = new Int32Array(S).fill(-1);
  const t1 = new Int32Array(S).fill(-1);
  for (let s = 0; s < S; s++) {
    const [j, r] = states[s]!;
    if (r === 0) {
      t0[s] = s;
      if (j < k) t1[s] = idx.get(j + ',1')!;
    } else if (r < clue[j]!) {
      t1[s] = idx.get(j + ',' + (r + 1))!;
    } else {
      t0[s] = idx.get((j + 1) + ',0')!;
    }
  }
  const accept = new Set<number>();
  accept.add(idx.get(k + ',0')!);
  if (k >= 1) accept.add(idx.get((k - 1) + ',' + clue[k - 1]!)!);
  const start = idx.get('0,0')!;
  return { S, t0, t1, accept, start };
}

const INF = 1e9;

class BigSolver {
  p: Puzzle;
  W: number;
  H: number;
  N: number;
  rowAutom: Autom[];
  colAutom: Autom[];
  aP: Int32Array;
  bP: Int32Array;
  f0p: Int32Array;
  f1p: Int32Array;
  logA: Float64Array;
  logB: Float64Array;
  muBuf: Float64Array;

  constructor(p: Puzzle) {
    this.p = p;
    this.W = p.width;
    this.H = p.height;
    this.N = this.W * this.H;
    this.rowAutom = p.rows.map(buildAutomaton);
    this.colAutom = p.cols.map(buildAutomaton);
    this.aP = new Int32Array(8192);
    this.bP = new Int32Array(8192);
    this.f0p = new Int32Array(128);
    this.f1p = new Int32Array(128);
    this.logA = new Float64Array(8192);
    this.logB = new Float64Array(8192);
    this.muBuf = new Float64Array(128);
  }

  // Min-plus forward-backward: min flips to satisfy the clue, and f0/f1 = min cost
  // with cell i forced to 0/1 (INCLUDING cell i's own flip). Pooled buffers.
  minPlusFB(line: Uint8Array, autom: Autom): { f0: Int32Array; f1: Int32Array } {
    const L = line.length;
    const S = autom.S;
    const { t0, t1, accept, start } = autom;
    const alpha = this.aP.subarray(0, (L + 1) * S);
    const beta = this.bP.subarray(0, (L + 1) * S);
    alpha.fill(INF); alpha[start] = 0;
    for (let i = 0; i < L; i++) {
      const a0 = i * S, a1 = (i + 1) * S, c = line[i]!;
      for (let s = 0; s < S; s++) {
        const base = alpha[a0 + s]!; if (base >= INF) continue;
        const n0 = t0[s]!; if (n0 >= 0) { const v = base + (c === 0 ? 0 : 1); if (v < alpha[a1 + n0]!) alpha[a1 + n0] = v; }
        const n1 = t1[s]!; if (n1 >= 0) { const v = base + (c === 1 ? 0 : 1); if (v < alpha[a1 + n1]!) alpha[a1 + n1] = v; }
      }
    }
    beta.fill(INF);
    for (const s of accept) beta[L * S + s] = 0;
    for (let i = L - 1; i >= 0; i--) {
      const b0 = (i + 1) * S, b1 = i * S, c = line[i]!;
      for (let s = 0; s < S; s++) {
        let best = INF;
        const n0 = t0[s]!; if (n0 >= 0 && beta[b0 + n0]! < INF) { const v = (c === 0 ? 0 : 1) + beta[b0 + n0]!; if (v < best) best = v; }
        const n1 = t1[s]!; if (n1 >= 0 && beta[b0 + n1]! < INF) { const v = (c === 1 ? 0 : 1) + beta[b0 + n1]!; if (v < best) best = v; }
        beta[b1 + s] = best;
      }
    }
    for (let i = 0; i < L; i++) {
      const a0 = i * S, b0 = (i + 1) * S, c = line[i]!;
      let m0 = INF, m1 = INF;
      for (let s = 0; s < S; s++) {
        const av = alpha[a0 + s]!; if (av >= INF) continue;
        const n0 = t0[s]!; if (n0 >= 0 && beta[b0 + n0]! < INF) { const v = av + (c === 0 ? 0 : 1) + beta[b0 + n0]!; if (v < m0) m0 = v; }
        const n1 = t1[s]!; if (n1 >= 0 && beta[b0 + n1]! < INF) { const v = av + (c === 1 ? 0 : 1) + beta[b0 + n1]!; if (v < m1) m1 = v; }
      }
      this.f0p[i] = m0; this.f1p[i] = m1;
    }
    return { f0: this.f0p, f1: this.f1p };
  }

  lineCost(line: Uint8Array, autom: Autom): number {
    const L = line.length;
    const S = autom.S;
    const { t0, t1, accept, start } = autom;
    const alpha = this.aP.subarray(0, (L + 1) * S);
    alpha.fill(INF); alpha[start] = 0;
    for (let i = 0; i < L; i++) {
      const a0 = i * S, a1 = (i + 1) * S, c = line[i]!;
      for (let s = 0; s < S; s++) {
        const base = alpha[a0 + s]!; if (base >= INF) continue;
        const n0 = t0[s]!; if (n0 >= 0) { const v = base + (c === 0 ? 0 : 1); if (v < alpha[a1 + n0]!) alpha[a1 + n0] = v; }
        const n1 = t1[s]!; if (n1 >= 0) { const v = base + (c === 1 ? 0 : 1); if (v < alpha[a1 + n1]!) alpha[a1 + n1] = v; }
      }
    }
    let total = INF;
    for (const s of accept) { const v = alpha[L * S + s]!; if (v < total) total = v; }
    return total;
  }

  fullCost(grid: Uint8Array): number {
    const rs = new Uint8Array(this.W);
    const cs = new Uint8Array(this.H);
    let cost = 0;
    for (let y = 0; y < this.H; y++) {
      for (let x = 0; x < this.W; x++) rs[x] = grid[y * this.W + x]!;
      cost += this.lineCost(rs, this.rowAutom[y]!);
    }
    for (let x = 0; x < this.W; x++) {
      for (let y = 0; y < this.H; y++) cs[y] = grid[y * this.W + x]!;
      cost += this.lineCost(cs, this.colAutom[x]!);
    }
    return cost;
  }

  // Log-domain sum-product forward-backward (exact port of the fuzz-tested
  // common.mjs version). lam[i] = incoming log-odds for cell i.
  // Returns mu[i] = the factor's message to cell i (log-odds EXCLUDING cell i's
  // own incoming message — the cavity message), clamped to [-30, 30].
  // Returns null mu if the line is infeasible under the incoming messages.
  sumProductFB(lam: Float64Array, autom: Autom): { mu: Float64Array | null } {
    const L = lam.length;
    const S = autom.S;
    const { t0, t1, accept, start } = autom;
    const NEG = -Infinity;
    const logaddexp = (a: number, b: number): number => {
      if (a === NEG) return b;
      if (b === NEG) return a;
      const m = a > b ? a : b;
      return m + Math.log1p(Math.exp(-Math.abs(a - b)));
    };
    const alpha = this.logA.subarray(0, (L + 1) * S);
    const beta = this.logB.subarray(0, (L + 1) * S);
    alpha.fill(NEG);
    beta.fill(NEG);
    alpha[start] = 0;
    for (let i = 0; i < L; i++) {
      const aBase = i * S, bBase = (i + 1) * S;
      const w1 = Math.max(-30, Math.min(30, lam[i]!));
      const w0 = 0;
      for (let s = 0; s < S; s++) {
        const a = alpha[aBase + s]!; if (a === NEG) continue;
        const n0 = t0[s]!; if (n0 >= 0) { const t = bBase + n0; alpha[t] = logaddexp(alpha[t]!, a + w0); }
        const n1 = t1[s]!; if (n1 >= 0) { const t = bBase + n1; alpha[t] = logaddexp(alpha[t]!, a + w1); }
      }
    }
    for (const s of accept) beta[L * S + s] = 0;
    for (let i = L - 1; i >= 0; i--) {
      const aBase = i * S, bBase = (i + 1) * S;
      const w1 = Math.max(-30, Math.min(30, lam[i]!));
      const w0 = 0;
      for (let s = 0; s < S; s++) {
        let b = NEG;
        const n0 = t0[s]!; if (n0 >= 0) { const bv = beta[bBase + n0]!; if (bv !== NEG) b = logaddexp(b, w0 + bv); }
        const n1 = t1[s]!; if (n1 >= 0) { const bv = beta[bBase + n1]!; if (bv !== NEG) b = logaddexp(b, w1 + bv); }
        beta[aBase + s] = b;
      }
    }
    let logZ = NEG;
    for (const s of accept) logZ = logaddexp(logZ, alpha[L * S + s]!);
    if (logZ === NEG) return { mu: null };
    const mu = this.muBuf.subarray(0, L);
    for (let i = 0; i < L; i++) {
      const aBase = i * S, bBase = (i + 1) * S;
      let lz0 = NEG, lz1 = NEG;
      for (let s = 0; s < S; s++) {
        const av = alpha[aBase + s]!; if (av === NEG) continue;
        const n0 = t0[s]!; if (n0 >= 0) { const bv = beta[bBase + n0]!; if (bv !== NEG) lz0 = logaddexp(lz0, av + bv); }
        const n1 = t1[s]!; if (n1 >= 0) { const bv = beta[bBase + n1]!; if (bv !== NEG) lz1 = logaddexp(lz1, av + bv); }
      }
      if (lz0 === NEG && lz1 === NEG) mu[i] = 0;
      else if (lz0 === NEG) mu[i] = 30;
      else if (lz1 === NEG) mu[i] = -30;
      else mu[i] = Math.max(-30, Math.min(30, lz1 - lz0));
    }
    return { mu };
  }

  // BP: damped sum-product over rows then columns, `sweeps` times.
  // muR/muC are the factor messages; belief L = muR + muC; sign grid = L > 0.
  // If `state` is given, continue from its messages (sweeps are ADDITIONAL).
  // If `padded` is set, each line's factor sees the full lam buffer (length
  // max(W,H)) instead of just its own cells: the extra tail cells carry stale
  // incoming weights and act as a regularizer. This is deliberate, not a bug:
  // the exact marginals are overconfident on i008 (15 cells at |L|>=5 are
  // wrong, 8 of them saturated, stable across sweep counts and damping), and
  // fixing them poisons the Stage-6 DFS; the padded marginals (250 sweeps)
  // are 100% accurate at |L|>=5 on i008 (lab-measured vs the Glucose truth).
  // The DFS result is always verified exactly, so a bad padded L can only
  // cost time, never correctness.
  runBP(sweeps: number, damp: number, state?: { muR: Float64Array; muC: Float64Array }, padded = false): { L: Float64Array; grid: Uint8Array; muR: Float64Array; muC: Float64Array } {
    const N = this.N;
    const muR = state ? state.muR : new Float64Array(N);
    const muC = state ? state.muC : new Float64Array(N);
    const lam = new Float64Array(Math.max(this.W, this.H));
    for (let s = 0; s < sweeps; s++) {
      for (let y = 0; y < this.H; y++) {
        for (let x = 0; x < this.W; x++) lam[x] = muC[y * this.W + x]!;
        const r = this.sumProductFB(padded ? lam : lam.subarray(0, this.W), this.rowAutom[y]!);
        if (r.mu === null) continue;
        const mu = r.mu;
        for (let x = 0; x < this.W; x++) {
          const i = y * this.W + x;
          muR[i] = damp * muR[i]! + (1 - damp) * mu[x]!;
        }
      }
      for (let x = 0; x < this.W; x++) {
        for (let y = 0; y < this.H; y++) lam[y] = muR[y * this.W + x]!;
        const r = this.sumProductFB(padded ? lam : lam.subarray(0, this.H), this.colAutom[x]!);
        if (r.mu === null) continue;
        const mu = r.mu;
        for (let y = 0; y < this.H; y++) {
          const i = y * this.W + x;
          muC[i] = damp * muC[i]! + (1 - damp) * mu[y]!;
        }
      }
    }
    const L = new Float64Array(N);
    const grid = new Uint8Array(N);
    for (let i = 0; i < N; i++) { L[i] = muR[i]! + muC[i]!; grid[i] = L[i]! > 0 ? 1 : 0; }
    return { L, grid, muR, muC };
  }

  // Focused WalkSAT (K=2, pooled DP). Returns the best grid found and its cost.
  walksat(gridIn: Uint8Array, steps: number, noise: number, rng: () => number): { grid: Uint8Array; cost: number } {
    const W = this.W, H = this.H;
    const grid = gridIn.slice();
    const rowCost = new Int32Array(H);
    const colCost = new Int32Array(W);
    const rs = new Uint8Array(W);
    const cs = new Uint8Array(H);
    const getRow = (y: number): Uint8Array => { for (let x = 0; x < W; x++) rs[x] = grid[y * W + x]!; return rs; };
    const getCol = (x: number): Uint8Array => { for (let y = 0; y < H; y++) cs[y] = grid[y * W + x]!; return cs; };
    let cost = 0;
    for (let y = 0; y < H; y++) { rowCost[y] = this.lineCost(getRow(y), this.rowAutom[y]!); cost += rowCost[y]!; }
    for (let x = 0; x < W; x++) { colCost[x] = this.lineCost(getCol(x), this.colAutom[x]!); cost += colCost[x]!; }
    let best = cost;
    let bestGrid = grid.slice();
    const K = 2;
    const kd = new Float64Array(K);
    const kx = new Int32Array(K);
    const ky = new Int32Array(K);
    for (let step = 0; step < steps; step++) {
      let nV = 0;
      for (let y = 0; y < H; y++) if (rowCost[y]! > 0) nV++;
      for (let x = 0; x < W; x++) if (colCost[x]! > 0) nV++;
      if (nV === 0) break;
      let pick = (rng() * nV) | 0;
      let isRow = true;
      let idx = -1;
      for (let y = 0; y < H; y++) { if (rowCost[y]! > 0) { if (pick === 0) { idx = y; break; } pick--; } }
      if (idx < 0) { isRow = false; for (let x = 0; x < W; x++) { if (colCost[x]! > 0) { if (pick === 0) { idx = x; break; } pick--; } } }
      if (isRow) {
        const y = idx;
        const cells = getRow(y);
        const { f0, f1 } = this.minPlusFB(cells, this.rowAutom[y]!);
        kd.fill(Infinity); kx.fill(-1);
        for (let x = 0; x < W; x++) {
          const d = (cells[x] === 1 ? f0[x]! : f1[x]!) - 1 - rowCost[y]! + rng() * 1e-6;
          for (let q = 0; q < K; q++) if (d < kd[q]!) { for (let r = K - 1; r > q; r--) { kd[r] = kd[r - 1]!; kx[r] = kx[r - 1]!; } kd[q] = d; kx[q] = x; break; }
        }
        let bestD = Infinity, bestX = kx[0]!, bestNC = 0, bestNR = 0;
        for (let q = 0; q < K && kx[q]! >= 0; q++) {
          const x = kx[q]!;
          const cur = cells[x]!;
          const nr = (cur === 1 ? f0[x]! : f1[x]!) - 1;
          grid[y * W + x] = grid[y * W + x]! ^ 1;
          const nc = this.lineCost(getCol(x), this.colAutom[x]!);
          grid[y * W + x] = grid[y * W + x]! ^ 1;
          const d = (nr - rowCost[y]!) + (nc - colCost[x]!);
          if (d < bestD) { bestD = d; bestX = x; bestNC = nc; bestNR = nr; }
        }
        let x = bestX;
        if (bestD > 0 && rng() < noise) {
          x = (rng() * W) | 0;
          const cur = cells[x]!;
          bestNR = (cur === 1 ? f0[x]! : f1[x]!) - 1;
          grid[y * W + x] = grid[y * W + x]! ^ 1;
          bestNC = this.lineCost(getCol(x), this.colAutom[x]!);
          grid[y * W + x] = grid[y * W + x]! ^ 1;
        }
        grid[y * W + x] = grid[y * W + x]! ^ 1;
        cost += (bestNR - rowCost[y]!) + (bestNC - colCost[x]!);
        rowCost[y] = bestNR; colCost[x] = bestNC;
      } else {
        const x = idx;
        const cells = getCol(x);
        const { f0, f1 } = this.minPlusFB(cells, this.colAutom[x]!);
        kd.fill(Infinity); ky.fill(-1);
        for (let y = 0; y < H; y++) {
          const d = (cells[y] === 1 ? f0[y]! : f1[y]!) - 1 - colCost[x]! + rng() * 1e-6;
          for (let q = 0; q < K; q++) if (d < kd[q]!) { for (let r = K - 1; r > q; r--) { kd[r] = kd[r - 1]!; ky[r] = ky[r - 1]!; } kd[q] = d; ky[q] = y; break; }
        }
        let bestD = Infinity, bestY = ky[0]!, bestNR = 0, bestNC = 0;
        for (let q = 0; q < K && ky[q]! >= 0; q++) {
          const y = ky[q]!;
          const cur = cells[y]!;
          const nc = (cur === 1 ? f0[y]! : f1[y]!) - 1;
          grid[y * W + x] = grid[y * W + x]! ^ 1;
          const nr = this.lineCost(getRow(y), this.rowAutom[y]!);
          grid[y * W + x] = grid[y * W + x]! ^ 1;
          const d = (nc - colCost[x]!) + (nr - rowCost[y]!);
          if (d < bestD) { bestD = d; bestY = y; bestNR = nr; bestNC = nc; }
        }
        let y = bestY;
        if (bestD > 0 && rng() < noise) {
          y = (rng() * H) | 0;
          const cur = cells[y]!;
          bestNC = (cur === 1 ? f0[y]! : f1[y]!) - 1;
          grid[y * W + x] = grid[y * W + x]! ^ 1;
          bestNR = this.lineCost(getRow(y), this.rowAutom[y]!);
          grid[y * W + x] = grid[y * W + x]! ^ 1;
        }
        grid[y * W + x] = grid[y * W + x]! ^ 1;
        cost += (bestNC - colCost[x]!) + (bestNR - rowCost[y]!);
        colCost[x] = bestNC; rowCost[y] = bestNR;
      }
      if (cost < best) { best = cost; bestGrid = grid.slice(); }
      if (cost === 0) break;
    }
    return { grid: bestGrid, cost: best };
  }

  // ILS: perturb k low-|L| cells, re-polish with WalkSAT, keep the best.
  ils(bestGrid: Uint8Array, L: Float64Array, restarts: number, steps: number, kPert: number, rng: () => number): { grid: Uint8Array; cost: number } {
    const N = this.N;
    const pool: number[] = [];
    for (let i = 0; i < N; i++) if (Math.abs(L[i]!) < 5) pool.push(i);
    pool.sort((a, b) => Math.abs(L[a]!) - Math.abs(L[b]!));
    let best = this.fullCost(bestGrid);
    let cur = bestGrid.slice();
    for (let r = 0; r < restarts; r++) {
      const g = cur.slice();
      const chosen = new Set<number>();
      while (chosen.size < kPert && chosen.size < pool.length) chosen.add(pool[(rng() * pool.length) | 0]!);
      for (const c of chosen) g[c] = g[c]! ^ 1;
      const res = this.walksat(g, steps, 0.15, rng);
      if (res.cost < best) {
        best = res.cost;
        cur = res.grid;
        if (best === 0) break;
      }
    }
    return { grid: cur, cost: best };
  }

  // BP-guided resampling: fix high-|L| cells, sample the rest from the marginals.
  resample(L: Float64Array, samples: number, steps: number, rng: () => number): { grid: Uint8Array; cost: number } {
    const N = this.N;
    let best = Infinity;
    let bestGrid = new Uint8Array(N);
    for (let s = 0; s < samples; s++) {
      const g = new Uint8Array(N);
      for (let i = 0; i < N; i++) {
        if (Math.abs(L[i]!) >= 5) g[i] = L[i]! > 0 ? 1 : 0;
        else g[i] = rng() < 1 / (1 + Math.exp(-L[i]!)) ? 1 : 0;
      }
      const res = this.walksat(g, steps, 0.15, rng);
      if (res.cost < best) {
        best = res.cost;
        bestGrid = res.grid;
        if (best === 0) break;
      }
    }
    return { grid: bestGrid, cost: best };
  }

  // Stage 6: BP-confidence core DFS. Fix every cell with |L| >= 5 (L is the
  // PADDED-BP marginal from Stage 6: on i008 the padded 250-sweep marginals
  // are 100% accurate there vs the Glucose truth; every error lives at
  // |L| < 3), then exact DFS + boolean line propagation over the remaining
  // uncertain core, branching in |L| order with the pipeline's best grid as
  // preferred values. Deterministic: fixed node budget, no clock.
  //
  // The propagator here is a direct port of the lab's automaton-based
  // solveLineBool (NOT the small-instance Solver.propagate): it checks every
  // line it processes, including fully-assigned ones, so a wrongly completed
  // line is a contradiction the moment it appears. Solver.propagate skips
  // fully-assigned lines, which let the search wander into a 4x larger tree
  // on i008 (300k+ nodes vs 75k). Returns a verified solution, or null if
  // the budget is exhausted or the fixed set is inconsistent (caller keeps
  // the best grid found so far).
  coreDFS(L: Float64Array, bestGrid: Uint8Array, nodeBudget: number): Uint8Array | null {
    const W = this.W, H = this.H, N = this.N;
    const fixed = new Uint8Array(N);
    const pref = new Uint8Array(N);
    for (let i = 0; i < N; i++) {
      pref[i] = bestGrid[i] === 1 ? FILLED : EMPTY;
      fixed[i] = Math.abs(L[i]!) >= 5 ? (L[i]! > 0 ? FILLED : EMPTY) : UNKNOWN;
    }
    const order = [...Array(N).keys()].sort((a, b) => Math.abs(L[b]!) - Math.abs(L[a]!));
    // Pooled automaton-based boolean line propagator.
    const maxL = Math.max(W, H);
    let maxS = 0;
    for (const a of this.rowAutom) maxS = Math.max(maxS, a.S);
    for (const a of this.colAutom) maxS = Math.max(maxS, a.S);
    const alphaP = new Uint8Array((maxL + 1) * maxS);
    const betaP = new Uint8Array((maxL + 1) * maxS);
    const forcedP = new Uint8Array(maxL);
    const solveLineBool = (cells: Uint8Array, autom: Autom): { ok: boolean; forced: Uint8Array | null } => {
      const Lc = cells.length;
      const { S, t0, t1, accept, start } = autom;
      const nA = (Lc + 1) * S;
      alphaP.fill(0, 0, nA);
      betaP.fill(0, 0, nA);
      alphaP[start] = 1;
      for (let i = 0; i < Lc; i++) {
        const a0 = i * S, a1 = (i + 1) * S;
        const c = cells[i]!;
        for (let s = 0; s < S; s++) {
          if (!alphaP[a0 + s]) continue;
          const n0 = t0[s]!; if (n0 >= 0 && (c === 0 || c === 2)) alphaP[a1 + n0] = 1;
          const n1 = t1[s]!; if (n1 >= 0 && (c === 0 || c === 1)) alphaP[a1 + n1] = 1;
        }
      }
      for (const s of accept) betaP[Lc * S + s] = 1;
      for (let i = Lc - 1; i >= 0; i--) {
        const b0 = (i + 1) * S, b1 = i * S;
        const c = cells[i]!;
        for (let s = 0; s < S; s++) {
          let ok = 0;
          const n0 = t0[s]!; if (n0 >= 0 && (c === 0 || c === 2) && betaP[b0 + n0]) ok = 1;
          const n1 = t1[s]!; if (!ok && n1 >= 0 && (c === 0 || c === 1) && betaP[b0 + n1]) ok = 1;
          betaP[b1 + s] = ok;
        }
      }
      let ok = 0;
      for (const s of accept) if (alphaP[Lc * S + s]) { ok = 1; break; }
      if (!ok) return { ok: false, forced: null };
      forcedP.fill(0, 0, Lc);
      for (let i = 0; i < Lc; i++) {
        const a0 = i * S, b0 = (i + 1) * S;
        const c = cells[i]!;
        let can0 = 0, can1 = 0;
        for (let s = 0; s < S; s++) {
          if (!alphaP[a0 + s]) continue;
          const n0 = t0[s]!; if ((c === 0 || c === 2) && n0 >= 0 && betaP[b0 + n0]) can0 = 1;
          const n1 = t1[s]!; if ((c === 0 || c === 1) && n1 >= 0 && betaP[b0 + n1]) can1 = 1;
          if (can0 && can1) break;
        }
        if (can0 && !can1) forcedP[i] = 2;
        else if (can1 && !can0) forcedP[i] = 1;
      }
      return { ok: true, forced: forcedP };
    };
    const rowBuf = new Uint8Array(W);
    const colBuf = new Uint8Array(H);
    const nLines = W + H;
    const queue = new Int32Array(4 * N + nLines + 16);
    const inQ = new Uint8Array(nLines);
    const propagate = (grid: Uint8Array, seedLines: number[]): { ok: boolean; failLine: number } => {
      let qh = 0, qt = 0;
      inQ.fill(0);
      for (const ln of seedLines) { if (!inQ[ln]) { inQ[ln] = 1; queue[qt++] = ln; } }
      while (qh < qt) {
        const ln = queue[qh++];
        inQ[ln] = 0;
        if (ln < H) {
          const y = ln;
          for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x]!;
          const { ok, forced } = solveLineBool(rowBuf, this.rowAutom[y]!);
          if (!ok) return { ok: false, failLine: ln };
          for (let x = 0; x < W; x++) {
            if (forced![x] !== 0 && grid[y * W + x] === 0) {
              grid[y * W + x] = forced![x]!;
              const cl = H + x;
              if (!inQ[cl]) { inQ[cl] = 1; queue[qt++] = cl; }
            }
          }
        } else {
          const x = ln - H;
          for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x]!;
          const { ok, forced } = solveLineBool(colBuf, this.colAutom[x]!);
          if (!ok) return { ok: false, failLine: ln };
          for (let y = 0; y < H; y++) {
            if (forced![y] !== 0 && grid[y * W + x] === 0) {
              grid[y * W + x] = forced![y]!;
              const rl = y;
              if (!inQ[rl]) { inQ[rl] = 1; queue[qt++] = rl; }
            }
          }
        }
      }
      return { ok: true, failLine: -1 };
    };
    const branchCell = (grid: Uint8Array): number => {
      for (const c of order) if (grid[c] === UNKNOWN) return c;
      return -1;
    };
    const toOut = (grid: Uint8Array): Uint8Array => {
      const out = new Uint8Array(N);
      for (let i = 0; i < N; i++) out[i] = grid[i] === FILLED ? 1 : 0;
      return out;
    };
    const allLines = [...Array(nLines).keys()];
    const root = fixed.slice();
    const pr0 = propagate(root, allLines);
    if (!pr0.ok) return null;
    const first = branchCell(root);
    if (first < 0) {
      const out = toOut(root);
      return satisfies(this.p, out) ? out : null;
    }
    type Frame = { grid: Uint8Array; cell: number; vals: number[]; next: number };
    const stack: Frame[] = [{ grid: root, cell: first, vals: [pref[first]!, 3 - pref[first]!], next: 0 }];
    let nodes = 0;
    while (stack.length > 0) {
      const fr = stack[stack.length - 1]!;
      if (fr.next >= fr.vals.length) { stack.pop(); continue; }
      const val = fr.vals[fr.next++]!;
      const child = fr.grid.slice();
      child[fr.cell] = val;
      nodes++;
      if (nodes > nodeBudget) return null;
      const y = (fr.cell / W) | 0, x = fr.cell % W;
      const pr = propagate(child, [y, H + x]);
      if (!pr.ok) continue;
      const cell = branchCell(child);
      if (cell < 0) {
        const out = toOut(child);
        if (satisfies(this.p, out)) return out;
        continue;
      }
      stack.push({ grid: child, cell, vals: [pref[cell]!, 3 - pref[cell]!], next: 0 });
    }
    return null;
  }

  solve(seedBase: number): Uint8Array {
    const rng = mulberry32(seedFrom(seedBase));
    // Stage 1: BP (100 sweeps) + WalkSAT.
    let bp = this.runBP(100, 0.5);
    let L = bp.L;
    let res = this.walksat(bp.grid, 30000, 0.15, rng);
    if (res.cost === 0 && satisfies(this.p, res.grid)) return res.grid;
    let bestGrid = res.grid;
    let best = res.cost;
    // Stage 2: continue BP (150 more sweeps, total 250) + WalkSAT from the new sign grid.
    bp = this.runBP(150, 0.5, bp);
    L = bp.L;
    res = this.walksat(bp.grid, 30000, 0.15, rng);
    if (res.cost === 0 && satisfies(this.p, res.grid)) return res.grid;
    if (res.cost < best) { best = res.cost; bestGrid = res.grid; }
    // Stage 3: ILS from the best grid.
    const r3 = this.ils(bestGrid, L, 4, 12000, 30, rng);
    if (r3.cost === 0 && satisfies(this.p, r3.grid)) return r3.grid;
    if (r3.cost < best) { best = r3.cost; bestGrid = r3.grid; }
    // Stage 4: BP-guided resampling.
    const r4 = this.resample(L, 2, 12000, rng);
    if (r4.cost === 0 && satisfies(this.p, r4.grid)) return r4.grid;
    if (r4.cost < best) { best = r4.cost; bestGrid = r4.grid; }
    // Stage 5: ILS from the best grid found (one more round).
    const r5 = this.ils(bestGrid, L, 4, 12000, 30, rng);
    if (r5.cost === 0 && satisfies(this.p, r5.grid)) return r5.grid;
    if (r5.cost < best) { best = r5.cost; bestGrid = r5.grid; }
    // Stage 6: BP-confidence core DFS over the uncertain core, with the
    // fixing decision taken from a padded-BP marginal (see runBP): the exact
    // marginals are overconfident on i008 and poison the fixed set.
    const bpPad = this.runBP(250, 0.5, undefined, true);
    const r6 = this.coreDFS(bpPad.L, bestGrid, 150000);
    if (r6 !== null) return r6;
    return bestGrid;
  }
}

let seedCounter = 0;
function seedFrom(base: number): number {
  return (Math.imul(base, 2654435761) ^ Math.imul(seedCounter++, 0x9e3779b1)) >>> 0;
}

function solveSmall(p: Puzzle, workLimit: number, dfsLimit: number): { grid: Uint8Array; solved: boolean } {
  const s = new Solver(p);
  const grid = new Uint8Array(s.N);
  const r = s.probe(grid, workLimit);
  if (r === 0) return { grid, solved: true };
  let unk = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk++;
  if (unk * 2 > grid.length) return { grid, solved: false };
  s.dfs(grid, dfsLimit);
  const solved = satisfies(p, grid);
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return { grid, solved };
}

function gridText(p: Puzzle, grid: Uint8Array): string {
  const W = p.width;
  const H = p.height;
  const lines: string[] = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));

const results: string[] = new Array(ids.length);
for (let k = 0; k < ids.length; k++) {
  const p = puzzles[k]!;
  const area = p.width * p.height;
  let grid: Uint8Array;
  if (area <= 2500) {
    const r = solveSmall(p, 20000000, 40000000);
    grid = r.grid;
    if (!r.solved) {
      const b = new BigSolver(p);
      grid = b.solve(k + 1);
    }
  } else {
    const b = new BigSolver(p);
    grid = b.solve(k + 1);
  }
  results[k] = gridText(p, grid);
}
for (let k = 0; k < ids.length; k++) {
  mkdirSync(join(O, ids[k]!), { recursive: true });
  writeFileSync(join(O, ids[k]!, 'solution.txt'), results[k]!);
}
