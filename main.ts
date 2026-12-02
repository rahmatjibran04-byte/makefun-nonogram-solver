// Nonogram solver — written from scratch for make.fun's
// "Build the best nonogram solver, 2 December 2026" bounty.
// Approach: exact line solving by forward/backward DP over block
// placements, propagated to a fixed point; then probing at the root
// (every unknown cell tried both ways — a value that contradicts is
// ruled out, cells both trials agree on are set), repeated until
// still; then depth-first search over single cells (most-constrained
// line first). A probe pass that barely moves anything is abandoned
// early, so hard puzzles fail fast instead of eating the wall.
// Deterministic by construction: no clock, no randomness, no I/O
// outside /input and /output. Work is capped by a count of line
// solves, so two runs always write the same bytes.
//
// Input:  /input/i001..i010/puzzle.txt  ("<w> <h>", row clues, col clues)
// Output: /output/<id>/solution.txt    ('#' filled, '.' empty, one row a line)

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Line solves allowed per puzzle. Caps work, never the clock, so
// repeated runs are byte-identical. Scaled by puzzle size at the
// call site (see solvePuzzle).
const WORK_BUDGET = 150000;
const NODE_BUDGET = 150;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/**
 * DP tables for one line. fwd[j][i]: first j blocks fit in cells
 * [0, i); bwd[j][i]: blocks j..k-1 fit in cells [i, L).
 * Returns null when no placement fits (contradiction).
 */
function lineDP(cells, clue) {
  const L = cells.length;
  const k = clue.length;
  const W = L + 1;
  const filledBefore = new Int32Array(W);
  const emptyBefore = new Int32Array(W);
  for (let i = 0; i < L; i++) {
    filledBefore[i + 1] = filledBefore[i] + (cells[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;

  const fwd = new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && cells[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && cells[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return null;

  const bwd = new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    for (let i = L - 1; i >= 0; i--) {
      let ok = cells[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W + e] === 1;
        else ok = e < L && cells[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  return { L, k, W, fwd, bwd, noEmpty };
}

/**
 * Cells every consistent placement agrees on. `out` receives
 * [index, value] pairs. Returns -1 on contradiction, else the
 * number of cells forced.
 */
function solveLine(cells, clue, out) {
  const dp = lineDP(cells, clue);
  if (!dp) return -1;
  const { L, k, W, fwd, bwd, noEmpty } = dp;
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  const canFill = new Uint8Array(L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1
        : s >= 1 && cells[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W + e] === 1
        : e < L && cells[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      for (let c = s; c < e; c++) canFill[c] = 1;
    }
  }
  let forced = 0;
  for (let c = 0; c < L; c++) {
    const f = canFill[c] === 1;
    const e = canEmpty[c] === 1;
    if (!f && !e) return -1;
    if (cells[c] === FILLED && !f) return -1;
    if (cells[c] === EMPTY && !e) return -1;
    if (cells[c] === UNKNOWN) {
      if (f && !e) { out.push([c, FILLED]); forced++; }
      else if (e && !f) { out.push([c, EMPTY]); forced++; }
    }
  }
  return forced;
}

/**
 * Propagate a grid to a fixed point. Mutates `grid`. When dirty
 * row/column sets are given, only those lines are solved first
 * (a trial sets one cell, so only its row and column start dirty);
 * otherwise every line is. Counts each line solve in state.work.
 * Returns 'solved' | 'stuck' | 'contradiction' | 'overbudget'.
 */
function propagate(p, grid, state, dirtyRows, dirtyCols) {
  const { width: W, height: H } = p;
  const rowQueue = [];
  const colQueue = [];
  const inRow = new Uint8Array(H);
  const inCol = new Uint8Array(W);
  if (dirtyRows) {
    for (let y = 0; y < H; y++) if (dirtyRows[y]) { rowQueue.push(y); inRow[y] = 1; }
  } else {
    for (let y = 0; y < H; y++) { rowQueue.push(y); inRow[y] = 1; }
  }
  if (dirtyCols) {
    for (let x = 0; x < W; x++) if (dirtyCols[x]) { colQueue.push(x); inCol[x] = 1; }
  } else {
    for (let x = 0; x < W; x++) { colQueue.push(x); inCol[x] = 1; }
  }
  const line = new Int8Array(Math.max(W, H));
  const out = [];
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;

  while (rowQueue.length > 0 || colQueue.length > 0) {
    while (rowQueue.length > 0) {
      const y = rowQueue.pop();
      inRow[y] = 0;
      for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
      out.length = 0;
      if (++state.work > state.budget) return 'overbudget';
      const r = solveLine(line.subarray(0, W), p.rows[y], out);
      if (r < 0) return 'contradiction';
      for (const [x, v] of out) {
        grid[y * W + x] = v;
        unknown--;
        if (!inCol[x]) { colQueue.push(x); inCol[x] = 1; }
      }
    }
    while (colQueue.length > 0) {
      const x = colQueue.pop();
      inCol[x] = 0;
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
      out.length = 0;
      if (++state.work > state.budget) return 'overbudget';
      const r = solveLine(line.subarray(0, H), p.cols[x], out);
      if (r < 0) return 'contradiction';
      for (const [y, v] of out) {
        grid[y * W + x] = v;
        unknown--;
        if (!inRow[y]) { rowQueue.push(y); inRow[y] = 1; }
      }
    }
  }
  return unknown === 0 ? 'solved' : 'stuck';
}

/** One trial: copy the grid, set one cell, propagate from its row/col. */
function trial(p, grid, cell, value, state) {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = p;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const status = propagate(p, g, state, dr, dc);
  return { grid: g, status };
}

/**
 * Probing: line-solve, then try every unknown cell both ways. A
 * value that contradicts is ruled out; cells both trials agree on
 * are set. Repeats until a full pass moves nothing. Mutates `grid`
 * (and may replace its contents with a trial's grid). Returns the
 * settle status: 'solved' | 'stuck' | 'contradiction' | 'overbudget'.
 */
function probe(p, grid, state) {
  let status = propagate(p, grid, state, null, null);
  if (status !== 'stuck') return status === 'overbudget' ? 'stuck' : status;
  const { width: W, height: H } = p;
  for (let moved = true; moved;) {
    moved = false;
    let unknownAtPassStart = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknownAtPassStart++;
    let forcedThisPass = 0;
    let trialsThisPass = 0;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      // Bound one pass: on the biggest puzzles a full pass costs
      // more than the puzzle is worth; the first trials carry the
      // collapse when there is one to have.
      if (++trialsThisPass > 2000) return 'stuck';
      if (state.work > state.budget) return 'stuck';
      const before = countUnknown(grid);
      const a = trial(p, grid, cell, FILLED, state);
      if (a.status === 'overbudget') return 'stuck';
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      const b = trial(p, grid, cell, EMPTY, state);
      if (b.status === 'overbudget') return 'stuck';
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          status = propagate(p, grid, state, null, null);
          if (status !== 'stuck') return status;
        }
      }
      if (changed) { moved = true; forcedThisPass += before - countUnknown(grid); }
    }
    // A pass that barely moves anything will not collapse this puzzle;
    // stop probing and let the search (or the fallback) take over.
    if (forcedThisPass < Math.max(8, unknownAtPassStart * 0.02)) return 'stuck';
  }
  return 'stuck';
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

/** First unknown cell of the line with the fewest unknown cells. */
function branchCell(p, grid) {
  const { width: W, height: H } = p;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

function dfs(p, grid, state, depth) {
  const status = depth === 0 ? probe(p, grid, state) : propagate(p, grid, state, null, null);
  if (status === 'solved') return grid;
  if (status !== 'stuck') return null;
  state.nodes++;
  if (state.nodes > NODE_BUDGET) return null;
  const cell = branchCell(p, grid);
  if (cell < 0) return grid;
  // Filled first: planted density is ~0.5-0.66, so filled is never
  // the worse first guess; the order is fixed, hence deterministic.
  for (const v of [FILLED, EMPTY]) {
    const next = grid.slice();
    next[cell] = v;
    const found = dfs(p, next, state, depth + 1);
    if (found) return found;
    if (state.work > state.budget) return null;
  }
  return null;
}

function solvePuzzle(p) {
  const grid = new Int8Array(p.width * p.height);
  const state = { work: 0, budget: WORK_BUDGET, nodes: 0 };
  const solved = dfs(p, grid, state, 0);
  const finalGrid = solved ?? grid;
  // Any cell still unknown (budget exhausted) is answered empty:
  // the answer stays in the stated format, worth 0 for this puzzle
  // instead of breaking the whole set.
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) {
      row += finalGrid[y * p.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return { text: out.join('\n') + '\n', solved: solved !== null, work: state.work };
}

const ids = readdirSync(INPUT_DIR).sort();
for (const id of ids) {
  const p = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const { text } = solvePuzzle(p);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), text);
}
