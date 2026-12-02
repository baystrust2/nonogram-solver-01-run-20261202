// Nonogram solver: exact line solving by dynamic programming, propagation to a
// fixed point, probing on the tightest line, and depth-first backtracking search.
// Deterministic by construction: work is budgeted by counted line solves, never
// by the wall clock, and every choice (branch cell, trial order) is a fixed
// function of the puzzle. No clock reads, no randomness, no environment input
// beyond the input/output directories.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Hard work budgets, counted in line solves (one line solved exactly). They
// bound the run by puzzle size, so a harder final set cannot time out: a
// puzzle that exhausts its budget is answered with its best partial grid
// (unknown cells empty, still in the required format) instead of searching on.
// Small and medium puzzles (side <= 50) get a generous budget: full probing
// collapses them. Big loose puzzles (side > 50) get a small budget and fail
// fast — cell trials cannot move them, so searching on only burns the wall.
const LINE_SOLVES_SMALL = 150000;
const LINE_SOLVES_BIG = 20000;
const PROBE_ROUNDS = 12;
const SEARCH_NODES_SMALL = 4000;
const SEARCH_NODES_BIG = 200;
const BIG_SIDE = 50;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

/** Parse puzzle.txt: "<width> <height>", then one clue line per row, then per column. */
function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): Clue => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/** Scratch buffers for one exact line solve, sized to the longest line. */
class LineWork {
  fwd: Uint8Array;
  bwd: Uint8Array;
  line: Int8Array;
  out: Int8Array;
  canEmpty: Uint8Array;
  mark: Int32Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;

  constructor(maxLen: number, maxBlocks: number) {
    this.fwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 2));
    this.line = new Int8Array(maxLen);
    this.out = new Int8Array(maxLen);
    this.canEmpty = new Uint8Array(maxLen);
    this.mark = new Int32Array(maxLen + 1);
    this.emptyBefore = new Int32Array(maxLen + 1);
    this.filledBefore = new Int32Array(maxLen + 1);
  }
}

/**
 * Solve one line exactly: every placement of the blocks consistent with the
 * known cells is weighed; a cell every placement agrees on is forced. Writes
 * the forced line into `out` (UNKNOWN where placements disagree) and returns
 * false when no placement fits (a contradiction).
 *
 * fwd[j][i]: the first j blocks fit inside cells [0, i).
 * bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
 */
function solveLine(line: Int8Array, clue: Clue, out: Int8Array, w: LineWork): boolean {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const { fwd, bwd, canEmpty, mark, emptyBefore, filledBefore } = w;
  // The DP tables are reused across calls, and the backward table has cells
  // (the past-the-end column of every row but the last) no call writes: they
  // must read as 0, so clear both tables up front.
  fwd.fill(0);
  bwd.fill(0);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;

  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  canEmpty.fill(0);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  mark.fill(0);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    const prev = j * W1;
    const next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      mark[s]++;
      mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

type Status = 'solved' | 'stuck' | 'contradiction';

interface Solver {
  puzzle: Puzzle;
  work: LineWork;
  /** Line solves spent so far on this puzzle. */
  spent: number;
  /** Line solves allowed for this puzzle. */
  budget: number;
  /** DFS nodes allowed for this puzzle. */
  nodeCap: number;
  rowBuf: Int8Array;
  colBuf: Int8Array;
  rowOut: Int8Array;
  colOut: Int8Array;
}

function makeSolver(puzzle: Puzzle): Solver {
  const maxLen = Math.max(puzzle.width, puzzle.height);
  let maxBlocks = 0;
  for (const c of [...puzzle.rows, ...puzzle.cols]) maxBlocks = Math.max(maxBlocks, c.length);
  const big = maxLen > BIG_SIDE;
  return {
    puzzle,
    work: new LineWork(maxLen, maxBlocks),
    spent: 0,
    budget: big ? LINE_SOLVES_BIG : LINE_SOLVES_SMALL,
    nodeCap: big ? SEARCH_NODES_BIG : SEARCH_NODES_SMALL,
    rowBuf: new Int8Array(puzzle.width),
    colBuf: new Int8Array(puzzle.height),
    rowOut: new Int8Array(puzzle.width),
    colOut: new Int8Array(puzzle.height),
  };
}

function gridHasUnknown(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return true;
  return false;
}

function lineClueOf(cells: ArrayLike<number>): Clue {
  const out: Clue = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  const same = (a: Clue, b: Clue): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.height; y++) {
    if (!same(lineClueOf(grid.subarray(y * p.width, (y + 1) * p.width)), p.rows[y]!)) return false;
  }
  for (let x = 0; x < p.width; x++) {
    const col = new Int8Array(p.height);
    for (let y = 0; y < p.height; y++) col[y] = grid[y * p.width + x]!;
    if (!same(lineClueOf(col), p.cols[x]!)) return false;
  }
  return true;
}

/**
 * Propagate exact line solving to a fixed point. Only lines flagged dirty are
 * (re)solved; a line that gains a cell flags the crossing lines dirty. Stops
 * at the work budget with 'stuck' (never mid-line, so the grid stays valid).
 */
function propagate(
  s: Solver,
  grid: Int8Array,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
): Status {
  const { width: W, height: H, rows, cols } = s.puzzle;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        s.rowBuf[x] = grid[y * W + x]!;
        if (s.rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++s.spent > s.budget) return 'stuck';
      if (!solveLine(s.rowBuf, rows[y]!, s.rowOut, s.work)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (s.rowOut[x] !== s.rowBuf[x]) {
          grid[y * W + x] = s.rowOut[x]!;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        s.colBuf[y] = grid[y * W + x]!;
        if (s.colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++s.spent > s.budget) return 'stuck';
      if (!solveLine(s.colBuf, cols[x]!, s.colOut, s.work)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (s.colOut[y] !== s.colBuf[y]) {
          grid[y * W + x] = s.colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  if (!gridHasUnknown(grid)) return verifyGrid(s.puzzle, grid) ? 'solved' : 'contradiction';
  return 'stuck';
}

function allDirty(p: Puzzle): [Uint8Array, Uint8Array] {
  return [new Uint8Array(p.height).fill(1), new Uint8Array(p.width).fill(1)];
}

/** The row or column with the fewest unknown cells (> 0): {isRow, index, cells}. */
function tightestLine(s: Solver, grid: Int8Array): { isRow: boolean; index: number; cells: number[] } {
  const { width: W, height: H } = s.puzzle;
  let best: { isRow: boolean; index: number; cells: number[] } | null = null;
  for (let y = 0; y < H; y++) {
    const cells: number[] = [];
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) cells.push(y * W + x);
    if (cells.length > 0 && (best === null || cells.length < best.cells.length)) {
      best = { isRow: true, index: y, cells };
    }
  }
  for (let x = 0; x < W; x++) {
    const cells: number[] = [];
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) cells.push(y * W + x);
    if (cells.length > 0 && (best === null || cells.length < best.cells.length)) {
      best = { isRow: false, index: x, cells };
    }
  }
  return best!;
}

/** One trial: copy the grid, set one cell, propagate from that cell's lines. */
function trial(s: Solver, grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = s.puzzle;
  const [rd, cd] = allDirty(s.puzzle);
  rd.fill(0);
  cd.fill(0);
  rd[(cell / W) | 0] = 1;
  cd[cell % W] = 1;
  void H;
  const status = propagate(s, g, rd, cd);
  return { grid: g, status };
}

/**
 * Probing on a stuck grid: try every unknown cell both ways. A value that
 * contradicts is ruled out; cells both trials agree on are set. Repeats
 * until a full pass moves nothing. Full probing (every cell, not just one
 * line) is what collapses medium puzzles: a single cell's trial can cascade
 * through the whole grid. Cells are tried in tightest-line order (the cell's
 * row or column with the fewest unknowns first), so the most informative
 * trials run first and a work budget cut mid-pass still spent itself well.
 * Returns the settled status.
 */
function probe(s: Solver, grid: Int8Array): Status {
  const { width: W, height: H } = s.puzzle;
  for (let round = 0; round < PROBE_ROUNDS; round++) {
    const [rd, cd] = allDirty(s.puzzle);
    const st = propagate(s, grid, rd, cd);
    if (st !== 'stuck') return st;
    // Order the unknown cells by the tightness of their row/column.
    const rowUnknown = new Int32Array(H);
    const colUnknown = new Int32Array(W);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) {
        rowUnknown[y]++;
        colUnknown[x]++;
      }
    const cells: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
    cells.sort((a, b) => {
      const ta = Math.min(rowUnknown[(a / W) | 0]!, colUnknown[a % W]!);
      const tb = Math.min(rowUnknown[(b / W) | 0]!, colUnknown[b % W]!);
      return ta - tb;
    });
    let moved = false;
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      if (s.spent > s.budget) return 'stuck';
      const a = trial(s, grid, cell, FILLED);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(s, grid, cell, EMPTY);
      if (b.status === 'solved') {
        grid.set(b.grid);
        return 'solved';
      }
      if (s.spent > s.budget) return 'stuck';
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
        continue;
      }
      if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
        continue;
      }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i]!;
          changed = true;
        }
      }
      if (changed) {
        moved = true;
        const [rd2, cd2] = allDirty(s.puzzle);
        const st2 = propagate(s, grid, rd2, cd2);
        if (st2 !== 'stuck') return st2;
      }
    }
    if (!moved) return 'stuck';
  }
  return 'stuck';
}

/**
 * Depth-first search: propagate, then probe, then branch on the first unknown
 * cell of the tightest line (filled first, then empty). Bounded by counted
 * nodes, never by time.
 */
function search(s: Solver, grid: Int8Array, nodes: { n: number }): boolean {
  if (nodes.n++ > s.nodeCap || s.spent > s.budget) return false;
  const st = probe(s, grid);
  if (st === 'solved') return true;
  if (st === 'contradiction') return false;
  if (s.spent > s.budget) return false;
  const line = tightestLine(s, grid);
  const cell = line.cells[0]!;
  for (const value of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = value;
    if (search(s, g, nodes)) {
      grid.set(g);
      return true;
    }
    if (nodes.n > s.nodeCap || s.spent > s.budget) return false;
  }
  return false;
}

/** Solve one puzzle; always returns a grid (partial grids become empty cells). */
function solvePuzzle(puzzle: Puzzle): Int8Array {
  const s = makeSolver(puzzle);
  const grid = new Int8Array(puzzle.width * puzzle.height);
  search(s, grid, { n: 0 });
  return grid;
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
