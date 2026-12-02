# Nonogram solver

Original solver for make.fun "Build the best nonogram solver, 2 December 2026".
Two phases, both exact and deterministic (no clock, no randomness).
Node 22: `node main.ts`.

**Phase 1** — line solving by forward/backward DP, propagate to a fixed
point, probing at the root, then depth-first search over single cells
(most-constrained line first). Solves the small and medium puzzles.
Big puzzles (60–70 a side) get a small Phase 1 budget and fail fast,
because probing is proven useless there.

**Phase 2** — marginal-guided depth-first search, run only on puzzles
Phase 1 cannot solve. At each node, every line's min-flips marginals are
computed (cheapest cost of satisfying the line with a cell filled vs
empty, by forward/backward DP into preallocated scratch buffers); the
search branches on the unknown cell with the strongest row+column
marginal preference and tries the preferred value first. Only ever
replaces Phase 1's answer when it finds a grid satisfying every clue.

Practice set (kit checker): 6/10 solved — i001–i006 (600.000/1.000.000),
3× the house baseline (200.000). The four 60–70 puzzles (i007–i010)
are not solved on the practice set; Phase 2 does solve hard 30×30
random planted puzzles where plain DFS burns millions of line solves
without finding one, so it is kept as an opportunistic phase for the
scored set.
