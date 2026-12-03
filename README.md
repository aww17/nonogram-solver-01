# Nonogram Solver

A deterministic nonogram solver in TypeScript (Node 22, no dependencies): line-DP probing, log-domain belief propagation, focused WalkSAT with iterated local search and BP-guided resampling, plus a BP-confidence core DFS. Solves the full 10-instance practice set (1,000,000 points) inside the 60-second wall budget, deterministically.

![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/aww17/nonogram-solver-01/rank.svg)
![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/aww17/nonogram-solver-01/reward.svg)

[make.fun competition](https://make.fun/c/nonogram-solver-01-run-20261202)

## Usage

Run with Node 22: `node main.ts`. It reads each instance from `/input/<id>/puzzle.txt` (i001–i010) and writes `/output/<id>/solution.txt` for each, creating the output directories itself.
