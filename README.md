# Falsification: ASTRA vs GUTO solve time (arXiv 2609.33993, Table 10)

Work in progress. The results will be added when the run finishes.

**Claim (card).** "On the 66-satellite Iridium-like constellation, when both are run until they reach the same solution,
ASTRA's ADMM solver takes 0.356 ± 0.051 s versus 0.991 ± 0.008 s for the GUTO baseline, about 2.8x faster."

**Criterion (card).** "With both solvers run to the same solution (equal objective and equal discretized topology) on the
Iridium-like constellation, ASTRA is not faster than GUTO by a margin larger than the run-to-run std, e.g. a speedup
below ~1.5x, or ASTRA reaches a different topology or objective value."

**What the released code does** (commit 72f531f). Table 10 comes from `iridium_full_precision_comparison()`:
- Both solvers run at eps = 2e-14.
- GUTO is cvxpy + SCS with Anderson acceleration switched off (`acceleration_lookback=0`).
- "Same solution" is checked on the matrices rounded to 4 decimals.

## Decision rule (written and committed before I saw any result)

- **Reference.** GUTO's convex problem solved by Clarabel (interior point) to 1e-12.
- **Same solution.** A run reaches the same solution when two conditions hold:
  - every entry of its 4-decimal matrix is within one rounding unit (1e-4) of the reference;
  - its discretized topology (the authors' `create_graph`, threshold −0.5, max 4 ISLs) is identical to the reference's.
- **Instance.** The primary instance is the one the Table 10 code builds: `generate_constellation(0.85, 0.75, 11, 6)` with the H approximation. The instance described in the paper's text (6 × 11, H+C) is reported as well.
- **Timing.**
  - I take the mean over 10 runs, end to end like the paper: problem data and cvxpy construction are inside the timed region.
  - For each released solver (authors' code, only eps varied over 1e-4…2e-14), its time is that of the fastest eps setting that reaches the same solution.
- **FALSIFIED** if either of these holds:
  - ASTRA's speed-up over released GUTO, under the timing rule above, is below 1.5x, or the gap between them is within their combined run-to-run std;
  - ASTRA at the paper's own setting (eps = 2e-14) does not reach the same solution.
- **Supporting evidence, not part of the rule:**
  - the paper protocol as released (both at 2e-14);
  - GUTO's identical problem solved with SCS with acceleration, Clarabel and OSQP.

## Layout

```
falsify/astra_bench.py   my benchmark (clones the authors' repo at the pinned commit; calls their code unchanged)
kaggle/                  the Kaggle kernel used to run it (CPU)
```
