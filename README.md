# Falsification: ASTRA vs GUTO solve time (arXiv 2609.33993, Table 10)

**Verdict: FALSIFIED** under my decision rule (below, committed before the run). Evidence strength: **strong** for the primary (Table 10 code) instance, where ASTRA is *slower* than the released GUTO once each solver is stopped at the loosest tolerance that reaches the same solution (0.54x); **moderate** for the instance in the paper's text (1.05x, below the 1.5x bar but a real, small difference).

Why the paper's speed-up appears: the released GUTO (SCS without acceleration) hits a cliff at extreme tolerances. On the primary instance it reaches the exact reference solution at eps = 1e-6 in 0.22 s and still takes 0.46 s at 1e-11, but 5.8 s at 1e-12 and 75 s at 1e-13 and 2e-14. The released Table 10 code runs both solvers at eps = 2e-14, exactly on that cliff, which gives a 91x (primary) / 151x (paper-text instance) "speed-up". Neither number, nor the card's 2.8x (0.356 s vs 0.991 s), survives stopping both solvers when they first reach the same solution.

## Results (Kaggle CPU, 4 vCPU Intel Xeon @ 2.20GHz, 1 BLAS thread; `kaggle_runs/run2/`)

Mean ± std over 10 end-to-end runs (problem data and cvxpy construction inside the timed region). "Same" = every entry of the 4-decimal matrix within 1e-4 of the reference and identical discretized topology; "exact" = the 4-decimal matrix equals the reference's.

| instance | released GUTO, fastest eps reaching "same" | released ASTRA, fastest eps reaching "same" | **ASTRA speed-up** | stricter "exact": GUTO / ASTRA (speed-up) | paper protocol, both eps = 2e-14 |
|---|---|---|---|---|---|
| Table 10 code: (11, 6), H | 0.198 ± 0.006 s (1e-5) | 0.366 ± 0.015 s (1e-7) | **0.54x** | 0.216 s (1e-6) / 0.493 s (1e-9) (0.44x) | GUTO 74.95 s, ASTRA 0.82 s (91.5x), both exact |
| paper text: 6 × 11, H+C | 0.245 ± 0.003 s (1e-5) | 0.233 ± 0.003 s (1e-7) | **1.05x** | 0.305 s (1e-7) / 0.316 s (1e-9) (0.97x) | GUTO 74.69 s, ASTRA 0.50 s (150.8x), both exact |

- ASTRA at the paper's own setting (eps = 2e-14) reaches the exact reference solution on both instances, so the "different solution" branch is not triggered. The verdict rests on the speed branch: 0.54x and 1.05x are both below 1.5x.
- The same convex problem solved by other standard solvers through cvxpy, end to end: SCS with acceleration 0.218 s (primary) / 0.279 s; Clarabel at default settings 0.318 s / 0.290 s (exact on the paper-text instance, "same" on the primary). Both are faster than ASTRA at matching accuracy on the primary instance.
- OSQP does not apply: cvxpy reports the problem cannot be reduced to a QP (it has cone constraints), so those two rows are empty.
- Reference: Clarabel at 1e-12 returns status `optimal_inaccurate` (infeasibility 6e-12 / 5e-10). Every released solver run at tight tolerance (both GUTO and ASTRA from 1e-9 down to 2e-14) produces exactly the same 4-decimal matrix, so the reference is not in doubt at the precision the paper checks.
- Full per-eps table (every arm, both instances): `kaggle_runs/run2/rows.json` and `kernel_log.txt`; summary: `summary.json`; versions (numpy 2.4.3, cvxpy 1.8.1, SCS 3.3.1, Clarabel 0.11.1, authors' commit 72f531f): `versions.json`.

## Caveats
- One CPU type (Kaggle, 4 vCPU, 1 BLAS thread). Absolute times differ from the paper's hardware; the comparison is between solvers on the same machine. The paper's own absolute numbers (0.356 s / 0.991 s) are not reproduced by the released code at 2e-14 either (0.82 s / 75 s here).
- The eps grid is 1e-4, 1e-5, …, 1e-13, 2e-14 (one point per decade). A finer grid could move each solver's "fastest matching" time by up to one step; on the primary instance ASTRA's next looser point (1e-6) does not reach "same", and GUTO at 1e-6 (0.216 s, exact) is still faster than any matching ASTRA run.
- I tested the H approximation for the Table 10 code instance (what the released code runs) and H+C for the paper-text instance, as pre-registered.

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
kaggle_runs/run2/        run output: rows.json (every arm), summary.json, versions.json, kernel_log.txt
```

## Agent trace

Raw Claude Code session (personal data removed): [Foysal348/neurips26-falsification-trace](https://huggingface.co/datasets/Foysal348/neurips26-falsification-trace). The GPU/CPU runs were executed on Lor Compute VMs from the prompts in `docs/` (Lor's outputs are in this repository).
