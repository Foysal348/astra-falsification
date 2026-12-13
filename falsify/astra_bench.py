"""ASTRA (arXiv 2609.33993), Table 10: is ASTRA's ADMM really ~2.8x faster than GUTO "when both are run until they reach
the same solution"?

The paper's Table 10 comes from iridium_full_precision_comparison() in the authors' algorithm_evaluation.py: both solvers
run at eps = 2e-14, GUTO = cvxpy + SCS with Anderson acceleration switched off (acceleration_lookback=0), and "same
solution" is checked on the matrices rounded to 4 decimals. This script measures, with the authors' own code at the
pinned commit:

  1. the paper protocol as released (both at eps = 2e-14), 10 runs each;
  2. a tolerance sweep for both released solvers (eps = 1e-4 ... 2e-14): wall time and whether the solution equals a
     high-accuracy reference (same 4-decimal matrix, which is the paper's own check, same discretized topology, and
     objective gap) -> the fastest setting at which each solver reaches the common solution;
  3. GUTO's exact convex problem (built from the authors' P, U, bounds) solved by standard solvers that cvxpy ships:
     SCS with its default acceleration, Clarabel (interior point) and OSQP with polishing.

Every arm is timed end to end like the paper (problem data P and U built inside the timed region, and for cvxpy arms the
problem construction and canonicalization too); cvxpy's own solve_time is recorded as well. BLAS is pinned to 1 thread
as in the authors' evaluation script. Two problem instances: the one Table 10's code builds (generate_constellation(...,
11, 6), H approximation) and the one the paper text describes (6 planes x 11 satellites, H+C approximation).

Usage (sets itself up: clones the authors' repo at the pinned commit and installs the paper's package versions):
  python astra_bench.py --out results
"""
import argparse
import json
import os
import platform
import subprocess
import sys

REPO = "https://github.com/JDNorberto/ASTRA-NeurIPS26.git"
COMMIT = "72f531f16a4e5b605d7bd1ad51528864f7701d28"
PINNED = ["numpy==2.4.3", "cvxpy==1.8.1", "networkx==3.6.1", "scipy==1.17.1"]
EXTRA = ["gurobipy", "pandas", "matplotlib", "clarabel", "osqp", "scs"]  # gurobipy: imported at module top by GUTO's file

p = argparse.ArgumentParser()
p.add_argument("--out", default="results")
p.add_argument("--src", default="ASTRA-NeurIPS26")
p.add_argument("--runs", type=int, default=10)
p.add_argument("--inner", action="store_true", help="internal: run the benchmark (after setup)")
args = p.parse_args()
OUT = os.path.abspath(args.out)
SRC = os.path.abspath(args.src)


def sh(cmd):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def setup():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.isdir(SRC):
        sh(["git", "clone", "-q", REPO, SRC])
    sh(["git", "-C", SRC, "checkout", "-q", COMMIT])
    head = subprocess.run(["git", "-C", SRC, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print("authors' repo at", head, flush=True)
    assert head == COMMIT, head
    if sh([sys.executable, "-m", "pip", "install", "-q", *PINNED, *EXTRA]) != 0:
        print("PINNED INSTALL FAILED; installing unpinned versions (recorded in versions.json)", flush=True)
        sh([sys.executable, "-m", "pip", "install", "-q", "numpy", "cvxpy", "networkx", "scipy", *EXTRA])
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rc = subprocess.run([sys.executable, os.path.abspath(__file__), "--inner", "--out", OUT, "--src", SRC,
                         "--runs", str(args.runs)], env=env).returncode
    sys.exit(rc)


if not args.inner:
    setup()

# ------------------------------------------------------------------------------------------------ benchmark (inner)
import contextlib  # noqa: E402
import io  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from importlib.metadata import version  # noqa: E402

import numpy as np  # noqa: E402
import cvxpy as cp  # noqa: E402

sys.path.insert(0, os.path.join(SRC, "code"))
os.chdir(os.path.join(SRC, "code"))
from satellite_simulation import generate_constellation  # noqa: E402
from algorithms.offline_topology_configuration import laplacian_matrix_with_utilities  # noqa: E402
from algorithms.admm_topology_configuration import admm_offline, _get_admm_matrices  # noqa: E402
from algorithms.tc_utils import create_connectivity_incentive, create_diag_mask  # noqa: E402
from utility_functions import CvxUtility  # noqa: E402
from graph_analysis import create_graph  # noqa: E402

FUNS = ["long_dist", "sat_dist"]
W = [0.6, 0.4]
MAX_ISL, MAX_DIST, LAM = 4, 0.8, 1e-4
SPP = np.repeat(11, 6)
NPL = len(SPP)
EPS = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 2e-14]
R = args.runs

versions = {k: version(k) for k in ["numpy", "cvxpy", "scs", "clarabel", "osqp", "scipy", "networkx"]}
versions.update(python=platform.python_version(), machine=platform.machine(), cpu=platform.processor(),
                nproc=os.cpu_count(), blas_threads=os.environ.get("OPENBLAS_NUM_THREADS"), commit=COMMIT,
                solvers=cp.installed_solvers())
try:
    versions["lscpu_model"] = [l for l in open("/proc/cpuinfo") if l.startswith("model name")][0].split(":")[1].strip()
except Exception:  # noqa: BLE001
    pass
print("VERSIONS", json.dumps(versions), flush=True)
json.dump(versions, open(os.path.join(OUT, "versions.json"), "w"), indent=1)


def problem_data(pos, cone):
    """Exactly the data both solvers build (authors' helpers, num_bs = 0)."""
    n = len(pos)
    P = create_connectivity_incentive(pos, 0, MAX_DIST, cone=cone)
    U = CvxUtility(FUNS, W, n, sats_pos=pos, sats_per_plane=SPP, k=3, num_planes=NPL, num_bs=0)()
    M = create_diag_mask(LAM, 1, 0, n)
    _, Bu, Bl = _get_admm_matrices(n, 0, MAX_ISL, 0)
    return P, U, M, Bu, Bl


def objective(X, P, U, M):
    return float(0.5 * np.sum(((X - P) * U) ** 2) - np.trace(M @ X))


def infeas(X, Bu, Bl):
    return float(max(np.abs(X - X.T).max(), np.abs(X.sum(1)).max(), np.maximum(X - Bu, 0).max(),
                     np.maximum(Bl - X, 0).max()))


def edges(X):
    e, _ = create_graph(X, MAX_ISL, len(X), 0, threshold=-0.5, print_metrics=False)
    return sorted(tuple(sorted((int(a), int(b)))) for a, b in e)


def round4(X):  # the authors' rounding (row-wise round(float(v), 4)), vectorized identically
    return np.array([[round(float(v), 4) for v in row] for row in X])


# --------------------------------------------------------------------------------------------------------- arms
def guto_released(pos, cone, eps):
    mat, _, st = laplacian_matrix_with_utilities(pos, W, FUNS, MAX_ISL, MAX_DIST, SPP, NPL, 0, eps=eps, cone=cone,
                                                 verbose=False)
    return mat, dict(iters=st[0], solver_solve_s=st[1])


def astra_released(pos, cone, eps):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):  # admm_offline prints the stopping iteration
        amat = admm_offline(pos, 0, 1, 1, LAM, MAX_ISL, 0, MAX_DIST, 100_000, FUNS, SPP, NPL, cone=cone, weights=W,
                            projected_its=5, eps=eps)
        amat = round4(amat)  # inside the timed region, as in the authors' Table 10 code
    m = re.search(r"iteration\s+(\d+)", buf.getvalue())
    return amat, dict(iters=int(m.group(1)) + 1 if m else 100_000)


def guto_problem(pos, cone, solver, **opts):
    """GUTO's convex problem, as in laplacian_matrix_with_utilities, solved by another cvxpy solver."""
    n = len(pos)
    P, U, M, Bu, Bl = problem_data(pos, cone)
    X = cp.Variable((n, n))
    obj = cp.Minimize(0.5 * cp.norm(cp.multiply(X - P, U), "fro") ** 2 - cp.trace(cp.multiply(LAM * np.identity(n), X)))
    cons = [X == X.T, X >= Bl, X <= Bu, cp.sum(X, axis=1) == 0]
    prob = cp.Problem(obj, cons)
    prob.solve(solver=solver, **opts)
    st = prob.solver_stats
    return round4(X.value), dict(iters=st.num_iters, solver_solve_s=st.solve_time, status=prob.status)


def timed(fn, *a, **kw):
    fn(*a, **kw)  # warm-up (imports, cvxpy caches); not counted
    ts, out, info = [], None, None
    for _ in range(R):
        t0 = time.perf_counter()
        out, info = fn(*a, **kw)
        ts.append(time.perf_counter() - t0)
    return out, info, ts


# ---------------------------------------------------------------------------------------------------- experiment
INSTANCES = {
    "table10_code_(11,6)_H": (generate_constellation(0.85, 0.75, 11, 6).reshape(-1, 3), False),
    "paper_text_6x11_H+C": (generate_constellation(0.85, 0.75, 6, 11).reshape(-1, 3), True),
}
rows = []
summary = {}
for iname, (pos, cone) in INSTANCES.items():
    print(f"\n################ instance {iname}: n={len(pos)}, cone={cone}", flush=True)
    P, U, M, Bu, Bl = problem_data(pos, cone)
    # high-accuracy reference: interior point at 1e-12, checked against both released solvers at 2e-14 below
    xref_raw = None
    n = len(pos)
    X = cp.Variable((n, n))
    prob = cp.Problem(cp.Minimize(0.5 * cp.norm(cp.multiply(X - P, U), "fro") ** 2
                                  - cp.trace(cp.multiply(LAM * np.identity(n), X))),
                      [X == X.T, X >= Bl, X <= Bu, cp.sum(X, axis=1) == 0])
    prob.solve(solver="CLARABEL", tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12, max_iter=500)
    xref_raw = X.value
    xref = round4(xref_raw)
    f_ref = objective(xref_raw, P, U, M)
    e_ref = edges(xref)
    print(f"reference: Clarabel 1e-12 status={prob.status} obj={f_ref:.12f} infeas={infeas(xref_raw, Bu, Bl):.1e} "
          f"edges={len(e_ref)}", flush=True)

    arms = []
    for eps in EPS:
        arms.append((f"GUTO_released_SCS_noaccel eps={eps:g}", guto_released, (pos, cone, eps), {}))
        arms.append((f"ASTRA_released eps={eps:g}", astra_released, (pos, cone, eps), {}))
        arms.append((f"GUTO_problem_SCS_accel eps={eps:g}", guto_problem, (pos, cone, "SCS"),
                     dict(eps=eps, eps_infeas=eps)))
    arms.append(("GUTO_problem_CLARABEL default", guto_problem, (pos, cone, "CLARABEL"), {}))
    arms.append(("GUTO_problem_CLARABEL tol=1e-10", guto_problem, (pos, cone, "CLARABEL"),
                 dict(tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)))
    arms.append(("GUTO_problem_OSQP polish eps=1e-6", guto_problem, (pos, cone, "OSQP"),
                 dict(eps_abs=1e-6, eps_rel=1e-6, polish=True, max_iter=200000)))
    arms.append(("GUTO_problem_OSQP polish eps=1e-9", guto_problem, (pos, cone, "OSQP"),
                 dict(eps_abs=1e-9, eps_rel=1e-9, polish=True, max_iter=200000)))

    for name, fn, a, kw in arms:
        try:
            Xo, info, ts = timed(fn, *a, **kw)
            r = dict(instance=iname, arm=name, mean_s=statistics.mean(ts), std_s=statistics.pstdev(ts),
                     median_s=statistics.median(ts), all_s=ts,
                     frob_round4_vs_ref=float(np.linalg.norm(Xo - xref, "fro")),
                     maxabs_vs_ref=float(np.abs(Xo - xref).max()),
                     same_round4=bool(np.array_equal(Xo, xref)), same_topology=edges(Xo) == e_ref,
                     within_1e4=bool(np.abs(Xo - xref).max() <= 1.0001e-4),
                     obj=objective(Xo, P, U, M), obj_ref_round4=objective(xref, P, U, M),
                     infeas=infeas(Xo, Bu, Bl), **{k: v for k, v in info.items()})
            r["obj_relgap"] = abs(r["obj"] - r["obj_ref_round4"]) / abs(r["obj_ref_round4"])
        except Exception as ex:  # noqa: BLE001
            r = dict(instance=iname, arm=name, error=repr(ex))
        rows.append(r)
        if "error" in r:
            print(f"  {name:42s} FAILED {r['error']}", flush=True)
        else:
            print(f"  {name:42s} {r['mean_s']:8.4f} ± {r['std_s']:.4f} s  same_round4={r['same_round4']!s:5}"
                  f" same_topo={r['same_topology']!s:5} frob={r['frob_round4_vs_ref']:.1e} objgap={r['obj_relgap']:.1e}"
                  f" iters={r.get('iters')}", flush=True)
        json.dump(rows, open(os.path.join(OUT, "rows.json"), "w"), indent=1)

    ok = [r for r in rows if r["instance"] == iname and "error" not in r and r["within_1e4"] and r["same_topology"]]
    # "same solution" = every entry within one 4th-decimal rounding unit of the reference and identical discretized
    # topology (strict 4-decimal equality is reported per row too; a value near a rounding boundary can flip it)

    def best(prefix):
        c = [r for r in ok if r["arm"].startswith(prefix)]
        return min(c, key=lambda r: r["mean_s"]) if c else None

    paper = {k: next((r for r in rows if r["instance"] == iname and r["arm"] == k), None)
             for k in ["GUTO_released_SCS_noaccel eps=2e-14", "ASTRA_released eps=2e-14"]}
    s = dict(reference=dict(obj=f_ref, edges=len(e_ref), status=prob.status))
    if all(v and "error" not in v for v in paper.values()):
        g, a_ = paper["GUTO_released_SCS_noaccel eps=2e-14"], paper["ASTRA_released eps=2e-14"]
        s["paper_protocol_eps2e-14"] = dict(GUTO_s=g["mean_s"], ASTRA_s=a_["mean_s"],
                                            ASTRA_speedup=g["mean_s"] / a_["mean_s"],
                                            both_equal_reference=g["same_round4"] and a_["same_round4"])
    for lab, pre in [("GUTO_released", "GUTO_released"), ("ASTRA_released", "ASTRA_released"),
                     ("GUTO_problem_SCS_accel", "GUTO_problem_SCS_accel"),
                     ("GUTO_problem_CLARABEL", "GUTO_problem_CLARABEL"), ("GUTO_problem_OSQP", "GUTO_problem_OSQP")]:
        b = best(pre)
        s[f"fastest_matching_{lab}"] = dict(arm=b["arm"], mean_s=b["mean_s"], std_s=b["std_s"]) if b else None
    a_best = s["fastest_matching_ASTRA_released"]
    for lab in ["GUTO_released", "GUTO_problem_SCS_accel", "GUTO_problem_CLARABEL", "GUTO_problem_OSQP"]:
        g = s[f"fastest_matching_{lab}"]
        if a_best and g:
            s[f"ASTRA_speedup_vs_{lab}_both_at_fastest_matching"] = g["mean_s"] / a_best["mean_s"]
    summary[iname] = s
    print(f"\nSUMMARY {iname}:\n" + json.dumps(s, indent=1), flush=True)

json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print("\nDONE", flush=True)
