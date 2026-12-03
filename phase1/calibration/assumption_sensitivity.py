"""Re-evaluate the trained controllers with each assumed model constant changed.

The CPU axis of the service model is fitted to measurements; the constants below
are modeling choices (Table 3, "Chosen"). Nothing is retrained: every controller
is evaluated with the standard 20-episode protocol, seeds 0-6, with one constant
halved or doubled (or moved to the bound named below), and compared with the
nominal plant in knee_sensitivity/<family>_nominal.csv.

  beta   BETA_MEM       latency factor of memory pressure          x0.5, x2
  zeta   OOM_DROP       success loss slope of memory pressure      x0.5, x2
  eta    OVERLOAD_DROP  success slope above the measured range     x0.5, x2
  wmax   MEM_NEED_MI    per-pod working set at the trace peak      x0.75, 512 MiB (the cap)
  kcpu   INTENSITY cpu  CPU intensity of every class               x0.75, x1.25
  oom    HARD_OOM       a memory shortfall kills the pod: the interval fails
                        completely (oom_kill), or it and the next one (oom_kill_restart)
  slo    RHO_KNEE       tail SLO: the knee moved so that mean latency crosses 20 ms where
                        the measured p95 (slo_p95, rho 0.78) or p99 (slo_p99, rho 0.70)
                        of the dense sweep does, instead of the mean (rho 0.83)

The memory intensity is covered by wmax: both scale the working set. MPC imports
the constants by name, so it keeps planning on the nominal model while the plant
changes, as a deployed model-based controller would.

  python3 calibration/assumption_sensitivity.py --family azure --condition zeta_x2
  python3 calibration/assumption_sensitivity.py --summarize
"""
import argparse
import csv
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE1 = os.path.dirname(HERE)
sys.path.insert(0, PHASE1)
sys.path.insert(0, HERE)

import envs.joint_hv_env as hv  # noqa: E402
import knee_sensitivity as ks  # noqa: E402

NOMINAL = dict(BETA_MEM=hv.BETA_MEM, OOM_DROP=hv.OOM_DROP, OVERLOAD_DROP=hv.OVERLOAD_DROP,
               MEM_NEED_MI=hv.MEM_NEED_MI)
CONDITIONS = {
    "beta_x0.5": dict(BETA_MEM=NOMINAL["BETA_MEM"] * 0.5),
    "beta_x2": dict(BETA_MEM=NOMINAL["BETA_MEM"] * 2),
    "zeta_x0.5": dict(OOM_DROP=NOMINAL["OOM_DROP"] * 0.5),
    "zeta_x2": dict(OOM_DROP=NOMINAL["OOM_DROP"] * 2),
    "eta_x0.5": dict(OVERLOAD_DROP=NOMINAL["OVERLOAD_DROP"] * 0.5),
    "eta_x2": dict(OVERLOAD_DROP=NOMINAL["OVERLOAD_DROP"] * 2),
    "wmax_x0.75": dict(MEM_NEED_MI=NOMINAL["MEM_NEED_MI"] * 0.75),
    "wmax_512": dict(MEM_NEED_MI=512.0),
    "kcpu_x0.75": dict(KCPU=0.75),
    "kcpu_x1.25": dict(KCPU=1.25),
    "oom_kill": dict(HARD_OOM=1),
    "oom_kill_restart": dict(HARD_OOM=2),
    "slo_p95": dict(RHO_KNEE=0.829),
    "slo_p99": dict(RHO_KNEE=0.752),
}
OUT_DIR = os.path.join(HERE, "assumption_sensitivity")
FIELDS = ["family", "condition", "algo", "seed", "workload", "sla_pct", "mean_lat_ms",
          "mean_cost_vcpu", "churn", "replica_reversals", "cpu_reversals", "mem_reversals"]


def apply(condition: str) -> None:
    for k, v in CONDITIONS[condition].items():
        if k == "KCPU":
            for wl in hv.INTENSITY:
                hv.INTENSITY[wl]["cpu"] *= v
        else:
            setattr(hv, k, v)


def run(family: str, condition: str, only: list | None = None, seeds: list | None = None,
        part: str = "") -> None:
    """only/seeds restrict the run to these baselines and evaluation seeds and skip the
    learned controllers; part writes to <family>_<condition>.<part>.csv, so several
    processes can share one condition (summarize() drops duplicate rows)."""
    apply(condition)
    hv.set_trace_family(family, "bb" if family == "bitbrains" else "azure")
    import train
    import eval_baselines as eb

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"{family}_{condition}{('.' + part) if part else ''}.csv")
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {(r["algo"], int(r["seed"])) for r in csv.DictReader(f)}
    new = not os.path.exists(out)
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        w.writeheader()

    def emit(algo, seed, rows):
        for r in rows:
            w.writerow(dict(family=family, condition=condition, algo=algo, seed=seed, **r))
        f.flush()
        print(f"[{family}/{condition}] {algo} seed{seed}: "
              + "  ".join(f"{r['workload']} {r['sla_pct']}" for r in rows), flush=True)

    for algo, seed, tag in ([] if only else ks.rl_jobs(family)):
        if (algo, seed) in done:
            continue
        name = f"{algo}_all{('_' + tag) if tag else ''}"
        mode = "continuous" if algo.startswith("pandey") else "discrete"
        env = train.make_env("all", seed, action_mode=mode)
        model = train.load_model(algo, os.path.join(PHASE1, "models", name), env, seed=seed)
        emit(algo, seed, train.evaluate(model, seed, action_mode=mode))

    tu = eb.HPA_TARGET_UTIL
    ctrl = {
        "hpa-only": lambda: eb.ClassicalController(vpa=False, target_util=tu),
        "hpa-vpa": lambda: eb.ClassicalController(vpa=True, target_util=tu),
        "slo-cost-aware": lambda: eb.SloCostAwareController(vpa=False),
        "slo-cost-aware-vpa": lambda: eb.SloCostAwareController(vpa=True),
        "predictive": lambda: eb.PredictiveController(vpa=False, target_util=tu),
        "predictive-vpa": lambda: eb.PredictiveController(vpa=True, target_util=tu),
        "mpc": lambda: eb.MPCController(),
        "coscal": eb._make_coscal,
    }
    for name in (only or ks.BASELINES):
        for seed in (seeds if seeds is not None else ks.SEEDS7):
            if (name, seed) in done:
                continue
            c = ctrl[name]()
            if c is None:
                break
            emit(name, seed, eb.evaluate_policy(c, seed))
    f.close()


def summarize() -> None:
    """Per family, condition, controller and class: mean compliance over seeds and the
    change against the nominal plant."""
    import numpy as np
    nominal = {}
    for fam in ("azure", "bitbrains"):
        with open(os.path.join(HERE, "knee_sensitivity", f"{fam}_nominal.csv")) as f:
            for r in csv.DictReader(f):
                nominal.setdefault((fam, r["algo"], r["workload"]), []).append(float(r["sla_pct"]))
    rows = []
    for p in sorted(glob.glob(os.path.join(OUT_DIR, "*_*.csv"))):
        if not p.endswith("summary.csv"):
            with open(p) as f:
                rows += list(csv.DictReader(f))
    groups, seen = {}, set()
    for r in rows:
        key = (r["family"], r["condition"], r["algo"], r["seed"], r["workload"])
        if key in seen:
            continue
        seen.add(key)
        groups.setdefault((r["family"], r["condition"], r["algo"], r["workload"]), []).append(float(r["sla_pct"]))
    out = []
    for (fam, cond, algo, wl), v in sorted(groups.items()):
        nom = nominal.get((fam, algo, wl))
        out.append(dict(family=fam, condition=cond, algo=algo, workload=wl, seeds=len(v),
                        sla_pct=round(float(np.mean(v)), 2),
                        sla_pct_nominal=round(float(np.mean(nom)), 2) if nom else "",
                        d_sla=round(float(np.mean(v) - np.mean(nom)), 2) if nom else ""))
    path = os.path.join(OUT_DIR, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["azure", "bitbrains"])
    ap.add_argument("--condition", choices=list(CONDITIONS))
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--only", nargs="+", choices=list(ks.BASELINES))
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--part", default="")
    a = ap.parse_args()
    if a.summarize:
        summarize()
    else:
        run(a.family, a.condition, a.only, a.seeds, a.part)
