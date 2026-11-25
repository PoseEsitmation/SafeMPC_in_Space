#!/usr/bin/env python
"""Compare trained CBF checkpoints against each other and the analytic barrier.

    python scripts/eval_bert_cbf.py runs/bert_cbf/*

Every barrier -- learned or analytic -- is scored on ONE test: the best-case
one-step condition from make_descent_fn,

    max_u [ h(f(x,u)) - (1 - gamma*dt) h(x) ] >= 0 ,

with f the env's own RK4 step.  An earlier version of this script scored the
analytic barrier on its own continuous-time condition instead (c0 + sum|b| >= 0
from make_space_cbf_components) and the learned ones on the above.  That is not
a comparison: b is proportional to |h_dot| there, so on states drifting
tangentially to the cone the control term vanishes and the test degenerates
into a claim about drift alone -- it reported ~49% on near-boundary states for
a certificate that is exact for this KOZ by construction.  The continuous-time
number is still printed, as "analytic H (cont)", but as a diagnostic of that
degeneracy, not as a row to rank.

Because a learned barrier can satisfy a descent condition by going flat, the
table also carries std(h) over all states and |h| on the near-boundary band.
A barrier with a high descent score and a collapsing |h| near its own zero set
has learned to say nothing, safely.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hypercrl.control.bert_cbf import (
    BertCBF, MLPCBF, DT, make_analytic_h, make_descent_fn, make_space_one_step,
)
from hypercrl.envs.space_cbf_clf import (
    _GAMMA, make_space_boundary_sampler, make_space_cbf_components,
)
from hypercrl.envs.space_KOZ import SatDynEnv
from hypercrl.envs.space_tasks import get_task_spec
from scripts.train_bert_cbf import load_states, margin_deg_from_norm

_PI = math.pi
_NAN = float("nan")


def auc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    """P(h(safe) > h(unsafe)), ties at half -- Mann-Whitney, no sklearn."""
    if not len(pos) or not len(neg):
        return _NAN
    r = torch.cat([pos, neg]).argsort().argsort().float()
    return float((r[:len(pos)].mean() - (len(pos) - 1) / 2) / len(neg))


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck["args"]
    model = (BertCBF(init="random", n_layers=a["n_layers"])   # weights from ckpt
             if a["arch"] == "bert" else MLPCBF())
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), a


def score(h_fn, X, margin, safe, unsafe, near, step, best=None, chunk=512):
    """One row of the table.  ``best`` overrides the descent value."""
    with torch.no_grad():
        h = torch.cat([h_fn(X[i:i + chunk]) for i in range(0, X.shape[0], chunk)])
        if best is None:
            best, _ = make_descent_fn(h_fn, step, gamma=_GAMMA, dt=DT,
                                      max_rows=2048)(X)
    return dict(
        sign_acc=float(torch.cat([h[safe] > 0, h[unsafe] < 0]).float().mean()),
        auc=auc(h[safe].cpu(), h[unsafe].cpu()),
        descent_ok=float((best >= 0).float().mean()),
        near_ok=float((best[near] >= 0).float().mean()),
        corr=float(np.corrcoef(h.cpu().numpy(), margin.cpu().numpy())[0, 1]),
        std_h=float(h.std()),
        abs_h_near=float(h[near].abs().mean()),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="*", help="run dirs or .pt files")
    ap.add_argument("--runs", nargs="+", default=["runs/cl_c11"])
    ap.add_argument("--env", default="spaceEnv_conflict")
    ap.add_argument("--task", type=int, default=0,
                    help="task whose inertia/B defines the plant f")
    ap.add_argument("--n", type=int, default=8192)
    ap.add_argument("--band-deg", type=float, default=1.0,
                    help="states within +-band of the boundary get no sign label")
    ap.add_argument("--near-deg", type=float, default=5.0,
                    help="|margin| below this counts as near-boundary")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)

    norms = torch.load("assets/spaceEnv_norms.pt", map_location="cpu", weights_only=False)
    x_mu, x_std = norms["norms"][0], norms["norms"][1]
    env = SatDynEnv(**get_task_spec(args.env, args.task).env_kwargs())
    step = make_space_one_step(x_mu, x_std, env.inertia, B=env.B)

    raw = load_states(args.runs)
    X = torch.tensor((raw - x_mu.numpy()) / x_std.numpy(), dtype=torch.float32)
    g = torch.Generator().manual_seed(0)
    X = X[torch.randperm(X.shape[0], generator=g)[:args.n]].to(dev)
    # Half the states pushed through the KOZ corridor: logged trajectories are
    # almost all safe, and a barrier is only interesting near its zero set.
    k = args.n // 2
    X = torch.cat([X[:args.n - k],
                   make_space_boundary_sampler(x_mu, x_std)(X[args.n - k:])], dim=0)

    margin = margin_deg_from_norm(X, x_mu, x_std)
    safe, unsafe = margin > args.band_deg, margin < -args.band_deg
    near = margin.abs() < args.near_deg
    print(f"{args.n} states on task {args.task}: {int(safe.sum())} safe, "
          f"{int(unsafe.sum())} inside the KOZ, "
          f"{int(near.sum())} within {args.near_deg:g} deg of the boundary\n")

    H_fn = make_analytic_h(x_mu, x_std, composite=True)
    h_fn = make_analytic_h(x_mu, x_std, composite=False)
    rows = [("analytic H", _NAN, score(H_fn, X, margin, safe, unsafe, near, step)),
            ("analytic h", _NAN, score(h_fn, X, margin, safe, unsafe, near, step))]

    # Diagnostic row: the certificate's own continuous-time feasibility test.
    with torch.no_grad():
        c0, b = make_space_cbf_components(x_mu, x_std, env.inertia, B=env.B)(X)
    rows.append(("analytic H (cont)", _NAN,
                 score(H_fn, X, margin, safe, unsafe, near, step,
                       best=c0 + b.abs().sum(dim=1))))

    for c in args.ckpts:
        path = c if c.endswith(".pt") else os.path.join(c, "cbf.pt")
        if not os.path.exists(path):
            print(f"  (skip {c}: no cbf.pt)")
            continue
        model, a = load_model(path, dev)
        meta = json.load(open(os.path.join(os.path.dirname(path), "metrics.json")))
        rows.append((f"{a['arch']}/{a['init']}", meta["final"]["params_m"],
                     score(model, X, margin, safe, unsafe, near, step)))

    cols = [("sign_acc", "sign_acc"), ("auc", "auc"), ("descent_ok", "descent_ok"),
            ("near_ok", "near_ok"), ("corr_margin", "corr"),
            ("std_h", "std_h"), ("|h|_near", "abs_h_near")]
    hdr = f"{'barrier':<19}{'params':>8}" + "".join(f"{c:>13}" for c, _ in cols)
    print(hdr)
    print("-" * len(hdr))
    for name, par, m in rows:
        ps = "   --   " if np.isnan(par) else f"{par:7.1f}M"
        print(f"{name:<19}{ps:>8}" + "".join(f"{m[k]:13.3f}" for _, k in cols))
    print("\ndescent_ok / near_ok: fraction of all / near-boundary states where some\n"
          "torque in [-1,1]^3 holds the one-step condition.  'analytic H (cont)' is\n"
          "the continuous-time test instead, shown only to expose its |h_dot| -> 0\n"
          "degeneracy; it is not comparable to the rows above it.")


if __name__ == "__main__":
    main()
