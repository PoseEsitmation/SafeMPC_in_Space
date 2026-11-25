#!/usr/bin/env python
"""Train a learned CBF (BERT encoder trunk) on spaceEnv states.

    conda activate safempc
    python scripts/train_bert_cbf.py --runs runs/cl_c11 --out runs/bert_cbf/pre
    python scripts/train_bert_cbf.py --arch mlp  --out runs/bert_cbf/mlp
    python scripts/train_bert_cbf.py --init random --out runs/bert_cbf/rand

The three commands above are the ablation: identical loss, data and schedule,
so the only difference is the trunk.  Without the MLP baseline a BERT number
means nothing.

What is learned
---------------
h_theta(x) with no assumed form, trained on three terms:

  safe     h(x) >= eps          wherever the true margin is > +band
  unsafe   h(x) <= -eps         wherever the true margin is < -band
  descent  max_u [ h(f(x,u)) - (1-gamma*dt) h(x) ] >= eps_d

The first two fix the zero level set to the real KOZ boundary; the third is
what makes it a *barrier* rather than a classifier -- it demands the actuator
can actually hold the level set.  f is the env's own RK4 step (validated to
4e-7 against SatDynEnv.step), so nothing here assumes the analytic certificate.

Ground truth comes from obs[7], the exact theta-margin the env computes, so
labels are noiseless and the only hard part is the descent term.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hypercrl.control.bert_cbf import (
    BertCBF, MLPCBF, make_descent_fn, make_space_one_step, DT,
)
from hypercrl.envs.space_cbf_clf import _GAMMA, make_space_boundary_sampler
from hypercrl.envs.space_KOZ import SatDynEnv
from hypercrl.envs.space_tasks import get_task_spec

_PI = math.pi


def margin_deg_from_norm(x_norm, x_mu, x_std):
    """Exact theta-margin in degrees from collector-normalised states."""
    obs7 = x_norm[:, 7] * float(x_std.flatten()[7]) + float(x_mu.flatten()[7])
    return ((obs7 + 1.0) * (3.0 * _PI / 4.0) - _PI / 2.0) * (180.0 / _PI)


def load_states(run_dirs):
    """Collector states from every data.pkl under the given run dirs."""
    out = []
    for d in run_dirs:
        for root, _, files in os.walk(d):
            if "data.pkl" not in files:
                continue
            with open(os.path.join(root, "data.pkl"), "rb") as fh:
                col = pickle.load(fh)
            for t in col.states:
                out.append(np.hstack(col.states[t]).T.astype(np.float32))
    if not out:
        raise SystemExit(f"no data.pkl found under {run_dirs}")
    return np.concatenate(out, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["runs/cl_c11"],
                    help="run dirs to pull states from (any depth)")
    ap.add_argument("--out", default="runs/bert_cbf/pre")
    ap.add_argument("--arch", choices=["bert", "mlp"], default="bert")
    ap.add_argument("--init", choices=["pretrained", "random"], default="pretrained")
    ap.add_argument("--n-layers", type=int, default=4,
                    help="BERT encoder blocks to keep (12 = all of bert-base)")
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--env", default="spaceEnv_conflict")
    ap.add_argument("--task", type=int, default=0, help="task whose inertia/B to use")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=_GAMMA)
    ap.add_argument("--eps", type=float, default=0.05, help="sign margin on h")
    ap.add_argument("--eps-descent", type=float, default=0.01)
    ap.add_argument("--band-deg", type=float, default=1.0,
                    help="states within +-band of the boundary get no sign label")
    ap.add_argument("--lambda-descent", type=float, default=1.0)
    ap.add_argument("--boundary-frac", type=float, default=0.5,
                    help="share of each batch resampled through the KOZ corridor; "
                         "logged trajectories are almost all safe, so without "
                         "this the unsafe term never fires")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device(args.device)

    norms = torch.load("assets/spaceEnv_norms.pt", map_location="cpu", weights_only=False)
    x_mu, x_std = norms["norms"][0], norms["norms"][1]

    spec = get_task_spec(args.env, args.task)
    env = SatDynEnv(**spec.env_kwargs())

    raw = load_states(args.runs)
    X = torch.tensor((raw - x_mu.numpy()) / x_std.numpy(), dtype=torch.float32)
    perm = torch.randperm(X.shape[0], generator=torch.Generator().manual_seed(args.seed))
    X = X[perm]
    n_val = min(20000, X.shape[0] // 10)
    X_val, X_tr = X[:n_val].to(dev), X[n_val:].to(dev)
    print(f"states: {X.shape[0]} ({X_tr.shape[0]} train / {n_val} val)")

    sampler = make_space_boundary_sampler(x_mu, x_std)
    step = make_space_one_step(x_mu, x_std, env.inertia, B=env.B)

    if args.arch == "bert":
        model = BertCBF(init=args.init, n_layers=args.n_layers,
                        freeze_encoder=args.freeze_encoder).to(dev)
    else:
        model = MLPCBF().to(dev)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{args.arch}/{args.init}: {n_par/1e6:.1f}M trainable params")

    descent = make_descent_fn(model, step, gamma=args.gamma, dt=DT)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=args.iters, pct_start=0.1)

    def make_batch(pool, n):
        idx = torch.randint(0, pool.shape[0], (n,), device=pool.device)
        xb = pool[idx]
        k = int(n * args.boundary_frac)
        if k:
            xb = torch.cat([xb[:n - k], sampler(xb[n - k:])], dim=0)
        return xb

    @torch.no_grad()
    def evaluate(pool, n=2048, chunk=512):
        model.eval()
        xb = make_batch(pool, n)
        m = margin_deg_from_norm(xb, x_mu, x_std)
        h = torch.cat([model(xb[i:i + chunk]) for i in range(0, n, chunk)])
        safe, unsafe = m > args.band_deg, m < -args.band_deg
        lab = torch.cat([torch.ones(int(safe.sum())), -torch.ones(int(unsafe.sum()))])
        val = torch.cat([h[safe], h[unsafe]]).cpu()
        acc = float(((val > 0).float() * 2 - 1 == lab).float().mean()) if len(lab) else float("nan")
        pos, neg = val[lab > 0], val[lab < 0]
        auc = float("nan")
        if len(pos) and len(neg):
            r = torch.cat([pos, neg]).argsort().argsort().float()
            auc = float((r[:len(pos)].mean() - (len(pos) - 1) / 2) / len(neg))
        best, _ = descent(xb)
        model.train()
        return dict(sign_acc=acc, auc=auc,
                    descent_ok=float((best >= 0).float().mean()),
                    descent_mean=float(best.mean()),
                    h_safe=float(pos.mean()) if len(pos) else float("nan"),
                    h_unsafe=float(neg.mean()) if len(neg) else float("nan"),
                    n_unsafe=int(unsafe.sum()))

    print(f"\n{'iter':>6} {'loss':>8} {'safe':>8} {'unsafe':>8} {'descent':>8} "
          f"{'acc':>6} {'auc':>6} {'d_ok':>6}")
    t0, hist = time.time(), []
    for it in range(1, args.iters + 1):
        xb = make_batch(X_tr, args.bs)
        m = margin_deg_from_norm(xb, x_mu, x_std)
        safe, unsafe = m > args.band_deg, m < -args.band_deg

        h = model(xb)
        l_safe = F.relu(args.eps - h[safe]).mean() if safe.any() else h.sum() * 0
        l_unsafe = F.relu(args.eps + h[unsafe]).mean() if unsafe.any() else h.sum() * 0
        best, _ = descent(xb)
        l_desc = F.relu(args.eps_descent - best).mean()
        loss = l_safe + l_unsafe + args.lambda_descent * l_desc

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()

        if it % 250 == 0 or it == 1:
            e = evaluate(X_val)
            hist.append(dict(iter=it, loss=float(loss.detach()), **e))
            print(f"{it:6d} {float(loss.detach()):8.4f} {float(l_safe.detach()):8.4f} "
                  f"{float(l_unsafe.detach()):8.4f} {float(l_desc.detach()):8.4f} "
                  f"{e['sign_acc']:6.3f} {e['auc']:6.3f} {e['descent_ok']:6.3f}")

    final = evaluate(X_val, n=8192)
    final.update(arch=args.arch, init=args.init, n_layers=args.n_layers,
                 params_m=n_par / 1e6, iters=args.iters,
                 minutes=(time.time() - t0) / 60, seed=args.seed)
    torch.save({"model": model.state_dict(), "args": vars(args)},
               os.path.join(args.out, "cbf.pt"))
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump({"final": final, "history": hist}, fh, indent=2)

    print(f"\nfinal  sign_acc={final['sign_acc']:.3f}  auc={final['auc']:.3f}  "
          f"descent_ok={final['descent_ok']:.3f}  "
          f"h_safe={final['h_safe']:+.3f}  h_unsafe={final['h_unsafe']:+.3f}")
    print(f"{final['minutes']:.1f} min -> {args.out}/cbf.pt")


if __name__ == "__main__":
    main()
