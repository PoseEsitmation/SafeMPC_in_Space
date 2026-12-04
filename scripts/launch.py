#!/usr/bin/env python
"""Launch continual-learning runs: one process per (arm, seed), N at a time.

    conda activate safempc
    python scripts/launch.py                          # 3 arms x seed 0, full profile
    python scripts/launch.py --seeds 0 1 2            # 9 runs, 4 at a time
    python scripts/launch.py --devices cuda:0 cuda:1  # spread across GPUs
    python scripts/launch.py --profile fast           # shortened runs (~1/3 the time)
    python scripts/launch.py --env spaceEnv_conflict --first-task-mult 2   # conflicting faults
    python scripts/launch.py --arms hnet gnorm gproj --grad-betas 0.5 1 2 5  # gradient weighting
    python scripts/launch.py --arms phnet --phnet-lrs 3e-4 1e-3  # student hnet learning rate
    python scripts/launch.py --arms phnet --phnet-betas 1 10 100  # student regulariser strength

Keep it alive on a server:
    nohup python scripts/launch.py --seeds 0 1 2 > launch.log 2>&1 &
"""
import argparse
import itertools
import os
import subprocess
import sys
import time

ARMS = {
    "hnet":         [],                             # hypernetwork, no replay
    "noreg":        ["--no-hnet-reg"],              # regulariser off, no replay
    "hnet_replay":  ["--replay"],                   # the method
    "noreg_replay": ["--replay", "--no-hnet-reg"],  # replay without the memory
    "hnet_replay_stored": ["--replay", "--replay-labels", "stored"],  # rehearsal, no relabelling
    "phnet":        ["--policy-hnet"],                # student hypernetwork, fixed beta
    "phnet_share":  ["--policy-hnet", "--policy-reg-mode", "share"],  # adaptive beta (cl_c7/c8/c9; saturates)
    "phnet_unprot": ["--policy-hnet", "--policy-reg-share", "0"],  # same, regulariser off
    # No regulariser: project the update off the earlier tasks' span (HyperCEZ).
    "phnet_ns":     ["--policy-hnet", "--policy-reg-mode", "nullspace"],
    # cl_c14 control: cl_c13's random embedding WITHOUT the projection, so the
    # plasticity gap can be attributed to one of the two changes, not both.
    "phnet_rand":   ["--policy-hnet", "--policy-emb-init", "random"],
    # cl_c15: nullspace (exact retention) with a partially copied embedding, the
    # only combination that could add a warm start to it.  Sweep --emb-mixes.
    "phnet_ns_mix": ["--policy-hnet", "--policy-reg-mode", "nullspace"],
    # bert2: null-space, plus the frozen learned barrier as extra observation.
    "phnet_ns_cbf": ["--policy-hnet", "--policy-reg-mode", "nullspace",
                     "--policy-cbf-embed", "runs/bert_cbf/bert_pre/cbf.pt"],
    # Same observation without the projection -- separates features from method.
    "phnet_cbf":    ["--policy-hnet", "--policy-emb-init", "random",
                     "--policy-cbf-embed", "runs/bert_cbf/bert_pre/cbf.pt"],
    "gnorm":        ["--reg-grad-mode", "norm"],     # ||g_reg|| = beta*||g_task||, one run per --grad-betas
    "gproj":        ["--reg-grad-mode", "project"],  # drop g_task's component against g_reg
}

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--arms", nargs="+", default=["hnet_replay", "noreg_replay", "hnet"],
                choices=list(ARMS))
ap.add_argument("--seeds", nargs="+", type=int, default=[0])
ap.add_argument("--tasks", type=int, default=3)
ap.add_argument("--env", default="spaceEnv_thruster")
ap.add_argument("--out", default="runs/cl_c6")
ap.add_argument("--devices", nargs="+", default=["cuda:0"])
ap.add_argument("--max-parallel", type=int, default=4)
ap.add_argument("--profile", choices=["full", "fast"], default="full")
ap.add_argument("--replay-frac", type=float, default=0.2,
                help="sampling share of all replayed old tasks (replay arms); "
                     "cl_s5 used the balanced default 1/(k+1), i.e. 1/2-2/3")
ap.add_argument("--replay-n", type=int, default=None,
                help="states per old task (default: 512 relabelled, all with stored labels)")
ap.add_argument("--reg-share", type=float, default=0.8,
                help="hnet regulariser's target share of the total loss (0 = fixed beta)")
ap.add_argument("--grad-betas", nargs="+", type=float, default=[0.5, 1, 2, 5],
                help="gnorm arm: ||g_reg|| / ||g_task|| values to sweep (one run each)")
ap.add_argument("--phnet-lrs", nargs="+", type=float, default=None,
                help="phnet arms: student hypernetwork learning rates to sweep "
                     "(one run each; default: policy_lr)")
ap.add_argument("--phnet-betas", nargs="+", type=float, default=None,
                help="phnet arms: constant student-regulariser weights to sweep, one run "
                     "per (lr, beta). 0.05 (the default) learns every task but forgets "
                     "task 0 completely; the old share controller sat near 1000 and froze "
                     "the student. The useful range is in between")
ap.add_argument("--emb-mixes", nargs="+", type=float, default=None,
                help="phnet arms: weight on the previous task's embedding when a new "
                     "task starts, one run each (1 = copy, 0 = random). cl_c14: copy "
                     "gives plasticity and no retention, random gives both partially; "
                     "alpha near 1 pins theta under nullspace (cl_c9's frozen regime)")
ap.add_argument("--ns-orths", nargs="+", type=float, default=None,
                help="phnet_ns arms: weights for the alignment penalty that keeps the "
                     "new task's head input out of the protected span, one run each. "
                     "cl_c13 ran at 0 and its free_direction_frac fell from ~0.99 to "
                     "0.29-0.44 within every task; the penalty is a squared fraction "
                     "in [0,1], so lambda ~1 makes it comparable to the BC loss")
ap.add_argument("--first-task-mult", type=float, default=1.0,
                help="run task 0 this many times longer")
ap.add_argument("--dry-run", action="store_true",
                help="print the exact command for every run and exit, without "
                     "launching anything or creating the output directory")
ap.add_argument("--wait-for-idle", action="store_true",
                help="wait until no other training is running before starting")
args = ap.parse_args()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Every run uses this interpreter.  Launched from conda's base, all of cl_s4's
# noreg runs and cl_s5's seeds 1-2 died at import ("No module named numpy").
pre = subprocess.run([sys.executable, "-c", "import numpy, torch, hypercrl"],
                     cwd=ROOT, capture_output=True, text=True)
if pre.returncode != 0:
    sys.exit(f"{sys.executable} can't import the project:\n"
             f"{pre.stderr.strip().splitlines()[-1]}\n"
             f"activate the right env first (conda activate safempc)")

if not args.dry_run:
    os.makedirs(os.path.join(ROOT, args.out), exist_ok=True)

# (label, arm, extra args); gnorm expands into one job per beta
variants = []
for arm in args.arms:
    if arm == "gnorm":
        variants += [(f"gnorm{b:g}", arm, ["--reg-grad-beta", f"{b:g}"]) for b in args.grad_betas]
    elif arm.startswith("phnet") and (args.phnet_lrs or args.phnet_betas
                                      or args.ns_orths or args.emb_mixes):
        # One run per (lr, beta, orth); any axis may be left at its default.
        # The alignment penalty needs a protected span, so it only applies to
        # nullspace arms; crossing it into the others would just relabel copies.
        orths = (args.ns_orths or [None]) if "nullspace" in ARMS[arm] else [None]
        mixes = args.emb_mixes or [None]
        for lr, b, o, m in itertools.product(args.phnet_lrs or [None],
                                             args.phnet_betas or [None],
                                             orths, mixes):
            label, extra = arm, []
            if lr is not None:
                label += f"_lr{lr:g}"; extra += ["--policy-hnet-lr", f"{lr:g}"]
            if b is not None:
                label += f"_b{b:g}";   extra += ["--policy-hnet-beta", f"{b:g}"]
            if o is not None:
                label += f"_o{o:g}";   extra += ["--policy-ns-orth", f"{o:g}"]
            if m is not None:
                label += f"_m{m:g}";   extra += ["--policy-emb-mix", f"{m:g}"]
            variants.append((label, arm, extra))
    else:
        variants.append((arm, arm, []))
jobs = [(v, seed) for seed in args.seeds for v in variants]
devices = itertools.cycle(args.devices)

print(f"{len(jobs)} run(s), {args.max_parallel} at a time, profile={args.profile}")
print(f"~{10 if args.profile == 'full' else 4} h per run alone; "
      f"expect longer when several share a GPU\n")

if args.dry_run:
    args.max_parallel = len(jobs) or 1      # emit every job in one pass

if args.wait_for_idle:
    while subprocess.run(["pgrep", "-f", "main.py run"], capture_output=True).returncode == 0:
        print("waiting for running training to finish ...", flush=True)
        time.sleep(300)

running = []   # (Popen, name, logfile)
queue = list(jobs)
failed = []

while queue or running:
    while queue and len(running) < args.max_parallel:
        (label, arm, extra), seed = queue.pop(0)
        name = f"cl_{label}_s{seed}"
        log = os.path.join(ROOT, args.out, f"{label}_seed{seed}.log")
        cmd = [sys.executable, "-u", "main.py", "run", "--method", "hnet",
               "--env", args.env, "--device", next(devices), "--seed", str(seed),
               "--num-tasks", str(args.tasks), "--savepath", args.out,
               "--cf-experiment", "--fixed-scenario", "--name", name,
               "--reg-share", str(args.reg_share),
               "--first-task-mult", str(args.first_task_mult)] + ARMS[arm] + extra
        if "--replay" in ARMS[arm]:
            cmd += ["--replay-frac", str(args.replay_frac)]
            if args.replay_n is not None:
                cmd += ["--replay-n", str(args.replay_n)]
        if args.profile == "fast":
            cmd.append("--cl-profile")
        if args.dry_run:
            print(f"  {name}\n    {' '.join(cmd)}\n    -> {log}")
            continue
        fh = open(log, "w")
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                             start_new_session=True)
        running.append((p, name, fh))
        print(f"[{time.strftime('%H:%M')}] start {name} (pid {p.pid}) -> {log}", flush=True)
        time.sleep(10)   # stagger CUDA start-up

    time.sleep(30)
    for entry in list(running):
        p, name, fh = entry
        if p.poll() is not None:
            fh.close()
            running.remove(entry)
            status = "ok" if p.returncode == 0 else f"FAILED ({p.returncode})"
            if p.returncode != 0:
                failed.append(name)
            print(f"[{time.strftime('%H:%M')}] done  {name}: {status} "
                  f"({len(queue)} queued, {len(running)} running)", flush=True)

print(f"\nall finished. failed: {failed or 'none'}")
print(f"analyse:  python scripts/plot_forgetting.py --runs {args.out} --out {args.out}/analysis")
