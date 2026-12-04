import argparse
import logging
import hypercrl
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s  %(name)s  %(message)s",
)


# Device parsing
def parse_device(device_str: str | None) -> str:

    # Default: auto-select
    if device_str is None:
        if torch.cuda.is_available():
            return "cuda:0"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    device_str = device_str.lower()

    if device_str == "cpu":
        return "cpu"

    if device_str.startswith("cuda"):
        if not torch.cuda.is_available():
            return "cpu"

        return "cuda:0" if device_str == "cuda" else device_str

    if device_str == "mps":
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    return "cpu"


# Method wrappers: forward CLI args to hypercrl
def run_hnet(args):
    """Run Hypernetwork-based continual learning."""
    return hypercrl.hnet(
        args.env,
        seed=args.seed,
        savepath=args.savepath,
        play=args.play,
        render=args.rendering,
        device=args.device,
        run_name=getattr(args, 'name', None),
        num_tasks=getattr(args, 'num_tasks', None),
        norms_path=getattr(args, 'norms_path', None),
        fast_dagger=getattr(args, 'fast_dagger', False),
        fixed_scenario=getattr(args, 'fixed_scenario', False),
        cf_experiment=getattr(args, 'cf_experiment', False),
        no_dagger=getattr(args, 'no_dagger', False),
        cl_profile=getattr(args, 'cl_profile', False),
        no_hnet_reg=getattr(args, 'no_hnet_reg', False),
        replay=getattr(args, 'replay', False),
        replay_labels=getattr(args, 'replay_labels', 'expert'),
        replay_frac=getattr(args, 'replay_frac', None),
        replay_n=getattr(args, 'replay_n', None),
        reg_share=getattr(args, 'reg_share', 0.8),
        first_task_mult=getattr(args, 'first_task_mult', 1.0),
        policy_hnet=getattr(args, 'policy_hnet', False),
        policy_reg_share=getattr(args, 'policy_reg_share', 0.8),
        policy_reg_mode=getattr(args, 'policy_reg_mode', 'fixed'),
        policy_hnet_lr=getattr(args, 'policy_hnet_lr', None),
        policy_hnet_beta=getattr(args, 'policy_hnet_beta', None),
        policy_emb_init=getattr(args, 'policy_emb_init', None),
        policy_emb_mix=getattr(args, 'policy_emb_mix', None),
        policy_cbf_embed=getattr(args, 'policy_cbf_embed', None),
        policy_cbf_embed_dim=getattr(args, 'policy_cbf_embed_dim', None),
        policy_cbf_embed_train=getattr(args, 'policy_cbf_embed_train', False),
        policy_ns_orth=getattr(args, 'policy_ns_orth', None),
        reg_grad_mode=getattr(args, 'reg_grad_mode', None),
        reg_grad_beta=getattr(args, 'reg_grad_beta', 1.0),
    )


def run_pnn(args):
    """Run Progressive Neural Networks baseline."""
    return hypercrl.pnn(
        args.env,
        seed=args.seed,
        savepath=args.savepath,
        render=args.rendering,
        device=args.device,
        run_name=getattr(args, 'name', None),
    )


def run_ewc(args):
    """Run Elastic Weight Consolidation (EWC)."""
    return hypercrl.ewc(
        args.env,
        seed=args.seed,
        savepath=args.savepath,
        render=args.rendering,
        device=args.device,
        run_name=getattr(args, 'name', None),
    )


def run_coreset(args):
    """Run coreset-based continual learning."""
    return hypercrl.coreset(
        args.env,
        seed=args.seed,
        savepath=args.savepath,
        render=args.rendering,
        device=args.device,
        run_name=getattr(args, 'name', None),
    )


def run_finetune(args):
    """Run naive fine-tuning baseline."""
    return hypercrl.finetune(
        args.env,
        seed=args.seed,
        savepath=args.savepath,
        render=args.rendering,
        device=args.device,
        run_name=getattr(args, 'name', None),
    )


def run_si(args):
    """Run Synaptic Intelligence (SI)."""
    return hypercrl.si(
        args.env,
        seed=args.seed,
        savepath=args.savepath,
        render=args.rendering,
        device=args.device,
        run_name=getattr(args, 'name', None),
    )


def run_multitask(args):
    """Run multitask learning baseline."""
    return hypercrl.multitask(
        args.env,
        seed=args.seed,
        savepath=args.savepath,
        render=args.rendering,
        device=args.device,
        run_name=getattr(args, 'name', None),
    )


def run_single(args):
    """Run single-task training baseline."""
    return hypercrl.single(
        args.env,
        seed=args.seed,
        savepath=args.savepath,
        render=args.rendering,
        device=args.device,
        run_name=getattr(args, 'name', None),
    )


def run_chunked_hnet(args):
    """Run chunked hypernetwork variant."""
    return hypercrl.chunked_hnet(
        args.env,
        seed=args.seed,
        savepath=args.savepath,
        render=args.rendering,
        device=args.device,
        run_name=getattr(args, 'name', None),
    )


def run_hnet_mt(args):
    """Run multitask hypernetwork training."""
    return hypercrl.hnet_mt(
        args.env,
        seed=args.seed,
        savepath=args.savepath,
        render=args.rendering,
        device=args.device,
        run_name=getattr(args, 'name', None),
    )


def run_hnet_replay(args):
    """Run hypernetwork with replay buffer."""
    return hypercrl.hnet_replay(
        args.env,
        seed=args.seed,
        savepath=args.savepath,
        render=args.rendering,
        device=args.device,
        run_name=getattr(args, 'name', None),
    )


# Method registry: dispatch table mapping CLI methods to implementations
METHODS = {
    "hnet": run_hnet,
    "pnn": run_pnn,
    "ewc": run_ewc,
    "coreset": run_coreset,
    "finetune": run_finetune,
    "si": run_si,
    "multitask": run_multitask,
    "single": run_single,
    "chunked_hnet": run_chunked_hnet,
    "hnet_mt": run_hnet_mt,
    "hnet_replay": run_hnet_replay,
}


# CLI entry point. Example: python main.py run --method hnet --env spaceEnv --device cpu
def main():
    parser = argparse.ArgumentParser(description="HyperCRL training CLI")

    sub = parser.add_subparsers(dest="cmd", required=True)

    # unified RUN command
    run_parser = sub.add_parser("run", help="Run a selected method")
    run_parser.add_argument("--method", required=True, choices=METHODS.keys())
    run_parser.add_argument("--env", required=True)
    run_parser.add_argument("--seed", type=int, default=None)
    run_parser.add_argument("--savepath", type=str, default=None)
    run_parser.add_argument("--play", action="store_true")
    run_parser.add_argument("--device", type=str, default=None)
    run_parser.add_argument("--rendering", action="store_true")
    run_parser.add_argument("--name", type=str, default=None, help="Optional name suffix for the run directory")
    run_parser.add_argument("--num-tasks", type=int, default=None, dest="num_tasks",
                             help="Override the number of continual-learning tasks (e.g. 1 for a single-task validation run)")
    run_parser.add_argument("--norms-path", type=str, default=None, dest="norms_path",
                             help="Path to a norms.pt holding frozen normalisation stats, so runs share one coordinate system. "
                                  "spaceEnv defaults to assets/spaceEnv_norms.pt; pass 'none' to estimate stats from this run's random phase instead")
    run_parser.add_argument("--fast-dagger", action="store_true", dest="fast_dagger",
                             help="Shortened single-task DAGGER-validation profile (~1.5h): 15k steps, 10 DAGGER iters, leaner rollouts/validation")
    run_parser.add_argument("--fixed-scenario", action="store_true", dest="fixed_scenario",
                             help="spaceEnv: pin the scenario geometry (init error 120-140°, KOZ half-angle 20°) — paper-equivalent fixed-corridor evaluation")
    run_parser.add_argument("--cf-experiment", action="store_true", dest="cf_experiment",
                             help="Evaluate the policy on all prior tasks at every task boundary (forgetting_matrix.csv)")
    run_parser.add_argument("--no-dagger", action="store_true", dest="no_dagger",
                             help="BC-only ablation: disable DAGGER rollouts")
    run_parser.add_argument("--replay", action="store_true", dest="replay",
                             help="Expert replay: relabel stored old-task states with the MPC expert through the hypernetwork, and train the (task-conditioned) policy on them")
    run_parser.add_argument("--no-hnet-reg", action="store_true", dest="no_hnet_reg",
                             help="Ablation arm: same hypernetwork, continual-learning regulariser off (beta=0)")
    run_parser.add_argument("--replay-labels", choices=["expert", "stored"], default="expert", dest="replay_labels",
                             help="Replay labels: 'expert' relabels old-task states with the MPC through the hypernetwork; "
                                  "'stored' reuses the expert actions recorded when the task was trained (plain rehearsal)")
    run_parser.add_argument("--replay-frac", type=float, default=None, dest="replay_frac",
                             help="Sampling share of all replayed old tasks together (default: balanced 1/(k+1) per task)")
    run_parser.add_argument("--replay-n", type=int, default=None, dest="replay_n",
                             help="States replayed per old task (default: 512 relabelled, or every MPC-phase state with stored labels)")
    run_parser.add_argument("--reg-share", type=float, default=0.8, dest="reg_share",
                             help="Adapt beta so the hnet regulariser is this share of the total loss (0 = fixed beta)")
    run_parser.add_argument("--policy-hnet", action="store_true", dest="policy_hnet",
                             help="Generate the student policy's weights with its own hypernetwork (one task embedding per task)")
    run_parser.add_argument("--policy-reg-share", type=float, default=0.8, dest="policy_reg_share",
                             help="With --policy-hnet --policy-reg-mode share: the student regulariser's target share of its loss (0 = no protection, whatever the mode)")
    run_parser.add_argument("--policy-reg-mode",
                             choices=["fixed", "share", "off", "nullspace"], default="fixed",
                             dest="policy_reg_mode",
                             help="With --policy-hnet: how earlier tasks are protected. fixed = constant --policy-hnet-beta (default); share = adapt beta to --policy-reg-share (saturated beta_max in every cl_c7/c8/c9 run); off = no protection; nullspace = no regulariser, project the update off the earlier tasks' span (exact retention, free plasticity; cl_c12 showed no beta gives both)")
    run_parser.add_argument("--policy-hnet-beta", type=float, default=None, dest="policy_hnet_beta",
                             help="With --policy-hnet --policy-reg-mode fixed: constant weight on the student's output regulariser (default 0.05). 0.05 learns new tasks but forgets task 0 completely (cl_c11); the saturated share controller sat near 1000 and froze the student instead (cl_c9)")
    run_parser.add_argument("--policy-emb-init", choices=["copy", "random"], default=None,
                             dest="policy_emb_init",
                             help="With --policy-hnet: a new task's embedding starts as a copy of the previous task's (copy, default) or freshly random. nullspace mode forces random, so this is the flag that makes the cl_c13-vs-cl_c12 plasticity comparison controlled")
    run_parser.add_argument("--policy-cbf-embed", default=None, dest="policy_cbf_embed",
                             help="Path to a trained barrier checkpoint (scripts/train_bert_cbf.py, e.g. runs/bert_cbf/bert_pre/cbf.pt). Its pooled representation plus h(x) are appended to the policy's observation, frozen. Use the LEARNED barrier only: the analytic one holds env.B and would leak the actuator matrix the policy must learn")
    run_parser.add_argument("--policy-cbf-embed-dim", type=int, default=None, dest="policy_cbf_embed_dim",
                             help="Width of the pooled-representation projection (default 16); total appended width is this + 1 for h(x)")
    run_parser.add_argument("--policy-cbf-embed-train", action="store_true", dest="policy_cbf_embed_train",
                             help="Train the projection. Breaks exact retention: it is one tensor shared by all tasks, so earlier tasks' inputs shift even though null-space keeps their generated weights exact. Not wired into the hypernetwork optimiser")
    run_parser.add_argument("--policy-emb-mix", type=float, default=None, dest="policy_emb_mix",
                             help="With --policy-hnet: new task's embedding = alpha*previous + (1-alpha)*random, renormalised; overrides --policy-emb-init (1 = copy, 0 = random). cl_c14 showed copy gives plasticity and random gives retention, so this is the dial between them, usable with nullspace for exact retention plus a warm start")
    run_parser.add_argument("--policy-ns-orth", type=float, default=None, dest="policy_ns_orth",
                             help="With --policy-reg-mode nullspace: weight on the penalty keeping the new task's head input out of the protected span (default 0 = cl_c13). cl_c13's free_direction_frac fell 0.99 -> 0.29-0.44 within every task, projecting away most of the head gradient")
    run_parser.add_argument("--policy-hnet-lr", type=float, default=None, dest="policy_hnet_lr",
                             help="With --policy-hnet: Adam lr of the student hypernetwork (default: policy_lr, 1e-4)")
    run_parser.add_argument("--reg-grad-mode", choices=["norm", "project"], default=None, dest="reg_grad_mode",
                             help="Combine the dynamics hnet's task and regulariser gradients by hand: norm = ||g_reg|| = beta*||g_task||, project = remove g_task's component conflicting with g_reg (default: plain sum)")
    run_parser.add_argument("--reg-grad-beta", type=float, default=1.0, dest="reg_grad_beta",
                             help="With --reg-grad-mode norm: ||g_reg|| / ||g_task||")
    run_parser.add_argument("--first-task-mult", type=float, default=1.0, dest="first_task_mult",
                             help="Run task 0 this many times longer (MPC steps and DAgger rounds) so its policy is trained before later tasks")
    run_parser.add_argument("--cl-profile", action="store_true", dest="cl_profile",
                             help="Shorter per-task profile for continual-learning runs (~1.3 h/task)")

    args = parser.parse_args()

    args.device = parse_device(args.device)
    print(f"[DEBUG] Using device: {args.device}")

    fn = METHODS[args.method]
    fn(args)


if __name__ == "__main__":
    main()