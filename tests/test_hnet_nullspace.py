"""Tests for null-space projection of hypernetwork updates.

The load-bearing one is test_protected_task_weights_are_unchanged_after_training:
if a protected task's generated weights move at all, the method has no claim over
the output regulariser it replaces.
"""
import pytest
import torch

from hypercrl.control.hnet_nullspace import (
    build_nullspace_bases, free_direction_fraction, hypernetwork_layer_inputs,
    project_updates_, protected_alignment_penalty,
)
from hypercrl.control.policy_hnet import HnetPolicy


def _policy(n_tasks=3, seed=0):
    torch.manual_seed(seed)
    p = HnetPolicy(state_dim=6, action_dim=3, n_tasks=n_tasks,
                   hidden_dims=(32, 32), hnet_arch=(24, 24), te_dim=8)
    return p


def _gen(policy, task_id):
    """The weights the hypernetwork generates for a task."""
    with torch.no_grad():
        return [w.detach().clone() for w in policy.hnet.forward(task_id=task_id)]


# ---------------------------------------------------------------------------
# Layer inputs
# ---------------------------------------------------------------------------
def test_layer_inputs_match_the_forward_pass():
    """One activation per [W, b] pair, and every head sees the same final one."""
    p = _policy()
    p.add_task(0)
    inputs = hypernetwork_layer_inputs(p.hnet, [0])
    assert len(inputs) == len(p.hnet.theta) // 2
    assert torch.allclose(inputs[0][0], p.hnet.get_task_emb(0).detach())
    n_trunk = len(p.hnet._hidden_dims) // 2
    heads = inputs[n_trunk:]
    assert len(heads) > 1, "policy should have several output heads"
    for h in heads[1:]:
        assert torch.allclose(h, heads[0]), "all heads must read one activation"


def test_layer_inputs_have_one_row_per_task():
    p = _policy()
    for t in range(2):
        p.add_task(t)
    inputs = hypernetwork_layer_inputs(p.hnet, [0, 1])
    assert all(x.shape[0] == 2 for x in inputs)


# ---------------------------------------------------------------------------
# Bases
# ---------------------------------------------------------------------------
def test_no_bases_when_there_is_nothing_to_protect():
    p = _policy()
    p.add_task(0)
    assert build_nullspace_bases(p.hnet, []) is None
    assert build_nullspace_bases(p.hnet, range(0)) is None


def test_basis_rank_is_at_most_one_per_protected_task():
    p = _policy()
    for t in range(3):
        p.add_task(t)
    for n in (1, 2, 3):
        for basis in build_nullspace_bases(p.hnet, range(n)):
            assert basis.shape[0] <= n
            # orthonormal rows
            g = basis.double() @ basis.double().T
            assert torch.allclose(g, torch.eye(g.shape[0], dtype=torch.float64), atol=1e-8)


def test_bases_cover_every_theta_pair():
    p = _policy()
    for t in range(2):
        p.add_task(t)
    bases = build_nullspace_bases(p.hnet, [0])
    assert 2 * len(bases) == len(p.hnet.theta)
    for basis, (W, _) in zip(bases, zip(p.hnet.theta[::2], p.hnet.theta[1::2])):
        assert basis.shape[1] == W.shape[1] + 1       # augmented with the bias


# ---------------------------------------------------------------------------
# The projection itself
# ---------------------------------------------------------------------------
def test_projection_kills_the_protected_output_change():
    """U @ [x_j; 1] must be zero after projecting, for every protected task."""
    p = _policy()
    for t in range(3):
        p.add_task(t)
    ids = [0, 1]
    bases = build_nullspace_bases(p.hnet, ids)
    inputs = hypernetwork_layer_inputs(p.hnet, ids)
    torch.manual_seed(1)
    deltas = [torch.randn_like(t) for t in p.hnet.theta]
    project_updates_(deltas, bases)
    for pair, x in enumerate(inputs):
        dW, db = deltas[2 * pair], deltas[2 * pair + 1]
        for row in range(x.shape[0]):
            change = dW @ x[row] + db
            assert change.abs().max() < 1e-4, f"pair {pair} task {row}: {change.abs().max()}"


def test_projection_leaves_free_directions_alone():
    """It must not simply zero the update."""
    p = _policy()
    for t in range(2):
        p.add_task(t)
    bases = build_nullspace_bases(p.hnet, [0])
    torch.manual_seed(2)
    deltas = [torch.randn_like(t) for t in p.hnet.theta]
    before = [d.clone() for d in deltas]
    project_updates_(deltas, bases)
    kept = sum(float(d.norm()) ** 2 for d in deltas)
    total = sum(float(d.norm()) ** 2 for d in before)
    assert kept / total > 0.8, f"projection removed {100*(1-kept/total):.0f}% of the update"


def test_projection_is_idempotent():
    p = _policy()
    for t in range(2):
        p.add_task(t)
    bases = build_nullspace_bases(p.hnet, [0])
    torch.manual_seed(3)
    deltas = [torch.randn_like(t) for t in p.hnet.theta]
    project_updates_(deltas, bases)
    once = [d.clone() for d in deltas]
    project_updates_(deltas, bases)
    for a, b in zip(once, deltas):
        assert torch.allclose(a, b, atol=1e-6)


def test_mismatched_lengths_raise():
    p = _policy()
    p.add_task(0)
    p.add_task(1)
    bases = build_nullspace_bases(p.hnet, [0])
    with pytest.raises(ValueError):
        project_updates_([torch.zeros(1)], bases)


# ---------------------------------------------------------------------------
# End to end: the claim
# ---------------------------------------------------------------------------
def test_protected_task_weights_are_unchanged_after_training():
    """Train on task 1 with projection; task 0's generated weights must not move.

    This is the whole point: exact retention without a regulariser.  Compare the
    unprotected control, which does move them.
    """
    p = _policy()
    p.add_task(0)
    p.add_task(1)
    target0 = _gen(p, 0)
    bases = build_nullspace_bases(p.hnet, [0])
    opt = torch.optim.Adam(list(p.hnet.theta) + [p.hnet.get_task_emb(1)], lr=1e-2)

    torch.manual_seed(4)
    x = torch.randn(32, 6)
    y = torch.randn(32, 3)
    for _ in range(50):
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(p(x, task_id=1), y).backward()
        theta = list(p.hnet.theta)
        before = [t.detach().clone() for t in theta]
        opt.step()
        with torch.no_grad():
            deltas = [t.detach() - b for t, b in zip(theta, before)]
            project_updates_(deltas, bases)
            for t, b, d in zip(theta, before, deltas):
                t.copy_(b + d)

    after0 = _gen(p, 0)
    drift = max(float((a - b).abs().max()) for a, b in zip(after0, target0))
    assert drift < 1e-3, f"task 0 generated weights drifted by {drift:.2e}"

    # ... and theta really did move, so the test is not vacuously passing.
    moved = max(float((t.detach() - b).abs().max())
                for t, b in zip(p.hnet.theta, before))
    assert moved > 0, "theta never moved; the test proves nothing"


def test_unprotected_training_does_move_the_old_task():
    """The control: without projection, task 0's weights drift a lot."""
    p = _policy()
    p.add_task(0)
    p.add_task(1)
    target0 = _gen(p, 0)
    opt = torch.optim.Adam(list(p.hnet.theta) + [p.hnet.get_task_emb(1)], lr=1e-2)
    torch.manual_seed(4)
    x, y = torch.randn(32, 6), torch.randn(32, 3)
    for _ in range(50):
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(p(x, task_id=1), y).backward()
        opt.step()
    drift = max(float((a - b).abs().max()) for a, b in zip(_gen(p, 0), target0))
    assert drift > 1e-2, f"unprotected drift was only {drift:.2e}"


def test_the_new_task_can_still_learn_under_projection():
    """Plasticity: the projected run must reduce its own loss substantially."""
    p = _policy()
    p.add_task(0)
    p.add_task(1)
    bases = build_nullspace_bases(p.hnet, [0])
    opt = torch.optim.Adam(list(p.hnet.theta) + [p.hnet.get_task_emb(1)], lr=1e-2)
    torch.manual_seed(5)
    x, y = torch.randn(64, 6), torch.randn(64, 3)
    losses = []
    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(p(x, task_id=1), y)
        loss.backward()
        losses.append(float(loss.detach()))
        theta = list(p.hnet.theta)
        before = [t.detach().clone() for t in theta]
        opt.step()
        with torch.no_grad():
            deltas = [t.detach() - b for t, b in zip(theta, before)]
            project_updates_(deltas, bases)
            for t, b, d in zip(theta, before, deltas):
                t.copy_(b + d)
    assert losses[-1] < 0.5 * losses[0], f"loss {losses[0]:.3f} -> {losses[-1]:.3f}"


def test_copied_embedding_leaves_no_free_capacity():
    """The interaction that makes emb_init='copy' unusable with projection.

    add_task(copy) sets e_1 = e_0 exactly, so task 1's hypernet activations are
    task 0's, lie inside the protected span, and every theta update is projected
    away.  Only the embedding is left free — the same dead end beta=1000 produced
    in cl_c9.
    """
    p = _policy()
    p.emb_init = "copy"
    for t in range(2):
        p.add_task(t)
    frac = free_direction_fraction(p.hnet, build_nullspace_bases(p.hnet, [0]), 1)
    assert frac < 1e-4, f"expected ~0 free capacity with a copied embedding, got {frac:.4f}"


def test_random_embedding_leaves_most_directions_free():
    p = _policy()
    p.emb_init = "random"
    for t in range(2):
        p.add_task(t)
    frac = free_direction_fraction(p.hnet, build_nullspace_bases(p.hnet, [0]), 1)
    assert 0.0 <= frac <= 1.0 + 1e-6
    assert frac > 0.3, f"only {frac:.3f} of the head direction is free with 1 protected task"


def test_free_fraction_grows_with_embedding_separation():
    p = _policy()
    p.emb_init = "copy"
    for t in range(2):
        p.add_task(t)
    bases = build_nullspace_bases(p.hnet, [0])
    e0 = p.hnet.get_task_emb(0).detach().clone()
    e1 = p.hnet.get_task_emb(1)
    torch.manual_seed(7)
    fracs = []
    for scale in (0.01, 0.1, 1.0):
        with torch.no_grad():
            e1.copy_(e0 + torch.randn_like(e0) * scale)
        fracs.append(free_direction_fraction(p.hnet, bases, 1))
    assert fracs == sorted(fracs), f"not monotone in separation: {fracs}"


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------
def test_embedding_noise_is_rejected():
    """temb_std != -1 perturbs e_j every forward, so the span is not fixed."""
    p = _policy()
    p.add_task(0)
    p.add_task(1)
    p.hnet._temb_std = 1.0
    with pytest.raises(NotImplementedError):
        build_nullspace_bases(p.hnet, [0])


# ---------------------------------------------------------------------------
# Trainer integration
# ---------------------------------------------------------------------------
def _trainer(mode, te_dim=8, iters=5, orth=0.0):
    """Same shape as tests/test_policy_hnet.py's fixture."""
    from types import SimpleNamespace
    from hypercrl.control.policy_hnet import HnetPolicyTrainer
    torch.manual_seed(0)
    policy = HnetPolicy(6, 3, n_tasks=3, hidden_dims=(32, 32),
                        hnet_arch=(24, 24), te_dim=te_dim)
    hp = SimpleNamespace(device="cpu", policy_train_iters=iters, policy_bs=8,
                         policy_lr=1e-3, policy_reg_share=0.8,
                         policy_reg_mode=mode, policy_hnet_beta=0.05,
                         policy_ns_orth=orth)
    return HnetPolicyTrainer(policy, hp)


def test_nullspace_mode_forces_a_random_embedding_init():
    t = _trainer("nullspace")
    assert t.policy.emb_init == "random"


def test_other_modes_keep_the_copied_embedding_init():
    for mode in ("fixed", "share", "off"):
        assert _trainer(mode).policy.emb_init == "copy", mode


def test_nullspace_mode_uses_no_regulariser_and_builds_bases():
    t = _trainer("nullspace")
    t.begin_task(0)
    assert t.reg_ctrl is None and t._bases is None and t._targets is None
    t.begin_task(1)
    assert t.reg_ctrl is None, "nullspace must not also run the output regulariser"
    assert t._targets is None, "nullspace needs no output targets"
    assert t._bases is not None and len(t._bases) == len(t.policy.hnet.theta) // 2


def test_fixed_mode_is_unchanged_by_this_feature():
    t = _trainer("fixed")
    t.begin_task(0)
    assert t._bases is None
    t.begin_task(1)
    assert t._bases is None and t._targets is not None and t.reg_ctrl is not None


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        _trainer("bogus")


def _drift_through_the_real_trainer(mode, iters=60, orth=0.0):
    """Train task 0, then a sign-flipped task 1; return (drift on task 0, task-1 fit).

    Goes through HnetPolicyTrainer.train() and the _RegularisedStep wrapper, so it
    exercises the same path a real run does.
    """
    from torch.utils.data import TensorDataset
    t = _trainer(mode, iters=iters, orth=orth)

    def data(sign):
        x = torch.randn(256, 6)
        return TensorDataset(x, sign * x[:, :3], x)

    t.begin_task(0)
    ds, w = t._make_policy_train_set(data(+1.0), None, 0)
    t.train(ds, sample_weights=w, task_id=0)

    target0 = _gen(t.policy, 0)
    t.begin_task(1)
    ds, w = t._make_policy_train_set(data(-1.0), None, 1)
    t.train(ds, sample_weights=w, task_id=1)

    drift = sum(float(((a - b) ** 2).sum())
                for a, b in zip(_gen(t.policy, 0), target0))
    x = torch.randn(128, 6)
    with torch.no_grad():
        fit = float(torch.nn.functional.mse_loss(t.policy(x, task_id=1), -x[:, :3]))
    return drift, fit


def test_nullspace_beats_both_beta_modes_on_retention_through_the_trainer():
    """The claim, end to end: ~zero drift from projection, large drift without it."""
    ns_drift, _ = _drift_through_the_real_trainer("nullspace")
    off_drift, _ = _drift_through_the_real_trainer("off")
    assert ns_drift < 1e-6, f"nullspace drifted {ns_drift:.3e}"
    assert off_drift > 1e3 * max(ns_drift, 1e-12), \
        f"unprotected drift {off_drift:.3e} vs nullspace {ns_drift:.3e}"


def test_nullspace_still_fits_the_conflicting_task():
    """Retention must not come from refusing to learn (the beta>=10 failure)."""
    _, ns_fit = _drift_through_the_real_trainer("nullspace")
    _, off_fit = _drift_through_the_real_trainer("off")
    # "off" is the plasticity ceiling: nothing constrains it at all.
    assert ns_fit < 4.0 * off_fit + 0.05, f"nullspace fit {ns_fit:.4f} vs free {off_fit:.4f}"


def test_anchor_is_taken_at_the_task_boundary():
    t = _trainer("nullspace")
    t.begin_task(0)
    assert t._anchor is None, "no anchor needed while nothing is protected"
    t.begin_task(1)
    assert t._anchor is not None and len(t._anchor) == len(t.policy.hnet.theta)
    for a, p in zip(t._anchor, t.policy.hnet.theta):
        assert torch.equal(a, p.detach()), "anchor must be theta as it is at the boundary"
    assert all(not a.requires_grad for a in t._anchor)


def test_drift_does_not_grow_with_step_count():
    """The reason the projection targets the cumulative deviation.

    Projecting per-step increments leaves an O(eps) residual along the protected
    span each step and those random-walk; projecting the deviation from the
    task-start theta does not accumulate.  At the real 26M-parameter scale the
    incremental form grew 3.6e-7 -> 2.9e-6 over 30 -> 1000 steps.
    """
    from torch.utils.data import TensorDataset

    def drift(iters):
        t = _trainer("nullspace", iters=iters)
        t.begin_task(0)
        x = torch.randn(256, 6)
        ds, w = t._make_policy_train_set(TensorDataset(x, x[:, :3], x), None, 0)
        t.train(ds, sample_weights=w, task_id=0)
        target0 = _gen(t.policy, 0)
        t.begin_task(1)
        ds, w = t._make_policy_train_set(TensorDataset(x, -x[:, :3], x), None, 1)
        t.train(ds, sample_weights=w, task_id=1)
        return max(float((a - b).abs().max())
                   for a, b in zip(_gen(t.policy, 0), target0))

    short, long = drift(20), drift(400)
    assert long < 20 * max(short, 1e-9), \
        f"drift grew with steps: {short:.3e} (20 iters) -> {long:.3e} (400 iters)"
    assert long < 1e-4, f"absolute drift {long:.3e} too large"


# ---------------------------------------------------------------------------
# Alignment penalty (cl_c14): the fix for cl_c13's within-task capacity collapse
# ---------------------------------------------------------------------------
def test_alignment_penalty_is_one_minus_free_fraction_squared():
    """The penalty must be the differentiable twin of the meter we report."""
    p = _policy()
    for t in range(2):
        p.add_task(t)
    bases = build_nullspace_bases(p.hnet, [0])
    pen = float(protected_alignment_penalty(p.hnet, bases, 1).detach())
    frac = free_direction_fraction(p.hnet, bases, 1)
    assert pen == pytest.approx(1.0 - frac ** 2, abs=1e-5), f"{pen} vs {1 - frac**2}"


def test_penalty_is_maximal_for_a_copied_embedding():
    """A copied embedding is fully inside the protected span: penalty ~1, free ~0."""
    torch.manual_seed(0)
    p = HnetPolicy(6, 3, n_tasks=3, hidden_dims=(32, 32), hnet_arch=(24, 24),
                   te_dim=8, emb_init="copy")
    for t in range(2):
        p.add_task(t)
    bases = build_nullspace_bases(p.hnet, [0])
    pen = float(protected_alignment_penalty(p.hnet, bases, 1).detach())
    assert pen == pytest.approx(1.0, abs=1e-4), pen


def test_penalty_has_gradient_to_the_new_embedding_and_theta():
    p = _policy()
    for t in range(2):
        p.add_task(t)
    bases = build_nullspace_bases(p.hnet, [0])
    emb = p.hnet.get_task_emb(1)
    protected_alignment_penalty(p.hnet, bases, 1).backward()
    assert emb.grad is not None and float(emb.grad.abs().max()) > 0, "no grad to e_t"
    assert any(t.grad is not None and float(t.grad.abs().max()) > 0 for t in p.hnet.theta),         "no grad to theta"


def test_minimising_the_penalty_recovers_free_capacity():
    """The mechanism: descending the penalty drives free_frac back toward 1."""
    torch.manual_seed(0)
    p = HnetPolicy(6, 3, n_tasks=3, hidden_dims=(32, 32), hnet_arch=(24, 24),
                   te_dim=8, emb_init="copy")       # start fully collapsed
    for t in range(2):
        p.add_task(t)
    bases = build_nullspace_bases(p.hnet, [0])
    before = free_direction_fraction(p.hnet, bases, 1)
    opt = torch.optim.Adam([p.hnet.get_task_emb(1)], lr=0.05)
    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        protected_alignment_penalty(p.hnet, bases, 1).backward()
        opt.step()
    after = free_direction_fraction(p.hnet, bases, 1)
    assert before < 0.01, f"setup wrong: started at {before:.4f}"
    assert after > 0.5, f"penalty did not recover capacity: {before:.4f} -> {after:.4f}"


def test_the_penalty_does_not_break_exact_retention():
    """Load-bearing: the new term must not cost the property that justifies the method."""
    drift_plain, _ = _drift_through_the_real_trainer("nullspace", orth=0.0)
    drift_orth, _ = _drift_through_the_real_trainer("nullspace", orth=1.0)
    assert drift_orth < 1e-6, f"orth penalty broke retention: drift {drift_orth:.3e}"
    assert drift_orth < 1e3 * max(drift_plain, 1e-12)


def test_orth_lambda_defaults_to_zero_so_cl_c13_reproduces():
    """An hparams object without the new field must behave exactly as cl_c13 did."""
    from types import SimpleNamespace
    from hypercrl.control.policy_hnet import HnetPolicyTrainer
    hp = SimpleNamespace(device="cpu", policy_train_iters=5, policy_bs=8,
                         policy_lr=1e-3, policy_reg_share=0.8,
                         policy_reg_mode="nullspace", policy_hnet_beta=0.05)
    t = HnetPolicyTrainer(_policy(), hp)            # no policy_ns_orth at all
    assert t._orth_lambda == 0.0
    assert t._last_orth_pen is None


def test_penalty_is_only_applied_in_nullspace_mode():
    """No bases means no protected span, so the term must stay off."""
    t = _trainer("fixed", orth=1.0)
    t.begin_task(0)
    assert t._bases is None
    assert t._last_orth_pen is None


# ---------------------------------------------------------------------------
# emb_mix (cl_c15): a continuous dial between copy and random embedding init
# ---------------------------------------------------------------------------
def _mixed(alpha, seed=0, te_dim=8):
    torch.manual_seed(seed)
    p = HnetPolicy(6, 3, n_tasks=3, hidden_dims=(32, 32), hnet_arch=(24, 24),
                   te_dim=te_dim, emb_mix=alpha)
    for t in range(2):
        p.add_task(t)
    return p


def test_emb_mix_one_is_exactly_the_copy_init():
    """alpha = 1 must reproduce the old behaviour bit for bit, not approximately."""
    mix = _mixed(1.0)
    torch.manual_seed(0)
    cp = HnetPolicy(6, 3, n_tasks=3, hidden_dims=(32, 32), hnet_arch=(24, 24),
                    te_dim=8, emb_init="copy")
    for t in range(2):
        cp.add_task(t)
    assert torch.equal(mix.hnet.get_task_emb(1).detach(),
                       cp.hnet.get_task_emb(1).detach())


def test_emb_mix_zero_is_exactly_the_random_init():
    mix = _mixed(0.0)
    torch.manual_seed(0)
    rnd = HnetPolicy(6, 3, n_tasks=3, hidden_dims=(32, 32), hnet_arch=(24, 24),
                     te_dim=8, emb_init="random")
    for t in range(2):
        rnd.add_task(t)
    assert torch.equal(mix.hnet.get_task_emb(1).detach(),
                       rnd.hnet.get_task_emb(1).detach())


def test_emb_mix_preserves_the_embedding_norm():
    """alpha must change direction only: the hyperfan init is scaled for temb_std,
    so an alpha-dependent norm would confound warm start with input magnitude."""
    import statistics as st
    norms = {}
    for a in (0.0, 0.5, 1.0):
        norms[a] = st.mean(float(_mixed(a, seed=s, te_dim=32).hnet
                                 .get_task_emb(1).detach().norm())
                           for s in range(40))
    assert norms[0.5] == pytest.approx(norms[0.0], rel=0.15), norms
    assert norms[0.5] == pytest.approx(norms[1.0], rel=0.15), norms


def test_free_capacity_decreases_monotonically_with_emb_mix():
    """The premise of the alpha sweep: alpha trades free theta capacity for warm start."""
    import statistics as st
    alphas = (0.0, 0.3, 0.5, 0.7, 0.9, 1.0)
    frac = {}
    for a in alphas:
        vals = []
        for s in range(5):
            p = _mixed(a, seed=s)
            vals.append(free_direction_fraction(p.hnet, build_nullspace_bases(p.hnet, [0]), 1))
        frac[a] = st.mean(vals)
    assert frac[0.0] > 0.5, f"random start should leave room: {frac}"
    assert frac[1.0] < 0.01, f"full copy should leave none: {frac}"
    ordered = [frac[a] for a in alphas]
    assert ordered == sorted(ordered, reverse=True), f"not monotone: {frac}"


def test_nullspace_does_not_overwrite_an_explicit_mix():
    """The forced-random override must not silently cancel the experiment."""
    from types import SimpleNamespace
    from hypercrl.control.policy_hnet import HnetPolicyTrainer
    pol = HnetPolicy(6, 3, n_tasks=3, hidden_dims=(32, 32), hnet_arch=(24, 24),
                     te_dim=8, emb_mix=0.7)
    hp = SimpleNamespace(device="cpu", policy_train_iters=5, policy_bs=8,
                         policy_lr=1e-3, policy_reg_share=0.8,
                         policy_reg_mode="nullspace", policy_hnet_beta=0.05)
    HnetPolicyTrainer(pol, hp)
    assert pol.emb_mix == 0.7, "nullspace clobbered the mix"


def test_emb_mix_is_validated():
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError):
            HnetPolicy(6, 3, n_tasks=2, hidden_dims=(32,), hnet_arch=(24,), emb_mix=bad)


def test_mixed_embedding_still_retains_exactly_under_projection():
    """alpha must not cost the property the method exists for."""
    from types import SimpleNamespace
    from torch.utils.data import TensorDataset
    from hypercrl.control.policy_hnet import HnetPolicyTrainer
    torch.manual_seed(0)
    pol = HnetPolicy(6, 3, n_tasks=3, hidden_dims=(32, 32), hnet_arch=(24, 24),
                     te_dim=8, emb_mix=0.7)
    hp = SimpleNamespace(device="cpu", policy_train_iters=60, policy_bs=8,
                         policy_lr=1e-3, policy_reg_share=0.8,
                         policy_reg_mode="nullspace", policy_hnet_beta=0.05)
    t = HnetPolicyTrainer(pol, hp)

    def data(sign):
        x = torch.randn(256, 6)
        return TensorDataset(x, sign * x[:, :3], x)

    t.begin_task(0)
    ds, w = t._make_policy_train_set(data(+1.0), None, 0)
    t.train(ds, sample_weights=w, task_id=0)
    target0 = _gen(t.policy, 0)
    t.begin_task(1)
    ds, w = t._make_policy_train_set(data(-1.0), None, 1)
    t.train(ds, sample_weights=w, task_id=1)
    drift = sum(float(((a - b) ** 2).sum()) for a, b in zip(_gen(t.policy, 0), target0))
    assert drift < 1e-6, f"mixed embedding broke retention: {drift:.3e}"
