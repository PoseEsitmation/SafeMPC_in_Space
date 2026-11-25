"""Tests for the learned (BERT-trunk) control barrier function.

The important one is test_one_step_matches_the_env: the descent term is only
meaningful if h is pushed forward by the plant the filter actually runs on.
Everything else here is shape and interface.
"""
import numpy as np
import pytest
import torch

from hypercrl.control.bert_cbf import (
    BOX_VERTICES, MLPCBF, SPACE_FIELDS, StateFieldEmbedding,
    make_descent_fn, make_space_one_step,
)
from hypercrl.envs.space_KOZ import SatDynEnv
from hypercrl.envs.space_tasks import get_task_spec

transformers = pytest.importorskip("transformers")


def _norms():
    n = torch.load("assets/spaceEnv_norms.pt", map_location="cpu", weights_only=False)
    return n["norms"][0], n["norms"][1]


def _tiny_bert():
    """A 2-layer, 32-wide BERT so tests never hit the network or the GPU."""
    from transformers import BertConfig
    from hypercrl.control.bert_cbf import BertCBF
    cfg = BertConfig(vocab_size=8, hidden_size=32, num_hidden_layers=2,
                     num_attention_heads=2, intermediate_size=64,
                     max_position_embeddings=16)
    return BertCBF(init="random", config=cfg)


# ---------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------
def test_one_step_matches_the_env():
    """RK4 step in normalised state space == SatDynEnv.step, to float32.

    If this drifts, the descent condition is being enforced on a plant that
    does not exist and the learned barrier guarantees nothing.
    """
    x_mu, x_std = _norms()
    env = SatDynEnv(**get_task_spec("spaceEnv_conflict", 0).env_kwargs())
    step = make_space_one_step(x_mu, x_std, env.inertia, B=env.B)

    rng = np.random.default_rng(0)
    worst = 0.0
    for trial in range(5):
        obs, _ = env.reset(seed=trial)
        for _ in range(5):
            u = rng.uniform(-1, 1, 3).astype(np.float32)
            x = (torch.tensor(obs, dtype=torch.float32).unsqueeze(0) - x_mu) / x_std
            pred = (step(x, torch.tensor(u).unsqueeze(0)) * x_std + x_mu).squeeze(0)
            obs, *_ = env.step(u)
            worst = max(worst, float(np.abs(pred.numpy() - obs).max()))
    assert worst < 1e-5, f"one-step map drifted from the env by {worst:.2e}"


def test_one_step_respects_the_actuator_allocation():
    """A faulted B must change where the state goes -- the conflict tasks
    differ only in B, so a step that ignored it would make every task look
    identical to the barrier."""
    x_mu, x_std = _norms()
    env = SatDynEnv(**get_task_spec("spaceEnv_conflict", 0).env_kwargs())
    nominal = make_space_one_step(x_mu, x_std, env.inertia, B=env.B)
    reversed_roll = make_space_one_step(x_mu, x_std, env.inertia,
                                        B=np.diag([-2.0, 2.0, 2.0]))
    x = torch.randn(4, 13) * 0.1
    u = torch.ones(4, 3)
    assert not torch.allclose(nominal(x, u), reversed_roll(x, u), atol=1e-6)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def test_field_embedding_gives_one_token_per_field_plus_cls():
    emb = StateFieldEmbedding(hidden=32)
    seq = emb(torch.randn(3, 13))
    assert seq.shape == (3, len(SPACE_FIELDS) + 1, 32) == (3, emb.seq_len, 32)


def test_history_component_is_not_an_input():
    """obs[12] is the previous quaternion scalar.  A barrier has to be a
    function of the current state, so no token may read it."""
    covered = set()
    for _, s in SPACE_FIELDS:
        covered |= set(range(s.start, s.stop))
    assert 12 not in covered and covered == set(range(12))


def test_bert_cbf_returns_one_scalar_per_state_and_is_deterministic():
    m = _tiny_bert().eval()
    x = torch.randn(6, 13)
    h1, h2 = m(x), m(x)
    assert h1.shape == (6,)
    assert torch.allclose(h1, h2), "dropout left on: h(x) must be a function"


def test_word_embeddings_are_dropped():
    """The 30522x768 token table is dead weight on continuous input."""
    m = _tiny_bert()
    assert m.bert.embeddings.word_embeddings.num_embeddings == 1


def test_freeze_encoder_leaves_only_head_and_projections_trainable():
    from transformers import BertConfig
    from hypercrl.control.bert_cbf import BertCBF
    cfg = BertConfig(vocab_size=8, hidden_size=32, num_hidden_layers=2,
                     num_attention_heads=2, intermediate_size=64,
                     max_position_embeddings=16)
    m = BertCBF(init="random", config=cfg, freeze_encoder=True)
    assert not any(p.requires_grad for p in m.encoder.parameters())
    assert all(p.requires_grad for p in m.head.parameters())


def test_mlp_baseline_has_the_same_interface():
    assert MLPCBF()(torch.randn(5, 13)).shape == (5,)


def test_pretrained_and_config_are_mutually_exclusive():
    from transformers import BertConfig
    from hypercrl.control.bert_cbf import BertCBF
    with pytest.raises(ValueError):
        BertCBF(init="pretrained", config=BertConfig())


# ---------------------------------------------------------------------------
# Descent condition
# ---------------------------------------------------------------------------
def test_descent_picks_the_best_box_vertex():
    """With h = +omega_x the best torque is the one that spins omega_x up, so
    the chosen vertex must have u_x = +1."""
    x_mu, x_std = _norms()
    env = SatDynEnv(**get_task_spec("spaceEnv_conflict", 0).env_kwargs())
    step = make_space_one_step(x_mu, x_std, np.eye(3) * 10.0, B=np.eye(3) * 2.0)
    h_fn = lambda x: x[:, 4]                       # noqa: E731  omega_x channel
    best, u = make_descent_fn(h_fn, step)(torch.zeros(4, 13))
    assert torch.all(u[:, 0] > 0)
    assert best.shape == (4,)


def test_chunking_does_not_change_the_result():
    x_mu, x_std = _norms()
    env = SatDynEnv(**get_task_spec("spaceEnv_conflict", 0).env_kwargs())
    step = make_space_one_step(x_mu, x_std, env.inertia, B=env.B)
    m = _tiny_bert().eval()
    x = torch.randn(9, 13) * 0.1
    whole, _ = make_descent_fn(m, step, max_rows=10_000)(x)
    split, _ = make_descent_fn(m, step, max_rows=16)(x)
    assert torch.allclose(whole, split, atol=1e-6)


def test_box_vertices_are_the_corners_of_the_torque_box():
    assert BOX_VERTICES.shape == (8, 3)
    assert set(BOX_VERTICES.flatten().tolist()) == {-1.0, 1.0}
    assert len({tuple(v.tolist()) for v in BOX_VERTICES}) == 8


# ---------------------------------------------------------------------------
# Analytic barrier exposed as an h_fn
# ---------------------------------------------------------------------------
def test_analytic_h_is_the_same_H_the_filter_uses():
    """Pin make_analytic_h to space_cbf_clf's own H without re-deriving it.

    The components function returns c0 = h_dot + |h_dot|/U*hdd_drift + gamma*H,
    and gamma enters nowhere else, so c0(gamma=1) - c0(gamma=0) == H exactly.
    If this drifts, the "analytic" row of the comparison is scoring some other
    barrier than the one the QP filters on.
    """
    from hypercrl.control.bert_cbf import make_analytic_h
    from hypercrl.envs.space_cbf_clf import make_space_cbf_components

    x_mu, x_std = _norms()
    env = SatDynEnv(**get_task_spec("spaceEnv_conflict", 0).env_kwargs())
    c_one = make_space_cbf_components(x_mu, x_std, env.inertia, gamma=1.0, B=env.B)
    c_nil = make_space_cbf_components(x_mu, x_std, env.inertia, gamma=0.0, B=env.B)

    x = torch.randn(64, 13, generator=torch.Generator().manual_seed(0)) * 0.4
    H_ref = c_one(x)[0] - c_nil(x)[0]
    H_mine = make_analytic_h(x_mu, x_std, composite=True)(x)
    assert torch.allclose(H_mine, H_ref, atol=1e-4), \
        f"max dev {float((H_mine - H_ref).abs().max()):.2e}"


def test_analytic_h_bare_margin_matches_the_env_margin():
    from hypercrl.control.bert_cbf import make_analytic_h
    from scripts.train_bert_cbf import margin_deg_from_norm

    x_mu, x_std = _norms()
    x = torch.randn(32, 13, generator=torch.Generator().manual_seed(1)) * 0.4
    deg = make_analytic_h(x_mu, x_std, composite=False)(x) * (180.0 / np.pi)
    assert torch.allclose(deg, margin_deg_from_norm(x, x_mu, x_std), atol=1e-3)


def test_composite_H_reduces_to_the_margin_at_rest():
    """h_dot = 0 when omega = 0, so the relative-degree-2 lift must vanish."""
    from hypercrl.control.bert_cbf import make_analytic_h
    x_mu, x_std = _norms()
    x = torch.randn(16, 13, generator=torch.Generator().manual_seed(2)) * 0.4
    x = (x * x_std.flatten() + x_mu.flatten())
    x[:, 4:7] = 0.0                                     # omega = 0 in obs space
    x = (x - x_mu.flatten()) / x_std.flatten()
    H = make_analytic_h(x_mu, x_std, composite=True)(x)
    h = make_analytic_h(x_mu, x_std, composite=False)(x)
    assert torch.allclose(H, h, atol=1e-6)
