"""Tests for the frozen barrier used as extra policy observation.

The load-bearing one is test_exact_retention_survives_the_extra_observation:
if the features move an old task's behaviour, cl_c13's BWT = 0.000 stops
meaning anything and the whole arm is uninterpretable.
"""
import os
from types import SimpleNamespace

import pytest
import torch

from hypercrl.control.bert_cbf import MLPCBF
from hypercrl.control.cbf_embed import CbfEmbedder
from hypercrl.control.policy_hnet import HnetPolicy, HnetPolicyTrainer
from hypercrl.control.policy_net import PolicyNet

REAL_CKPT = "/home/schmijo/Documents/Workspace/SafeStuff/runs/bert_cbf/bert_pre/cbf.pt"


@pytest.fixture
def mlp_ckpt(tmp_path):
    """A tiny mlp-arch checkpoint: no transformers, no download, fast."""
    torch.manual_seed(0)
    m = MLPCBF(state_dim=13, hidden=32, n_layers=2)
    p = tmp_path / "cbf.pt"
    torch.save({"model": m.state_dict(), "args": {"arch": "mlp"}}, p)
    return str(p)


def test_width_is_projection_plus_h(mlp_ckpt):
    e = CbfEmbedder(mlp_ckpt, proj_dim=8)
    assert e.width == 9
    out = e(torch.randn(5, 13))
    assert out.shape == (5, 9)


def test_last_column_is_the_barrier_value(mlp_ckpt):
    """h must be passed through untouched, not projected."""
    e = CbfEmbedder(mlp_ckpt, proj_dim=4)
    x = torch.randn(6, 13)
    out = e(x)
    with torch.no_grad():
        h = e.trunk(x)
    assert torch.allclose(out[:, -1], h, atol=1e-6)


def test_trunk_is_frozen_and_stays_in_eval(mlp_ckpt):
    e = CbfEmbedder(mlp_ckpt)
    assert not any(p.requires_grad for p in e.trunk.parameters())
    e.train(True)                         # policy switching to train mode
    assert not e.trunk.training, "barrier must not start tracking policy batches"


def test_projection_frozen_by_default_and_trainable_on_request(mlp_ckpt):
    assert not any(p.requires_grad for p in CbfEmbedder(mlp_ckpt).proj.parameters())
    assert all(p.requires_grad
               for p in CbfEmbedder(mlp_ckpt, trainable=True).proj.parameters())


def test_frozen_embedder_passes_no_gradient_to_the_policy_loss(mlp_ckpt):
    """Frozen means frozen: no grad reaches the barrier from the policy's loss."""
    e = CbfEmbedder(mlp_ckpt, proj_dim=6)
    pol = PolicyNet(13, 3, hidden_dims=(16,), dropout=0.0, cbf_embed=e)
    pol(torch.randn(4, 13)).pow(2).sum().backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0.0
               for p in e.parameters())


def test_policynet_input_widens_by_exactly_the_feature_count(mlp_ckpt):
    base = PolicyNet(13, 3, hidden_dims=(16,), dropout=0.0)
    e = CbfEmbedder(mlp_ckpt, proj_dim=16)
    aug = PolicyNet(13, 3, hidden_dims=(16,), dropout=0.0, cbf_embed=e)
    assert aug.net[0].in_features == base.net[0].in_features + e.width


def test_hnetpolicy_generates_a_wider_input_layer(mlp_ckpt):
    e = CbfEmbedder(mlp_ckpt, proj_dim=16)
    p = HnetPolicy(13, 3, n_tasks=2, hidden_dims=(32, 32), hnet_arch=(24, 24),
                   te_dim=8, cbf_embed=e)
    p.add_task(0)
    W = p.hnet.forward(task_id=0)
    assert W[0].shape[1] == 13 + e.width, W[0].shape
    assert p(torch.randn(4, 13), task_id=0).shape == (4, 3)


def test_features_are_deterministic(mlp_ckpt):
    """A barrier is a certificate; the same state must give the same features."""
    e = CbfEmbedder(mlp_ckpt)
    x = torch.randn(8, 13)
    assert torch.equal(e(x), e(x))


def _drift(cbf_embed, iters=60):
    from torch.utils.data import TensorDataset
    torch.manual_seed(0)
    pol = HnetPolicy(13, 3, n_tasks=3, hidden_dims=(32, 32), hnet_arch=(24, 24),
                     te_dim=8, cbf_embed=cbf_embed)
    hp = SimpleNamespace(device="cpu", policy_train_iters=iters, policy_bs=8,
                         policy_lr=1e-3, policy_reg_share=0.8,
                         policy_reg_mode="nullspace", policy_hnet_beta=0.05)
    t = HnetPolicyTrainer(pol, hp)

    def data(sign):
        x = torch.randn(256, 13)
        return TensorDataset(x, sign * x[:, :3], x)

    t.begin_task(0)
    ds, w = t._make_policy_train_set(data(+1.0), None, 0)
    t.train(ds, sample_weights=w, task_id=0)
    tgt = [q.detach().clone() for q in pol.hnet.forward(task_id=0)]
    t.begin_task(1)
    ds, w = t._make_policy_train_set(data(-1.0), None, 1)
    t.train(ds, sample_weights=w, task_id=1)
    return sum(float(((a - b) ** 2).sum())
               for a, b in zip(pol.hnet.forward(task_id=0), tgt))


def test_exact_retention_survives_the_extra_observation(mlp_ckpt):
    """The whole arm is only interpretable if BWT = 0.000 still holds."""
    d = _drift(CbfEmbedder(mlp_ckpt, proj_dim=16))
    assert d < 1e-6, f"cbf features broke null-space retention: {d:.3e}"


@pytest.mark.skipif(not os.path.exists(REAL_CKPT), reason="no trained bert checkpoint")
def test_the_real_bert_checkpoint_loads_and_embeds():
    e = CbfEmbedder(REAL_CKPT, proj_dim=16)
    assert e.arch == "bert"
    assert e.width == 17
    out = e(torch.randn(3, 13))
    assert out.shape == (3, 17) and torch.isfinite(out).all()
