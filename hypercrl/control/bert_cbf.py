"""A learned control barrier function whose trunk is BERT's encoder.

The analytic certificate in ``hypercrl.envs.space_cbf_clf`` fixes the barrier's
form: h(x) = theta - half_angle, with H(x) = h + |h_dot|*h_dot/(2*u_max) to lift
it to relative degree 2.  That form is exact for one spherical keep-out zone and
has to be rederived by hand for anything else.  This module learns h instead:

    h_theta : R^13  ->  R ,     h > 0 on the safe set, h < 0 inside the KOZ,

with no assumed functional form, trained so that some admissible torque keeps
h from decreasing too fast (the discrete-time CBF condition below).

Why BERT.  The 13-dim observation is not a token sequence, so the pretrained
*word* embeddings are useless here and are dropped.  What is reused is the
encoder: 12 pre-trained transformer blocks (85M parameters, 768 hidden, 12
heads) that read a short sequence of field tokens --- attitude error, body
rate, margin, cone angle, avoid direction --- and let every field attend to
every other.  Whether language pretraining transfers to continuous control
state is an empirical question, not an assumption: ``scripts/train_bert_cbf.py``
takes ``--init {pretrained,random}`` and ``--arch {bert,mlp}`` so the three can
be compared under one training loop.

The token layout is also the extension point.  Adding a second keep-out zone,
or a time-varying one, means appending tokens, not rederiving a Lie derivative.

State layout (collector-normalised, 13-dim) is documented in space_cbf_clf.py.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# Shared with the analytic certificate so the two can never drift apart.
from hypercrl.envs.space_cbf_clf import (
    _BORESIGHT_B,
    _B_NOMINAL,
    _GAMMA,
    _PI,
    _SCALE_OMEGA,
    _SIN_GUARD,
    _U_MAX,
)

HIDDEN = 768          # bert-base-uncased
DT = 0.1              # SatDynEnv.time_per_step

# (name, slice) over the 13-dim observation.  Grouped by meaning, not by
# scalar: a quaternion is one token, not four, so attention operates over
# physical quantities.  obs[12] (qe_0_prev) is history, not state, and is
# excluded -- a barrier must be a function of the current state alone.
SPACE_FIELDS: Tuple[Tuple[str, slice], ...] = (
    ("q_e",        slice(0, 4)),    # error quaternion, scalar-first
    ("omega",      slice(4, 7)),    # body rate / 5 rad/s
    ("margin",     slice(7, 8)),    # theta - half_angle, normalised
    ("theta",      slice(8, 9)),    # angle to the avoid vector, normalised
    ("rel_avoid",  slice(9, 12)),   # (avoid_b - boresight) / |...|
)

# The 8 corners of the torque box [-1, 1]^3.  The CBF condition is checked at
# the best admissible torque; for a control-affine system the optimum of an
# affine function over a box is always a vertex, and one Euler-to-RK4 step is
# close enough to affine in u that the vertices remain the right candidates.
BOX_VERTICES = torch.tensor(
    [[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)],
    dtype=torch.float32,
)


# ---------------------------------------------------------------------------
# Input embedding: 13 numbers -> a short sequence BERT can read
# ---------------------------------------------------------------------------
class StateFieldEmbedding(nn.Module):
    """Project each physical field of the observation to its own token.

    Produces ``(B, 1 + n_fields, 768)``: a learned [CLS] token whose output is
    pooled by the head, followed by one token per field.  Each field gets its
    own projection (a quaternion and a body rate have nothing in common) plus a
    learned field embedding that tells the encoder which quantity it is
    looking at -- the analogue of a position embedding for an unordered set.
    """

    def __init__(self, fields=SPACE_FIELDS, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.fields = tuple(fields)
        self.proj = nn.ModuleList(
            [nn.Linear(s.stop - s.start, hidden) for _, s in self.fields]
        )
        self.field_emb = nn.Parameter(torch.zeros(1, len(self.fields) + 1, hidden))
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        nn.init.normal_(self.field_emb, std=0.02)   # BERT's own init scale
        nn.init.normal_(self.cls, std=0.02)

    @property
    def seq_len(self) -> int:
        return len(self.fields) + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        toks = [p(x[:, s]) for p, (_, s) in zip(self.proj, self.fields)]
        seq = torch.stack(toks, dim=1)                        # (B, n_fields, H)
        seq = torch.cat([self.cls.expand(x.shape[0], -1, -1), seq], dim=1)
        return seq + self.field_emb


# ---------------------------------------------------------------------------
# The barrier
# ---------------------------------------------------------------------------
class BertCBF(nn.Module):
    """h_theta(x): BERT's encoder over field tokens, pooled to one scalar.

    Parameters
    ----------
    init : {"pretrained", "random"}
        Load bert-base-uncased's weights, or the same architecture from
        scratch.  The ablation that says whether language pretraining helps.
    n_layers : int or None
        Keep only the first n encoder blocks.  12 is all of bert-base; 4 is
        usually enough here and trains several times faster.
    freeze_encoder : bool
        Train only the field projections and the head.
    """

    def __init__(self, init: str = "pretrained", n_layers: Optional[int] = None,
                 freeze_encoder: bool = False, model_name: str = "bert-base-uncased",
                 dropout: Optional[float] = 0.0, config=None) -> None:
        super().__init__()
        from transformers import BertConfig, BertModel

        if init not in ("pretrained", "random"):
            raise ValueError(f"init must be pretrained/random, got {init!r}")
        if config is not None and init == "pretrained":
            raise ValueError("config= builds an untrained trunk; pass init='random'")

        if config is not None:          # tests build a tiny trunk, no download
            bert = BertModel(config, add_pooling_layer=False)
        elif init == "pretrained":
            bert = BertModel.from_pretrained(model_name, add_pooling_layer=False)
        else:
            bert = BertModel(BertConfig.from_pretrained(model_name),
                             add_pooling_layer=False)

        if n_layers is not None:
            if not 1 <= n_layers <= len(bert.encoder.layer):
                raise ValueError(f"n_layers must be 1..{len(bert.encoder.layer)}")
            bert.encoder.layer = bert.encoder.layer[:n_layers]
            bert.config.num_hidden_layers = n_layers

        # The 30522-token word embedding is dead weight once the input is a
        # continuous state: inputs_embeds bypasses it entirely.  Replace it
        # with a 1-row stub so it neither trains nor lands in a checkpoint.
        bert.embeddings.word_embeddings = nn.Embedding(1, bert.config.hidden_size)

        if dropout is not None:
            # A barrier is a deterministic certificate; stochastic dropout
            # would make h(x) differ between the descent term and the sign
            # terms within one step.
            for m in bert.modules():
                if isinstance(m, nn.Dropout):
                    m.p = dropout

        self.bert = bert
        self.encoder = bert.encoder          # what the docstring calls "the encoder"
        self.embed = StateFieldEmbedding(hidden=bert.config.hidden_size)
        self.head = nn.Sequential(
            nn.LayerNorm(bert.config.hidden_size),
            nn.Linear(bert.config.hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 13) collector-normalised state -> h: (B,)."""
        seq = self.embed(x)
        out = self.bert(inputs_embeds=seq).last_hidden_state
        return self.head(out[:, 0]).squeeze(-1)


class MLPCBF(nn.Module):
    """Same interface, a plain MLP trunk -- the baseline BertCBF must beat."""

    def __init__(self, state_dim: int = 13, hidden: int = 256, n_layers: int = 4) -> None:
        super().__init__()
        dims = [state_dim] + [hidden] * n_layers
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.LayerNorm(b), nn.GELU()]
        self.net = nn.Sequential(*layers, nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# One-step dynamics, so the descent condition can be checked without a
# hand-derived Lie derivative of h.
# ---------------------------------------------------------------------------
def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product, scalar-first, batched."""
    w1, x1, y1, z1 = a.unbind(dim=-1)
    w2, x2, y2, z2 = b.unbind(dim=-1)
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dim=-1)


def make_space_one_step(
    x_mu: torch.Tensor,
    x_std: torch.Tensor,
    inertia,
    B=_B_NOMINAL,
    dt: float = DT,
) -> Callable:
    """Return step(x_norm, u_raw) -> x_norm', the env's RK4 step in state space.

    Integrates the same system SatDynEnv.step does --- quaternion kinematics,
    Euler's equation, and the avoid vector --- so a barrier trained against
    this map is trained against the plant the filter actually runs on.

    The avoid direction is integrated in the body frame as d(a_b)/dt =
    -omega x a_b, which is what a fixed inertial direction looks like from a
    rotating body.  That removes any need for the absolute attitude or the
    inertial avoid vector, neither of which is in the observation.  The KOZ
    half-angle is held constant across the step (it is a property of the zone,
    not of the state) and recovered as theta - margin.
    """
    I_np = np.array(inertia, dtype=np.float64)
    I_t = torch.tensor(I_np, dtype=torch.float32)
    I_inv_t = torch.tensor(np.linalg.inv(I_np), dtype=torch.float32)
    B_t = torch.tensor(np.asarray(B), dtype=torch.float32)
    bore_t = torch.tensor(_BORESIGHT_B, dtype=torch.float32)
    x_mu_f, x_std_f = x_mu.flatten(), x_std.flatten()

    def deriv(q, omega, av_b, tau, I, Ii):
        omega_q = torch.cat([torch.zeros_like(omega[:, :1]), omega], dim=1)
        q_dot = 0.5 * _quat_mul(q, omega_q)
        Iw = omega @ I.T
        omega_dot = (-torch.cross(omega, Iw, dim=1) + tau) @ Ii.T
        av_dot = -torch.cross(omega, av_b, dim=1)
        return q_dot, omega_dot, av_dot

    def step(x_norm: torch.Tensor, u_raw: torch.Tensor) -> torch.Tensor:
        dev = x_norm.device
        I, Ii, Bm = I_t.to(dev), I_inv_t.to(dev), B_t.to(dev)
        bore = bore_t.to(dev).unsqueeze(0)
        mu, std = x_mu_f.to(dev), x_std_f.to(dev)

        obs = x_norm * std + mu
        q = obs[:, 0:4]
        omega = obs[:, 4:7] * _SCALE_OMEGA
        margin = (obs[:, 7] + 1.0) * (3.0 * _PI / 4.0) - _PI / 2.0
        theta = (obs[:, 8] + 1.0) * (_PI / 2.0)
        rel_av = obs[:, 9:12]

        half_sin = (theta / 2.0).sin().unsqueeze(1)
        av_b = bore + 2.0 * half_sin * rel_av
        av_b = av_b / av_b.norm(dim=1, keepdim=True).clamp(min=1e-9)
        half_angle = theta - margin                      # constant over the step

        tau = u_raw @ Bm.T
        k1 = deriv(q, omega, av_b, tau, I, Ii)
        k2 = deriv(*[a + 0.5 * dt * b for a, b in zip((q, omega, av_b), k1)], tau, I, Ii)
        k3 = deriv(*[a + 0.5 * dt * b for a, b in zip((q, omega, av_b), k2)], tau, I, Ii)
        k4 = deriv(*[a + dt * b for a, b in zip((q, omega, av_b), k3)], tau, I, Ii)
        q_n, omega_n, av_n = [
            a + dt / 6.0 * (b1 + 2 * b2 + 2 * b3 + b4)
            for a, b1, b2, b3, b4 in zip((q, omega, av_b), k1, k2, k3, k4)
        ]

        q_n = q_n / q_n.norm(dim=1, keepdim=True).clamp(min=1e-9)
        av_n = av_n / av_n.norm(dim=1, keepdim=True).clamp(min=1e-9)

        theta_n = (av_n * bore).sum(dim=1).clamp(-1.0, 1.0).acos()
        margin_n = theta_n - half_angle
        rel_n = av_n - bore
        rel_n = rel_n / rel_n.norm(dim=1, keepdim=True).clamp(min=1e-9)

        obs_n = torch.empty_like(obs)
        obs_n[:, 0:4] = q_n
        obs_n[:, 4:7] = omega_n / _SCALE_OMEGA
        obs_n[:, 7] = -1.0 + (margin_n + _PI / 2.0) * 4.0 / (3.0 * _PI)
        obs_n[:, 8] = -1.0 + theta_n * 2.0 / _PI
        obs_n[:, 9:12] = rel_n
        obs_n[:, 12] = q[:, 0]                           # qe_0_prev
        return (obs_n - mu) / std

    return step


def make_descent_fn(
    h_fn: Callable,
    step: Callable,
    gamma: float = _GAMMA,
    dt: float = DT,
    vertices: torch.Tensor = BOX_VERTICES,
    max_rows: int = 2048,
) -> Callable:
    """Best-case discrete-time CBF margin at each state.

    Returns fn(x) -> (best, argmax_u) where

        best(x) = max_{u in vertices} [ h(f(x,u)) - (1 - gamma*dt) * h(x) ].

    best >= 0 means some admissible torque keeps the barrier from decaying
    faster than the class-K rate gamma*h, which is the discrete-time analogue
    of h_dot + gamma*h >= 0 and the condition the runtime QP enforces.
    Training pushes this above a margin; a state where it stays negative is one
    the actuator genuinely cannot save, not a modelling artefact.

    One call evaluates h on ``len(vertices) * B`` states, so ``max_rows`` caps
    how many go through the trunk at once.  Chunking changes nothing about the
    result or the gradient; without it a 4096-state evaluation batch becomes
    32768 BERT sequences and runs the GPU out of memory.
    """
    def descent(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        V = vertices.to(x.device)
        n_v, Bsz = V.shape[0], x.shape[0]
        x_rep = x.repeat_interleave(n_v, dim=0)
        u_rep = V.repeat(Bsz, 1)

        rows = max(max_rows - max_rows % n_v, n_v)   # keep each state whole
        parts = [h_fn(step(x_rep[i:i + rows], u_rep[i:i + rows]))
                 for i in range(0, x_rep.shape[0], rows)]
        h_next = torch.cat(parts).view(Bsz, n_v)

        h_now = torch.cat([h_fn(x[i:i + rows]) for i in range(0, Bsz, rows)])
        cond = h_next - (1.0 - gamma * dt) * h_now.unsqueeze(1)
        best, idx = cond.max(dim=1)
        return best, V[idx]

    return descent


def make_analytic_h(
    x_mu: torch.Tensor,
    x_std: torch.Tensor,
    composite: bool = True,
    u_max_torque: float = _U_MAX,
) -> Callable:
    """The analytic barrier as a plain ``h_fn``, scoreable like a learned one.

    ``space_cbf_clf`` exposes only the affine decomposition (c0, b) of its own
    *continuous-time* condition Hdot + gamma*H = c0 + b.u, which cannot be
    compared with a learned barrier scored on the one-step condition in
    :func:`make_descent_fn`.  And the mismatch is not just "two tests": b is
    proportional to |h_dot| (see ``make_space_cbf_components``), so wherever
    h_dot ~ 0 -- the whole set drifting tangentially to the cone, i.e. most of
    the near-boundary states -- the control term vanishes identically and
    ``c0 + sum|b| >= 0`` degenerates into a claim about the drift alone.  Any
    "the analytic certificate only holds on X% of states" number taken from it
    measures that degeneracy, not the certificate.  Routing this h_fn through
    make_descent_fn instead puts every barrier on one test.

    ``composite=True`` returns H = h + |h_dot|*h_dot/(2*u_max), the
    relative-degree-2 quantity the QP filters on; ``False`` returns the bare
    margin h.  The one-step condition is positively homogeneous in h, so the
    radian scale here versus the O(0.1) scale of a trained h cannot move the
    verdict -- only the sign pattern can.
    """
    mu, std = x_mu.flatten(), x_std.flatten()
    bore_c = torch.tensor(_BORESIGHT_B, dtype=torch.float32)

    def h_fn(x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        obs = x * std.to(dev) + mu.to(dev)
        h = (obs[:, 7] + 1.0) * (3.0 * _PI / 4.0) - _PI / 2.0        # rad
        if not composite:
            return h
        omega = obs[:, 4:7] * _SCALE_OMEGA                            # rad/s
        theta = (obs[:, 8] + 1.0) * (_PI / 2.0)                       # rad
        bore = bore_c.to(dev).unsqueeze(0).expand(x.shape[0], 3)
        av = bore + 2.0 * (theta / 2.0).sin().unsqueeze(1) * obs[:, 9:12]
        av = av / av.norm(dim=1, keepdim=True).clamp(min=1e-9)
        c_perp = torch.cross(bore, av, dim=1)                         # |.| = sin(theta)
        sin_raw = theta.sin()
        h_dot = -(omega * c_perp).sum(dim=1) / sin_raw.clamp(min=_SIN_GUARD)
        h_dot = torch.where(sin_raw > _SIN_GUARD, h_dot, torch.zeros_like(h_dot))
        return h + h_dot.abs() * h_dot / (2.0 * u_max_torque)

    return h_fn
