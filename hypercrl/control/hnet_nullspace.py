"""Null-space projection of hypernetwork updates: exact retention, free plasticity.

Ported from HyperCEZ (``algorl/backends/jax/nn/hypercez/nullspace.py``, JAX/flax)
to this project's PyTorch unchunked ``HyperNetwork``.

Why this exists
---------------
cl_c9 / cl_c11 / cl_c12 mapped the output regulariser end to end and found it is
not a stability-plasticity dial but a **switch between two failure modes**:
beta <= 0.05 learns a conflicting task and forgets task 0 completely; beta >= 10
keeps task 0 perfectly and never learns anything new; beta = 1 manages neither.
Both effects are monotone, so no beta gives both and there is nothing to find in
between.

Null-space projection sidesteps the trade instead of tuning it.  A previous task
``j`` reaches an unchunked hypernetwork through exactly one frozen input -- its
embedding ``e_j`` -- so every hypernet layer sees exactly **one** activation
vector per previous task.  Folding the bias in as a constant input, a linear
layer's output for task ``j`` changes by ``[x_j, 1] . [dW; db]``.  Remove the
part of the update lying in ``span{[x_j, 1]}`` and that layer's output for task
``j`` is unchanged -- hence every downstream activation, hence task ``j``'s
generated weights, **exactly**.  No regulariser, no beta, and the current task
keeps every direction orthogonal to that span at the full learning rate.

The price is capacity, not accuracy: the protected span grows by at most one
rank per task, so the free subspace shrinks as tasks accumulate.  With this
project's policy hypernetwork (te_dim 10 -> two 128-unit layers -> heads) two
protected tasks occupy rank <= 2 of 11 / 129 / 129 dimensions, so there is
ample room.  :func:`free_direction_fraction` reports when that stops being true.

Three implementation points that are easy to get wrong
------------------------------------------------------
* The projection applies to the optimiser **update**, after Adam, not to the
  gradient.  Adam's per-coordinate rescaling would move a projected gradient
  straight back out of the free subspace.
* Project the **cumulative** deviation from theta at the task boundary, not each
  step's increment.  The two are identical in exact arithmetic (projection is
  linear) but not in float32: projecting increments leaves an O(eps) residual
  along the protected span every step, and those residuals random-walk.  Measured
  at the real 26M-parameter scale, incremental drift in the protected task's
  generated weights grows 3.6e-7 (30 steps) -> 1.8e-6 (300) -> 2.9e-6 (1000),
  while the cumulative form stays flat at ~3e-7 and is also slightly faster.
* The bases stay valid for the whole task.  They are a function of theta and the
  protected embeddings, and the projection is exactly what keeps those
  activations fixed, so they are built once at the task boundary.

Retention is therefore exact to float32, not exact in principle: expect ~3e-7 on
the protected tasks' generated weights, against 3.7e-1 for the beta=0.05
regulariser on the same toy problem.

Assumes the unchunked :class:`~hypercrl.hypercl.hyper_model.HyperNetwork`:
bias terms on, no dropout, no batchnorm in the hypernet trunk, and a single task
embedding as the only task-dependent input.  :func:`build_nullspace_bases`
checks all of this and raises rather than silently protecting nothing.
"""
from __future__ import annotations

from typing import Iterable, List, Optional

import torch
import torch.nn.functional as F


def _check_supported(hnet) -> None:
    """Fail loudly on a hypernetwork this projection would silently mis-handle."""
    if not getattr(hnet, "_use_bias", True):
        raise NotImplementedError(
            "null-space projection expects bias terms (theta as [W, b] pairs)")
    if getattr(hnet, "_dropout", None) is not None:
        raise NotImplementedError(
            "dropout in the hypernet trunk makes the protected activations "
            "stochastic, so the projection would not hold them fixed")
    if getattr(hnet, "_use_batch_norm", False):
        raise NotImplementedError("batchnorm in the hypernet trunk is not supported")
    if getattr(hnet, "requires_ext_input", False):
        raise NotImplementedError(
            "a chunked hypernetwork feeds one activation per (task, chunk), so a "
            "task's span is no longer rank 1; use the regulariser instead")
    if getattr(hnet, "_noise_dim", -1) != -1:
        raise NotImplementedError("input noise makes the protected activations stochastic")
    if getattr(hnet, "_temb_std", -1) != -1:
        raise NotImplementedError(
            "task-embedding noise (temb_std) perturbs e_j at every forward, so a "
            "task's input is not a fixed vector")
    if len(hnet.theta) % 2:
        raise RuntimeError(f"expected [W, b] pairs, got {len(hnet.theta)} tensors")


def hypernetwork_layer_inputs(hnet, task_ids: Iterable[int]) -> List[torch.Tensor]:
    """The activation each hypernet layer receives, per task.

    Returns one ``(n_tasks, in_dim)`` tensor per ``[W, b]`` pair of
    ``hnet.theta``, mirroring :meth:`HyperNetwork.forward`: the first pair sees
    the task embedding, each later trunk pair sees the previous pair's
    activation, and **every** output head sees the final trunk activation.
    """
    _check_supported(hnet)
    theta = list(hnet.theta)
    n_pairs = len(theta) // 2
    n_trunk = len(hnet._hidden_dims) // 2
    ids = [int(t) for t in task_ids]
    per_layer: List[List[torch.Tensor]] = [[] for _ in range(n_pairs)]

    with torch.no_grad():
        for task in ids:
            h = hnet.get_task_emb(task).detach().reshape(1, -1)
            for p in range(n_trunk):
                per_layer[p].append(h.squeeze(0).clone())
                h = F.linear(h, theta[2 * p], theta[2 * p + 1])
                if hnet._act_fn is not None:
                    h = hnet._act_fn(h)
            for p in range(n_trunk, n_pairs):      # all heads read the same h
                per_layer[p].append(h.squeeze(0).clone())
    return [torch.stack(rows) for rows in per_layer]


def _row_basis(inputs: torch.Tensor, rel_tol: float) -> torch.Tensor:
    """Orthonormal rows spanning ``{[x_j, 1]}``; shape ``(rank, in_dim + 1)``.

    The SVD runs in float64 because the bases decide what is protected exactly.
    """
    aug = torch.cat(
        [inputs.double(), torch.ones(inputs.shape[0], 1, dtype=torch.float64,
                                     device=inputs.device)], dim=1)
    _, s, vh = torch.linalg.svd(aug, full_matrices=False)
    keep = s > rel_tol * s.max()
    return vh[keep].to(inputs.dtype)


def build_nullspace_bases(hnet, protected_task_ids: Iterable[int],
                          rel_tol: float = 1e-6) -> Optional[List[torch.Tensor]]:
    """Bases of the activations the protected tasks feed each hypernet layer.

    ``None`` when there is nothing to protect (task 0).  One ``(rank, in_dim+1)``
    tensor per ``[W, b]`` pair, in ``hnet.theta`` order.
    """
    ids = sorted({int(t) for t in protected_task_ids})
    if not ids:
        return None
    return [_row_basis(x, rel_tol) for x in hypernetwork_layer_inputs(hnet, ids)]


@torch.no_grad()
def project_updates_(deltas: List[torch.Tensor],
                     bases: List[torch.Tensor]) -> List[torch.Tensor]:
    """Strip the protected directions out of a theta update, in place.

    ``deltas`` is a flat list matching ``hnet.theta``.  For each pair, the update
    is treated as the augmented matrix ``U = [dW | db]`` of shape
    ``(out, in + 1)`` -- task ``j``'s output change is ``U @ [x_j; 1]`` -- and
    every row of ``U`` is projected off ``span(basis)``.
    """
    if len(deltas) != 2 * len(bases):
        raise ValueError(f"{len(deltas)} update tensors for {len(bases)} layer bases")
    for p, basis in enumerate(bases):
        if basis.numel() == 0:
            continue
        dW, db = deltas[2 * p], deltas[2 * p + 1]
        U = torch.cat([dW, db.reshape(-1, 1)], dim=1)
        U -= (U @ basis.T) @ basis
        dW.copy_(U[:, :-1])
        db.copy_(U[:, -1])
    return deltas


@torch.no_grad()
def free_direction_fraction(hnet, bases: List[torch.Tensor], task_id: int) -> float:
    """Share of the current task's head input lying outside the protected span.

    1.0 means the heads can still move this task's generated weights in any
    direction; near 0 means the hypernetwork has run out of room for it, which
    is the capacity limit this method trades the beta trade-off for.
    """
    head_input = hypernetwork_layer_inputs(hnet, [task_id])[-1][0].double()
    aug = torch.cat([head_input, torch.ones(1, dtype=torch.float64,
                                            device=head_input.device)])
    basis = bases[-1].double()
    residual = aug - basis.T @ (basis @ aug)
    return float(residual.norm() / aug.norm())


def _head_input(hnet, task_id: int) -> torch.Tensor:
    """The current task's head activation, **differentiable** in theta and e_t.

    Same trunk walk as :func:`hypernetwork_layer_inputs`, without ``no_grad``
    and without detaching the embedding, so a penalty built on it can move both.
    """
    theta = list(hnet.theta)
    n_trunk = len(hnet._hidden_dims) // 2
    h = hnet.get_task_emb(task_id).reshape(1, -1)
    for p in range(n_trunk):
        h = F.linear(h, theta[2 * p], theta[2 * p + 1])
        if hnet._act_fn is not None:
            h = hnet._act_fn(h)
    return h.squeeze(0)


def protected_alignment_penalty(hnet, bases, task_id: int) -> torch.Tensor:
    """Squared share of the new task's head input lying *inside* the protected span.

    Equals ``1 - free_direction_fraction**2``, but differentiable, so minimising
    it rotates the new task's head input out of the protected span.

    Why this exists
    ---------------
    cl_c13 showed the capacity cost is **not** the static one the module
    docstring assumed.  ``free_direction_frac`` started at 0.986-0.994 with a
    fresh embedding and fell to **0.29-0.44 by the end of every task, in all 3
    seeds** -- so by then 60-70% of the head gradient was being projected away.
    The projection holds the *protected* tasks' activations fixed, but nothing
    stops the *new* task's activations from rotating toward them as its own
    embedding trains.  That is the leading candidate for cl_c13's weak
    plasticity (diag t1 4.1 vs beta=0.05's 63.5), with
    Spearman(free_frac_end, diag reward) = +0.60 over n=6 -- suggestive only.

    Retention is untouched by this term: it only steers where the *new* task
    sits, and the projection afterwards still removes anything that would move
    an old task's generated weights.
    """
    x = _head_input(hnet, task_id)
    aug = torch.cat([x, x.new_ones(1)])
    basis = bases[-1].to(aug.dtype)
    inside = basis.T @ (basis @ aug)
    return (inside @ inside) / (aug @ aug).clamp_min(1e-12)
