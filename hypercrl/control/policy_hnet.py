"""Hypernetwork student: the policy's weights are generated per task.

PolicyNet is a plain network, so training it on a new task overwrites the old
ones.  In cl_c6 every no-replay run had 0 s on target on task 0 after task 1,
while the dynamics hypernetwork kept the teacher's memory intact.  Here the
student gets the same protection (von Oswald et al. 2020): a task embedding
goes into a hypernetwork, a whole MLP's weights come out, and an output
regulariser keeps the weights generated for old embeddings fixed.

Separate from policy_net.py on purpose.  PolicyNet and PolicyTrainer are used
unchanged; HnetPolicyTrainer only subclasses PolicyTrainer:
  * the parent constructor is given a 1-unit placeholder network (it builds an
    AdamW over policy.net), then the hypernetwork student replaces it;
  * the regulariser enters through an optimiser wrapper: the parent calls
    optimizer.step() right after loss.backward(), and the wrapper adds
    beta * reg there;
  * the wrapper never sees the per-step task loss, so beta is set from the mean
    task loss of the previous training phase (the value train() returns).

Regulariser strength is chosen by ``policy_reg_mode``:
  * ``"fixed"``   (default) beta = policy_hnet_beta, constant.  This is what the
    cl_grad sweep settled on for the dynamics hypernetwork.
  * ``"share"``   the adaptive RegShareBeta controller.  Kept so old runs can be
    reproduced, but see its saturation warning: with the student, theta starts on
    the old targets, R is ~1e-5, the controller asks for beta ~2e5 and sits on the
    beta_max clamp for the whole run.  Every cl_c7/c8/c9 phnet run was in this
    state, which pinned theta and left only the task embedding free to move.
  * ``"off"``     no protection (the phnet_unprot ablation); also what
    ``--policy-reg-share 0`` selects, whatever the mode.
  * ``"nullspace"`` no regulariser at all: the optimiser update is projected off
    the span the earlier tasks' embeddings feed each hypernet layer, which leaves
    their generated weights unchanged to float32 while the new task keeps every
    orthogonal direction at full learning rate.  Measured in cl_c13 (n=3):
    filtered ``goal_steps`` drift exactly 0.000 and BWT 0.000, with reward
    moving <=7.1e-4 relative -- exact on the metric, not bit-identical.
    ``policy_ns_orth`` > 0 adds the alignment penalty that keeps the new task's
    head input out of the protected span (cl_c13's capacity collapse).  Ported from HyperCEZ; see
    :mod:`hypercrl.control.hnet_nullspace` for why the beta modes cannot work —
    cl_c12 showed beta is a switch between forgetting and not learning, with a
    dead zone at beta=1 that does neither.
"""
from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from hypercrl.control import hnet_nullspace as nsp
from hypercrl.control.policy_net import PolicyNet, PolicyTrainer
from hypercrl.hypercl import HyperNetwork
from hypercrl.hypercl.utils import hnet_regularizer as hreg


class HnetPolicy(nn.Module):
    """MLP student whose weights its own hypernetwork generates per task.

    Its own hypernetwork, not the dynamics one: the two are trained at
    different times on different losses.  The generated MLP has PolicyNet's
    shape (4 × 256, ReLU, linear head) with parameter-free LayerNorm and no
    Dropout.  ``n_tasks`` > 0 makes PolicyTrainer tag every row with its task,
    which forward() uses to pick that task's weights.
    """

    def __init__(self, state_dim: int, action_dim: int, n_tasks: int,
                 hidden_dims: tuple = (256, 256, 256, 256),
                 hnet_arch: tuple = (128, 128), te_dim: int = 10,
                 temb_std: float = 1.0, emb_init: str = "copy",
                 emb_mix: float = None, cbf_embed=None) -> None:
        super().__init__()
        # Frozen trained barrier as extra observation; widens the generated
        # MLP's input layer, so it must be set before target_shapes are built.
        self.cbf_embed = cbf_embed
        self.n_tasks = n_tasks
        self.action_dim = action_dim
        self.temb_std = temb_std
        if emb_init not in ("copy", "random"):
            raise ValueError(f"emb_init must be copy/random, got {emb_init!r}")
        self.emb_init = emb_init
        if emb_mix is not None and not 0.0 <= float(emb_mix) <= 1.0:
            raise ValueError(f"emb_mix must be in [0, 1], got {emb_mix!r}")
        # None = use emb_init; else the weight on the previous task's embedding,
        # so 1.0 == "copy" and 0.0 == "random" and it overrides emb_init.
        self.emb_mix = None if emb_mix is None else float(emb_mix)
        cbf_w = cbf_embed.width if cbf_embed is not None else 0
        dims = [state_dim + cbf_w, *hidden_dims, action_dim]
        shapes = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            shapes += [[d_out, d_in], [d_out]]
        self.hnet = HyperNetwork(shapes, layers=list(hnet_arch), te_dim=te_dim,
                                 activation_fn=nn.ReLU(), verbose=False)
        for W in self.hnet.theta:          # same init as the dynamics hnet
            if W.ndimension() == 1:
                nn.init.constant_(W, 0)
            else:
                nn.init.xavier_uniform_(W)
        # Output heads scaled so the generated MLP starts Kaiming-like.
        self.hnet.apply_hyperfan_init(temb_var=temb_std ** 2)

    @property
    def num_tasks_seen(self) -> int:
        return self.hnet._num_tasks

    def add_task(self, task_id: int) -> None:
        """New embedding for task_id.

        ``emb_init="copy"`` starts it from the previous task's, so the new task
        begins at the last skill instead of a random network; the old embedding
        itself stays untouched.

        ``emb_init="random"`` keeps the freshly drawn embedding.  This is
        **required** by ``policy_reg_mode="nullspace"``: a copied embedding is
        identical to the protected one, so the new task's hypernet activations
        coincide with the protected task's and lie entirely inside its protected
        span — the projection then removes every theta update and the free
        direction fraction is 0.000 (measured), leaving only the embedding able
        to move.  With a fresh embedding it is ~0.73.
        """
        if task_id < self.hnet._num_tasks:
            return
        self.hnet.add_task(task_id, self.temb_std)
        emb = self.hnet.get_task_emb(task_id)
        emb.data = emb.data.to(next(iter(self.hnet.theta)).device)
        if task_id == 0:
            return
        if self.emb_mix is not None:
            # alpha * e_prev + (1 - alpha) * e_random, renormalised by
            # sqrt(alpha^2 + (1-alpha)^2) so the mix keeps the norm the two
            # endpoints have.  Without that, alpha = 0.5 would shrink the
            # embedding to 0.71x and confound "how warm the start is" with
            # "how big the hypernet's input is" -- the hyperfan output init was
            # scaled for temb_std, so the generated weights' scale depends on it.
            a = self.emb_mix
            with torch.no_grad():
                mixed = a * self.hnet.get_task_emb(task_id - 1) + (1.0 - a) * emb
                emb.copy_(mixed / ((a ** 2 + (1.0 - a) ** 2) ** 0.5))
        elif self.emb_init == "copy":
            with torch.no_grad():
                emb.copy_(self.hnet.get_task_emb(task_id - 1))

    def _mlp(self, x: torch.Tensor, W) -> torch.Tensor:
        for i in range(0, len(W) - 2, 2):
            x = F.relu(F.layer_norm(F.linear(x, W[i], W[i + 1]), (W[i].shape[0],)))
        return F.linear(x, W[-2], W[-1])

    def forward(self, x: torch.Tensor, task_id=None) -> torch.Tensor:
        if task_id is None:
            raise ValueError("HnetPolicy requires task_id")
        if self.cbf_embed is not None:
            x = torch.cat([x, self.cbf_embed(x)], dim=1)
        if torch.is_tensor(task_id) and task_id.dim() == 2:   # one-hot rows
            ids = task_id.argmax(dim=1)
            tasks = ids.unique().tolist()
            if len(tasks) == 1:
                return self._mlp(x, self.hnet.forward(task_id=tasks[0]))
            out = x.new_zeros(x.shape[0], self.action_dim)
            for j in tasks:
                idx = (ids == j).nonzero(as_tuple=True)[0]
                out = out.index_copy(0, idx, self._mlp(x[idx], self.hnet.forward(task_id=j)))
            return out
        return self._mlp(x, self.hnet.forward(task_id=int(task_id)))


class _FixedBeta:
    """Constant regulariser weight, with RegShareBeta's interface."""

    def __init__(self, beta: float) -> None:
        self.beta = beta

    def reset(self, task_id) -> None:
        pass

    def update(self, task_id, loss_task, reg_raw) -> float:
        return self.beta


class _RegularisedStep:
    """Optimiser wrapper: adds the output regulariser, or projects the update.

    PolicyTrainer.train() runs zero_grad → loss.backward → clip → step.  At
    step() the task gradients are in place; the regulariser's are added on top,
    the total is clipped again, then the real optimiser steps.

    In ``nullspace`` mode there is no regulariser at all.  Instead theta's
    **cumulative** deviation from the task boundary is projected off the
    protected tasks' span after the real optimiser has stepped — after, because
    Adam's per-coordinate rescaling would move a projected gradient back out of
    the free subspace, and cumulative because projecting per-step increments
    lets float32 residuals random-walk out of it (see hnet_nullspace).
    """

    def __init__(self, trainer: "HnetPolicyTrainer", optimizer) -> None:
        self.trainer = trainer
        self.optimizer = optimizer
        self.param_groups = optimizer.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        t = self.trainer
        if t._targets is not None and t.reg_ctrl is not None:
            reg = hreg.calc_fix_target_reg(t.policy.hnet, t._task_id, targets=t._targets)
            beta = (t.reg_ctrl.update(t._task_id, t._phase_loss, reg.item())
                    if t._phase_loss else t.reg_ctrl.beta)
            (beta * reg).backward()
            torch.nn.utils.clip_grad_norm_(t.policy.parameters(), 0.5)
            t._log_reg(reg.item(), beta)
        if t._orth_lambda and t._bases is not None:
            # cl_c13: free_direction_frac fell 0.99 -> ~0.35 inside every task, so
            # most of the head gradient was projected away by the end of it.  Push
            # the new task's head input back out of the protected span.
            pen = nsp.protected_alignment_penalty(t.policy.hnet, t._bases, t._task_id)
            (t._orth_lambda * pen).backward()
            torch.nn.utils.clip_grad_norm_(t.policy.parameters(), 0.5)
            t._last_orth_pen = float(pen.detach())
        self.optimizer.step()
        if t._bases is None:
            return
        with torch.no_grad():
            theta = list(t.policy.hnet.theta)
            deltas = [p.detach() - a for p, a in zip(theta, t._anchor)]
            nsp.project_updates_(deltas, t._bases)
            for p, a, d in zip(theta, t._anchor, deltas):
                p.copy_(a + d)
        t._log_nullspace()


class HnetPolicyTrainer(PolicyTrainer):
    """PolicyTrainer for an HnetPolicy, adding the forgetting protection.

    Call begin_task(task_id) at the start of every task.  How beta is chosen is
    set by ``policy_reg_mode`` (fixed / share / off) — see the module docstring.
    ``policy_reg_share`` of 0 or None still means "no protection", so the
    existing phnet_unprot arm is unchanged.
    """

    def __init__(self, policy: HnetPolicy, hparams, cbf_fn=None, clf_fn=None) -> None:
        # The parent builds its AdamW over policy.net; give it a placeholder.
        super().__init__(PolicyNet(1, 1, hidden_dims=(), dropout=0.0), hparams,
                         cbf_fn=cbf_fn, clf_fn=clf_fn)
        self.policy = policy
        self.n_tasks = policy.n_tasks
        self.optimizer = None                     # per task, see begin_task
        self.lr = (getattr(hparams, "policy_hnet_lr", None)
                   or getattr(hparams, "policy_lr", 1e-4))
        share = getattr(hparams, "policy_reg_share", 0.8)
        mode = getattr(hparams, "policy_reg_mode", None) or "fixed"
        if not share:        # --policy-reg-share 0 keeps meaning "no protection"
            mode = "off"
        if mode not in ("fixed", "share", "off", "nullspace"):
            raise ValueError(
                f"policy_reg_mode must be fixed/share/off/nullspace, got {mode!r}")
        self.reg_mode = mode
        self.reg_share = share
        self.reg_beta_init = getattr(hparams, "policy_hnet_beta", 0.05)
        self.reg_ctrl = None
        self._targets = None
        self._bases = None        # null-space mode only; see hnet_nullspace
        self._anchor = None       # theta at the task boundary (null-space mode)
        # Weight on the alignment penalty that keeps the new task's head input out
        # of the protected span.  0 reproduces cl_c13 exactly.
        self._orth_lambda = float(getattr(hparams, "policy_ns_orth", 0.0) or 0.0)
        self._last_orth_pen = None
        if (mode == "nullspace" and self.policy.emb_mix is not None
                and self.policy.emb_mix >= 0.99):
            logging.getLogger(__name__).warning(
                "policy_reg_mode=nullspace with emb_mix=%.3g: a fully copied "
                "embedding lies inside the protected span, so free theta capacity "
                "is ~0 and only the task embedding can move (cl_c9's frozen-theta "
                "regime, which never learned a conflicting task).",
                self.policy.emb_mix)
        if (mode == "nullspace" and self.policy.emb_mix is None
                and self.policy.emb_init != "random"):
            # A copied embedding leaves the new task zero free theta capacity.
            logging.getLogger(__name__).warning(
                "policy_reg_mode=nullspace forces emb_init='random' (was %r): a "
                "copied embedding sits inside the protected span, so every theta "
                "update would be projected away.", self.policy.emb_init)
            self.policy.emb_init = "random"
        self._task_id = 0
        self._phase_loss = None   # mean task loss of the last train() phase
        self._writer = None

    def begin_task(self, task_id: int) -> None:
        """Freeze the old tasks' generated weights as targets; add task_id.

        Only theta and the new task's embedding are optimised, so the old
        embeddings never move.
        """
        # Local: hypercrl.tools imports hypercrl.control (import cycle).
        from hypercrl.tools.reg_share import RegShareBeta

        hnet = self.policy.hnet
        self._task_id = task_id
        nullspace = self.reg_mode == "nullspace"
        # Null-space mode protects exactly, so it needs no output targets.
        self._targets = (None if nullspace or task_id == 0
                         else hreg.get_current_targets(task_id, hnet))
        self.policy.add_task(task_id)
        self.optimizer = _RegularisedStep(
            self, torch.optim.Adam(list(hnet.theta) + [hnet.get_task_emb(task_id)], lr=self.lr))
        if task_id == 0 or self.reg_mode == "off":
            self.reg_ctrl = None
        elif nullspace:
            self.reg_ctrl = None
        elif self.reg_mode == "share":
            self.reg_ctrl = RegShareBeta(self.reg_share, self.reg_beta_init,
                                         name="policy hnet")
        else:
            self.reg_ctrl = _FixedBeta(self.reg_beta_init)
        # Bases are a function of theta and the protected embeddings, and the
        # projection is what holds those fixed, so building once per task is exact.
        self._bases = (nsp.build_nullspace_bases(hnet, range(task_id))
                       if nullspace and task_id > 0 else None)
        # theta at the task boundary: the projection is applied to the deviation
        # from here, so float32 residuals cannot accumulate (see hnet_nullspace).
        self._anchor = ([t.detach().clone() for t in hnet.theta]
                        if self._bases is not None else None)

    def train(self, dataset, writer=None, sample_weights=None, task_id=0) -> float:
        if self.optimizer is None:
            raise RuntimeError("HnetPolicyTrainer: call begin_task(task_id) first")
        self._writer = writer
        mean_loss = super().train(dataset, writer=writer, sample_weights=sample_weights,
                                  task_id=task_id)
        if mean_loss:
            self._phase_loss = mean_loss    # carries into the next task's first phase
        return mean_loss

    def _log_nullspace(self) -> None:
        """Track the remaining free capacity — the cost null-space mode pays."""
        if self._writer is None or self._bases is None or (self._step + 1) % 200:
            return
        self._writer.add_scalar(
            "policy_hnet/free_direction_frac",
            nsp.free_direction_fraction(self.policy.hnet, self._bases, self._task_id),
            self._step + 1)
        self._writer.add_scalar("policy_hnet/protected_rank",
                                float(self._bases[-1].shape[0]), self._step + 1)
        if self._last_orth_pen is not None:
            self._writer.add_scalar("policy_hnet/orth_penalty",
                                    self._last_orth_pen, self._step + 1)

    def _log_reg(self, reg: float, beta: float) -> None:
        if self._writer is None or (self._step + 1) % 200:
            return
        reg_w = beta * reg
        L = self._phase_loss or 0.0
        self._writer.add_scalar("policy_hnet/loss_reg", reg_w, self._step + 1)
        self._writer.add_scalar("policy_hnet/loss_task_phase", L, self._step + 1)
        self._writer.add_scalar("policy_hnet/reg_share", reg_w / max(L + reg_w, 1e-12),
                                self._step + 1)
        self._writer.add_scalar("policy_hnet/beta", beta, self._step + 1)
