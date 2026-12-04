"""A trained barrier network, frozen, as extra policy input.

The policy sees only the 13-dim state today.  The filter that corrects it knows
much more: how close the keep-out zone is, and whether any torque can still
avoid it.  This module hands a compressed form of that knowledge to the policy
*as observation*, without letting it enforce anything -- the external QP filter
and the learned-intervention metric are untouched, unlike the CBF safety head
that lived inside ``PolicyNet.forward`` until 2026-07-15 (commit 3177bc0) and
was removed for making safety architectural rather than learned.

Why the *learned* barrier and not the analytic one
--------------------------------------------------
``SpaceAttitudeCBF.__init__`` does ``self._B = env.B``: the analytic filter holds
the ground-truth actuator matrix.  Feeding features derived from it into the
policy would leak exactly what the policy has to learn under thruster faults and
would invalidate the conflict-task result rather than improve it.  A barrier
trained from data (``scripts/train_bert_cbf.py``) carries no ``env.B``, so it is
the only sound source for these features.

What comes out
--------------
``width = proj_dim + 1`` columns, appended to the state:
  * ``proj_dim`` a projection of the pooled representation -- for BertCBF the
    CLS token over the field tokens (attitude error, body rate, margin, cone
    angle, avoid direction), which the barrier's own head reduces to one scalar
    and otherwise throws away;
  * ``1``        the barrier value h(x) itself.

The projection is **frozen by default**, and that is load-bearing rather than
lazy.  It is one tensor shared by every task, so a *trainable* projection shifts
the input distribution of tasks already learned.  Null-space projection would
still hold their generated weights exact, but their behaviour would change
anyway, because the features they read moved -- so cl_c13's BWT = 0.000 would
stop meaning anything.  Frozen, the features are a fixed function of the state
and exact retention survives.  ``trainable=True`` is available for the
non-null-space arms and warns.
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

_LOG = logging.getLogger(__name__)


class CbfEmbedder(nn.Module):
    """Frozen trained barrier -> (proj_dim + 1) state features.

    Parameters
    ----------
    ckpt_path : str
        A checkpoint from ``scripts/train_bert_cbf.py``: ``{"model", "args"}``.
        The architecture is rebuilt from the stored args, so bert/mlp and the
        layer count do not have to be repeated here.
    proj_dim : int
        Width of the pooled-representation projection.  16 keeps the appended
        block the same order as the 13-dim state instead of swamping it.
    trainable : bool
        Train the projection.  Breaks exact retention (see module docstring).
    """

    def __init__(self, ckpt_path: str, proj_dim: int = 16,
                 trainable: bool = False, device=None) -> None:
        super().__init__()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not (isinstance(ck, dict) and "model" in ck):
            raise ValueError(f"{ckpt_path}: expected a dict with a 'model' key")
        args = ck.get("args", {}) or {}
        if hasattr(args, "__dict__"):
            args = vars(args)
        arch = args.get("arch", "bert")
        self.arch = arch

        # Geometry comes from the saved weights, not from args: a checkpoint
        # whose args omit (or disagree with) hidden/n_layers would otherwise
        # rebuild the wrong shapes, and load_state_dict(strict=False) does not
        # forgive a size mismatch -- it raises.
        sd = ck["model"]

        # Local import: transformers is only needed for the bert arch.
        from hypercrl.control.bert_cbf import BertCBF, MLPCBF
        if arch == "bert":
            idx = [int(k.split("bert.encoder.layer.")[1].split(".")[0])
                   for k in sd if k.startswith("bert.encoder.layer.")]
            n_layers = (max(idx) + 1) if idx else args.get("n_layers", 4)
            # Build the config locally instead of BertConfig.from_pretrained:
            # that call reaches HuggingFace and took **1084 s** on a warm cache
            # here, and would hang or fail outright on a host without outbound
            # network.  Every dimension is recoverable from the checkpoint, so
            # the trunk is rebuilt offline and byte-identical in shape.
            from transformers import BertConfig
            hid = sd["bert.encoder.layer.0.attention.self.query.weight"].shape[0]
            inter = sd["bert.encoder.layer.0.intermediate.dense.weight"].shape[0]
            vocab = sd["bert.embeddings.word_embeddings.weight"].shape[0]
            pos = sd["bert.embeddings.position_embeddings.weight"].shape[0]
            typ = sd["bert.embeddings.token_type_embeddings.weight"].shape[0]
            cfg = BertConfig(
                vocab_size=vocab, hidden_size=hid, num_hidden_layers=n_layers,
                num_attention_heads=max(1, hid // 64), intermediate_size=inter,
                max_position_embeddings=pos, type_vocab_size=typ,
            )
            trunk = BertCBF(init="random", n_layers=n_layers, config=cfg)
            hidden = trunk.bert.config.hidden_size
        elif arch == "mlp":
            lin = sorted(int(k.split(".")[1]) for k in sd
                         if k.startswith("net.") and k.endswith(".weight")
                         and sd[k].dim() == 2)
            if lin:
                hidden = sd[f"net.{lin[0]}.weight"].shape[0]
                n_layers = len(lin) - 1          # the last Linear is the head
            else:
                hidden, n_layers = 256, 4
            trunk = MLPCBF(state_dim=sd[f"net.{lin[0]}.weight"].shape[1] if lin else 13,
                           hidden=hidden, n_layers=n_layers)
        else:
            raise ValueError(f"unknown arch {arch!r} in {ckpt_path}")

        missing, unexpected = trunk.load_state_dict(sd, strict=False)
        if missing or unexpected:
            _LOG.warning("CbfEmbedder %s: %d missing / %d unexpected keys",
                         ckpt_path, len(missing), len(unexpected))
        trunk.eval()
        for p in trunk.parameters():
            p.requires_grad_(False)
        self.trunk = trunk
        self.hidden = hidden
        self.proj_dim = int(proj_dim)

        self.proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, self.proj_dim))
        if not trainable:
            for p in self.proj.parameters():
                p.requires_grad_(False)
        else:
            _LOG.warning(
                "CbfEmbedder(trainable=True): the projection is shared across "
                "tasks, so training it shifts earlier tasks' inputs and exact "
                "retention stops holding even under null-space projection.")
        self.trainable = bool(trainable)
        if device is not None:
            self.to(device)

    @property
    def width(self) -> int:
        """Columns this appends to the state."""
        return self.proj_dim + 1

    def train(self, mode: bool = True):
        """Keep the barrier in eval mode whatever the policy does.

        A barrier is a deterministic certificate; the trunk's norm layers must
        not start tracking the policy's batches.
        """
        super().train(mode)
        self.trunk.eval()
        return self

    @torch.no_grad()
    def _pooled(self, x: torch.Tensor):
        """(pooled representation, h) for a (B, 13) normalised state."""
        if self.arch == "bert":
            seq = self.trunk.embed(x)
            out = self.trunk.bert(inputs_embeds=seq).last_hidden_state
            pooled = out[:, 0]                       # CLS over the field tokens
            h = self.trunk.head(pooled).squeeze(-1)
        else:
            pooled = self.trunk.net[:-1](x)
            h = self.trunk.net[-1](pooled).squeeze(-1)
        return pooled, h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 13) normalised state -> (B, proj_dim + 1) features."""
        pooled, h = self._pooled(x)
        feats = self.proj(pooled)
        if not self.trainable:
            feats = feats.detach()
        return torch.cat([feats, h.unsqueeze(-1)], dim=1)
