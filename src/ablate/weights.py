"""Weight orthogonalization ("baking" a direction or subspace into the model).

Runtime hooks are ideal for search, but for a shippable model we fold the
projection directly into every weight matrix that writes to the residual stream,
so the model can *never* express the subspace ``span(Q)`` and no hook is needed:

    W_out  <-  (I - QᵀQ) W_out            (attention / MLP output projections)
    E      <-  E (I - QᵀQ)                 (token embeddings, per row)

``Q`` is an orthonormal basis ``(k, D)``; ``k == 1`` is single-direction baking.
Supports both ``nn.Linear`` (Llama/Mistral/Qwen/SmolLM/Pythia) and GPT-2's
``Conv1D`` (weight stored transposed).
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn

from . import utils
from .subspace import as_basis, orthonormalize


@torch.no_grad()
def _orthogonalize_module(module: nn.Module, Q: torch.Tensor, alpha: float = 1.0) -> None:
    """Remove ``alpha`` times the ``span(Q)`` part of a residual-writing module's output."""
    W = module.weight.data
    Qd = Q.to(dtype=W.dtype, device=W.device)  # (k, D)

    if utils.is_conv1d(module):
        # GPT-2 Conv1D: y = x @ W, W is (in, out=D). Output dim is dim 1.
        # W <- W (I - QᵀQ) = W - (W Qᵀ) Q
        module.weight.data = W - alpha * ((W @ Qd.T) @ Qd)
    else:
        # nn.Linear: y = W x (+ b), W is (out=D, in). Output dim is dim 0.
        # W <- (I - QᵀQ) W = W - Qᵀ (Q W)
        module.weight.data = W - alpha * (Qd.T @ (Qd @ W))

    bias = getattr(module, "bias", None)
    if bias is not None:
        b = bias.data
        bq = Qd.to(b.dtype)
        bias.data = b - alpha * (bq.T @ (bq @ b))


@torch.no_grad()
def _orthogonalize_embedding(emb: nn.Embedding, Q: torch.Tensor, alpha: float = 1.0) -> None:
    W = emb.weight.data  # (vocab, D): each row is a residual vector
    Qd = Q.to(dtype=W.dtype, device=W.device)
    emb.weight.data = W - alpha * ((W @ Qd.T) @ Qd)


@torch.no_grad()
def bake_subspace(model: nn.Module, basis: torch.Tensor, include_embedding: bool = True, config=None) -> None:
    """Permanently orthogonalize ``model``'s weights against ``span(basis)``.

    Without ``config`` every layer is edited at full strength. With one, only the
    layers in its range are edited, scaled by its ``alpha`` (the embedding only when
    the range starts at layer 0).

    Mutates ``model`` in place. ``basis`` may be a ``(D,)`` direction or a
    ``(k, D)`` basis; it is orthonormalized defensively.
    """
    Q = orthonormalize(as_basis(basis))
    if Q.shape[0] == 0:
        return
    layers = utils.get_decoder_layers(model)
    alpha = 1.0 if config is None else config.alpha
    rng = range(len(layers)) if config is None else config.layer_range(len(layers))
    writers = [w for i in rng for w in utils.get_residual_writers(layers[i])]   # raises before any edit
    if include_embedding and rng.start == 0:
        _orthogonalize_embedding(utils.get_embedding(model), Q, alpha)
    for writer in writers:
        _orthogonalize_module(writer, Q, alpha)


class WeightEditor:
    """Try weight edits and undo them exactly, so a search can score the very
    weights that will be shipped.

    Keeps a CPU copy of every editable tensor (about a quarter of the model).
    """

    def __init__(self, model: nn.Module):
        self.model = model
        mods = [utils.get_embedding(model)]
        for layer in utils.get_decoder_layers(model):
            mods += utils.get_residual_writers(layer)
        self._mods = mods
        self._orig = [(m.weight.data.to("cpu", copy=True),
                       None if getattr(m, "bias", None) is None else m.bias.data.to("cpu", copy=True)) for m in mods]
        self.base_logits = {}     # benign-prompt logits of the unedited model, filled by evaluate()

    @torch.no_grad()
    def restore(self) -> None:
        for m, (w, b) in zip(self._mods, self._orig):
            m.weight.data.copy_(w)
            if b is not None:
                m.bias.data.copy_(b)

    @contextmanager
    def applied(self, basis: torch.Tensor, config):
        try:
            bake_subspace(self.model, basis, config=config)
            yield self
        finally:
            self.restore()


# Backward-compatible single-direction alias.
def bake_direction(model: nn.Module, direction: torch.Tensor, include_embedding: bool = True) -> None:
    bake_subspace(model, direction, include_embedding)
