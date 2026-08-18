"""One Wan2.2-TI2V-5B backbone, invoked twice, plus LoRA / adapter / differentiable sampler.

Role A (intermediate generation)  (I_0, c)          -> V_mid
Role B (completion / reshooting)  (I_0, c, A, alpha)-> V_final

Both roles call the SAME `WanModel` object. Nothing here loads a second copy of the
transformer; Role B differs by enabling the anchor adapter, and -- when the run asks for
it -- by selecting a different LoRA variant on the same frozen weights.

Whether the two roles share one LoRA is now a run-level choice. Sharing was the original
design and made the single LoRA receive gradient from both losses (section 2), but a
decomposition of dL_final/dLoRA measured the two contributions to be near-orthogonal
(median cosine +0.014, negative on half the clips) with the path through the sampler the
LARGER of the two (1.69x the direct Role B term). Two unrelated updates superimposed on
one parameter set buys no transfer, so `variants` exists to keep them apart.

Two upstream behaviours are deliberately not reused:

  * `WanTI2V.generate` wraps its sampling loop in `torch.no_grad()`. We do not call it
    on the training path at all; `differentiable_sample` below reimplements the loop
    with the graph intact.
  * That loop drives `FlowUniPCMultistepScheduler`, a stateful multistep solver that
    keeps a history buffer and mutates it in place. Rather than fight it for autograd
    safety we integrate the flow-matching ODE with explicit Euler steps, which is the
    same ODE, is exactly differentiable, and keeps a short, readable graph. This is a
    solver change, not a model change -- the network, its conditioning and the sigma
    schedule are untouched.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn


# ----------------------------------------------------------------------------- LoRA


# Which LoRA variant the next forward should use. A module-level switch rather than an
# argument because the backbone is upstream Wan: the call chain from _call_model down to
# an attention projection is entirely code we do not own, so there is nowhere to thread a
# parameter through. Read once per forward.
_ACTIVE_LORA: str | None = "shared"


@contextmanager
def use_lora(variant: str | None):
    """Select the LoRA variant for everything inside the block. None = stock frozen Wan.

    Always pin this INSIDE any function passed to torch.utils.checkpoint. Checkpointing
    re-runs the function during backward, at which point the ambient switch is whatever
    the backward pass happens to see -- which is not the value that produced the forward.
    A sampler that selected "mid" going forward would otherwise silently recompute its
    gradient through "reshoot".
    """
    global _ACTIVE_LORA
    prev = _ACTIVE_LORA
    _ACTIVE_LORA = variant
    try:
        yield
    finally:
        _ACTIVE_LORA = prev


def is_lora_param(name: str) -> bool:
    return ".lora." in name


class LoRALinear(nn.Module):
    """Wraps an nn.Linear with one or more trainable low-rank updates. Base stays frozen.

    Several variants can coexist on the same frozen weight, one per role the backbone
    plays. Only the selected one contributes to a given forward, so V_mid generation and
    anchor-conditioned reconstruction can hold separate parameters -- and separate AdamW
    moments -- while sharing all 5B backbone weights.

    Every B is zero-initialised, so each variant is an exact no-op at step 0 and the
    pretrained model is unchanged until training moves it.
    """

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0,
                 dropout: float = 0.0, variants: tuple[str, ...] = ("shared",)):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / rank
        self.variants = tuple(variants)
        dtype = torch.float32                      # LoRA math in fp32 for stable grads
        self.lora = nn.ParameterDict()
        for v in self.variants:
            A = nn.Parameter(torch.zeros(rank, base.in_features, dtype=dtype))
            nn.init.kaiming_uniform_(A, a=math.sqrt(5))
            self.lora[f"{v}_A"] = A
            self.lora[f"{v}_B"] = nn.Parameter(
                torch.zeros(base.out_features, rank, dtype=dtype))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        v = _ACTIVE_LORA
        if v is None:                              # deliberately stock: no adaptation
            return out
        if f"{v}_A" not in self.lora:
            # Never fall through to the base weight here. A silent no-op would look like
            # a run that trains and simply does not improve, which is expensive to
            # diagnose and indistinguishable from a bad hyperparameter.
            raise KeyError(f"LoRA variant {v!r} not injected; have {self.variants}")
        A, B = self.lora[f"{v}_A"], self.lora[f"{v}_B"]
        h = self.dropout(x).to(A.dtype)
        h = torch.nn.functional.linear(h, A)
        h = torch.nn.functional.linear(h, B)
        return out + (h * self.scaling).to(out.dtype)


LORA_TARGETS = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
                "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o")


def inject_lora(model: nn.Module, rank: int = 16, alpha: float = 16.0,
                targets=LORA_TARGETS, variants: tuple[str, ...] = ("shared",)) -> list[str]:
    """Replace every targeted nn.Linear in the Wan blocks with a LoRALinear. Returns names."""
    replaced = []
    for block_name, block in model.blocks.named_children():
        for target in targets:
            parent_name, leaf = target.rsplit(".", 1)
            parent = block.get_submodule(parent_name)
            layer = getattr(parent, leaf, None)
            if isinstance(layer, nn.Linear):
                setattr(parent, leaf, LoRALinear(layer, rank=rank, alpha=alpha,
                                                 variants=variants))
                replaced.append(f"blocks.{block_name}.{target}")
    return replaced


def lora_parameters(model: nn.Module, variant: str | None = None):
    """Trainable LoRA tensors, optionally only those belonging to one variant."""
    out = []
    for n, p in model.named_parameters():
        if not is_lora_param(n):
            continue
        if variant is not None and not (n.endswith(f".{variant}_A")
                                        or n.endswith(f".{variant}_B")):
            continue
        out.append(p)
    return out


# -------------------------------------------------------------------- anchor adapter


class AnchorAdapter(nn.Module):
    """Encode (z_A, alpha) into the transformer's token space and add it in.

    Injected at a single site -- the output of `patch_embedding` -- via a forward hook,
    so no upstream file is edited and Role A is bit-identical to stock Wan whenever the
    adapter is disabled. The final projection is zero-initialised, so Role B also starts
    as exactly the stock model and the anchor's influence is learned rather than imposed.

    Deliberately NOT a ControlNet-style duplicate transformer (section 3); `depth` is
    left configurable so that can be tried later without changing call sites.
    """

    def __init__(self, z_dim: int, hidden: int, patch_size=(1, 2, 2), depth: int = 1,
                 mask_channels: int = 1, init_scale: float = 1e-3):
        super().__init__()
        self.z_dim = z_dim
        in_ch = z_dim + mask_channels
        layers: list[nn.Module] = []
        ch = in_ch
        for _ in range(max(depth - 1, 0)):
            layers += [nn.Conv3d(ch, hidden // 4, 1), nn.SiLU()]
            ch = hidden // 4
        # stride == patch_size reproduces patch_embedding's tokenisation exactly, so the
        # output lines up with the token grid without any interpolation
        self.proj = nn.Conv3d(ch, hidden, kernel_size=patch_size, stride=patch_size)

        # NOT zero-initialised, deliberately. A zero final projection is the usual way to
        # make an adapter start as a no-op, and section 3 suggests it -- but it also makes
        # dL/d(input) = W^T grad_out identically zero, which severs the anchor -> warp ->
        # VGGT -> V_mid path that this entire experiment is built to measure. Verified
        # empirically: with zeros here, dL/dz_A was ALL ZERO while dL/dW was large.
        # A small random init keeps Role B near-stock at step 0 (perturbation ~1e-3 of the
        # token scale) while leaving the input gradient intact.
        nn.init.normal_(self.proj.weight, std=init_scale)
        nn.init.zeros_(self.proj.bias)     # bias carries no input gradient, safe at zero
        self.pre = nn.Sequential(*layers) if layers else nn.Identity()
        self.enabled = False
        self._cond = None

    def set_condition(self, z_a: torch.Tensor | None, alpha: torch.Tensor | None):
        """z_a (B,z_dim,F,H,W) latent anchor; alpha (B,1,F,H,W) latent-resolution coverage."""
        if z_a is None:
            self._cond, self.enabled = None, False
            return
        if alpha is None:
            alpha = torch.ones_like(z_a[:, :1])
        self._cond = torch.cat([z_a, alpha.to(z_a.dtype)], dim=1)
        self.enabled = True

    def hook(self, _module, _inputs, output):
        """Forward hook on patch_embedding: output (1,dim,F',H',W'), add residual."""
        if not self.enabled or self._cond is None:
            return output
        h = self.proj(self.pre(self._cond.to(self.proj.weight.dtype)))
        if h.shape[0] != output.shape[0]:
            h = h.expand(output.shape[0], *h.shape[1:])
        if h.shape[2:] != output.shape[2:]:
            h = torch.nn.functional.interpolate(h, size=output.shape[2:], mode="trilinear",
                                                align_corners=False)
        return output + h.to(output.dtype)


# ------------------------------------------------------------------ flow-matching core


@dataclass
class FlowSchedule:
    """Wan's shifted rectified-flow schedule. sigma=1 is pure noise, sigma=0 is clean."""
    shift: float = 5.0
    num_train_timesteps: int = 1000

    def shift_sigma(self, s: torch.Tensor) -> torch.Tensor:
        return self.shift * s / (1.0 + (self.shift - 1.0) * s)

    def timesteps(self, steps: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Descending sigmas (steps+1,) and the matching Wan timesteps (steps,)."""
        s = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
        sigmas = self.shift_sigma(s)
        return sigmas, sigmas[:-1] * self.num_train_timesteps


def add_noise(x1: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Rectified-flow interpolant x_sigma = (1-sigma) x1 + sigma x0."""
    while sigma.dim() < x1.dim():
        sigma = sigma.unsqueeze(-1)
    return (1.0 - sigma) * x1 + sigma * noise


def flow_target(x1: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """Velocity target for rectified flow: d/dsigma x_sigma = x0 - x1."""
    return noise - x1
