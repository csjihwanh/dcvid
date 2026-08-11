"""The shared-backbone pipeline: load once, invoke twice, keep the graph intact."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

WAN_REPO = Path("/home/jovyan/data-1/csjihwanh/scam/Wan2.2")
if str(WAN_REPO) not in sys.path:
    sys.path.insert(0, str(WAN_REPO))

import wan  # noqa: E402
from wan.configs import WAN_CONFIGS  # noqa: E402

from .wan_backbone import (  # noqa: E402
    AnchorAdapter,
    FlowSchedule,
    add_noise,
    flow_target,
    inject_lora,
    lora_parameters,
)

DEFAULT_CKPT = WAN_REPO / "weights/Wan2.2-TI2V-5B"


class ReshootPipeline(nn.Module):
    """Wan2.2-TI2V-5B held once, with a shared LoRA and a Role-B-only anchor adapter."""

    def __init__(self, ckpt_dir=DEFAULT_CKPT, device="cuda", lora_rank=16, lora_alpha=16.0,
                 adapter_depth=1, t5_cpu=True, dtype=torch.bfloat16):
        super().__init__()
        self.device = torch.device(device)
        self.cfg = WAN_CONFIGS["ti2v-5B"]
        self.dtype = dtype

        # WanTI2V owns the transformer, the VAE and the T5 encoder. One instance only.
        self.wan = wan.WanTI2V(
            config=self.cfg, checkpoint_dir=str(ckpt_dir), device_id=(self.device.index if self.device.index is not None else 0),
            rank=0, t5_fsdp=False, dit_fsdp=False, use_sp=False, t5_cpu=t5_cpu,
            convert_model_dtype=True,
        )
        self.model = self.wan.model
        self.vae = self.wan.vae
        self.text_encoder = self.wan.text_encoder

        # everything frozen, then LoRA + adapter added back as the only trainables
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.n_base_params = sum(p.numel() for p in self.model.parameters())

        self.lora_names = inject_lora(self.model, rank=lora_rank, alpha=lora_alpha)
        self.model.to(self.device)

        z_dim = self.vae.model.z_dim
        self.adapter = AnchorAdapter(z_dim=z_dim, hidden=self.cfg.dim,
                                     patch_size=tuple(self.cfg.patch_size),
                                     depth=adapter_depth).to(self.device)
        self._hook = self.model.patch_embedding.register_forward_hook(self.adapter.hook)

        self.schedule = FlowSchedule(shift=self.cfg.sample_shift,
                                     num_train_timesteps=self.cfg.num_train_timesteps)
        self.vae_stride = tuple(self.cfg.vae_stride)
        self.patch_size = tuple(self.cfg.patch_size)

    # ------------------------------------------------------------------ bookkeeping

    def parameter_report(self) -> dict:
        lora = lora_parameters(self.model)
        adapt = list(self.adapter.parameters())
        vae_n = sum(p.numel() for p in self.vae.model.parameters())
        total_trainable = sum(p.numel() for p in self.trainable_parameters())
        frozen = self.n_base_params + vae_n
        return {
            "wan_transformer_total": self.n_base_params,
            "wan_vae_total": vae_n,
            "frozen_total": frozen,
            "lora_params": sum(p.numel() for p in lora),
            "lora_tensors": len(lora),
            "lora_sites": len(self.lora_names),
            "adapter_params": sum(p.numel() for p in adapt),
            "trainable_total": total_trainable,
            "trainable_pct_of_backbone": 100.0 * total_trainable / max(frozen, 1),
        }

    def trainable_parameters(self, include_adapter: bool = True):
        params = list(lora_parameters(self.model))
        if include_adapter:
            params += list(self.adapter.parameters())
        return params

    # ------------------------------------------------------------------ conditioning

    def encode_text(self, prompts: list[str]) -> list[torch.Tensor]:
        """T5 context. Text is frozen conditioning and carries no gradient we need."""
        with torch.no_grad():
            self.text_encoder.model.to(self.device)
            ctx = self.text_encoder(prompts, self.device)
        return [c.to(self.device) for c in ctx]

    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        """(T,3,H,W) in [0,1] -> latent (z,F',H',W').

        NOT wrapped in no_grad on purpose (section 3): the VAE parameters are frozen but
        gradient must reach its *input*, which is how the anchor's loss gets back to the
        renderer and from there to V_mid.
        """
        x = (video.permute(1, 0, 2, 3) * 2.0 - 1.0).to(self.device, self.dtype)
        return self.vae.encode([x])[0]

    def decode_latent(self, z: torch.Tensor) -> torch.Tensor:
        """latent -> (T,3,H,W) in [0,1], differentiable."""
        out = self.vae.decode([z.to(self.dtype)])[0]
        return (out.permute(1, 0, 2, 3) + 1.0) * 0.5

    def latent_shape(self, frames: int, height: int, width: int):
        return (self.vae.model.z_dim,
                (frames - 1) // self.vae_stride[0] + 1,
                height // self.vae_stride[1],
                width // self.vae_stride[2])

    def seq_len(self, latent_shape) -> int:
        _, f, h, w = latent_shape
        return int(f * h * w // (self.patch_size[1] * self.patch_size[2]))

    # ------------------------------------------------------------------ model call

    def _call_model(self, latent, timestep_scalar, context, seq_len, first_mask):
        """One transformer evaluation with Wan's per-token timestep modulation.

        `first_mask` is Wan's mask2: zero on latent frame 0 so the clean conditioning
        frame is presented at t=0 while the rest of the clip sits at t.
        """
        ts = (first_mask[0][:, ::2, ::2] * timestep_scalar).flatten()
        ts = torch.cat([ts, ts.new_ones(seq_len - ts.size(0)) * timestep_scalar])
        # The ODE is integrated in fp32 for stable accumulation across steps while the
        # backbone runs bf16. Upstream reconciles the two with autocast, which is what
        # makes an fp32 latent legal against bf16 weights; it is an autograd-transparent
        # context (unlike the no_grad it is bundled with upstream, which we drop).
        model_dtype = self.model.patch_embedding.weight.dtype
        with torch.amp.autocast("cuda", dtype=model_dtype):
            out = self.model([latent], t=ts.unsqueeze(0).float(),
                             context=context, seq_len=seq_len)[0]
        return out.float()

    @staticmethod
    def first_frame_mask(latent: torch.Tensor) -> torch.Tensor:
        m = torch.ones_like(latent)
        m[:, 0] = 0.0
        return m

    # ------------------------------------------------------------------ Role A / B

    def differentiable_sample(self, image_latent, context, latent_shape, steps=4,
                              guide_scale=1.0, context_null=None, seed=0,
                              checkpoint_steps=True) -> torch.Tensor:
        """V_mid latent by explicit-Euler flow matching, with the graph retained.

        No no_grad, no inference_mode, no .detach(), no numpy. Every step is a plain
        tensor op, so d(latent_out)/d(LoRA) is a real path.
        """
        gen = torch.Generator(device=self.device).manual_seed(seed)
        latent = torch.randn(*latent_shape, device=self.device, dtype=torch.float32,
                             generator=gen)
        mask = self.first_frame_mask(latent)
        # frame 0 is pinned to the encoded conditioning image, exactly as upstream does
        latent = (1.0 - mask) * image_latent + mask * latent

        sigmas, timesteps = self.schedule.timesteps(steps, self.device)
        seq = self.seq_len(latent_shape)

        for i in range(steps):
            t_scalar = timesteps[i]

            def step_fn(lat, t_scalar=t_scalar):
                v = self._call_model(lat, t_scalar, context, seq, mask)
                if guide_scale != 1.0 and context_null is not None:
                    v_u = self._call_model(lat, t_scalar, context_null, seq, mask)
                    v = v_u + guide_scale * (v - v_u)
                return v

            if checkpoint_steps and torch.is_grad_enabled():
                velocity = torch.utils.checkpoint.checkpoint(step_fn, latent,
                                                             use_reentrant=False)
            else:
                velocity = step_fn(latent)

            dsigma = (sigmas[i + 1] - sigmas[i]).to(latent.dtype)
            latent = latent + dsigma * velocity.to(latent.dtype)
            latent = (1.0 - mask) * image_latent + mask * latent

        return latent

    def flow_loss(self, clean_latent, context, seed=0, anchor=None, anchor_alpha=None,
                  sigma=None) -> tuple[torch.Tensor, dict]:
        """Wan's native rectified-flow objective on a single sampled sigma.

        `anchor` switches the model into Role B: the adapter is enabled for this call
        only, so Role A stays bit-identical to stock Wan.
        """
        self.adapter.set_condition(anchor, anchor_alpha)
        try:
            gen = torch.Generator(device=self.device).manual_seed(seed)
            noise = torch.randn(clean_latent.shape, device=self.device,
                                dtype=torch.float32, generator=gen)
            if sigma is None:
                s = torch.rand(1, device=self.device, generator=gen)
                sigma = self.schedule.shift_sigma(s)
            sigma = sigma.to(self.device).float().view(1)

            x_sigma = add_noise(clean_latent.float(), noise, sigma)
            target = flow_target(clean_latent.float(), noise)

            mask = self.first_frame_mask(x_sigma)
            x_sigma = (1.0 - mask) * clean_latent.float() + mask * x_sigma

            seq = self.seq_len(tuple(clean_latent.shape))
            t_scalar = sigma[0] * self.schedule.num_train_timesteps
            pred = self._call_model(x_sigma, t_scalar, context, seq, mask)

            # frame 0 is given clean, so it carries no training signal
            valid = mask
            loss = (((pred.float() - target) ** 2) * valid).sum() / valid.sum().clamp(min=1)
            return loss, {"sigma": float(sigma[0]), "timestep": float(t_scalar)}
        finally:
            self.adapter.set_condition(None, None)
