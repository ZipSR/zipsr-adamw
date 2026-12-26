# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""RLVR trainer and optimizer integrations (TRL SFT/GRPO and verl)."""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn as nn

from ..core.grouping_policy import is_moe_router_param_name, is_ssm_fp32_param_name
from ..core.runtime_hooks import (
    StagedParamTags,
    get_expert_pager_cls,
    get_staged_param_tags,
    stage_param_tags,
)
from ..distributed.pager import CPUOffloadZipSR
from ..grouping import (
    _CONV_MODULES,
    _DIRECT_EMBED_PARAM_TOKENS,
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    _build_groups_from_named_params,
    _is_conv_param_name,
    _is_norm_param_name,
    _name_matches_patterns,
    is_1d_norm_module,
    is_embedding_module,
    is_moe_grouped_tensor,
    match_exempt_cautious_names,
)
from ..losses.chunked_ce import chunked_per_token_logps_and_entropy
from ..optim import ZipSRAdamW
from ..runtime.builder import build_zipsr_adamw
from .trainers import compute_chunked_ce_loss, resolve_base_and_lm_head


@dataclass
class ZipSRTRLConfig:
    """Optimizer and chunked-loss knobs forwarded to TRL trainer subclasses."""

    mode: str | None = None
    use_cautious: bool | None = None
    cautious_2d_only: bool = True
    emb_state_fp32: bool = False
    emb_state_mode: str | None = None
    preset: str | None = None
    state_format: str = "auto"
    use_chunked_ce: bool = True
    chunk_size: int = 2048
    cpu_offload: bool = False
    expert_paged: bool | None = None
    page_mode: Literal["states_only", "weights_and_states"] = "states_only"
    hot_cache_experts: int = 0
    zipsr_kwargs: dict[str, Any] = field(default_factory=dict)


def _create_zipsr_optimizer_for_trainer(trainer: Any, cfg: ZipSRTRLConfig) -> Any:
    if getattr(trainer, "optimizer", None) is None:
        args = getattr(trainer, "args", None)
        lr = float(getattr(args, "learning_rate", 2e-5))
        weight_decay = float(getattr(args, "weight_decay", 0.01))
        beta1 = float(getattr(args, "adam_beta1", 0.9))
        beta2 = float(getattr(args, "adam_beta2", 0.999))
        eps = float(getattr(args, "adam_epsilon", 1e-8))
        grad_accum = int(getattr(args, "gradient_accumulation_steps", 1))
        bundle = build_zipsr_adamw(
            trainer.model,
            lr=lr,
            weight_decay=weight_decay,
            betas=(beta1, beta2),
            eps=eps,
            mode=cfg.mode,
            use_cautious=cfg.use_cautious,
            cautious_2d_only=cfg.cautious_2d_only,
            emb_state_fp32=cfg.emb_state_fp32,
            emb_state_mode=cfg.emb_state_mode,
            preset=cfg.preset,
            state_format=cfg.state_format,
            grad_accum=grad_accum,
            create_step_controller=False,
            **dict(cfg.zipsr_kwargs),
        )
        opt: Any = bundle.optimizer
        if cfg.cpu_offload:
            use_paged = (
                bool(cfg.expert_paged)
                if cfg.expert_paged is not None
                else bool(opt.expert_chunked_3d)
            )
            if use_paged:
                opt = get_expert_pager_cls()(
                    opt,
                    model=trainer.model,
                    page_mode=cfg.page_mode,
                    hot_cache_experts=int(cfg.hot_cache_experts),
                )
            else:
                opt = CPUOffloadZipSR(opt)
        trainer.optimizer = opt
    return trainer.optimizer


def make_zipsr_sft_trainer_cls(base_cls: type[Any]) -> type[Any]:
    """Create a `ZipSRSFTTrainer` subclass bound to `base_cls` (real `trl.SFTTrainer` or stub)."""

    class _ZipSRSFTTrainer(base_cls):
        """Drop-in TRL `SFTTrainer` pairing `build_zipsr_adamw` + `chunked_linear_cross_entropy`.

        Avoids deprecated TRL v2.0.0 `compute_loss_func` and rejects conflicting
        `args.use_liger_kernel=True` when ZipSR chunked CE is enabled.
        """

        def __init__(
            self,
            *args: Any,
            zipsr_config: ZipSRTRLConfig | None = None,
            **kwargs: Any,
        ) -> None:
            self._zipsr_cfg = zipsr_config or ZipSRTRLConfig()
            train_args = kwargs.get("args")
            if train_args is None and len(args) >= 2:
                train_args = args[1]
            if self._zipsr_cfg.use_chunked_ce and bool(
                getattr(train_args, "use_liger_kernel", False)
            ):
                raise ValueError(
                    "ZipSRSFTTrainer with use_chunked_ce=True cannot be combined with "
                    "deprecated args.use_liger_kernel=True; set use_liger_kernel=False."
                )
            if kwargs.get("compute_loss_func") is not None:
                warnings.warn(
                    "ZipSRSFTTrainer overrides compute_loss() directly instead of deprecated "
                    "TRL v2 compute_loss_func; consider removing compute_loss_func.",
                    UserWarning,
                    stacklevel=2,
                )
            super().__init__(*args, **kwargs)

        def create_optimizer(self) -> Any:
            return _create_zipsr_optimizer_for_trainer(self, self._zipsr_cfg)

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            if self._zipsr_cfg.use_chunked_ce and not return_outputs and "labels" in inputs:
                loss = compute_chunked_ce_loss(
                    model,
                    inputs,
                    chunk_size=self._zipsr_cfg.chunk_size,
                    num_items_in_batch=num_items_in_batch,
                )
                if loss is not None:
                    return loss
            return super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )

    _ZipSRSFTTrainer.__name__ = "ZipSRSFTTrainer"
    _ZipSRSFTTrainer.__qualname__ = "ZipSRSFTTrainer"
    return _ZipSRSFTTrainer


def make_zipsr_grpo_trainer_cls(base_cls: type[Any]) -> type[Any]:
    """Create a `ZipSRGRPOTrainer` subclass bound to `base_cls` (real `trl.GRPOTrainer` or stub)."""

    class _ZipSRGRPOTrainer(base_cls):
        """Drop-in TRL `GRPOTrainer` pairing `build_zipsr_adamw` + `chunked_per_token_logps_and_entropy`."""

        def __init__(
            self,
            *args: Any,
            zipsr_config: ZipSRTRLConfig | None = None,
            **kwargs: Any,
        ) -> None:
            self._zipsr_cfg = zipsr_config or ZipSRTRLConfig()
            super().__init__(*args, **kwargs)

        def create_optimizer(self) -> Any:
            return _create_zipsr_optimizer_for_trainer(self, self._zipsr_cfg)

        def _get_per_token_logps_and_entropies(
            self,
            model: Any,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None,
            logits_to_keep: int,
            batch_size: int | None = None,
            compute_entropy: bool = False,
            pixel_values: Any = None,
            image_grid_thw: Any = None,
            num_images: Any = None,
            pixel_attention_mask: Any = None,
            image_sizes: Any = None,
            token_type_ids: Any = None,
            mm_token_type_ids: Any = None,
            sampling_mask: Any = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            if (
                not self._zipsr_cfg.use_chunked_ce
                or sampling_mask is not None
                or pixel_values is not None
                or image_grid_thw is not None
                or num_images is not None
                or pixel_attention_mask is not None
                or image_sizes is not None
                or mm_token_type_ids is not None
            ):
                return super()._get_per_token_logps_and_entropies(
                    model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size=batch_size,
                    compute_entropy=compute_entropy,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    num_images=num_images,
                    pixel_attention_mask=pixel_attention_mask,
                    image_sizes=image_sizes,
                    token_type_ids=token_type_ids,
                    mm_token_type_ids=mm_token_type_ids,
                    sampling_mask=sampling_mask,
                )

            resolved = resolve_base_and_lm_head(model)
            if resolved is None:
                return super()._get_per_token_logps_and_entropies(
                    model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size=batch_size,
                    compute_entropy=compute_entropy,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    num_images=num_images,
                    pixel_attention_mask=pixel_attention_mask,
                    image_sizes=image_sizes,
                    token_type_ids=token_type_ids,
                    mm_token_type_ids=mm_token_type_ids,
                    sampling_mask=sampling_mask,
                )

            if logits_to_keep is not None and int(logits_to_keep) >= int(input_ids.shape[1]):
                raise ValueError(
                    f"logits_to_keep={int(logits_to_keep)} must be strictly less than "
                    f"input_ids seq len={int(input_ids.shape[1])} to prevent causal self-prediction leakage."
                )
            backbone, lm_head = resolved
            temperature = float(getattr(self, "temperature", 1.0))
            mb_size = (
                int(batch_size)
                if batch_size is not None and int(batch_size) > 0
                else int(input_ids.shape[0])
            )
            all_logps: list[torch.Tensor] = []
            all_ents: list[torch.Tensor] = []
            for start in range(0, int(input_ids.shape[0]), mb_size):
                end = min(start + mb_size, int(input_ids.shape[0]))
                fwd_kw: dict[str, Any] = {
                    "input_ids": input_ids[start:end],
                    "use_cache": False,
                }
                if attention_mask is not None:
                    fwd_kw["attention_mask"] = attention_mask[start:end]
                if token_type_ids is not None:
                    fwd_kw["token_type_ids"] = token_type_ids[start:end]
                out = backbone(**fwd_kw)
                hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                target_ids = input_ids[start:end]
                logps, ent = chunked_per_token_logps_and_entropy(
                    hidden,
                    lm_head.weight,
                    target_ids,
                    lm_head_bias=getattr(lm_head, "bias", None),
                    logits_to_keep=int(logits_to_keep),
                    shift_inputs=True,
                    temperature=temperature,
                    compute_entropy=bool(compute_entropy),
                    chunk_size=self._zipsr_cfg.chunk_size,
                )
                all_logps.append(logps)
                if compute_entropy and ent is not None:
                    all_ents.append(ent)

            logps_cat = torch.cat(all_logps, dim=0)
            ent_cat = torch.cat(all_ents, dim=0) if compute_entropy else None
            return logps_cat, ent_cat

    _ZipSRGRPOTrainer.__name__ = "ZipSRGRPOTrainer"
    _ZipSRGRPOTrainer.__qualname__ = "ZipSRGRPOTrainer"
    return _ZipSRGRPOTrainer


def __getattr__(name: str) -> Any:
    if name in ("ZipSRSFTTrainer", "ZipSRGRPOTrainer"):
        try:
            import trl
        except ImportError as exc:
            raise ImportError(
                f"{name} requires optional dependency `trl` (pip install trl). "
                "For custom stubs/base classes use make_zipsr_sft_trainer_cls / make_zipsr_grpo_trainer_cls."
            ) from exc
        if name == "ZipSRSFTTrainer":
            cls = make_zipsr_sft_trainer_cls(trl.SFTTrainer)
        else:
            cls = make_zipsr_grpo_trainer_cls(trl.GRPOTrainer)
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_verl_tier0_config(
    *,
    lr: float = 1.0e-6,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.999),
    mode: str | None = None,
    emb_state_mode: str | None = None,
    preset: str | None = None,
    state_format: str = "auto",
) -> dict[str, Any]:
    """Return a zero-code `verl` `FSDPOptimizerConfig` dict safe for unnamed iterators."""
    from ..core.grouping_policy import resolve_preset

    mode_res, _caut_unused, emb_mode_res = resolve_preset(
        preset,
        mode=mode,
        use_cautious=False,
        emb_state_mode=emb_state_mode,
    )
    override: dict[str, Any] = {
        "state_format": state_format,
        "mode": mode_res,
        "use_cautious": False,
    }
    if emb_mode_res is not None:
        override["emb_state_mode"] = emb_mode_res
    if preset is not None:
        override["preset"] = str(preset).strip().lower()
    return {
        "optimizer": "ZipSRAdamW",
        "optimizer_impl": "zipsr_adamw",
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "betas": [float(betas[0]), float(betas[1])],
        "override_optimizer_config": override,
    }


def tag_verl_model_for_zipsr(module: nn.Module) -> int:
    """Attach non-persistent ZipSR metadata tags onto every parameter of `module`.

    Survives `FSDP2` `fully_shard` wrapping when called before or after sharding, enabling
    `ZipSRVerlAdamW` to reconstruct `Emb32`/`LN32` promotion and dot-segment MoE-router
    Cautious exemptions even when `verl` passes an unnamed `module.parameters()` iterator.
    """
    modules_by_name = dict(module.named_modules())
    tagged = 0
    seen: set[int] = set()
    for name, p in module.named_parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        parent_mod = modules_by_name.get(parent_name)
        is_emb = (
            parent_mod is not None and is_embedding_module(parent_mod, parent_name)
        ) or _name_matches_patterns(name, _DIRECT_EMBED_PARAM_TOKENS)
        is_norm = (
            (parent_mod is not None and is_1d_norm_module(parent_mod))
            or (p.ndim <= 1 and _is_norm_param_name(name))
            or is_ssm_fp32_param_name(name)
            or is_moe_router_param_name(name)
        )
        is_conv = (
            parent_mod is not None and isinstance(parent_mod, _CONV_MODULES)
        ) or _is_conv_param_name(name, p)
        is_moe = (
            (not is_emb)
            and (not is_norm)
            and (not is_conv)
            and is_moe_grouped_tensor(name, p, parent_mod)
        )
        stage_param_tags(
            p,
            StagedParamTags(
                name=name,
                is_emb=bool(is_emb),
                is_norm=bool(is_norm),
                is_conv=bool(is_conv),
                is_moe_grouped=bool(is_moe),
            ),
        )
        tagged += 1
    return tagged


class ZipSRVerlAdamW(ZipSRAdamW):
    """`verl`-compatible `ZipSRAdamW` reconstructing parameter groups from tagged parameters.

    Class name intentionally contains `"AdamW"` so `verl`'s `build_optimizer` forwards `betas`.
    If parameters are untagged and `use_cautious=True`:
      - With `require_param_names_for_cautious=True` (default): raises `ValueError` (fail-closed)
        to prevent silently Cautious-masking MoE routers or untied `lm_head`.
      - With `require_param_names_for_cautious=False`: warns and disables Cautious masking.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float | torch.Tensor = 1e-6,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        *,
        use_cautious: bool | None = None,
        cautious_2d_only: bool = True,
        exempt_cautious_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
        promote_embeddings: bool = True,
        promote_norms: bool = True,
        emb_state_fp32: bool = False,
        emb_state_mode: str | None = None,
        preset: str | None = None,
        cast_2d_to_bf16: bool = True,
        mode: str | None = None,
        state_format: str = "auto",
        require_param_names_for_cautious: bool = True,
        **kwargs: Any,
    ) -> None:
        from ..core.grouping_policy import normalize_emb_state_mode, resolve_preset
        from ..kernels import emb_rowv as _emb_rowv_ops  # noqa: F401

        mode_res, use_cautious_res, emb_mode_raw = resolve_preset(
            preset,
            mode=mode,
            use_cautious=use_cautious,
            emb_state_mode=emb_state_mode,
        )
        canon_emb_mode, eff_emb_fp32 = normalize_emb_state_mode(
            emb_mode_raw, emb_state_fp32=emb_state_fp32
        )
        mode = mode_res
        use_cautious = use_cautious_res
        raw_items = list(params)
        already_grouped = bool(raw_items) and isinstance(raw_items[0], dict)
        eff_use_cautious = bool(use_cautious)
        exempt_ids: set[int] = set(kwargs.pop("exempt_cautious_param_ids", None) or ())

        if already_grouped:
            final_params: Any = raw_items
        else:
            p_list: list[torch.Tensor] = raw_items  # type: ignore[assignment]
            staged_list = [get_staged_param_tags(p) for p in p_list]
            all_tagged = bool(p_list) and all(t is not None for t in staged_list)
            if all_tagged:
                tags_by_pid = {
                    id(p): t for p, t in zip(p_list, staged_list, strict=True) if t is not None
                }
                named_params = [(tags_by_pid[id(p)].name, p) for p in p_list]
                pats = tuple(exempt_cautious_patterns)
                exempt_names = match_exempt_cautious_names(
                    [n for n, _ in named_params], patterns=pats
                )
                emb_ids: set[int] = set()
                norm_ids: set[int] = set()
                conv_ids: set[int] = set()
                moe_grouped_ids: dict[int, bool] = {}
                promoted_any = False
                has_non_fp32 = False
                for name, p in named_params:
                    if not p.requires_grad:
                        continue
                    pid = id(p)
                    tag = tags_by_pid[pid]
                    is_emb = bool(tag.is_emb)
                    is_norm = bool(tag.is_norm)
                    is_conv = bool(tag.is_conv)
                    if is_emb and promote_embeddings:
                        emb_ids.add(pid)
                    if is_norm and promote_norms:
                        norm_ids.add(pid)
                    if is_conv:
                        conv_ids.add(pid)
                    moe_grouped_ids[pid] = bool(tag.is_moe_grouped)
                    if is_emb or is_conv or name in exempt_names:
                        exempt_ids.add(pid)
                    keep_fp32 = (promote_embeddings and is_emb) or (promote_norms and is_norm)
                    if keep_fp32:
                        if p.is_floating_point() and p.dtype != torch.float32:
                            p.data = p.data.to(dtype=torch.float32)
                            promoted_any = True
                    elif (
                        mode != "fp32_master"
                        and cast_2d_to_bf16
                        and p.ndim >= 2
                        and not is_conv
                        and not _name_matches_patterns(name, ("lora_a", "lora_b"))
                        and p.is_floating_point()
                        and p.dtype == torch.float32
                    ):
                        p.data = p.data.to(dtype=torch.bfloat16)
                    if p.is_floating_point() and p.dtype != torch.float32:
                        has_non_fp32 = True

                if promoted_any and has_non_fp32:
                    warnings.warn(
                        "ZipSRVerlAdamW promoted embedding/norm parameters to FP32 while leaving "
                        "other trainable weights in non-FP32 (e.g. BF16). Run forward passes under "
                        "torch.amp.autocast(..., dtype=torch.bfloat16) or pass promote_embeddings=False/promote_norms=False.",
                        UserWarning,
                        stacklevel=2,
                    )

                quant_groups, fp32_groups = _build_groups_from_named_params(
                    named_params,
                    emb_ids,
                    norm_ids,
                    exempt_ids,
                    lr=lr,
                    weight_decay=weight_decay,
                    betas=betas,
                    eps=eps,
                    emb_state_fp32=eff_emb_fp32,
                    emb_state_mode=canon_emb_mode,
                    pats=pats,
                    no_decay_1d=True,
                    conv_ids=conv_ids,
                    moe_grouped_ids=moe_grouped_ids,
                )
                final_params = quant_groups + fp32_groups
            else:
                if eff_use_cautious:
                    if require_param_names_for_cautious:
                        raise ValueError(
                            "ZipSRVerlAdamW received untagged parameters with use_cautious=True. "
                            "Call tag_verl_model_for_zipsr(model) before build_optimizer, "
                            "or pass use_cautious=False (Tier-0) / require_param_names_for_cautious=False."
                        )
                    warnings.warn(
                        "ZipSRVerlAdamW received untagged parameters; disabling Cautious masking "
                        "to protect MoE routers and untied lm_head.",
                        UserWarning,
                        stacklevel=2,
                    )
                    eff_use_cautious = False
                final_params = p_list

        super().__init__(
            final_params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            mode=mode,
            emb_state_fp32=eff_emb_fp32,
            emb_state_mode=canon_emb_mode,
            use_cautious=eff_use_cautious,
            cautious_2d_only=cautious_2d_only,
            exempt_cautious_param_ids=exempt_ids,
            state_format=state_format,
            **kwargs,
        )


def verl_chunked_logps_entropy(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None = None,
    logits_to_keep: int | None = None,
    temperature: float = 1.0,
    chunk_size: int = 1024,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop-in replacement returning `(entropy, log_probs)` matching `verl` actor output order."""
    log_probs, entropy = chunked_per_token_logps_and_entropy(
        hidden_states,
        lm_head_weight,
        target_ids,
        lm_head_bias=lm_head_bias,
        logits_to_keep=logits_to_keep,
        temperature=temperature,
        compute_entropy=True,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
    )
    assert entropy is not None
    return entropy, log_probs


__all__ = [
    "ZipSRTRLConfig",
    "ZipSRVerlAdamW",
    "build_verl_tier0_config",
    "make_zipsr_grpo_trainer_cls",
    "make_zipsr_sft_trainer_cls",
    "tag_verl_model_for_zipsr",
    "verl_chunked_logps_entropy",
]
