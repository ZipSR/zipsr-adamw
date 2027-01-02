# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""RLVR trainer and optimizer integrations (TRL SFT/GRPO and verl)."""
from __future__ import annotations
import inspect
import os
import warnings
from collections.abc import Iterable, Mapping, Sequence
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
from ..sync.bridges import SGLangImmutableVersionSession, format_vllm_cache_salt
from ..sync.rollout_verify import PeriodicRolloutHashHook, RolloutHashConfig
from .trainers import (
    _resolve_step_controller_flag,
    compute_chunked_ce_loss,
    has_unbypassable_dist_wrapper,
    resolve_base_and_lm_head,
)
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
    create_step_controller: bool | None = None
    zipsr_kwargs: dict[str, Any] = field(default_factory=dict)
    rollout_hash_config: RolloutHashConfig | None = None
def build_rollout_hash_hook(cfg: ZipSRTRLConfig, **kwargs: Any) -> PeriodicRolloutHashHook | None:
    """Build optional `PeriodicRolloutHashHook` from `ZipSRTRLConfig.rollout_hash_config`."""
    return None if cfg.rollout_hash_config is None else PeriodicRolloutHashHook(cfg.rollout_hash_config, **kwargs)
def _create_zipsr_optimizer_for_trainer(trainer: Any, cfg: ZipSRTRLConfig) -> Any:
    if getattr(trainer, "optimizer", None) is None:
        args = getattr(trainer, "args", None)
        grad_accum = int(getattr(args, "gradient_accumulation_steps", 1))
        z_kw = dict(cfg.zipsr_kwargs)
        bundle = build_zipsr_adamw(
            trainer.model,
            lr=float(getattr(args, "learning_rate", 2e-5)),
            weight_decay=float(getattr(args, "weight_decay", 0.01)),
            betas=(float(getattr(args, "adam_beta1", 0.9)), float(getattr(args, "adam_beta2", 0.999))),
            eps=float(getattr(args, "adam_epsilon", 1e-8)),
            mode=cfg.mode,
            use_cautious=cfg.use_cautious,
            cautious_2d_only=cfg.cautious_2d_only,
            emb_state_fp32=cfg.emb_state_fp32,
            emb_state_mode=cfg.emb_state_mode,
            preset=cfg.preset,
            state_format=cfg.state_format,
            grad_accum=grad_accum,
            create_step_controller=_resolve_step_controller_flag(grad_accum, z_kw.get("use_transient_fp32_grad", "auto"), cfg.create_step_controller),
            **z_kw,
        )
        opt: Any = bundle.optimizer
        if bundle.controller is not None:
            trainer.zipsr_controller = bundle.controller
            opt.step_controller = bundle.controller
        if cfg.cpu_offload:
            if (bool(cfg.expert_paged) if cfg.expert_paged is not None else bool(opt.expert_chunked_3d)):
                opt = get_expert_pager_cls()(opt, model=trainer.model, page_mode=cfg.page_mode, hot_cache_experts=int(cfg.hot_cache_experts))
            else:
                raise RuntimeError("CPUOffloadZipSR has been removed; use LayerPagedZipSR instead.")
        trainer.optimizer = opt
    return trainer.optimizer
def make_zipsr_sft_trainer_cls(base_cls: type[Any]) -> type[Any]:
    """Create a `ZipSRSFTTrainer` subclass bound to `base_cls` (real `trl.SFTTrainer` or stub)."""
    class _ZipSRSFTTrainer(base_cls):
        """Drop-in TRL `SFTTrainer` pairing `build_zipsr_adamw` + `chunked_linear_cross_entro..."""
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
            if (
                self._zipsr_cfg.use_chunked_ce
                and not return_outputs
                and "labels" in inputs
                and not has_unbypassable_dist_wrapper(model)
            ):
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
def _run_chunked_grpo_logps(backbone: Any, lm_head: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor | None, token_type_ids: Any, logits_to_keep: int, batch_size: int | None, temperature: float, compute_entropy: bool, chunk_size: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    if logits_to_keep is not None and int(logits_to_keep) >= int(input_ids.shape[1]):
        raise ValueError(f"logits_to_keep={int(logits_to_keep)} must be strictly less than input_ids seq len={int(input_ids.shape[1])} to prevent causal self-prediction leakage.")
    mb = int(batch_size) if (batch_size is not None and int(batch_size) > 0) else int(input_ids.shape[0])
    all_logps, all_ents = [], []
    for start in range(0, int(input_ids.shape[0]), mb):
        end = min(start + mb, int(input_ids.shape[0]))
        fkw: dict[str, Any] = {"input_ids": input_ids[start:end], "use_cache": False}
        if attention_mask is not None:
            fkw["attention_mask"] = attention_mask[start:end]
        if token_type_ids is not None:
            fkw["token_type_ids"] = token_type_ids[start:end]
        out = backbone(**fkw)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        lp, ent = chunked_per_token_logps_and_entropy(hidden, lm_head.weight, input_ids[start:end], lm_head_bias=getattr(lm_head, "bias", None), logits_to_keep=int(logits_to_keep), shift_inputs=True, temperature=temperature, compute_entropy=bool(compute_entropy), chunk_size=chunk_size)
        all_logps.append(lp)
        if compute_entropy and ent is not None:
            all_ents.append(ent)
    return torch.cat(all_logps, dim=0), (torch.cat(all_ents, dim=0) if compute_entropy else None)
def make_zipsr_grpo_trainer_cls(base_cls: type[Any]) -> type[Any]:
    """Create a `ZipSRGRPOTrainer` subclass bound to `base_cls` (real `trl.GRPOTrainer` or stub)."""
    class _ZipSRGRPOTrainer(base_cls):
        """Drop-in TRL `GRPOTrainer` pairing `build_zipsr_adamw` + `chunked_per_token_logps_and_entropy`."""
        def __init__(self, *args: Any, zipsr_config: ZipSRTRLConfig | None = None, **kwargs: Any) -> None:
            self._zipsr_cfg = zipsr_config or ZipSRTRLConfig()
            super().__init__(*args, **kwargs)
        def create_optimizer(self) -> Any:
            return _create_zipsr_optimizer_for_trainer(self, self._zipsr_cfg)
        def _get_per_token_logps_and_entropies(self, model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor | None, logits_to_keep: int, batch_size: int | None = None, compute_entropy: bool = False, pixel_values: Any = None, image_grid_thw: Any = None, num_images: Any = None, pixel_attention_mask: Any = None, image_sizes: Any = None, token_type_ids: Any = None, mm_token_type_ids: Any = None, sampling_mask: Any = None) -> tuple[torch.Tensor, torch.Tensor | None]:
            extras = (sampling_mask, pixel_values, image_grid_thw, num_images, pixel_attention_mask, image_sizes, mm_token_type_ids)
            can_chunk = (
                self._zipsr_cfg.use_chunked_ce
                and all(x is None for x in extras)
                and not has_unbypassable_dist_wrapper(model)
            )
            resolved = resolve_base_and_lm_head(model) if can_chunk else None
            if resolved is None:
                return super()._get_per_token_logps_and_entropies(model, input_ids, attention_mask, logits_to_keep, batch_size=batch_size, compute_entropy=compute_entropy, pixel_values=pixel_values, image_grid_thw=image_grid_thw, num_images=num_images, pixel_attention_mask=pixel_attention_mask, image_sizes=image_sizes, token_type_ids=token_type_ids, mm_token_type_ids=mm_token_type_ids, sampling_mask=sampling_mask)
            return _run_chunked_grpo_logps(resolved[0], resolved[1], input_ids, attention_mask, token_type_ids, logits_to_keep, batch_size, float(getattr(self, "temperature", 1.0)), bool(compute_entropy), self._zipsr_cfg.chunk_size)
    _ZipSRGRPOTrainer.__name__ = _ZipSRGRPOTrainer.__qualname__ = "ZipSRGRPOTrainer"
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
def _classify_verl_param(name: str, p: torch.Tensor, parent_name: str, parent_mod: Any) -> StagedParamTags:
    is_emb = (parent_mod is not None and is_embedding_module(parent_mod, parent_name)) or _name_matches_patterns(name, _DIRECT_EMBED_PARAM_TOKENS)
    is_norm = (parent_mod is not None and is_1d_norm_module(parent_mod)) or (p.ndim <= 1 and _is_norm_param_name(name)) or is_ssm_fp32_param_name(name) or is_moe_router_param_name(name)
    is_conv = (parent_mod is not None and isinstance(parent_mod, _CONV_MODULES)) or _is_conv_param_name(name, p)
    return StagedParamTags(name=name, is_emb=bool(is_emb), is_norm=bool(is_norm), is_conv=bool(is_conv), is_moe_grouped=bool((not is_emb) and (not is_norm) and (not is_conv) and is_moe_grouped_tensor(name, p, parent_mod)))
def tag_verl_model_for_zipsr(module: nn.Module) -> int:
    """Attach non-persistent ZipSR metadata tags onto every parameter of `module`."""
    mods, seen, tagged = dict(module.named_modules()), set(), 0
    for name, p in module.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        stage_param_tags(p, _classify_verl_param(name, p, parent_name, mods.get(parent_name)))
        tagged += 1
    return tagged
def _tag_and_cast_verl_param(p: torch.Tensor, tag: Any, sets: tuple[set[int], set[int], set[int], dict[int, bool], set[int]], exempt_names: set[str], cfg: tuple[str, bool, bool, bool]) -> tuple[bool, bool]:
    if tag.is_emb and cfg[1]:
        sets[0].add(id(p))
    if tag.is_norm and cfg[2]:
        sets[1].add(id(p))
    if tag.is_conv:
        sets[2].add(id(p))
    sets[3][id(p)] = bool(tag.is_moe_grouped)
    if tag.is_emb or tag.is_conv or tag.name in exempt_names:
        sets[4].add(id(p))
    promoted = False
    if ((cfg[1] and tag.is_emb) or (cfg[2] and tag.is_norm)) and p.is_floating_point() and p.dtype != torch.float32:
        p.data, promoted = p.data.to(dtype=torch.float32), True
    elif cfg[0] != "fp32_master" and cfg[3] and p.ndim >= 2 and not tag.is_conv and not _name_matches_patterns(tag.name, ("lora_a", "lora_b")) and p.is_floating_point() and p.dtype == torch.float32:
        p.data = p.data.to(dtype=torch.bfloat16)
    return promoted, (p.is_floating_point() and p.dtype != torch.float32)
def _build_verl_tagged_groups(p_list: list[torch.Tensor], tags_list: list[Any], *, exempt_ids: set[int], pats: tuple[str, ...], mode: str, promote_embeddings: bool, promote_norms: bool, cast_2d_to_bf16: bool, lr: float | torch.Tensor, weight_decay: float, betas: tuple[float, float], eps: float, eff_emb_fp32: bool, canon_emb_mode: str | None) -> list[dict[str, Any]]:
    named_params = [(t.name, p) for p, t in zip(p_list, tags_list, strict=True)]
    exempt_names = match_exempt_cautious_names([n for n, _ in named_params], patterns=pats)
    sets: tuple[set[int], set[int], set[int], dict[int, bool], set[int]] = (set(), set(), set(), {}, exempt_ids)
    flags = [_tag_and_cast_verl_param(p, t, sets, exempt_names, (mode, promote_embeddings, promote_norms, cast_2d_to_bf16)) for p, t in zip(p_list, tags_list, strict=True) if p.requires_grad]
    if any(f[0] for f in flags) and any(f[1] for f in flags):
        warnings.warn("ZipSRVerlAdamW promoted embedding/norm parameters to FP32 while leaving other trainable weights in non-FP32 (e.g. BF16). Run forward passes under torch.amp.autocast(..., dtype=torch.bfloat16) or pass promote_embeddings=False/promote_norms=False.", UserWarning, stacklevel=2)
    return sum(_build_groups_from_named_params(named_params, sets[0], sets[1], exempt_ids, lr=lr, weight_decay=weight_decay, betas=betas, eps=eps, emb_state_fp32=eff_emb_fp32, emb_state_mode=canon_emb_mode, pats=pats, no_decay_1d=True, conv_ids=sets[2], moe_grouped_ids=sets[3]), [])
def _resolve_verl_params(raw_items: list[Any], eff_use_cautious: bool, require_names: bool, grp_kw: dict[str, Any]) -> tuple[Any, bool]:
    if raw_items and isinstance(raw_items[0], dict):
        return raw_items, eff_use_cautious
    staged = [get_staged_param_tags(p) for p in raw_items]
    if raw_items and all(isinstance(p, torch.Tensor) for p in raw_items) and all(t is not None for t in staged):
        return _build_verl_tagged_groups([p for p in raw_items if isinstance(p, torch.Tensor)], staged, **grp_kw), eff_use_cautious
    if eff_use_cautious and require_names:
        raise ValueError("ZipSRVerlAdamW received untagged parameters with use_cautious=True. Call tag_verl_model_for_zipsr(model) before build_optimizer, or pass use_cautious=False (Tier-0) / require_param_names_for_cautious=False.")
    if eff_use_cautious:
        warnings.warn("ZipSRVerlAdamW received untagged parameters; disabling Cautious masking to protect MoE routers and untied lm_head.", UserWarning, stacklevel=3)
        return raw_items, False
    return raw_items, eff_use_cautious
class ZipSRVerlAdamW(ZipSRAdamW):
    """`verl`-compatible `ZipSRAdamW` reconstructing parameter groups from tagged paramet..."""
    def __init__(self, params: Iterable[torch.Tensor] | Iterable[dict[str, Any]], lr: float | torch.Tensor = 1e-6, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01, *, use_cautious: bool | None = None, cautious_2d_only: bool = True, exempt_cautious_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS, promote_embeddings: bool = True, promote_norms: bool = True, emb_state_fp32: bool = False, emb_state_mode: str | None = None, preset: str | None = None, cast_2d_to_bf16: bool = True, mode: str | None = None, state_format: str = "auto", require_param_names_for_cautious: bool = True, **kwargs: Any) -> None:
        from ..core.grouping_policy import normalize_emb_state_mode, resolve_preset
        from ..kernels import emb_rowv as _emb_rowv_ops  # noqa: F401
        mode_res, use_cautious_res, emb_mode_raw = resolve_preset(preset, mode=mode, use_cautious=use_cautious, emb_state_mode=emb_state_mode)
        canon_emb_mode, eff_emb_fp32 = normalize_emb_state_mode(emb_mode_raw, emb_state_fp32=emb_state_fp32)
        exempt_ids = set(kwargs.pop("exempt_cautious_param_ids", None) or ())
        grp_kw = {"exempt_ids": exempt_ids, "pats": tuple(exempt_cautious_patterns), "mode": mode_res, "promote_embeddings": promote_embeddings, "promote_norms": promote_norms, "cast_2d_to_bf16": cast_2d_to_bf16, "lr": lr, "weight_decay": weight_decay, "betas": betas, "eps": eps, "eff_emb_fp32": eff_emb_fp32, "canon_emb_mode": canon_emb_mode}
        final_params, eff_use_cautious = _resolve_verl_params(list(params), bool(use_cautious_res), require_param_names_for_cautious, grp_kw)
        super().__init__(final_params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, mode=mode_res, emb_state_fp32=eff_emb_fp32, emb_state_mode=canon_emb_mode, use_cautious=eff_use_cautious, cautious_2d_only=cautious_2d_only, exempt_cautious_param_ids=exempt_ids, state_format=state_format, **kwargs)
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
def open_sglang_rollout_version_session(
    branch_tag: str,
    head_ver: int,
    *,
    layout_sig_u64: int = 0,
    flexkv_enabled: bool = False,
    flexkv_namespace_isolated: bool = False,
) -> SGLangImmutableVersionSession:
    """Bind an immutable SGLang rollout request session and fail closed on unisolated FlexKV."""
    SGLangImmutableVersionSession.require_flexkv_safe(
        flexkv_enabled=flexkv_enabled, namespace_isolated=flexkv_namespace_isolated
    )
    return SGLangImmutableVersionSession(branch_tag, head_ver, layout_sig_u64=layout_sig_u64)


def _validate_vllm_reload_env(prefix: str, *, offload_group_size: int = 0, env: Mapping[str, str] | None = None) -> None:
    if isinstance(offload_group_size, bool) or int(offload_group_size) != 0:
        raise ValueError(f"F-PT-06: {prefix} ZipSR weight sync requires offload_group_size == 0, got {offload_group_size!r}.")
    mode = str((os.environ if env is None else env).get("VLLM_RELOAD_MODE", "direct")).strip().lower()
    if mode != "direct":
        raise ValueError(f"F-PT-06: {prefix} ZipSR requires VLLM_RELOAD_MODE='direct', got {mode!r}.")


def validate_openrlhf_vllm_sync(*, offload_group_size: int = 0, env: Mapping[str, str] | None = None, engine: Any | None = None) -> None:
    """Enforce `offload_group_size == 0` and `VLLM_RELOAD_MODE=direct` against `F-PT-06`."""
    _validate_vllm_reload_env("OpenRLHF", offload_group_size=offload_group_size, env=env)
    if engine is not None and not callable(getattr(engine, "finish_weight_update", None)):
        raise ValueError("OpenRLHF engine must expose callable finish_weight_update().")


def _accepts_weight_version(fn: Any) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.kind == inspect.Parameter.VAR_KEYWORD or (p.name == "weight_version" and p.kind != inspect.Parameter.POSITIONAL_ONLY) for p in params)


def _verify_weights_sha256(prefix: str, train_weights: Mapping[str, torch.Tensor], rollout_weights: Mapping[str, torch.Tensor]) -> str:
    from ..sync.safetensors_stream import compute_canonical_weights_sha256
    exp_sha, act_sha = compute_canonical_weights_sha256(train_weights), compute_canonical_weights_sha256(rollout_weights)
    if exp_sha != act_sha:
        raise RuntimeError(f"{prefix} weights_sha256 mismatch: expected {exp_sha[:16]}, got {act_sha[:16]}.")
    return exp_sha


def finalize_openrlhf_weight_sync(
    engine: Any, train_weights: Mapping[str, torch.Tensor], rollout_weights: Mapping[str, torch.Tensor],
    *, weight_version: int | None = None, offload_group_size: int = 0, env: Mapping[str, str] | None = None,
) -> str:
    """Invoke `finish_weight_update()` and fail-closed verify canonical `weights_sha256`."""
    validate_openrlhf_vllm_sync(offload_group_size=offload_group_size, env=env, engine=engine)
    if weight_version is not None and _accepts_weight_version(engine.finish_weight_update):
        engine.finish_weight_update(weight_version=int(weight_version))
    else:
        engine.finish_weight_update()
    return _verify_weights_sha256("OpenRLHF", train_weights, rollout_weights)


def validate_verl_vllm_sync(*, offload_group_size: int = 0, env: Mapping[str, str] | None = None) -> None:
    """Enforce `offload_group_size == 0` and `VLLM_RELOAD_MODE=direct` against `F-PT-06`."""
    _validate_vllm_reload_env("veRL", offload_group_size=offload_group_size, env=env)


def verify_verl_weights_sha256(train_weights: Mapping[str, torch.Tensor], rollout_weights: Mapping[str, torch.Tensor]) -> str:
    """Fail-closed verify canonical `weights_sha256` across veRL actor and rollout weights."""
    return _verify_weights_sha256("veRL", train_weights, rollout_weights)


def extract_verl_split_mxfp8_delta(
    name: str, data_u8: torch.Tensor, scale_u8: torch.Tensor,
    data_dirty_mask: torch.Tensor, scale_dirty_mask: torch.Tensor,
    *, fp8_dtype_tag: str = "e4m3fn", offload_group_size: int = 0, env: Mapping[str, str] | None = None,
) -> Any:
    """Zero-copy `SplitMXFP8CarryDeltaExtractor` entry guarded by `F-PT-06` checks."""
    from ..sync.split_mxfp8_delta import SplitMXFP8CarryDeltaExtractor
    validate_verl_vllm_sync(offload_group_size=offload_group_size, env=env)
    return SplitMXFP8CarryDeltaExtractor(fp8_dtype_tag=fp8_dtype_tag).emit_from_masks(name, data_u8, scale_u8, data_dirty_mask, scale_dirty_mask)


__all__ = [
    "PeriodicRolloutHashHook",
    "RolloutHashConfig",
    "SGLangImmutableVersionSession",
    "ZipSRTRLConfig",
    "ZipSRVerlAdamW",
    "build_rollout_hash_hook",
    "build_verl_tier0_config",
    "extract_verl_split_mxfp8_delta",
    "finalize_openrlhf_weight_sync",
    "format_vllm_cache_salt",
    "make_zipsr_grpo_trainer_cls",
    "make_zipsr_sft_trainer_cls",
    "open_sglang_rollout_version_session",
    "tag_verl_model_for_zipsr",
    "validate_openrlhf_vllm_sync",
    "validate_verl_vllm_sync",
    "verl_chunked_logps_entropy",
    "verify_verl_weights_sha256",
]
