# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""CLI entrypoint for `zipsr-export-delta` (export and apply/merge checkpoint deltas)."""
from __future__ import annotations
import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any
_DELTA_FORMATS: tuple[str, ...] = (
    "zdr2-safetensors",
    "peft-lora",
    "diffusers-lora",
    "comfyui-lora",
    "ulp-diff",
    "bitdelta",
    "lora-sparse",
)
_COMFY_PREFIXES: tuple[str, ...] = ("flux", "flux2", "wan", "sdxl", "dit")
_DELTA_ARG_SPECS: tuple[tuple[tuple[str, ...], dict[str, Any]], ...] = (
    (("--apply",), {
        "action": "store_true",
        "help": "Apply/merge an exported delta onto --base.",
    }),
    (("--swap",), {
        "action": "store_true",
        "help": "Swap --active-delta out and --next-delta in onto --base.",
    }),
    (("--active-delta",), {
        "default": None,
        "help": "Active delta path for --swap.",
    }),
    (("--next-delta",), {
        "default": None,
        "help": "Next delta path for --swap.",
    }),
    (("--base",), {
        "required": True,
        "help": "Base checkpoint path (dir, .safetensors, or .pt).",
    }),
    (("--ft",), {
        "default": None,
        "help": "Fine-tuned checkpoint path (export mode).",
    }),
    (("--delta",), {
        "default": None,
        "help": "Delta artifact path (--apply mode).",
    }),
    (("--out",), {
        "required": True,
        "help": "Output file or directory path.",
    }),
    (("--format",), {
        "dest": "fmt",
        "default": "zdr2-safetensors",
        "choices": list(_DELTA_FORMATS),
        "help": "Delta export format (default: zdr2-safetensors).",
    }),
    (("--rank",), {
        "type": int,
        "default": 64,
        "help": "LoRA / SVD rank (default: 64).",
    }),
    (("--energy-threshold",), {
        "type": float,
        "default": None,
        "help": "Optional adaptive SVD energy threshold in (0, 1], e.g. 0.99.",
    }),
    (("--warn-energy-threshold",), {
        "type": float,
        "default": 0.85,
        "help": "Squared Frobenius energy warning threshold (default: 0.85).",
    }),
    (("--sparse-ratio",), {
        "type": float,
        "default": 0.01,
        "help": "Top-k sparse residual fraction for lora-sparse (default: 0.01).",
    }),
    (("--arch-prefix",), {
        "default": "flux",
        "choices": list(_COMFY_PREFIXES),
        "help": "ComfyUI key prefix convention (default: flux).",
    }),
    (("--base-model-name-or-path",), {
        "default": "",
        "help": "Optional base_model_name_or_path recorded in PEFT adapter_config.json.",
    }),
    (("--task-type",), {
        "default": "CAUSAL_LM",
        "help": "PEFT task_type (default: CAUSAL_LM).",
    }),
    (("--target-modules",), {
        "default": None,
        "help": "Comma-separated target module names or suffixes (default: all 2D/matched).",
    }),
    (("--allow-non-vllm-rank",), {
        "action": "store_true",
        "help": "Allow LoRA ranks outside vLLM MaxLoRARanks.",
    }),
    (("--snap-vllm-rank",), {
        "action": "store_true",
        "help": "Snap non-standard rank upward to nearest vLLM MaxLoRARanks value.",
    }),
    (("--compression",), {
        "default": "auto",
        "choices": ["auto", "zstd", "zlib", "raw"],
        "help": "ulp-diff compression codec (default: auto).",
    }),
    (("--dtype",), {
        "default": "bf16",
        "choices": ["bf16", "fp16", "fp32"],
        "help": "Factor/residual storage dtype (default: bf16).",
    }),
    (("--seed",), {
        "type": int,
        "default": 0,
        "help": "Deterministic randomized SVD seed.",
    }),
    (("--n-iter",), {
        "type": int,
        "default": 2,
        "help": "SVD power iterations (default: 2).",
    }),
    (("--alpha",), {
        "type": float,
        "default": 1.0,
        "help": "Scaling alpha for --apply mode.",
    }),
    (("--verify",), {
        "dest": "verify",
        "action": "store_true",
        "default": True,
        "help": "Verify SHA-256 digest on ulp-diff --apply (default: enabled).",
    }),
    (("--no-verify",), {
        "dest": "verify",
        "action": "store_false",
        "help": "Disable SHA-256 verification on ulp-diff --apply (unsafe opt-out).",
    }),
    (("--allow-unsafe-pickle",), {
        "action": "store_true",
        "help": "Allow unsafe weights_only=False loading for legacy .pt checkpoints.",
    }),
)
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="zipsr-export-delta", description="Export, apply, or swap clean-room ZipSR checkpoint deltas (default: zdr2-safetensors).")
    for flags, kw in _DELTA_ARG_SPECS:
        p.add_argument(*flags, **kw)
    return p
def _DictModule(sd: dict[str, Any]) -> Any:
    import torch.nn as nn
    m: Any = nn.Module()
    for i, (_k, v) in enumerate(sd.items()):
        setattr(m, f"_p{i}", nn.Parameter(v.detach().clone(), requires_grad=False))
    key_map = {f"_p{i}": k for i, k in enumerate(sd.keys())}
    m._key_map = key_map
    orig = m.named_parameters
    m.named_parameters = lambda *a, **kw: ((key_map[n], p) for n, p in orig(*a, **kw))
    return m
def _run_swap_mode(args: argparse.Namespace) -> int:
    from ..sync.checkpoint_io import _save_safetensors_file, load_state_dict_source
    from ..sync.delta_artifact import swap_zipsr_delta
    mod = _DictModule(load_state_dict_source(args.base, allow_unsafe_pickle=args.allow_unsafe_pickle))
    rep = swap_zipsr_delta(mod, args.active_delta, args.next_delta, verify_base_hash=args.verify)
    _save_safetensors_file({k: p.detach() for k, p in mod.named_parameters()}, args.out, metadata={"format": "pt"})
    print(json.dumps({"command": "swap-delta", **rep, "out_path": str(args.out)}, indent=2))
    return 0
def _run_apply_mode(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    from ..sync.delta_artifact import apply_delta
    if not args.delta:
        parser.error("--delta is required when --apply is set.")
    merged = apply_delta(args.base, args.delta, out_path=args.out, alpha=args.alpha, verify=args.verify, allow_unsafe_pickle=args.allow_unsafe_pickle)
    print(json.dumps({"command": "apply-delta", "n_tensors": len(merged), "alpha": float(args.alpha), "out_path": str(args.out)}, indent=2))
    return 0
def _run_export_mode(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    from ..sync.delta_artifact import export_delta
    if not args.ft:
        parser.error("--ft is required in export mode (or pass --apply).")
    targets = [t.strip() for t in str(args.target_modules).split(",") if t.strip()] if args.target_modules else None
    summary = export_delta(args.base, args.ft, args.out, fmt=args.fmt, rank=args.rank, energy_threshold=args.energy_threshold, sparse_ratio=args.sparse_ratio, arch_prefix=args.arch_prefix, base_model_name_or_path=args.base_model_name_or_path, task_type=args.task_type, target_modules=targets, allow_non_vllm_rank=args.allow_non_vllm_rank, snap_vllm_rank=args.snap_vllm_rank, compression=args.compression, dtype=args.dtype, seed=args.seed, n_iter=args.n_iter, allow_unsafe_pickle=args.allow_unsafe_pickle, warn_energy_threshold=args.warn_energy_threshold)
    if "rho_r_global" in summary:
        print(f"[zipsr-export-delta] rho_r_global={summary['rho_r_global']:.4f} eps_r_global={summary['eps_r_global']:.4f} min={summary['rho_r_min']:.4f} p10={summary['rho_r_p10']:.4f} median={summary['rho_r_median']:.4f} severity={summary['energy_severity']}", file=sys.stderr)
    print(json.dumps(summary, indent=2))
    return 0
def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.swap:
        return _run_swap_mode(args)
    return _run_apply_mode(parser, args) if args.apply else _run_export_mode(parser, args)
if __name__ == "__main__":
    raise SystemExit(main())
