# Tri-Silicon Weight Bridge (`zipsr-convert bridge-weights`)

Converts checkpoints safely across PyTorch/HF, MLX, and Sleek without mutating legacy `from-adamw`, `to-adamw`, or `export-hf` subcommands.

## Target Formats

- `bf16-safetensors`: HF naming, single `model.safetensors` or sharded `model-00001-of-NNNNN.safetensors` plus `model.safetensors.index.json`.
- `mlx-safetensors`: little-endian `BF16` with `__metadata__["format"] = "mlx"` and canonical `weights_sha256` (excluding `__zipsr_*` keys).
  - With `--align-mmap`: inserts `256 B` tensor alignment and `16384 B` shard padding for zero-copy `zipsr-mlx` `mmap`.
  - Without `--align-mmap`: emits standard unpadded SafeTensors compatible with `mlx-lm`.
- `sleek-manifest`: writes BF16 SafeTensors alongside `sleek_weights_manifest.json` (`schema_version="1.0"`) and `quantization_allocation.json` (`Sleek v0.3.0` format).

## Numerical & Security Contracts

- `Split-MXFP8` (`MXFP8_E4M3_SAFE_MAX = 440.0`, signed `s4` in `[-8, +7]`): rejects `UE8M0 == 0xFF` and `E4M3` NaN bytes (`(u8 & 0x7F) == 0x7F`), decodes via `FP32 -> BF16`.
- Refuses silent `BF16 -> FP16` downcasts unless `--allow-lossy-cast` is passed; protects `global_scale` / `*_scale*` tensors from unintended casting.
- Deduplicates `tie_word_embeddings` storage groups and records `tied_keys` in manifests.
- Performs 2-pass streaming writes with atomic `os.replace`, checking `>= 2.5x` free disk space before writing.
- Sandbox (`CVE-2026-65920`): validates input/output paths and every `weight_map` entry with `_validate_safe_path(..., base_dir=...)`; `torch.load` defaults to `weights_only=True`.
