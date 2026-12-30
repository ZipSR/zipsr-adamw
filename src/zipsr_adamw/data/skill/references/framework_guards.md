# Framework Guards & Telemetry Reference

## `auto_zipsr()` (`zipsr_adamw.integrations.auto_config`)

- Orchestrates `plan_memory()` and builder selection (`ZipSRAdamW`, `LayerPagedZipSR`, etc.).
- Protects modules matching `("embed", "norm", "lm_head")` in FP32 by default.
- `dry_run=True` returns a JSON-serializable `AutoZipSRPlan` without mutating weights or initializing CUDA.

## `ZipSRTelemetryCallback` (`zipsr_adamw.integrations.telemetry_callbacks`)

- `DuckLogSink(target, owns_handle=False)`: invokes `target.log(payload, step=int(step))` without `commit=`, compatible with both `WandB` and `SwanLab`.
- `TensorBoardSink(writer, owns_handle=False)`: skips non-finite (`NaN`/`Inf`) scalars.
- `JsonlSink(path)`: validates target via `_validate_safe_path` and emits strict RFC 8259 JSON (`allow_nan=False`).
- Samples at host flush boundaries (`flush_every=50`, `w_rms_every>=100`); zero `.item()` calls on the step hot path.

## `TorchTitan` Dual-Era Adapter (`zipsr_adamw.integrations.torchtitan_adapter`)

- Era A (`<= v0.2.2`): `build_zipsr_torchtitan_optimizers(...)` + `examples/torchtitan_zipsr_config.toml`.
- Era B (`>= v0.3.0 / v0.5.0`): `ZipSRTorchTitanConfig` + `ZipSRTorchTitanContainer`.
- Explicit `init_state()` avoids `lr=0.0` dummy-step pollution; `state_dict()` / `load_state_dict()` preserve `zipsr_meta`.
- Rejects `early_step_in_backward=True` paired with `max_norm > 0` or `grad_accum > 1`.

## `setup_zipsr_optimizer` / `make_trl_zipsr_optimizer` 6 Guards

1. Auto-switches `.eval()` models to `.train()` when `ensure_train_mode=True`.
2. Probes both `activation_checkpointing*` (`transformers >= 5.23.0`) and legacy `gradient_checkpointing*` names.
3. With `LayerPagedZipSR`, rejects DDP/FSDP2/DTensor and requires `max_grad_norm=0.0` (use `pager.clip_grad_norm_()`).
4. Rejects `step_in_backward=True` paired with `fp16`, `GradScaler`, or global `max_grad_norm > 0.0`.
5. Blocks `GradScaler` / `fp16` with masterless BF16 ZipSR.
6. Detects `Fabric(precision="bf16-true")` Emb32/LN32 downcast risks.
