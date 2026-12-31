# CLI `--json` Schema & Exit Codes

All `zipsr` JSON-emitting subcommands (`doctor`, `bench`, `plan-memory`, `convert bridge-weights`) emit a single RFC 8259 JSON object (`allow_nan=False`) to `stdout` and send human-readable warnings/tables to `stderr`.

## Common Top-Level Envelope

- `schema_version`: `"1.0"`
- `command`: `"zipsr-doctor" | "zipsr-bench" | "zipsr-plan-memory" | "zipsr-convert"`
- `zipsr_version`: string matching package `__version__`
- `ok`: boolean (`true` on `pass` or `warn`, `false` on `fail`)
- `status`: `"pass" | "warn" | "fail"`
- `findings`: list of `{code, severity, detail, remediation}`
- `capabilities`: dict of boolean/version/enum flags

## Exit Codes

- `0`: `pass` or `warn` (`ok == true`)
- `1`: `fail` (`ok == false`)
- `2`: invalid CLI arguments or rejected unsafe path

## `zipsr-plan-memory --json` Backward Compatibility

Preserves all `19` `MemoryPlan.to_dict()` keys (including `theoretical_alloc_gib` and `safe_reserved_upper_bound_gib`) alongside the flat common envelope keys (`schema_version`, `command`, `zipsr_version`, `ok`, `status`, `findings`, `capabilities`).

## `zipsr-bench --json` Anti-Distortion & 4-Metric VRAM Fields

- `warmup_ms`: must be `>= 100` (default `150`)
- `l2_flush`: explicit boolean (`false` by default)
- `peak_allocated_bytes`, `peak_reserved_bytes`, `driver_peak_bytes` (with `driver_peak_null_reason`), `host_rss_peak_bytes`
- Per-arm row: `compiled`, `weight_dtype`, `master_weight_bytes_per_param`, `optimizer_state_bytes_per_param`, `step_ms_p20`, `step_ms_p50`, `step_ms_p80`, `step_ms_p90`

## Privacy Guarantees

`zipsr-doctor --json` never emits `sys.executable`, `site-packages` paths, home directories, usernames, hostnames, credentials, or environment variable values.
