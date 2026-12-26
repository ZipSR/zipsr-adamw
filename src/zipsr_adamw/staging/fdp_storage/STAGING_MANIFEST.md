---
owner: a2o-labs/zipsr-adamw-storage
entered_on: 2026-12-26
sunset_date: 2027-03-26
silicon_exit_criteria: Verified end-to-end async DCP write/read throughput and NVMe FDP write-amplification factor on enterprise FDP-capable NVMe hardware with Linux kernel >= 6.8 and liburing.
promotion_target: src/zipsr_adamw/distributed/
---

# `staging/fdp_storage`

Linux `io_uring` + `O_DIRECT` + NVMe FDP async DCP storage backend quarantined until real FDP NVMe silicon verification passes.
Registers `"iouring_fdp"` unidirectionally into `zipsr_adamw.core.runtime_hooks` on import.
