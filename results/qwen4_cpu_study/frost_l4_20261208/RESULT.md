# Frost 35B L4 allocation attempt

2026-12-08 03:05 UTC: requested Colab Pro L4, standard memory, GPU variant, runtime `frost35-l4-bench-1208`. Eligibility was true, but the provider returned `FAILED_PRECONDITION` (HTTP 200, request ID `96b6d4d1-8286-429a-a37c-b9044aefb9f1`). This does not establish whether capacity, quota, or another precondition caused the failure. The MCP cooldown indicated no retry before 03:10:43 UTC. No retry was attempted.

No VM was allocated, so model download, loading, GPU/CPU offload, and inference throughput were not measured. The intended model was Cyber-Frost-35B Q4_K_M, as used in the CPU smoke test; inference settings were not finalized or applied. Runtime list was empty after the failure. The balance was 267.72084587533095 CCU before and after, assignments 0 and reported consumption 0 CCU/hour; delayed billing cannot be excluded.
