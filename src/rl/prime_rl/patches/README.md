# Prime-RL patches

RL training uses upstream Prime-RL at the commit pinned by the
`external/prime-rl` submodule plus the patches in this folder. Apply them in
order with:

```bash
bash scripts/apply_prime_rl_sft_patch.sh
```

The script resets the submodule to the pinned commit and then applies all
patches. Local changes in the submodule are lost.

| Patch | Purpose |
|---|---|
| `rl-lora-init-adapter-prime-rl.patch` | Adds `trainer.model.lora.init_adapter_path`, so RL starts from the SFT LoRA adapter. |
| `rl-lm-head-temperature-compat-prime-rl.patch` | Passes `labels` and `temperature` only to LM heads that accept them, so the LoRA-wrapped head works. |
| `rl-metrics-all-aggregation-prime-rl.patch` | Logs rollout metrics aggregated over all environments as `metrics/all/*`. |
| `rl-buffer-round-robin-sampling-prime-rl.patch` | Adds `orchestrator.buffer.env_sampling_strategy` (`random` or `round_robin`) and per-environment batch metrics. |
| `rl-rollout-task-state-column-prime-rl.patch` | Keeps the `task` column in rollout state. |
| `rl-local-inference-ready-prime-rl.patch` | Waits until the local vLLM server answers before training starts. |
| `rl-vllm-dp-coordinator-timeout-prime-rl.patch` | Fails with an error instead of hanging when the vLLM data-parallel coordinator does not start. |
