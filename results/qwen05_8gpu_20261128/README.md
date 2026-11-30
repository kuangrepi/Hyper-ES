# Qwen 0.5B measured end to end efficiency

A completed single-seed comparison using the **same eight NVIDIA GeForce RTX 3090
(24 GiB) GPUs**, sequentially allocated to Hyper-ES and GRPO-LoRA. The run completed
on November 29, 2026 (UTC). This is a measured supplement to the paper's extrapolated
efficiency estimate, not a replacement for multi-seed accuracy results.

## Main measurements

| Method | Elapsed hours | Allocated GPU-hours | Single-device sampled peak memory GB |
|---|---:|---:|---:|
| Hyper-ES | 5.623 | 44.984 | 25.766 |
| GRPO-LoRA | 5.310 | 42.483 | 25.769 |

Decimal points denote fractional hours, not thousands separators. Memory uses
decimal GB; both whole-device peaks are approximately 24.00 GiB. GPU-hours include
idle time on the allocated eight-card set. Final testing is excluded. Hyper-ES is
about **18.8 minutes (5.89%) slower** in this run, with essentially the same sampled
whole-device peak. These measurements do not establish a speed or peak-memory advantage.

| Hyper-ES stage | Elapsed hours |
|---|---:|
| Direction generation | 3.179 |
| Grid search | 0.376 |
| CMA-ES including final export | 2.071 |

The main Hyper-ES interval begins immediately before the first direction launch
and ends when the final search evaluation result is received. Stage times use
whole-process boundaries, so their sum differs slightly from the main interval.
GRPO-LoRA includes startup, training, validation, checkpoints and final adapter export.
Ten directions are scheduled in batches of eight and two; the entire eight-card
allocation is charged throughout, including the partially occupied second batch.

## Accuracy

Accuracy in percent, greedy decoding, one expert/data seed (605):

| Dataset | Hyper-ES | GRPO-LoRA |
|---|---:|---:|
| Search validation set | 61.17 | 58.83 |
| GSM8K | 50.11 | 50.72 |
| SVAMP | 62.33 | 62.67 |
| MultiArith | 93.89 | 92.78 |
| GSM-Hard | 17.29 | 17.44 |
| Four-test macro average | 55.905 | 55.901 |

The test macro averages are effectively tied; this single run does not establish
an accuracy improvement. Validation accuracy is measured on the search set and
must not be treated as an independent generalization estimate.

Actual gradient-updated prompt draws were **17,920 versus 19,968**, a **10.26%**
reduction. The frequently cited **10.4%** instead uses the nominal 20,000-row
baseline dataset as denominator. Each prompt generates eight rollout trajectories.
The measurements count actor-update inputs rather than unique questions.

## Protocol and caveats

- Qwen2.5-0.5B-Instruct, rank 32, alpha 64, global prompt batch 256, rollout group 8.
- Ten freshly trained directions, seven updates each; baseline 78 updates.
- DARE+TIES only: scale 1.0–3.0 by 0.1 and four dropout rates, 84 evaluations.
- CMA-ES: 960 coordinates, 50 generations, population 24, sigma 0.3, unit initial
  coordinate scales, unscaled sigmoid dropout, final distribution mean.
- Fixed 600-question search set; search uses extracted-answer equality. Both final
  models use the same MathVerify evaluator. Training and evaluation output limits
  are 1024 tokens; final/search total context is 2048 tokens.
- The paper's main text says 1024 training output tokens, whereas Table 7 says 2048.
  This run follows the main text and historical logs. Its grid follows Table 9's
  84 evaluations, rather than Appendix D.2's broader flag-combination description.
- Native training-worker allocated/reserved peaks were also recorded. They exclude
  other processes' allocations and must not be substituted for whole-device peaks.
- System RAM includes other host activity. Summed process RSS may double-count
  shared pages. Energy is integrated from sampled device power, not a wall meter.
- Whole-device memory sampling targeted 50 ms intervals; actual intervals and gaps
  are included in `stages.json`. The largest recorded stage gap was about 0.707 s.
- This bundle comes from the original research pipeline. The compact serial code
  in this release was packaged afterward and is not the timed implementation.

## Files

- `efficiency.csv` / `efficiency.json`: the three main measurements.
- `accuracy.json`: dataset-level scores, generation tokens, truncation counts and test generation time.
- `stages.json`: stage durations, sampled memory, utilization, estimated energy and host memory.
- `native_memory_and_counts.json`: per-direction/baseline native peaks and actual update inputs.
- `gradient_samples.json`: actual and nominal-denominator sample savings.
- `protocol.json`, `data_protocol.json`, `software_versions.json`: experimental settings.
- `grid.csv`, `es_history.json`: all 84 grid scores and 50-generation convergence history.
- `timing_boundaries.json`: original timing events.
- `MANIFEST.json`: SHA-256 hashes of exported machine-readable files.

Model weights, generated answers, host-specific paths/identifiers and large raw
telemetry are intentionally not included in this compact public bundle.
