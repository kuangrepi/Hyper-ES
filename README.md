# Hyper-ES

Code for **Hyper-ES: Effective Evolution Strategies for LLM Reasoning via Descent Direction Merging**.
[Paper](https://arxiv.org/abs/2608.05541).

## Initial code and measurement release

This release includes a compact DARE–TIES/CMA-ES reference implementation,
a GPU resource measurement tool, and measured Qwen2.5-0.5B results on eight
RTX 3090 GPUs. The full GRPO direction-training pipeline and the persistent,
parallel evaluation scheduler are not included yet.

The published measurements were obtained with the original research pipeline,
**not with the newly packaged serial reference**. The reference demonstrates
the search algorithm; it is not a reproduction of the reported wall-clock time.

| Component | Location |
|---|---|
| Cached LoRA deltas, DARE–TIES, rank-r reconstruction | [`hyper_es/merge.py`](hyper_es/merge.py) |
| 84-point grid and layer-wise CMA-ES | [`hyper_es/search.py`](hyper_es/search.py) |
| Whole-device resource sampling | [`tools/measure.py`](tools/measure.py) |
| Measured efficiency and accuracy | [`results/qwen05_8gpu_20261128`](results/qwen05_8gpu_20261128) |

## Minimal search

Python 3.10 or newer is required. Install a PyTorch build suitable for your hardware,
then the core dependencies:

```bash
pip install -r requirements-core.txt
python -m unittest discover -s tests -v
```

Provide ordinary PEFT LoRA adapters from the same base model with matching rank,
alpha and module layout. Each adapter directory must contain
`adapter_config.json` and `adapter_model.safetensors`. Qwen-style attention and
MLP modules are supported; DoRA, RSLoRA, trained biases and per-module rank/alpha
patterns are rejected rather than silently misinterpreted.

The evaluator is an importable Python function with this interface:

```python
def score(adapter_directory: str, config: dict) -> float:
    # Evaluate this adapter on your fixed validation set.
    # Return accuracy in [0, 1], not percentage points.
    ...
```

For example, after implementing `my_evaluator.score`:

```bash
python -m hyper_es.search \
  --adapters adapters/step_1 adapters/step_2 adapters/step_3 \
  --evaluator my_evaluator:score \
  --device cuda:0 --output runs/new_search
```

List all ten direction adapters for the 0.5B setting. The search uses
scale 1.0–3.0 in increments of 0.1, dropout rates 0.3/0.5/0.7/0.9 and DARE+TIES
only (84 grid evaluations), followed by 50 CMA-ES generations, population 24,
initial sigma 0.3 and unit coordinate scales. Dropout logits use sigmoid;
mixing weights use softmax. Normalizing positive weights is equivalent to
using their exponentials in the weighted TIES ratio and sign election.
The final adapter is constructed from the final distribution mean.

DARE masks are not divided by the keep probability. The global merge multiplier
is `scale × number_of_directions`. Full BA deltas are cached, then merged
matrices are reconstructed as rank-r LoRA adapters using randomized SVD.
The reference seeds PyTorch at startup; its serial execution order and SVD
randomness need not reproduce the original parallel run's exact outputs.
It does not train directions, download models, or supply a task-specific evaluator.

## Resource measurement

```bash
pip install -r requirements-measurement.txt
python tools/measure.py --gpus 0,1,2,3,4,5,6,7 \
  --output measurements/new_run -- python your_foreground_pipeline.py
```

Use an exclusively allocated GPU set and a foreground pipeline that waits for
all workers. The tool checks that selected GPUs have no compute processes at
startup and sets `CUDA_VISIBLE_DEVICES`; this is not a cluster-wide reservation
or protection against other jobs starting later.

It records whole-device memory at a target 20 Hz and power/utilization at roughly
1 Hz. Actual sample intervals are reported. GPU-hours mean **allocated GPU count
times elapsed hours**, including idle gaps. Power integration is an estimate;
memory is a sampled peak, not a guaranteed instantaneous maximum. Process-tree
RSS can double-count shared pages. This generic wrapper times the whole command;
the published experiment additionally used explicit first-direction and final-ES
evaluation events. Native PyTorch allocator peaks require instrumentation inside
training workers and are distinct from the sampled whole-device metric.
