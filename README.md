# InferGen — independent research implementation

This project explores incremental decoding from cache-free PyTorch forward passes. It implements a subset of the ideas in [InferGen](https://arxiv.org/abs/2612.18018). It is an independent experiment, unaffiliated with the paper authors.

`infergen.compile` exports an ATen graph and derives state updates for supported causal operations. The runtime can save a prefix, branch requests, and reorder batches. The optional vLLM integration maps selected attention and convolution patterns to engine operators. Unsupported graphs can fail during capture or lowering. Check numerical agreement for your model before relying on generated outputs.

## Run the synthetic checks

Use a CUDA-enabled PyTorch installation on Linux. Run these commands from the project root. The checks create random tensors locally and require no model downloads.

```bash
PYTHONPATH=. python tests/rules.py
PYTHONPATH=. python tests/states.py
```

## Benchmark a local causal language model

Use a trusted, locally available checkpoint that fits on one GPU. The benchmark needs Transformers and Accelerate. The engine modes also need vLLM. These integrations depend on version-specific APIs. A reference combination is Python 3.12, PyTorch 2.11, Transformers 5.5 and vLLM 0.25. Optional window-attention paths use `flash_attn_interface`.

```bash
export HF_HUB_OFFLINE=1
export MODEL_DIR=/path/to/local/checkpoint
for mode in plain mapped fused nograph graph native; do
  python benchmark.py "$MODEL_DIR" "$mode" || break
done
```

The benchmark creates four synthetic 1,024-token prompts and generates 32 tokens per request. The timing includes prefill and decoding. It discards one warmup and reports the median-based throughput of three runs. The standalone mode compares full recomputation, compiled recomputation, and incremental decoding. The engine modes compare eager mapping, extra fusion, compilation with graph replay disabled, default graph execution, and the native engine. Engine transitions also change scheduling overhead. The benchmark measures throughput only. It does not check token equality or reproduce a particular dataset.

Keep checkpoints, prompts, and runtime logs outside the repository. Third-party libraries may print local configuration details during startup.

## DeepSeek-V3 FP8 experiment

The experimental backend targets the original DeepSeek-V3 configuration. `latent.py` matches shared low-rank KV projections and rotary keys. `moe.py` distinguishes routing offsets from temporal scans. `schedule.py` writes a residual program with MLA, dense and routed branches. `distributed.py` executes this plan using vLLM's DeepSeek-specific MLA, MoE, MLP and weight-loading components. This path requires architecture-specific integration. Strict numerical equivalence with native decoding remains unresolved.

Use a trusted local checkpoint. Start from the repository root. The guard and plan checks use meta tensors. The plan is generated locally and must match the checkpoint used in the next step.

```bash
export V3=/path/to/DeepSeek-V3
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD"
python tests/guards.py
python tests/v3probe.py
```

The full benchmark needs eight GPUs with sufficient memory for the FP8 checkpoint, KV cache and execution buffers. Both paths use the same four synthetic inputs. Use `eager`, `nograph` or `graph` to select the execution mode. Each invocation loads the full checkpoint.

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0
NATIVE=0 python tests/v3run.py graph
NATIVE=1 python tests/v3run.py graph
```

The probe checks the expected counts of latent states and grouped operations. Compare timing only after checking workload and numerical behavior separately. Never run these checks with Python assertions disabled.
