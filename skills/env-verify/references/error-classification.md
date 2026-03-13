# Error Classification by Layer

When inference fails, classify the error to identify which layer is responsible.

## Layer Model

```
Layer 4: FlagGems / FlagCX / FlagTree  (multi-chip operators)
Layer 3: vllm-plugin-FL               (operator routing)
Layer 2: vLLM 0.13.0                  (serving framework)
Layer 1: Model code                   (modeling files, imports, configs)
Layer 0: Environment                  (PyTorch, CUDA/SDK, Python deps)
```

## Classification Rules

| Error Pattern | Layer | Meaning |
|--------------|-------|---------|
| `ImportError: No module named X` | 0 (env) | Missing Python package |
| `ModuleNotFoundError` in model files | 1 (model) | Model needs a dep not installed |
| `CUDA error` / `CUDA out of memory` | 0 (env) | Driver or memory issue |
| `RuntimeError: NCCL error` | 0 (env) | Communication backend issue |
| `torch_npu` / `torch_musa` errors | 0 (env) | Vendor PyTorch plugin issue |
| `torch.xxx not found` / `no attribute` | 0 (env) | PyTorch version mismatch |
| `KeyError` in model config | 1 (model) | Config mismatch with vLLM version |
| `ValueError: Unsupported model` | 1 (model) | vLLM doesn't support this model arch |
| `FileNotFoundError` for model files | 1 (model) | Corrupt or incomplete download |
| `vllm.xxx error` / `vllm.engine` | 2 (vLLM) | vLLM internal bug or config |
| `vllm_fl.xxx error` | 3 (plugin) | Plugin code bug |
| `FlagGems operator not found` | 4 (multi-chip) | Missing op implementation |
| `Triton compilation error` | 4 (multi-chip) | FlagTree backend issue |
| `flagcx.xxx error` | 4 (multi-chip) | FlagCX communication issue |
| `Numerical mismatch / NaN` | 4 (multi-chip) | Operator precision issue |
| `Segmentation fault` | 0 or 4 | Native code crash — check stack trace |
| `OOM` / `Killed` | 0 (env) | Insufficient GPU or system memory |
| Server hangs (no response) | any | Deadlock — check if all_reduce involved |

## Isolation Strategy

- **env-verify** runs with Layer 4 disabled → any error is Layers 0-3
- **model-verify Run A** also disables Layer 4 → model-specific errors in Layers 0-3
- **model-verify Run B** enables Layer 4 → new errors are Layer 4
- **Diff(Run A, Run B)** = errors caused specifically by multi-chip stack
