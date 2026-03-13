---
name: env-verify
description: |
  Verify the base serving stack (Layers 0-3) using Qwen3-0.6B with FlagGems/FlagCX
  disabled. Downloads small model, runs offline inference + vllm serve + OpenAI
  request. Isolates environment errors from multi-chip operator errors.
user-invokable: true
allowed-tools: "Bash(*) Read Edit Write Glob Grep WebSearch WebFetch AskUserQuestion"
---

# Environment Verification (Qwen3-0.6B)

Verify Layers 0-3 (env, model, vLLM, plugin) work end-to-end using a small model
with multi-chip operators **disabled**. Any error found here is NOT caused by
FlagGems/FlagCX/FlagTree — it's a base-stack issue.

## Skill Components

```
env-verify/
├── SKILL.md                            # This file — execution flow
├── scripts/
│   ├── run_offline_inference.py         # Phase A: load model + generate (JSON output)
│   └── test_serve_mode.py              # Phase B: start server, health, chat (JSON output)
└── references/
    └── error-classification.md          # Layer-based error classification rules
```

**Shared scripts:** `run_offline_inference.py` and `test_serve_mode.py` are also
used by the `model-verify` skill with different arguments (target model, TP size).

## Prerequisites

- Running container with vLLM 0.13.0 + vllm-plugin-FL installed (from `install-stack`)
- FlagGems/FlagTree/FlagCX may or may not be installed — doesn't matter for this step

If invoked standalone, ask for container name.
If invoked from `/flagrelease`, container name and install results are passed as context.

## Execution Flow

### Step 1: Download Qwen3-0.6B

Skip if `/data/models/Qwen3-0.6B/config.json` already exists inside container.

```bash
docker exec <CONTAINER> python3 -c "
from modelscope import snapshot_download
snapshot_download('Qwen/Qwen3-0.6B', local_dir='/data/models/Qwen3-0.6B')
"
```

If `modelscope` not installed, install it first:
```bash
docker exec <CONTAINER> pip install ${PIP_INDEX} modelscope
```

**Timeout:** 300s for download.

### Step 2: Phase A — Offline Inference

Copy and run `scripts/run_offline_inference.py` inside the container with
multi-chip stack disabled:

```bash
docker cp <SKILL_DIR>/scripts/run_offline_inference.py <CONTAINER>:/tmp/
docker exec <CONTAINER> bash -c '
export USE_FLAGGEMS=0
unset FLAGCX_PATH
timeout 120 python3 /tmp/run_offline_inference.py \
    --model /data/models/Qwen3-0.6B
'
```

Parse the JSON output. If Phase A fails, capture error and **still proceed to
Phase B** (different code path may reveal different errors).

### Step 3: Phase B — Serve Mode

Copy and run `scripts/test_serve_mode.py` inside the container:

```bash
docker cp <SKILL_DIR>/scripts/test_serve_mode.py <CONTAINER>:/tmp/
docker exec <CONTAINER> bash -c '
export USE_FLAGGEMS=0
unset FLAGCX_PATH
timeout 180 python3 /tmp/test_serve_mode.py \
    --model /data/models/Qwen3-0.6B \
    --health-timeout 120
'
```

The script handles server lifecycle internally: starts vllm serve, polls /health,
sends chat completion, stops server, and outputs JSON.

### Step 4: Classify Errors

If either phase failed, read `references/error-classification.md` and classify
each error by layer (0=env, 1=model, 2=vLLM, 3=plugin).

### Step 5: Produce Report

```json
{
  "status": "PASS | FAIL",
  "stage": "env-verify",
  "model": "Qwen3-0.6B",
  "flags": {"USE_FLAGGEMS": "0", "FLAGCX_PATH": "unset"},
  "result": {
    "model_download": "PASS | FAIL",
    "phase_a_offline": "PASS | FAIL",
    "phase_a_output": "...",
    "phase_b_serve": "PASS | FAIL",
    "phase_b_health": "PASS | FAIL",
    "phase_b_chat": "PASS | FAIL",
    "phase_b_response": "..."
  },
  "errors": [
    {
      "layer": "env | model | vllm | plugin",
      "phase": "A | B",
      "error": "...",
      "traceback": "...",
      "suggestion": "..."
    }
  ]
}
```

**Status logic:**
- `PASS` — both Phase A and Phase B succeed
- `FAIL` — either phase fails

## Error Handling

| Failure | Behavior |
|---------|----------|
| Model download fails | Report, retry once, then fail with report |
| vLLM import fails | Should be caught in install-stack; report and exit |
| Model loading crashes | Report (OOM, config, file corruption) |
| Inference produces garbage | Report output, flag as precision/dtype issue |
| Server hangs | Kill after timeout, capture logs |
| Phase A timeout | Kill after 120s, report as hang |
| Phase B timeout | Kill after 180s, report as hang |

**Rule:** Run BOTH phases regardless. Record all errors. Proceed to next pipeline
step if possible (unless fatal: segfault, OOM, device not found).

## Timeout Rules

| Operation | Timeout |
|-----------|---------|
| Model download | 300s |
| Phase A (offline inference) | 120s |
| Phase B (serve + test) | 180s |
