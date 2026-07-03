# Hermes Agent + Qwen3.6-27B on 16GB VRAM — Full Optimization Guide

## Summary

This repository documents a complete research and optimization journey for
running Qwen3.6-27B family models with Hermes Agent on 16GB VRAM hardware
using ik_llama.cpp. It covers:

- **Quantization tradeoffs** between IQ4_XS, Q3_K_XL, and other quant variants
- **Critical bugs** discovered in the Hermes + ik_llama.cpp integration
- **Source-level fixes** for ik_llama.cpp checkpoint restore failures
- **Battle-tested server configurations** for 16K to 192K context workflows

All findings are based on real-world long-context agentic workflows on an
RTX 3080 Laptop (16GB VRAM).

For the isolated source-level checkpoint patch only, see:
[ik-llama-checkpoint-fix](https://github.com/ddjfw/ik-llama-checkpoint-fix)

---

## Environment

| Component | Details |
|-----------|---------|
| GPU | NVIDIA RTX 3080 Laptop (16GB VRAM) |
| Models tested | Qwen3.6-27B-Omnimerge-v4-IQ4_XS, Ornstein3.6-27B-MTP-NSC-ACE-SABER-IQ4_XS, Qwen3.6-27B-Q3_K_XL |
| Runtime | ik_llama.cpp (build 4551, commit 3f40e73c) |
| Client | Hermes Agent v0.15.1 |
| OS | Windows |
| Context tested | Up to 135K tokens |

---

## Part 1: Quantization Research — IQ4_XS vs Q3_K_XL

### Background

All testing was done on Qwen3.6-27B variants targeting 16GB VRAM.
The key question was: **which quantization strategy best balances
model quality, context length, and stability on 16GB VRAM?**

### Models Compared

| Model | Size | Strategy | Output bits |
|-------|------|----------|-------------|
| Qwen3.6-27B-Omnimerge-v4-IQ4_XS | ~12.76GB | Mixed-bit, avg ~4bit | iq5_k output override |
| Qwen3.6-27B-Q3_K_XL | larger | 3-bit knowledge, 8-bit output | q8_0 output |
| Qwen3.6-27B-Q3_K_M | smaller | 3-bit balanced | 3-bit output |

### Key Finding: Output Layer Matters More Than Average BPW

The Omnimerge-v4-IQ4_XS model uses a deliberate output weight override:
the GGUF optimizer chose `iq4_k` for `output.weight`, but this was
manually overridden to `iq5_k` (+152 MB). The reasoning:

> Under-quantizing the output head creates systematic logit errors
> that compound across generations. Every token's logits pass through
> this layer.

This mirrors a common pattern in community Qwen3.6 quants — universally
protecting the output tensor at q8_0 or higher regardless of the overall
bit budget.

### Practical Results on Hermes Agentic Workflows

| Model | Stability on Hermes | Long context (80K+) | Notes |
|-------|---------------------|---------------------|-------|
| IQ4_XS (Omnimerge-v4) | ❌ Failed initially | ❌ | Bugs in runtime, not model quality |
| Q3_K_XL (q8 output) | ✅ Worked | ⚠️ Degraded logic | 3-bit knowledge causes misjudgment |
| Q3_K_M | ✅ Worked | ⚠️ | Balanced but weaker output |
| IQ4_XS (after fixes) | ✅ Stable | ✅ | Best overall after runtime fixes |

**Conclusion:** The IQ4_XS failures were **not a model quality issue**.
They were caused entirely by runtime bugs in ik_llama.cpp and Hermes
integration. After applying the fixes described in Part 2, IQ4_XS
outperformed Q3_K_XL for agentic tasks.

### Why Q3_K_XL (q8 output) Was Not the Best Choice

The Q3_K_XL approach protects the output at q8_0 while dropping
mid-layer knowledge to 3-bit. In practice on long-context agentic tasks:

- The model frequently misjudged situations
- Mishandled interpretation of its own prior decisions
- Required more human intervention to correct reasoning errors
- MoE variants failed consistently at 80K+ context

The IQ4_XS approach (4-bit base + iq5_k output) proved to be
the better tradeoff for 16GB VRAM agentic workflows.

---

## Part 2: Bugs Found and Fixed

### Bug 1: Checkpoint Churn (0.20 tok/s)

**Symptom:** Token generation dropping to 0.20 tok/s.
Single responses taking 32+ minutes.

```log
prompt eval time = 417680.51 ms / 26845 tokens
eval time       = 1546036.93 ms / 303 tokens (0.20 tokens per second)
total time      = 1963717.44 ms / 27148 tokens
```

**Root Cause:** The checkpoint system in ik_llama.cpp was
non-functional for Qwen3.6-style hybrid/recurrent models.
Checkpoints were created but never successfully restored.
Every cache miss triggered full prompt replay from position 0,
and checkpoint overhead during replay made it catastrophically slow.

**Quick Fix:**

```bash
--ctx-checkpoints 0
```

**Permanent Fix:** Source-level patch to `examples/server/server-context.cpp`

Three changes:
1. Checkpoint search logic — matches on `pos_max <= pos_next`
2. Minimum token threshold — lowered from 64 to 4
3. Interval guard rewrite — auto-computes from `n_ctx / ctx_checkpoints_n`

After the patch, results with `--ctx-checkpoints 8`:

| Metric | Before | After |
|--------|--------|-------|
| Token generation | 0.20 tok/s | ~12 tok/s |
| Checkpoint restore | Always failed | 40-50ms |
| 68.9K token prefill | 111 seconds | 41 seconds |

See: [ik-llama-checkpoint-fix](https://github.com/ddjfw/ik-llama-checkpoint-fix)

---

### Bug 2: --reasoning-format deepseek Breaks Hermes Compression

**Symptom:** Hermes context compression triggers but never commits.
The next request still carries the full pre-compaction prompt.
Context window fills up prematurely and the model hits token limits
— this was the initial failure mode observed with IQ4_XS on Hermes.

**Root Cause:** The `deepseek` reasoning format repackages `<think>`
blocks into a separate `reasoning_content` JSON field. This restructuring
interferes with Hermes's internal compression pipeline, which expects
raw model output to parse tool calls and structured responses.

**Fix:**

```bash
--reasoning-format none
```

The model still generates `<think>` blocks. The server passes output
through without restructuring. After this change, Hermes compression
correctly commits to the session.

> **Note:** `--reasoning-format deepseek-legacy` keeps tags in
> `message.content` while also populating `message.reasoning_content`.
> This may be useful when the frontend requires a specific format.

---

### Bug 3: Hermes Auxiliary Title Generation Loop

**Symptom:** Session freezes after main response is delivered.
Server logs show repeated small requests (~600-1000 tokens) being
sent and cancelled every 30 seconds.

```log
slot.prompt.tokens.size() = 673
srv stop: cancel task, id_task = 15217
Auxiliary title generation failed: Request timed out.
```

**Root Cause:** Hermes auto-generates session titles using the same
local model endpoint. On slow hardware this times out, retries,
times out again, and creates a blocking loop.

**Fix in Hermes `config.yaml`:**

```yaml
agent:
  task_completion_guidance: false
  environment_probe: false

display:
  turn_completion_explainer: false

auxiliary:
  title_generation:
    provider: auto
    timeout: 1
```

> **Note:** `provider: none` does not work — Hermes tries to look up
> a provider literally named "none" and asks for `NONE_API_KEY`.
> Use `timeout: 1` to make it fail immediately instead.

**Hard disable (title_generator.py):**

```python
def maybe_auto_title(...) -> None:
    return  # hard disable
```

---

### Bug 4: Prompt Cache RAM Exhaustion

**Symptom:** Repeated full prompt reprocessing on every turn.
With 16 checkpoints enabled, a single 18K-token cached prompt
consumed over 5GB of cache RAM, exceeding the 4GB default.

**Fix:**

```bash
-cram 14336
-cram-n-min 100
```

---

### Bug 5: SWA Cache Miss on Context Structure Changes

**Symptom:** Server shows full prompt replay even after compaction.
Hermes sends a small ~6K compacted context, but the server still
replays 80K of pre-compaction state.

**Root Cause:** ik_llama.cpp cannot safely resume from a partially
reused KV state on Qwen3.6's SWA/recurrent architecture. Any change
to the prompt structure between turns (tool calls, compression
summaries, steering messages) causes cache reuse to fail and triggers
full reprocessing.

**Status:** Structural to the model architecture. Cannot be fully
eliminated via configuration. The checkpoint patch (Bug 1 fix)
significantly reduces the cost of each replay, making this tolerable.

---

## Part 3: Recommended Runtime Configuration

### Stable Daily Driver (32K, MTP ON) — Recommended

```bash
llama-server.exe ^
  -m "Ornstein3.6-27B-MTP-NSC-ACE-SABER-IQ4_XS.gguf" ^
  -c 32768 ^
  -b 512 -ub 256 ^
  -t 8 -tb 12 ^
  -ngl 999 ^
  -fa on ^
  -ctk q6_K -ctv q6_K ^
  -khad -vhad ^
  -np 1 ^
  -cram 14336 ^
  -cram-n-min 100 ^
  --ctx-checkpoints 8 ^
  --spec-type mtp --spec-draft-n-max 2 --spec-draft-p-min 0.75 ^
  --reasoning-format none ^
  --temp 0.6 --top-p 0.95 --top-k 20 ^
  --jinja ^
  --peg ^
  --host 127.0.0.1 --port 8080 ^
  --no-mmap
```

### Long Context (135K, MTP OFF)

```bash
llama-server.exe ^
  -m "Ornstein3.6-27B-MTP-NSC-ACE-SABER-IQ4_XS.gguf" ^
  -c 135000 ^
  -b 128 -ub 64 ^
  -t 8 -tb 12 ^
  -ngl 999 ^
  -fa on ^
  -amb 128 ^
  -ctk q4_0 -ctv q4_0 ^
  -khad -vhad ^
  -np 1 ^
  -cram 14336 ^
  -cram-n-min 100 ^
  --ctx-checkpoints 8 ^
  --reasoning-format none ^
  --temp 0.6 --top-p 0.95 --top-k 20 ^
  --jinja ^
  --peg ^
  --host 127.0.0.1 --port 8080 ^
  --no-mmap
```

See `ornstein.bat` for the full interactive launcher with all presets.

---

## Part 4: Context Preset Reference

| Preset | CTX | Batch/UB | KV Cache | MTP | Notes |
|--------|-----|----------|----------|-----|-------|
| 16K-Safe | 16K | 256/128 | q6_K | ON | Stable |
| 32K-Safe | 32K | 512/256 | q6_K | ON | **Recommended** |
| 32K-Agent | 32K | 512/256 | q4_0 | ON | LangGraph |
| 48K-Agent | 48K | 256/128 | q4_0 | ON | Extended agent |
| 16K-Quality | 16K | 256/128 | q8_0 | ON | Precision |
| 32K-Quality | 32K | 512/256 | q8_0 | ON | Precision |
| 16K-Speed | 16K | 2048/1024 | q4_0 | ON | Fast prefill |
| 32K-Speed | 32K | 2048/1024 | q4_0 | ON | Fast prefill |
| 64K-Long | 64K | 256/128 | q4_0 | ON | Long context |
| 96K-Long | 96K | 256/128 | q4_0 | OFF | RAG |
| 110K-Long | 110K | 256/128 | q4_0 | OFF | Deep research |
| 135K-Extreme | 135K | 128/64 | q4_0 | OFF | Max context |
| 160K-Long | 160K | 128/64 | q4_0 | OFF | Experimental |
| 192K-Extreme | 192K | 64/64 | q4_0 | OFF | Experimental |

---

## Related

- [ik-llama-checkpoint-fix](https://github.com/ddjfw/ik-llama-checkpoint-fix)
— Isolated source-level checkpoint patch for ik_llama.cpp

- [HuggingFace Discussion Thread](https://huggingface.co/k0valik/Qwen3.6-27B-Omnimerge-v4-IQ4_XS-12.76GiB-GGUF/discussions/1)
— Full original discussion including community feedback from model author

---

## License

MIT
