# gguf2strata

A one-command CLI that turns **GGUF models + GGUF LoRAs** into ready-to-serve **Strata** profiles — without hand-editing JSON files, manually splitting trunks, or wrestling with pack folders.

## What it automates

1. **Inspect any GGUF or LoRA** (`gguf2strata inspect`) — shows architecture, shards, PLE table location, whether a Qwen4 trunk split is needed, or LoRA rank/alpha/target layers.
2. **Merge GGUF LoRAs directly onto quantized GGUFs** (`merge-lora` / `apply-lora` / `import --lora`) — supports:
   - Standard 2D linear projections (`attn_output`, `ssm_out`, `ffn_down_shexp`, `ple_value`, etc.)
   - **3D MoE routed experts** (`ffn_down_exps`, `ffn_gate_exps`, `ffn_up_exps`) streamed in low-RAM chunks
   - **Embedding tables** (`token_embd.weight`) with the exact GGML `ggml_get_rows` orientation
   - Stacking multiple LoRAs with per-adapter scales (`--lora a.gguf:1.0 --lora b.gguf:0.5`)
   - Untouched tensors are copied raw byte-for-byte with zero re-quantization loss; KV metadata (tokenizer, chat template, etc.) is preserved byte-for-byte.
3. **Auto-prepare Strata's required files** — Qwen4 40-layer trunk split (`qwen4_split_gguf.py`), companion pack folder (`iq_pack.py --compat-bf16`), uniform `expert-profile`, and BF16/F16/Q8_0 MTP runtime packing.
4. **Clean daily serving** (`gguf2strata list` / `gguf2strata serve <alias>`) — switch models by short name and toggle `--port`, `--no-vision`, `--no-mtp`, `--spec`, `--kv`, or `--ctx` on the fly without editing JSONs.

> **Note on supported models:** Strata uses compiled per-architecture engines ("shapes"). `gguf2strata` supports every GGUF family Strata's engines run — including **Qwen4-35B-A3B** (`qwen4exp`), **Qwen3.8-Flash-Next** (`qwen35moe` / `qwen3next`), **Qwen3.6-35B-A3B** (`qwen3moe`), and **Ling-3.2-Air** (`bailingmoe2`). Run `gguf2strata inspect <file.gguf>` to check any file in under a second.

---

## Install (zero virtualenv needed)

The included launcher automatically uses Strata's own bundled Python 3.12 (which already ships `numpy` and `gguf`):

```bash
chmod +x bin/gguf2strata
ln -sf "$(pwd)/bin/gguf2strata" ~/.local/bin/gguf2strata
gguf2strata doctor
```

---

## Quick Examples

### 1. Apply a LoRA to an existing Strata model (keeps original untouched)

```bash
gguf2strata apply-lora cyber-frost-35b \
  --lora /path/to/Qwen4-35B-A3B-Uncensored-LoRA.gguf \
  --name cyber-frost-uncensored \
  --out-dir /path/to/fast-ssd/strata-models
```

Or apply a LoRA directly onto a trunk `.gguf` while inheriting PLE / MTP / vision / port settings from an existing profile:

```bash
gguf2strata apply-lora /path/to/trunk40-DarkCyberFrost-q8_0.gguf \
  --inherit cyber-frost-35b \
  --lora /path/to/Qwen4-35B-A3B-Uncensored-LoRA.gguf \
  --name darkcyberfrost-uncensored \
  --out-dir /path/to/fast-ssd/strata-models
```

### 2. Import a brand-new GGUF model (multi-shard or single-file)

```bash
gguf2strata import /path/to/MyQwen4-Q8_0-00001-of-00002.gguf \
  --name my-qwen4 \
  --out-dir /path/to/strata-models \
  --mtp /path/to/mtp-bf16.gguf \
  --mmproj /path/to/mmproj-bf16.gguf \
  --port 9931 \
  --kv fp16 \
  --ctx 131072
```

Add `--lora /path/to/adapter.gguf` to merge a LoRA during the same import command.

### 3. List & Serve any model

```bash
gguf2strata list
gguf2strata serve darkcyberfrost-uncensored
gguf2strata serve darkcyberfrost-uncensored --port 9931 --no-vision --spec 3 --spec-min-p 0.5
gguf2strata serve darkcyberfrost-uncensored --loop --loop-passes 2   # Qwen4 Loop adapter (auto-disables MTP)
gguf2strata serve darkcyberfrost-uncensored --plan                  # dry-run: show exact engine command
```

### 4. Standalone GGUF LoRA merge (even without Strata)

```bash
gguf2strata merge-lora base.gguf \
  --lora adapter1.gguf:1.0 \
  --lora adapter2.gguf:0.5 \
  --out merged.gguf
```

If merging onto an exotic i-quant (e.g. `IQ3_XXS`) that cannot be re-encoded in Python, pass `--fallback-dtype Q8_0` to re-encode only the LoRA-touched tensors as `Q8_0` while keeping all other tensors untouched.

---

## Running Tests

```bash
~/.local/share/strata/components/control/*/python/bin/python3.12 -m unittest discover -s tests -v
```
