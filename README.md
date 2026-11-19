# ninfer-qad

Convert NVIDIA's [Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD)
checkpoint into a [NInfer](https://github.com/Neroued/ninfer) `.ninfer` artifact
for Blackwell GPUs (RTX 50 series, sm_120).

Status: **untested override, expect one first-run fix** (see "Known risks").
Checked against Neroued/ninfer master on 2026-11-19.

## Why an override

NInfer's built-in `qwen3_8_27b_nvfp4` recipe already imports NVIDIA NVFP4
checkpoints, but it was written for the older `nvidia/Qwen3.8-27B-NVFP4`
(PTQ) release. The QAD release (quantization-aware distillation, NVIDIA
ModelOpt v0.48, published 2026-11-04) differs in exactly three ways:

| Tensor group | Old NVFP4 checkpoint | QAD checkpoint | Official recipe expects |
| --- | --- | --- | --- |
| `linear_attn.in_proj_qkv` / `in_proj_z` / `out_proj` | FP8 | **NVFP4** | FP8 |
| `lm_head` | unquantized | **NVFP4** | FP8 import |
| `mlp.*` (layers 56-63) | FP8 | NVFP4 (truncated config, auto-detected) | FP8 |

The override (`qwen3_8_27b_nvfp4_qad_override.py`) probes each tensor's
stored encoding and imports it as-is, and rebuilds the output head in FP8
from the BF16 base model because NInfer ships no NVFP4 output-head kernel.

The engine side is already QAD-ready: master has NVFP4 kernels for the
fused qkv+z split (`n16384_k5120`, split rows 10240+6144) and the gated
DeltaNet output projection (`n5120_k6144`).

## Requirements

- NInfer checkout at current `master`, built (`cmake --build build --parallel`)
- Python 3.11 with PyTorch and NumPy
- ~110 GB disk for sources + artifact; CUDA GPU used by default (`--device cpu` works, slow)

## Convert

```bash
hf download Qwen/Qwen3.8-27B --local-dir ~/models/Qwen3.8-27B
hf download nvidia/Qwen3.8-27B-NVFP4-QAD --local-dir ~/models/Qwen3.8-27B-NVFP4-QAD

git clone https://github.com/Neroued/ninfer.git && cd ninfer
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

python3 -m tools.convert \
  --model ~/models/Qwen3.8-27B \
  --recipe qwen3_8_27b_nvfp4 \
  --source quantized=~/models/Qwen3.8-27B-NVFP4-QAD \
  --override /path/to/qwen3_8_27b_nvfp4_qad_override.py \
  --components text,vision,mtp \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name qwen3.8-27b \
  --out models/qwen3_8_27b_nvfp4_qad.ninfer
```

Add `--source dflash2=~/models/Qwen3.8-27B-DFlash2` and `dflash2` in
`--components` if you also want the DFlash2 speculative backend.

## Run

```bash
./build/rtx5090-release/apps/ninfer models/qwen3_8_27b_nvfp4_qad.ninfer \
  --max-context 262144 --kv-capacity auto
```

Weights need ~17 GiB VRAM; a 32 GB card leaves room for useful context.

## Known risks (first run)

1. **Fused activation calibration.** NInfer fuses `in_proj_qkv` + `in_proj_z`
   into one NVFP4 split op, and a shared A4 input requires identical
   calibration. ModelOpt calibrates the two modules independently, so their
   `input_scale` scalars may differ. If conversion or startup rejects them,
   change the gdn entries in the override to `activation_policy="AllowA8"`
   (A16 fallback path) and reconvert.
2. **lm_head route.** If the regenerated FP8 head perplexity-regresses,
   alternatives: import the NVFP4 codes and dequantize to BF16/Q8 instead
   (needs a small custom method, not just an override).
3. **Upstream may do this for you.** NInfer publishes ready-made artifacts;
   a QAD build may appear in the download table, making this repo obsolete.

## License

The override is MIT. The converted weights are governed by the NVIDIA Open
Model Agreement; Qwen3.8-27B itself is Apache 2.0.
