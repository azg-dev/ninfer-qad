"""NInfer conversion override for nvidia/Qwen3.8-27B-NVFP4-QAD.

The official `qwen3_8_27b_nvfp4` recipe was written for
nvidia/Qwen3.8-27B-NVFP4, which keeps the DeltaNet (linear_attn)
projections in FP8 and ships lm_head unquantized. The QAD checkpoint
(quantization-aware distillation, NVIDIA ModelOpt v0.48) stores the
linear_attn projections and lm_head as NVFP4 instead, so the official
import geometry checks fail against it.

This override re-imports every text projection from whatever encoding
the checkpoint actually stores (NVFP4 or FP8, detected per tensor), and
regenerates the FP8 output head from the BF16 base weights because
NInfer has no NVFP4 output-head kernel.

Usage (from the NInfer repository root, Python 3.11 + PyTorch):

    python3 -m tools.convert \
      --model /path/to/Qwen3.8-27B \
      --recipe qwen3_8_27b_nvfp4 \
      --source quantized=/path/to/Qwen3.8-27B-NVFP4-QAD \
      --override /path/to/qwen3_8_27b_nvfp4_qad_override.py \
      --components text,vision,mtp \
      --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
      --proposal \
      --name qwen3.8-27b \
      --out models/qwen3_8_27b_nvfp4_qad.ninfer

Tested against Neroued/ninfer master as of 2026-11-19. Not yet run
end-to-end; see README.md for the known first-run risks.
"""

from tools.convert.methods import fp8_row_maxabs, import_encoded

FP8 = "fp8_e4m3fn_row_bf16"
NVFP4 = "nvfp4"

# Logical projection suffix -> checkpoint module stem (tools/convert/qwen3_5.py).
# gdn/a_projection and gdn/b_projection (in_proj_a/in_proj_b, N=48) are absent on
# purpose: CUTLASS FP4 needs N % 64 == 0, they stay BF16 via the base recipe.
_PROJ = {
    "attention/query": "self_attn.q_proj",
    "attention/gate": "self_attn.q_proj",
    "attention/key": "self_attn.k_proj",
    "attention/value": "self_attn.v_proj",
    "attention/output": "self_attn.o_proj",
    "gdn/query": "linear_attn.in_proj_qkv",
    "gdn/key": "linear_attn.in_proj_qkv",
    "gdn/value": "linear_attn.in_proj_qkv",
    "gdn/z": "linear_attn.in_proj_z",
    "gdn/output": "linear_attn.out_proj",
    "mlp/gate": "mlp.gate_proj",
    "mlp/up": "mlp.up_proj",
    "mlp/down": "mlp.down_proj",
}


def _stored_format(store, layer, stem):
    """Encoding the checkpoint actually carries for this module, or None."""
    for prefix in (
        f"model.language_model.layers.{layer}.{stem}",
        f"model.layers.{layer}.{stem}",
    ):
        try:
            if store.has(prefix + ".weight_packed"):
                return NVFP4
            info = store.describe(prefix + ".weight")
        except Exception:
            continue
        if info.dtype == "F8_E4M3":
            return FP8
        return None
    return None


def configure(model, recipe, sources):
    quantized = sources["quantized"]
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        parts = name.split("/")
        stem = _PROJ.get("/".join(parts[3:]))
        if stem is None:
            continue
        fmt = _stored_format(quantized, parts[2], stem)
        if fmt is None:
            continue  # unquantized in this checkpoint; keep the base recipe choice
        recipe.assign(
            name,
            format=fmt,
            method=import_encoded,
            source=model.source(name, quantized, fmt),
            activation_policy="AllowA4" if fmt == NVFP4 else "AllowA8",
        )
    # QAD quantizes lm_head to NVFP4, but NInfer ships no NVFP4 output-head
    # kernel. Rebuild the FP8 head from the BF16 base weights, the same way
    # the base recipe builds the token embedding.
    recipe.assign(
        "text/output_head",
        format=FP8,
        method=fp8_row_maxabs,
        source=model.source("text/output_head", sources["base"]),
    )
