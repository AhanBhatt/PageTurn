"""Load a pinned checkpoint locally with one BF16 model on the GPU."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from pageturn.assets import MODEL_PATHS
from pageturn.geometry import QWEN, Geometry
from pageturn.model.adapters import ADAPTERS, DecoderAdapter

# Compatibility aliases for v1 experiment scripts.
NUM_LAYERS = QWEN.num_layers
HIDDEN_SIZE = QWEN.hidden_size
NUM_QUERY_HEADS = QWEN.num_query_heads
NUM_KV_HEADS = QWEN.num_kv_heads
HEAD_DIM = QWEN.head_dim
MAX_LENGTH = QWEN.max_length


@dataclass(frozen=True)
class LoadedModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    geometry: Geometry
    adapter: type[DecoderAdapter]

    @cached_property
    def packed_layers(self):
        from pageturn.model.projections import PackedLayer

        return tuple(PackedLayer.from_layer(layer) for layer in self.model.model.layers)

    @property
    def device(self) -> torch.device:
        return self.model.model.embed_tokens.weight.device

    @property
    def eos_token_ids(self) -> frozenset[int]:
        eos = self.model.generation_config.eos_token_id
        return frozenset([eos] if isinstance(eos, int) else eos)

    def encode_prompt(self, prompt: str) -> list[int]:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )


def load_model(
    asset_dir: str | Path | None = None,
    device: str | torch.device = "cuda",
    *,
    model: str = "qwen",
) -> LoadedModel:
    """Read downloaded weights only. The named checkpoint determines the allowed adapter."""
    if model not in ADAPTERS:
        raise ValueError(f"Unknown model {model!r}. Choose from {tuple(ADAPTERS)}")
    adapter = ADAPTERS[model]
    asset_dir = MODEL_PATHS[model] if asset_dir is None else Path(asset_dir)
    if not asset_dir.is_dir():
        raise FileNotFoundError(
            f"Missing model assets at {asset_dir}. Run pageturn assets download --model {model}."
        )
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("The decoder requires CUDA with native BF16 support")
    config = AutoConfig.from_pretrained(asset_dir, local_files_only=True, trust_remote_code=False)
    geometry = adapter.validate(config)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(device)[0] < 8:
        raise RuntimeError("The decoder requires CUDA with native BF16 support")
    weights = AutoModelForCausalLM.from_pretrained(
        asset_dir,
        config=config,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device).eval()
    if any(p.device != weights.device or p.dtype != torch.bfloat16 for p in weights.parameters()):
        raise RuntimeError("Expected all model weights on one CUDA device in BF16")
    if weights.lm_head.weight is not weights.model.embed_tokens.weight:
        raise RuntimeError("Expected the embedding and output weights to remain tied")
    if weights.generation_config.eos_token_id is None:
        raise ValueError("The model checkpoint did not supply EOS token IDs")
    tokenizer = AutoTokenizer.from_pretrained(asset_dir, local_files_only=True, trust_remote_code=False)
    return LoadedModel(weights, tokenizer, geometry, adapter)
