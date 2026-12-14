"""Load the pinned checkpoint locally with one BF16 model on the GPU."""

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

NUM_LAYERS = 28
HIDDEN_SIZE = 1536
NUM_QUERY_HEADS = 12
NUM_KV_HEADS = 2
HEAD_DIM = 128
MAX_LENGTH = 32_768


@dataclass(frozen=True)
class LoadedModel:
    model: Qwen2ForCausalLM
    tokenizer: PreTrainedTokenizerBase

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


def load_model(asset_dir: str | Path, device: str | torch.device = "cuda") -> LoadedModel:
    """Read only downloaded checkpoint files and validate the fixed model geometry."""
    asset_dir = Path(asset_dir)
    if not asset_dir.is_dir():
        raise FileNotFoundError(f"Missing model assets at {asset_dir}. Run pageturn assets download.")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("Qwen2 requires a CUDA device for this runner")
    config = AutoConfig.from_pretrained(asset_dir, local_files_only=True, trust_remote_code=False)
    expected = {
        "model_type": "qwen2",
        "num_hidden_layers": NUM_LAYERS,
        "hidden_size": HIDDEN_SIZE,
        "num_attention_heads": NUM_QUERY_HEADS,
        "num_key_value_heads": NUM_KV_HEADS,
        "max_position_embeddings": MAX_LENGTH,
        "use_sliding_window": False,
        "rope_theta": 1_000_000.0,
        "rope_scaling": None,
        "tie_word_embeddings": True,
    }
    for key, value in expected.items():
        if getattr(config, key, None) != value:
            raise ValueError(
                f"Unsupported Qwen2 config {key}={getattr(config, key, None)!r}; expected {value!r}"
            )
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    if head_dim != HEAD_DIM or any(kind != "full_attention" for kind in config.layer_types):
        raise ValueError("Unsupported attention geometry")
    model = AutoModelForCausalLM.from_pretrained(
        asset_dir,
        config=config,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model = model.to(device).eval()
    if any(p.device != model.device or p.dtype != torch.bfloat16 for p in model.parameters()):
        raise RuntimeError("Expected all model weights on one CUDA device in BF16")
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError("Expected the Qwen2 embedding and output weights to remain tied")
    if model.generation_config.eos_token_id is None:
        raise ValueError("The model checkpoint did not supply EOS token IDs")
    tokenizer = AutoTokenizer.from_pretrained(asset_dir, local_files_only=True, trust_remote_code=False)
    return LoadedModel(model, tokenizer)
