"""Execute the original Qwen2 projections and MLP around paged attention."""

from collections.abc import Callable, Sequence

import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from pageturn.backends.base import AttentionBackend, RequestId
from pageturn.model.loader import HEAD_DIM, LoadedModel

LayerObserver = Callable[[int, torch.Tensor], None]


class Qwen2Runner:
    def __init__(self, loaded: LoadedModel, backend: AttentionBackend, mlp_chunk_size: int = 1024):
        if loaded.device != backend.device:
            raise ValueError("Model and cache must be on the same CUDA device")
        if mlp_chunk_size < 1:
            raise ValueError("mlp_chunk_size must be positive")
        self.loaded = loaded
        self.backend = backend
        self.mlp_chunk_size = mlp_chunk_size

    def _tokens(self, tokens: Sequence[int]) -> torch.Tensor:
        return torch.tensor(tokens, dtype=torch.long, device=self.loaded.device)

    @torch.inference_mode()
    def prefill(
        self,
        request_id: RequestId,
        prefix_tokens: Sequence[int],
        *,
        observe_layer: LayerObserver | None = None,
    ) -> None:
        """Prefill the prompt prefix. The caller feeds the final token through decode."""
        if not prefix_tokens:
            self.backend.finish_prefill(request_id, 0)
            return
        positions = torch.arange(len(prefix_tokens), dtype=torch.long, device=self.loaded.device)
        self._forward(self._tokens(prefix_tokens), positions, observe_layer, prefill_id=request_id)
        self.backend.finish_prefill(request_id, len(prefix_tokens))

    @torch.inference_mode()
    def decode(
        self,
        request_ids: Sequence[RequestId],
        tokens: Sequence[int],
        *,
        observe_layer: LayerObserver | None = None,
    ) -> torch.Tensor:
        """Feed one currently uncached token per active request; return next-token logits."""
        if len(request_ids) != len(tokens) or not request_ids:
            raise ValueError("Decode needs one token per active request")
        try:
            positions = self.backend.begin_step(request_ids)
            hidden = self._forward(self._tokens(tokens), self._tokens(positions), observe_layer, decode=True)
            logits = self.loaded.model.lm_head(self.loaded.model.model.norm(hidden))
            self.backend.finish_step()
        except BaseException:
            self.backend.abort_step()
            raise
        return logits

    def _forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        observe_layer: LayerObserver | None,
        *,
        prefill_id: RequestId | None = None,
        decode: bool = False,
    ) -> torch.Tensor:
        model = self.loaded.model.model
        hidden = model.embed_tokens(tokens)
        cos, sin = model.rotary_emb(hidden, positions[None])
        for index, layer in enumerate(model.layers):
            projections = layer.self_attn
            normalized = layer.input_layernorm(hidden)
            q = projections.q_proj(normalized).view(len(tokens), -1, HEAD_DIM)
            k = projections.k_proj(normalized).view(len(tokens), -1, HEAD_DIM)
            v = projections.v_proj(normalized).view(len(tokens), -1, HEAD_DIM)
            q, k = apply_rotary_pos_emb(q, k, cos[0], sin[0])
            del normalized
            if decode:
                self.backend.append(index, k, v)
                attended = self.backend.decode(index, q)
                self.backend.seal_if_full(index)
            else:
                attended = self.backend.prefill(index, prefill_id, q, k, v)
            del q, k, v

            hidden = hidden + projections.o_proj(attended.view(len(tokens), -1))
            del attended
            normalized = layer.post_attention_layernorm(hidden)
            if len(tokens) <= self.mlp_chunk_size:
                hidden = hidden + layer.mlp(normalized)
            else:
                # Each MLP is position-independent. Write each chunk directly into
                # the residual to bound temporary activations for a long prompt.
                for start in range(0, len(tokens), self.mlp_chunk_size):
                    stop = start + self.mlp_chunk_size
                    hidden[start:stop].add_(layer.mlp(normalized[start:stop]))
            del normalized
            if observe_layer is not None:
                observe_layer(index, hidden)
        return hidden
