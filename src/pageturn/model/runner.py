"""Shared decoder using checkpoint-native projections, RoPE and MLP modules."""

from collections.abc import Callable, Sequence

import torch

from pageturn.backends.base import AttentionBackend, RequestId
from pageturn.model.loader import LoadedModel

LayerObserver = Callable[[int, torch.Tensor], None]


class DecoderRunner:
    def __init__(
        self, loaded: LoadedModel, backend: AttentionBackend, mlp_chunk_size: int = 1024, *,
        fuse_projections: bool = False,
    ):
        if loaded.device != backend.device:
            raise ValueError("Model and cache must be on the same CUDA device")
        if getattr(backend, "geometry", loaded.geometry) != loaded.geometry:
            raise ValueError("Model and cache must have matching geometry")
        if mlp_chunk_size < 1:
            raise ValueError("mlp_chunk_size must be positive")
        self.loaded = loaded
        self.head_dim = loaded.geometry.head_dim
        self.rotate = loaded.adapter.rotate
        self.backend = backend
        self.packed = loaded.packed_layers if fuse_projections else None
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
            # One host transfer for the input IDs and their absolute positions.
            inputs = torch.tensor((tokens, positions), dtype=torch.long, device=self.loaded.device)
            hidden = self._forward(inputs[0], inputs[1], observe_layer, decode=True)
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
            packed = self.packed[index] if decode and self.packed else None
            if packed:
                q, k, v = packed.project(normalized, self.head_dim)
            else:
                q = projections.q_proj(normalized).view(len(tokens), -1, self.head_dim)
                k = projections.k_proj(normalized).view(len(tokens), -1, self.head_dim)
                v = projections.v_proj(normalized).view(len(tokens), -1, self.head_dim)
            q, k = self.rotate(q, k, cos[0], sin[0])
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
            if packed:
                hidden = hidden + packed.feed_forward(layer.mlp, normalized)
            elif len(tokens) <= self.mlp_chunk_size:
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
