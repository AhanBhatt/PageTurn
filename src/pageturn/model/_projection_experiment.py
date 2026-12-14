"""Rejected packed-linear experiment for scripts/profile_projections.py only."""

from dataclasses import dataclass

import torch
from torch.nn.functional import linear

from pageturn.model.runner import DecoderRunner


@torch.inference_mode()
def _pack(parameters):
    # Keep native HF modules usable and avoid retaining a second model. Only
    # the current concatenation temporarily occupies additional weight memory.
    packed = torch.cat(parameters, dim=0)
    widths = [p.size(0) for p in parameters]
    for parameter, view in zip(parameters, packed.split(widths), strict=True):
        parameter.set_(view)
    return packed


@dataclass(frozen=True)
class PackedLayer:
    qkv: torch.Tensor
    qkv_bias: torch.Tensor | None
    widths: tuple[int, int, int]
    gate_up: torch.Tensor

    @classmethod
    def from_layer(cls, layer):
        attn, mlp = layer.self_attn, layer.mlp
        projections = (attn.q_proj, attn.k_proj, attn.v_proj)
        weights = [proj.weight for proj in projections]
        bias = [proj.bias for proj in projections]
        return cls(
            _pack(weights),
            None if bias[0] is None else _pack(bias),
            tuple(proj.out_features for proj in projections),
            _pack((mlp.gate_proj.weight, mlp.up_proj.weight)),
        )

    def project(self, x, dim):
        q, k, v = linear(x, self.qkv, self.qkv_bias).split(self.widths, dim=-1)
        return (
            q.view(len(x), -1, dim),
            k.view(len(x), -1, dim),
            v.contiguous().view(len(x), -1, dim),
        )

    def feed_forward(self, mlp, x):
        gate, up = linear(x, self.gate_up).chunk(2, dim=-1)
        return mlp.down_proj(mlp.act_fn(gate) * up)


class PackedRunner(DecoderRunner):
    """Keep the ablation available without a switch on the production runner."""

    def __init__(self, loaded, backend, packed):
        super().__init__(loaded, backend)
        self.packed = packed

    def _forward(self, tokens, positions, observe_layer, *, prefill_id=None, decode=False):
        if not decode:
            return super()._forward(tokens, positions, observe_layer, prefill_id=prefill_id)
        model = self.loaded.model.model
        hidden = model.embed_tokens(tokens)
        cos, sin = model.rotary_emb(hidden, positions[None])
        for index, layer in enumerate(model.layers):
            projections = layer.self_attn
            normalized = layer.input_layernorm(hidden)
            packed = self.packed[index]
            q, k, v = packed.project(normalized, self.head_dim)
            q, k = self.rotate(q, k, cos[0], sin[0])
            del normalized
            self.backend.append(index, k, v)
            attended = self.backend.decode(index, q)
            self.backend.seal_if_full(index)
            del q, k, v
            hidden = hidden + projections.o_proj(attended.view(len(tokens), -1))
            del attended
            normalized = layer.post_attention_layernorm(hidden)
            hidden = hidden + packed.feed_forward(layer.mlp, normalized)
            del normalized
            if observe_layer is not None:
                observe_layer(index, hidden)
        return hidden
