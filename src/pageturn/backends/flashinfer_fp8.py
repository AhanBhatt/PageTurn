"""Optional FlashInfer FA2 baseline with scaled E4M3FN K/V pages."""

import torch

from pageturn.geometry import QWEN, Geometry

from .flashinfer_bf16 import BYTES_PER_PAGE as BF16_BYTES_PER_PAGE
from .flashinfer_bf16 import DEFAULT_WORKSPACE_BYTES, FlashInferBF16Backend

# Fixed, model-wide power-of-two divisors for K/V. Each scale is representable
# exactly in FP32 and shared by all layers, active requests, and physical pages.
KEY_SCALE = 0.25
VALUE_SCALE = 0.0625
BYTES_PER_PAGE = BF16_BYTES_PER_PAGE // 2


class FlashInferFP8Backend(FlashInferBF16Backend):
    """Keep K/V in unified FP8 pages while prefilling with causal BF16 attention."""

    name = "flashinfer-fp8"
    kv_dtype = torch.float8_e4m3fn
    wrapper_backend = "fa2"
    k_scale = KEY_SCALE
    v_scale = VALUE_SCALE

    def __init__(
        self,
        cache_budget_bytes: int,
        *,
        device: str | torch.device = "cuda",
        workspace_bytes: int = DEFAULT_WORKSPACE_BYTES,
        geometry: Geometry = QWEN,
        reuse_plan: bool = True,
        fixed_split_size: int | None = None,
        disable_split_kv: bool = False,
    ) -> None:
        super().__init__(
            cache_budget_bytes, device=device, tensor_cores=True, workspace_bytes=workspace_bytes,
            geometry=geometry,
            reuse_plan=reuse_plan, fixed_split_size=fixed_split_size, disable_split_kv=disable_split_kv,
        )

    def memory_stats(self) -> dict:
        return {
            **super().memory_stats(),
            "kv_dtype": "float8_e4m3fn",
            "k_scale": KEY_SCALE,
            "v_scale": VALUE_SCALE,
            "scale_axes": "one model-wide scalar per K/V",
        }
