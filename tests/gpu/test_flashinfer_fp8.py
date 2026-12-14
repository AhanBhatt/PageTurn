import pytest
import torch

from pageturn.backends.flashinfer_fp8 import BYTES_PER_PAGE, KEY_SCALE, VALUE_SCALE, FlashInferFP8Backend
from pageturn.cache.reference import attention

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


def test_fp8_flashinfer_uses_scaled_e4m3_bytes_across_page_boundary() -> None:
    backend = FlashInferFP8Backend(4 * 2**20)
    generator = torch.Generator(device="cuda").manual_seed(17)
    k = torch.randn(65, 2, 128, generator=generator, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(65, 2, 128, generator=generator, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(65, 12, 128, generator=generator, device="cuda", dtype=torch.bfloat16)
    # Exercise explicit saturation in both packing entry points.
    k[4, 1, 3] = 140
    v[63, 1, 5] = -35
    expected_k = (k.float() / KEY_SCALE).clamp(-448, 448).to(torch.float8_e4m3fn)
    expected_v = (v.float() / VALUE_SCALE).clamp(-448, 448).to(torch.float8_e4m3fn)
    backend.reserve("fp8", 64, 2)
    backend.prefill(0, "fp8", q[:63], k[:63], v[:63])
    backend.finish_prefill("fp8", 63)
    actual = backend.request_stats("fp8", include_page_ids=True)["physical_page_ids"][0]
    assert backend._k_pages.dtype == backend._v_pages.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(
        backend._k_pages[0, actual, :, :63].transpose(0, 1).view(torch.uint8),
        expected_k[:63].view(torch.uint8), rtol=0, atol=0,
    )
    torch.testing.assert_close(
        backend._v_pages[0, actual, :, :63].transpose(0, 1).view(torch.uint8),
        expected_v[:63].view(torch.uint8), rtol=0, atol=0,
    )
    for position in (63, 64):
        assert backend.begin_step(["fp8"]) == (position,)
        backend.append(0, k[position:position + 1], v[position:position + 1])
        output = backend.decode(0, q[position:position + 1])
        backend.seal_if_full(0)
        backend.finish_step()
        stored = backend.request_stats("fp8", include_page_ids=True)["physical_page_ids"][position // 64]
        torch.testing.assert_close(
            backend._k_pages[0, stored, :, position % 64].view(torch.uint8),
            expected_k[position].view(torch.uint8), rtol=0, atol=0,
        )
        torch.testing.assert_close(
            backend._v_pages[0, stored, :, position % 64].view(torch.uint8),
            expected_v[position].view(torch.uint8), rtol=0, atol=0,
        )
        expected = attention(
            q[position],
            expected_k[:position + 1].float() * KEY_SCALE,
            expected_v[:position + 1].float() * VALUE_SCALE,
        )
        torch.testing.assert_close(output[0], expected.bfloat16(), rtol=0.02, atol=0.003)
    stats = backend.memory_stats()
    assert stats["algorithm"] == "fa2"
    assert stats["live_cache_bytes"] == 65 * BYTES_PER_PAGE // 64
    assert stats["k_scale"] == KEY_SCALE and stats["v_scale"] == VALUE_SCALE
    backend.release("fp8")
    assert backend.memory_stats()["live_cache_bytes"] == 0
