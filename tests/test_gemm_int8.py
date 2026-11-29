"""Exact int8 GEMM: the arithmetic a finite-field GEMM is built on.

"Exact" is the property being tested, not an implementation detail: XMX int8 dot products
accumulate in int32 with no rounding, which is what lets 8 binary planes of a GF(2^8) matrix
be multiplied as 8 integer GEMMs and recombined with XOR. If this module ever rounds, the
bit-plane trick silently produces wrong field products.
"""

from __future__ import annotations

import numpy as np
import pytest

from triton_crypto.primitives.gemm import (
    gemm_int8_np,
    gemm_int8_torch,
    gf2_8_matmul_torch,
    gf16_matmul_torch,
)


@pytest.mark.parametrize(
    ("m", "k", "n"),
    [
        (16, 16, 16),
        (32, 64, 32),
        (64, 96, 48),
        (17, 33, 19),
        (1, 1, 1),
        (128, 128, 128),
    ],
)
def test_matches_numpy_exactly(m, k, n):
    rng = np.random.default_rng(m * 1000 + k * 100 + n)
    a = rng.integers(-128, 128, (m, k), dtype=np.int8)
    b = rng.integers(-128, 128, (k, n), dtype=np.int8)
    got = gemm_int8_torch(a, b).cpu().numpy()
    assert np.array_equal(got.astype(np.int64), gemm_int8_np(a, b))


def test_extremes_do_not_round():
    """-128 x -128 is the largest magnitude: 16384 per term, and K = 1024 stays in int32."""
    a = np.full((16, 1024), -128, dtype=np.int8)
    b = np.full((1024, 16), -128, dtype=np.int8)
    got = gemm_int8_torch(a, b).cpu().numpy()
    assert np.array_equal(got, gemm_int8_np(a, b))
    assert int(got[0, 0]) == 1024 * 16384


def test_uint8_range_inputs():
    """Bit planes are 0/1, so the common case in a GF(2^k) GEMM is non-negative."""
    rng = np.random.default_rng(7)
    a = rng.integers(0, 2, (64, 64)).astype(np.int8)
    b = rng.integers(0, 2, (64, 64)).astype(np.int8)
    got = gemm_int8_torch(a, b).cpu().numpy()
    assert np.array_equal(got, gemm_int8_np(a, b))
    # for binary operands the int product counts the *intersection* of the two planes
    assert got[0].max() <= 64


def test_reference_checks_shape_and_range():
    with pytest.raises(ValueError, match="not a matrix product"):
        gemm_int8_np(np.zeros((4, 5), np.int8), np.zeros((6, 7), np.int8))
    with pytest.raises(ValueError, match="int8 operands"):
        gemm_int8_np(np.full((2, 2), 200, np.int64), np.ones((2, 2), np.int64))


def test_out_buffer_is_used():
    import torch

    from triton_crypto.devices import resolve_device

    rng = np.random.default_rng(11)
    a = rng.integers(-8, 8, (32, 32), dtype=np.int8)
    b = rng.integers(-8, 8, (32, 32), dtype=np.int8)
    out = torch.empty((32, 32), dtype=torch.int32, device=resolve_device())
    got = gemm_int8_torch(a, b, out=out)
    assert got.data_ptr() == out.data_ptr()
    assert np.array_equal(got.cpu().numpy().astype(np.int64), gemm_int8_np(a, b))


def _gmul(x: int, y: int) -> int:
    """GF(2^8) product with the AES polynomial x^8 + x^4 + x^3 + x + 1 (0x11B)."""
    r = 0
    for _ in range(8):
        if y & 1:
            r ^= x
        y >>= 1
        x <<= 1
        if x & 0x100:
            x ^= 0x11B
    return r & 0xFF


def _reduce_mask(k: int) -> int:
    """`x^k mod 0x11B` as a bit mask over x^0..x^7, for 0 <= k <= 14."""
    m = 1 << k
    while m & ~0xFF:
        top = m.bit_length() - 1  # m = x^top
        m ^= 1 << top
        m ^= 0x1B << (top - 8)  # x^top = x^(top-8) * (x^4+x^3+x+1)
    return m


def test_bit_planes_compute_a_gf2_8_product():
    """Bit-plane construction: 64 tiny int8 GEMMs == one GF(2^8) product.

    For binary operands an int8 GEMM *is* a GF(2) matrix product, so the product of two 8x8
    GF(2^8) matrices can be assembled from per-bit-plane products XOR-ed through the
    polynomial's reduction masks. If the int8 GEMM rounded, this would be wrong in a way no
    single-plane test could see.
    """
    rng = np.random.default_rng(3)
    mat = rng.integers(0, 256, (8, 8), dtype=np.uint16)
    val = rng.integers(0, 256, (8, 8), dtype=np.uint16)

    ref = (
        np.array(
            [
                [_gmul(int(mat[i, j]), int(val[j, k])) for k in range(8)]
                for i in range(8)
                for j in range(8)
            ]
        )
        .reshape(8, 8, 8)
        .sum(axis=1)
        & 0
    )  # placeholder
    # reference: proper matrix product in GF(2^8)
    ref = np.zeros((8, 8), dtype=np.uint16)
    for i in range(8):
        for k in range(8):
            acc = 0
            for j in range(8):
                acc ^= _gmul(int(mat[i, j]), int(val[j, k]))
            ref[i, k] = acc

    got = np.zeros((8, 8), dtype=np.uint16)
    for bit_a in range(8):
        a_plane = ((mat >> bit_a) & 1).astype(np.int8)
        for bit_b in range(8):
            b_plane = ((val >> bit_b) & 1).astype(np.int8)
            acc = gemm_int8_torch(a_plane, b_plane).cpu().numpy().astype(np.uint16) & 1
            mask = _reduce_mask(bit_a + bit_b)
            for bit in range(8):
                if (mask >> bit) & 1:
                    got ^= acc << bit
    assert np.array_equal(got, ref)


def test_bit_planes_match_the_reference_elementwise():
    """Same thing without the field interpretation: every plane product is exact."""
    rng = np.random.default_rng(4)
    a = rng.integers(0, 2, (16, 16)).astype(np.int8)
    b = rng.integers(0, 2, (16, 16)).astype(np.int8)
    assert np.array_equal(gemm_int8_torch(a, b).cpu().numpy(), gemm_int8_np(a, b))


def test_gf2_8_matmul_agrees_with_the_bit_plane_reference():
    """`gf2_8_matmul_torch` assembles 64 int8 GEMMs; this checks the assembly, not the GEMM.

    The reference here is the same construction done in numpy, which is independent of the device
    path (counts instead of XOR, one `@` per plane pair), and `test_bit_planes_compute_a_gf2_8_product`
    independently pins the construction itself against a scalar `_gmul` at 8x8.
    """
    n = 32
    rng = np.random.default_rng(11)
    a = rng.integers(0, 256, (n, n), dtype=np.uint16)
    b = rng.integers(0, 256, (n, n), dtype=np.uint16)
    want = np.zeros((n, n), dtype=np.uint16)
    for i in range(8):
        for j in range(8):
            prod = ((a >> i) & 1).astype(np.uint16) @ ((b >> j) & 1).astype(np.uint16)
            mask = _reduce_mask(i + j)
            for bit in range(8):
                if mask >> bit & 1:
                    want ^= ((prod & 1) << bit).astype(np.uint16)
    got = gf2_8_matmul_torch(a, b).cpu().numpy().astype(np.uint16)
    assert np.array_equal(got, want)


def test_gf2_8_matmul_rejects_a_bad_inner_dimension():
    with pytest.raises(ValueError, match="not a product"):
        gf2_8_matmul_torch(np.zeros((4, 5), np.uint16), np.zeros((6, 3), np.uint16))


def test_gf16_matmul_karatsuba9_matches_reference():
    """9-plane Karatsuba GF(16) matmul matches scalar GF(16) mod x^4 + x + 1."""
    rng = np.random.default_rng(19)
    a = rng.integers(0, 16, (37, 53), dtype=np.uint8)
    b = rng.integers(0, 16, (53, 29), dtype=np.uint8)

    def g16(x: int, y: int) -> int:
        p = ((x & 1) * y) ^ ((x & 2) * y) ^ ((x & 4) * y) ^ ((x & 8) * y)
        t = p & 0xF0
        return (p ^ (t >> 4) ^ (t >> 3)) & 0xF

    want = np.zeros((37, 29), dtype=np.uint8)
    for i in range(37):
        for j in range(29):
            acc = 0
            for k in range(53):
                acc ^= g16(int(a[i, k]), int(b[k, j]))
            want[i, j] = acc

    got = gf16_matmul_torch(a, b).cpu().numpy()
    assert np.array_equal(got, want)


def test_batched_gemm_int64_plane_offset_above_2gb():
    """Regression: `_gemm_int8_batched_kernel` must not wrap signed int32 offsets at >= 2^31.

    Uses `stride_p = 2^28` (which fits in signed int32, matching the real bug where Triton passes
    plane strides as `i32`) so plane 8 sits at byte offset `8 * 2^28 = 2^31`.
    """
    import torch

    from triton_crypto.devices import resolve_device, sync
    from triton_crypto.primitives.gemm import _gemm_int8_batched_kernel

    dev = resolve_device()
    stride_p = 1 << 28
    try:
        buf_a = torch.zeros(8 * stride_p + 512, dtype=torch.int8, device=dev)
        buf_b = torch.zeros(8 * stride_p + 512, dtype=torch.int8, device=dev)
        buf_o = torch.zeros(8 * stride_p + 256, dtype=torch.uint8, device=dev)
    except RuntimeError as exc:
        pytest.skip(f"insufficient device memory for >2 GiB offset test: {exc}")

    a_view = buf_a.as_strided((9, 16, 32), (stride_p, 32, 1))
    b_view = buf_b.as_strided((9, 32, 16), (stride_p, 16, 1))
    o_view = buf_o.as_strided((9, 16, 16), (stride_p, 16, 1))

    rng = np.random.default_rng(23)
    a8 = torch.from_numpy(rng.integers(0, 2, (16, 32), dtype=np.int8)).to(dev)
    b8 = torch.from_numpy(rng.integers(0, 2, (32, 16), dtype=np.int8)).to(dev)
    a_view[8].copy_(a8)
    b_view[8].copy_(b8)

    _gemm_int8_batched_kernel[(1, 1, 9)](
        a_view,
        b_view,
        o_view,
        16,
        16,
        32,
        a_view.stride(0),
        a_view.stride(1),
        a_view.stride(2),
        b_view.stride(0),
        b_view.stride(1),
        b_view.stride(2),
        o_view.stride(0),
        o_view.stride(1),
        o_view.stride(2),
        BM=16,
        BN=16,
        BK=32,
    )
    sync(dev)
    want8 = ((a8.cpu().to(torch.int32) @ b8.cpu().to(torch.int32)) & 1).to(torch.uint8)
    assert torch.equal(o_view[8].cpu(), want8)


def test_karatsuba_expand_recombine_int64_offset_above_2gb():
    """Regression: GF(16) (9-plane) and GF(2^8) (27-plane) expand/recombine handle P*n >= 2^31.

    Since `b * b == b` on binary planes, feeding `expand(x)` directly into `recombine` computes
    exact squaring `x^2` in the field, exercising both expand writes and recombine reads past 2^31.
    """
    import torch
    import triton

    from triton_crypto.devices import resolve_device, sync
    from triton_crypto.primitives.gemm import (
        _gf16_kara9_planes_kernel,
        _gf16_kara9_recombine_kernel,
        _gf256_kara27_planes_kernel,
        _gf256_kara27_recombine_kernel,
    )

    dev = resolve_device()

    # GF(16): 8 * n_elems > 2^31
    n16 = (1 << 28) + 64
    try:
        x16 = torch.randint(0, 16, (n16,), dtype=torch.uint8, device=dev)
        p9 = torch.empty((9, n16), dtype=torch.int8, device=dev)
        out16 = torch.empty((n16,), dtype=torch.uint8, device=dev)
    except RuntimeError as exc:
        pytest.skip(f"insufficient device memory for >2 GiB Karatsuba test: {exc}")

    _gf16_kara9_planes_kernel[(triton.cdiv(n16, 1024),)](x16, p9, n16, BLOCK=1024)
    _gf16_kara9_recombine_kernel[(triton.cdiv(n16, 1024),)](
        p9.view(torch.uint8), out16, n16, BLOCK=1024
    )
    sync(dev)

    def g16_sq(v: int) -> int:
        p = ((v & 1) * v) ^ ((v & 2) * v) ^ ((v & 4) * v) ^ ((v & 8) * v)
        t = p & 0xF0
        return (p ^ (t >> 4) ^ (t >> 3)) & 0xF

    tail16 = x16[-64:].cpu().numpy()
    want16 = np.array([g16_sq(int(v)) for v in tail16], dtype=np.uint8)
    assert np.array_equal(out16[-64:].cpu().numpy(), want16)
    del x16, p9, out16

    # GF(2^8): 26 * n_elems > 2^31
    n256 = (1 << 31) // 26 + 64
    try:
        x256 = torch.randint(0, 256, (n256,), dtype=torch.uint8, device=dev)
        p27 = torch.empty((27, n256), dtype=torch.int8, device=dev)
        out256 = torch.empty((n256,), dtype=torch.int32, device=dev)
    except RuntimeError as exc:
        pytest.skip(f"insufficient device memory for >2 GiB GF(2^8) Karatsuba test: {exc}")

    _gf256_kara27_planes_kernel[(triton.cdiv(n256, 1024),)](x256, p27, n256, BLOCK=1024)
    _gf256_kara27_recombine_kernel[(triton.cdiv(n256, 1024),)](
        p27.view(torch.uint8), out256, n256, BLOCK=1024
    )
    sync(dev)

    tail256 = x256[-64:].cpu().numpy()
    want256 = np.array([_gmul(int(v), int(v)) for v in tail256], dtype=np.int32)
    assert np.array_equal(out256[-64:].cpu().numpy(), want256)
