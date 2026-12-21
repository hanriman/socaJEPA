"""Core tests for QuadTreeTokenizer, SR-RoPE, learned_quadtree, random_split, and readouts."""

from __future__ import annotations

import pytest
import torch

from models.encoders.hf_vit import create_hf_vit
from models.socajepa import (
    GeomPosMLP,
    QuadTreeTokenizer,
    SocaAttnPoolReadout,
    SocaViT,
    apply_2d_rope,
    build_quadtree_grid_geometry,
    compute_2d_rope,
    make_rope_periods,
)


def test_quadtree_geometry_and_pixel_quadrant_alignment():
    """Coarse centers match child means and pixel impulses land at the exact (TL, TR, BL, BR) geometry."""
    coarse_geom, fine_geom = build_quadtree_grid_geometry(8)
    assert coarse_geom.shape == (64, 3) and fine_geom.shape == (64, 4, 3)
    assert torch.allclose(fine_geom[..., :2].mean(dim=1), coarse_geom[..., :2], atol=1e-6)
    assert torch.all(coarse_geom[..., 2] == 1.0) and torch.all(fine_geom[..., 2] == 0.0)

    tok = QuadTreeTokenizer(image_size=64, patch_size=4, embed_dim=16, mode="quadtree_b", num_splits=64, num_rand_splits=0)
    with torch.no_grad():
        tok.patch_proj.weight.fill_(1.0)
        tok.patch_proj.bias.zero_()

    # Activate each of the 4 fine children inside coarse cell (r=3, c=5).
    cell_r, cell_c = 3, 5
    cell_id = cell_r * 8 + cell_c
    for dr in range(2):
        for dc in range(2):
            fy, fx = 2 * cell_r + dr, 2 * cell_c + dc
            img = torch.zeros(1, 3, 64, 64)
            img[:, :, fy * 4 : (fy + 1) * 4, fx * 4 : (fx + 1) * 4] = 1.0
            out = tok(img)
            active = out.tokens[0, 64:].abs().sum(dim=-1) > 0
            assert active.sum().item() == 1
            k = int(torch.nonzero(active, as_tuple=False).item())
            assert k % 4 == 2 * dr + dc
            assert int(out.split_indices[0, k // 4].item()) == cell_id
            expected_xy = torch.tensor([(2.0 * fx + 1.0) / 16.0 - 1.0, (2.0 * fy + 1.0) / 16.0 - 1.0])
            assert torch.allclose(out.geom[0, 64 + k, :2], expected_xy, atol=1e-6)


def test_learned_quadtree_quadrant_corner_and_qta_keep_alignment():
    """quadrant_pos[0..3] matches (TL, TR, BL, BR) children and quadtree_a keeps the exact unsplit parents."""
    for mode, n_splits in [("quadtree_b", 64), ("quadtree_a", 8)]:
        m = SocaViT(
            size="tiny",
            image_size=64,
            patch_size=4,
            mode=mode,
            num_splits=n_splits,
            num_rand_splits=0,
            pos_mode="learned_quadtree",
        )
        m.eval()
        with torch.no_grad():
            m.tokenizer.patch_proj.weight.zero_()
            m.tokenizer.patch_proj.bias.zero_()
            m.cls_token.fill_(1.0)
            m.cls_pos.fill_(10.0)
            for cid in range(64):
                m.coarse_pos[0, cid].fill_(100.0 + cid)
            for q in range(4):
                m.quadrant_pos[0, 0, q].fill_(1000.0 * (q + 1))
            m.scale_embed[0].fill_(10000.0)
            m.scale_embed[1].fill_(20000.0)

        captured = {}

        def _capture_x(_mod, args):
            captured.setdefault("x", args[0].detach())

        handle = m.blocks[0].register_forward_pre_hook(_capture_x)
        try:
            x = torch.randn(2, 3, 64, 64)
            tok = m.tokenizer(x)
            m(x)
        finally:
            handle.remove()

        blk_in = captured["x"]
        assert torch.allclose(blk_in[:, 0], m.cls_token.squeeze(1).expand(2, -1) + m.cls_pos[0, 0])

        n_kept = 64 - n_splits if mode == "quadtree_a" else 64
        for b in range(2):
            split_set = set(tok.split_indices[b].tolist()) if mode == "quadtree_a" else set()
            kept_cids = [c for c in range(64) if c not in split_set]
            for i, cid in enumerate(kept_cids):
                assert torch.allclose(blk_in[b, 1 + i], m.coarse_pos[0, cid] + m.scale_embed[0], atol=1e-5)
            for s in range(n_splits):
                cid = int(tok.split_indices[b, s].item())
                for q in range(4):
                    tok_pos = 1 + n_kept + 4 * s + q
                    exp = m.coarse_pos[0, cid] + m.quadrant_pos[0, 0, q] + m.scale_embed[1]
                    assert torch.allclose(blk_in[b, tok_pos], exp, atol=1e-5)


def test_sr_rope_non_aliased_cls_unrotated_and_fp32_autocast():
    """All SR-RoPE bands vary spatially without aliasing, keep [CLS] unrotated, and compute in FP32."""
    periods = make_rope_periods(head_dim=64, base=100.0)
    assert float(periods.min()) > 1.01
    assert torch.isclose(periods[-1], torch.tensor(100.0), atol=1e-5)

    coarse_geom, fine_geom = build_quadtree_grid_geometry(8)
    for pos in (coarse_geom[None, :, :2], fine_geom.reshape(1, 256, 3)[..., :2]):
        rope = compute_2d_rope(positions=pos, periods=periods, rope_scale=8.0)
        assert (rope.sin[0, 0].std(dim=0) > 1e-3).all()
        assert (rope.cos[0, 0].std(dim=0) > 1e-3).all()

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        rope = compute_2d_rope(positions=coarse_geom[None, :, :2], periods=periods, rope_scale=8.0)
        assert rope.sin.dtype == torch.float32 and rope.cos.dtype == torch.float32
        x = torch.randn(1, 3, 65, 64, dtype=torch.bfloat16)
        y = apply_2d_rope(x, rope)
        assert y.dtype == torch.bfloat16
        assert torch.allclose(x[:, :, :1], y[:, :, :1])
        assert not torch.allclose(x[:, :, 1:], y[:, :, 1:])

    mlp = GeomPosMLP(embed_dim=192)
    assert torch.allclose(mlp(coarse_geom[None]), torch.zeros(1, 64, 192))


@pytest.mark.parametrize(
    "mode,expected_tokens",
    [
        ("quadtree_b", 97),
        ("quadtree_a", 89),
        ("random_split", 97),
        ("uniform_64", 65),
    ],
)
@pytest.mark.parametrize("pos_mode", ["sr_rope", "learned_quadtree"])
@pytest.mark.parametrize("readout_mode", ["cls", "attn_pool"])
def test_socavit_modes_pos_readout_shapes_and_ddp_grad_flow(mode, expected_tokens, pos_mode, readout_mode):
    """Every (mode, pos_mode, readout_mode) combo has exact token counts, std~0.02 conv init, and zero unused params."""
    torch.manual_seed(5)
    m = SocaViT(
        size="tiny",
        image_size=64,
        patch_size=4,
        mode=mode,
        num_splits=8,
        num_rand_splits=2 if mode != "uniform_64" else 0,
        pos_mode=pos_mode,
        readout_mode=readout_mode,
    )
    assert float(m.tokenizer.patch_proj.weight.std()) < 0.05
    assert float(m.tokenizer.patch_proj.bias.abs().max()) == 0.0

    m.train()
    x = torch.randn(2, 3, 64, 64)
    out = m(x)
    assert out.last_hidden_state.shape == (2, expected_tokens, 192)
    out.last_hidden_state[:, 0].pow(2).mean().backward()

    for name, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Unused param ({mode}/{pos_mode}/{readout_mode}): {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad ({mode}/{pos_mode}/{readout_mode}): {name}"

    if pos_mode == "learned_quadtree" and mode != "uniform_64":
        assert m.scale_embed.grad[1].norm().item() > 0.0
        for q in range(4):
            assert m.quadrant_pos.grad[0, 0, q].norm().item() > 0.0

    # Also spot-check 224x224 (P=14) token count for the canonical endpoints.
    if pos_mode == "learned_quadtree" and readout_mode == "cls" and mode in ("quadtree_b", "uniform_64"):
        m224 = SocaViT(size="tiny", image_size=224, patch_size=14, mode=mode, pos_mode=pos_mode, readout_mode=readout_mode)
        assert m224(torch.randn(1, 3, 224, 224)).last_hidden_state.shape == (1, expected_tokens, 192)


def test_random_split_fixed_seed_deterministic_and_persisted():
    """Random-Split-96 uses one seed-deterministic fixed 8-cell subset across train/eval/frames and saves it."""
    x = torch.randn(4, 3, 64, 64)
    m42 = SocaViT(size="tiny", image_size=64, patch_size=4, mode="random_split", num_splits=8, rand_split_seed=42)
    m42_b = SocaViT(size="tiny", image_size=64, patch_size=4, mode="random_split", num_splits=8, rand_split_seed=42)
    m43 = SocaViT(size="tiny", image_size=64, patch_size=4, mode="random_split", num_splits=8, rand_split_seed=43)

    assert "tokenizer.fixed_rand_splits" in m42.state_dict()
    assert torch.equal(m42.tokenizer.fixed_rand_splits, m42_b.tokenizer.fixed_rand_splits)
    assert not torch.equal(m42.tokenizer.fixed_rand_splits, m43.tokenizer.fixed_rand_splits)

    m42.train()
    out_tr = m42(x)
    m42.eval()
    out_ev = m42(x)
    assert torch.equal(out_tr.split_indices, out_ev.split_indices)
    for b in range(1, x.size(0)):
        assert torch.equal(out_ev.split_indices[0], out_ev.split_indices[b])
    assert torch.allclose(out_ev.last_hidden_state, m42(x).last_hidden_state, atol=1e-6)

    # State dict round-trip preserves the trained split cells even when constructed with another seed.
    m43.load_state_dict(m42.state_dict())
    assert torch.equal(m43.tokenizer.fixed_rand_splits, m42.tokenizer.fixed_rand_splits)

    # Non-random modes must not register fixed_rand_splits (preserves legacy state dicts).
    for other_mode in ("quadtree_b", "quadtree_a", "uniform_64"):
        m_other = SocaViT(size="tiny", image_size=64, patch_size=4, mode=other_mode, num_splits=8)
        assert "tokenizer.fixed_rand_splits" not in m_other.state_dict()


def test_stateless_eval_determinism_and_train_exploration():
    """Eval mode is batch-independent & deterministic; train mode explores random splits."""
    torch.manual_seed(0)
    model = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", num_splits=8, num_rand_splits=2)
    x = torch.randn(3, 3, 64, 64)
    model.eval()
    out_batch = model(x)
    out_single = model(x[1:2])
    assert torch.allclose(out_batch.last_hidden_state[1], out_single.last_hidden_state[0], atol=1e-5)
    assert torch.equal(out_batch.split_indices[1], out_single.split_indices[0])

    model.train()
    seen = {tuple(model(x[:1]).split_indices[0].tolist()) for _ in range(8)}
    assert len(seen) > 1


def test_attn_pool_step0_meanpool_and_no_cls_in_blocks():
    """SocaAttnPoolReadout starts as exact projected MeanPool and removes [CLS] from transformer blocks."""
    torch.manual_seed(11)
    pool = SocaAttnPoolReadout(embed_dim=192, heads=6)
    spatial = torch.randn(2, 96, 192)
    w = pool.compute_attn_weights(spatial)
    assert torch.allclose(w, torch.full_like(w, 1.0 / 96.0), atol=1e-6)

    captured = {}

    def _capture_proj(_mod, args):
        captured.setdefault("x", args[0].detach())

    hook = pool.proj.register_forward_pre_hook(_capture_proj)
    try:
        pool(spatial)
    finally:
        hook.remove()
    assert torch.allclose(captured["x"].squeeze(1), pool.kv(spatial)[:, :, 192:].mean(dim=1), atol=1e-5)

    m = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", pos_mode="learned_quadtree", readout_mode="attn_pool")
    assert m.cls_token is None and m.cls_pos is None and m.attn_pool is not None
    seen_len = {}
    def _capture_len(_mod, args):
        seen_len["n"] = args[0].size(1)

    h = m.blocks[0].register_forward_pre_hook(_capture_len)
    try:
        out = m(torch.randn(2, 3, 64, 64))
    finally:
        h.remove()
    assert seen_len["n"] == 96 and out.last_hidden_state.shape == (2, 97, 192)


def test_gradient_checkpointing_legacy_ckpt_and_hf_vit_mask_token():
    """Grad-ckpt matches eager across pos/readout modes, legacy ckpts stay bit-exact, and HFViT freezes mask_token."""
    x = torch.randn(2, 3, 64, 64)
    for pos_mode, readout_mode in [("sr_rope", "cls"), ("learned_quadtree", "cls"), ("sr_rope", "attn_pool")]:
        torch.manual_seed(0)
        m1 = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", num_rand_splits=0,
                     pos_mode=pos_mode, readout_mode=readout_mode, gradient_checkpointing=False)
        m2 = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", num_rand_splits=0,
                     pos_mode=pos_mode, readout_mode=readout_mode, gradient_checkpointing=True)
        m2.load_state_dict(m1.state_dict())
        o1, o2 = m1(x), m2(x)
        assert torch.allclose(o1.last_hidden_state, o2.last_hidden_state, atol=1e-5)
        o1.last_hidden_state[:, 0].pow(2).mean().backward()
        o2.last_hidden_state[:, 0].pow(2).mean().backward()
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            if p1.grad is not None:
                assert torch.allclose(p1.grad, p2.grad, atol=1e-5)

    # Legacy unpickled checkpoint lacking pos_mode/readout_mode attributes must match defaults bit-for-bit.
    torch.manual_seed(2)
    m_def = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", num_rand_splits=0)
    m_legacy = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", num_rand_splits=0)
    m_legacy.load_state_dict(m_def.state_dict())
    delattr(m_legacy, "pos_mode")
    delattr(m_legacy, "readout_mode")
    m_def.eval()
    m_legacy.eval()
    assert torch.equal(m_def(x).last_hidden_state, m_legacy(x).last_hidden_state)

    # Official HFViT retains mask_token for checkpoint compatibility while freezing it for DDP.
    hf = create_hf_vit(size="tiny", image_size=64, patch_size=8, use_mask_token=True)
    assert hf.embeddings.mask_token is not None and hf.embeddings.mask_token.requires_grad is False
