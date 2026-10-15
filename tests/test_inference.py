"""Inference helpers and weight-transfer utilities."""
import torch

import impl
from helpers import seed_all, seeded_fill, tensor_stats
from test_archs import build


def _frames(n, size, seed=11):
    g = torch.Generator().manual_seed(seed)
    return [torch.rand(3, size, size, generator=g) for _ in range(n)]


def test_sisr_tiled_matches_fixture(fixture_store):
    G = seeded_fill(build("sisr_edsr_x2")).eval()
    img = _frames(1, 40)[0]
    out = impl.sisr_forward_tiled(G, img, device="cpu", scale=2, tile=16, pad=4, tile_batch=3,
                                  use_amp=False, channels_last=False)
    fixture_store.check("sisr_tiled", tensor_stats(out))


def test_sisr_arch_inference(fixture_store):
    out = {}
    for name in ("sisr_edsr_x2", "sisr_edsr_x2_k5", "sisr_unet_tiny_x2", "sisr_unet_small_x2"):
        cfg = impl.sisr_infer_arch(build(name).state_dict())
        out[name] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}
    fixture_store.check("sisr_infer_arch", out)


def test_vsr_stream(fixture_store):
    out = {}
    for name in ("vsr_vsrnet_x2", "vsr_propvsr_x2", "vsr_propvsr_causal_x2"):
        model = seeded_fill(build(name)).eval()
        frames = [f.unsqueeze(0) for f in _frames(6, 24)]  # loader yields [1,3,H,W]
        with torch.no_grad():
            res = impl.vsr_stream(model, frames, device=torch.device("cpu"), T=3, precision="fp32")
        out[name] = tensor_stats(res)
    fixture_store.check("vsr_stream", out)


def test_bvsrpp_chunked(fixture_store):
    model = seeded_fill(build("vsr_bvsrpp_native_x2")).eval()
    frames = _frames(7, 64)
    with torch.no_grad():
        res = impl.bvsrpp_chunked(model, frames, device=torch.device("cpu"), precision="fp32", chunk=5, overlap=1)
    fixture_store.check("bvsrpp_chunked", tensor_stats(res))


def test_load_sisr_into_vsr(tmp_path):
    edsr = seeded_fill(build("sisr_edsr_x2"))
    path = tmp_path / "edsr.pt"
    torch.save({"G": edsr.state_dict()}, path)
    seed_all(0)
    G = impl.vsr_vsrnet(scale=2, n_feats=16, n_resblocks=3, T=3)
    impl.load_sisr_into_vsr(G, str(path))
    assert torch.equal(G.feat[0].weight, edsr.head.weight)
    for i in range(3):
        assert torch.equal(G.trunk[i].body[0].weight, edsr.body[i].body[0].weight)
        assert torch.equal(G.trunk[i].body[2].bias, edsr.body[i].body[2].bias)
    assert torch.equal(G.ups[0].weight, edsr.tail[0][0].weight)
    assert torch.equal(G.tail.weight, edsr.tail[1].weight)


def test_pretrained_flex_routes_sisr_checkpoints(tmp_path):
    from nigmo_sr.vsr.train.init_weights import load_pretrained_G_flex
    edsr = seeded_fill(build("sisr_edsr_x2"))
    path = tmp_path / "edsr_last_G.pt"
    torch.save(edsr.state_dict(), path)  # raw state dict, like *_last_G.pt
    seed_all(0)
    G = impl.vsr_vsrnet(scale=2, n_feats=16, n_resblocks=3, T=3)
    load_pretrained_G_flex(G, str(path), "cpu")
    assert torch.equal(G.feat[0].weight, edsr.head.weight)
    assert torch.equal(G.trunk[2].body[0].weight, edsr.body[2].body[0].weight)


def test_smart_depth_remap(tmp_path, fixture_store):
    seed_all(0)
    teacher = seeded_fill(impl.vsr_propvsr(scale=2, n_feats=16, n_resblocks=6, T=3))
    path = tmp_path / "teacher.pt"
    torch.save({"G": teacher.state_dict()}, path)
    seed_all(0)
    student = impl.vsr_propvsr(scale=2, n_feats=16, n_resblocks=3, T=3)
    info = impl.smart_depth_remap(student, str(path))
    assert info["applied"]
    assert torch.equal(student.flow.net[0].weight, teacher.flow.net[0].weight)
    fixture_store.check("depth_remap", {"map": list(info["depth_map"]), "teacher": info["teacher_blocks"],
                                        "student": info["student_blocks"], "missing": len(info["missing"]),
                                        "unexpected": len(info["unexpected"])})


def test_bvsrpp_cross_mode_pretrained(fixture_store):
    src = seeded_fill(build("vsr_bvsrpp_native_x2"))
    obj = {"model": src.state_dict(), "arch": src.arch_config()}
    dst = build("vsr_bvsrpp_oq_x2")
    _, info = impl.bvsrpp_load_pretrained_flexible(dst, obj)
    fixture_store.check("bvsrpp_cross_mode", {"loaded": info["loaded_tensors"], "source": info["source_tensors"],
                                              "missing": len(info["missing"]), "fraction": round(info["loaded_fraction"], 6)})
