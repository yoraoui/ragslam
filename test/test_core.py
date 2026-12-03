"""Unit tests that need no robot, no network and no models (run: pytest test/)."""
import math

import numpy as np
import pytest

from ragslam.gaussian_map import GaussianMap
from ragslam.geometry import ate_rmse, inv_T, make_T, quat_to_rot, rot_to_quat, so3_exp
from ragslam.gicp import gicp, knn_covariances
from ragslam.memory import EpisodicMemory
from ragslam.pipeline import RagsSlam

K = np.array([[200.0, 0, 64], [0, 200.0, 48], [0, 0, 1]])


def room_points(n=4000, seed=0):
    """Points on 3 walls + floor of a box room (structure in all directions)."""
    r = np.random.default_rng(seed)
    a = r.uniform(-2, 2, (n, 2))
    pts = np.concatenate([
        np.c_[a[:n // 4, 0], a[:n // 4, 1] * 0.5, np.full(n // 4, 3.0)],          # back wall z=3
        np.c_[np.full(n // 4, -2.0), a[n // 4:n // 2, 1] * 0.5, a[n // 4:n // 2, 0] * 0.7 + 1.5],
        np.c_[np.full(n // 4, 2.0), a[n // 2:3 * n // 4, 1] * 0.5, a[n // 2:3 * n // 4, 0] * 0.7 + 1.5],
        np.c_[a[3 * n // 4:, 0], np.full(n - 3 * n // 4, 1.0), a[3 * n // 4:, 1] * 0.7 + 1.5],  # floor y=1
    ])
    return pts


def test_quat_roundtrip():
    R = so3_exp(np.array([0.3, -0.2, 0.9]))
    assert np.allclose(quat_to_rot(rot_to_quat(R)), R, atol=1e-9)


def test_gicp_recovers_pose():
    dst = room_points()
    T_true = make_T(so3_exp(np.array([0.02, 0.08, -0.03])), [0.10, -0.05, 0.08])
    src = (dst - T_true[:3, 3]) @ T_true[:3, :3]            # src = T_true^-1 * dst
    src += np.random.default_rng(1).normal(0, 0.003, src.shape)
    T, info = gicp(src, knn_covariances(src), dst, knn_covariances(dst), np.eye(4), max_iter=40)
    assert info['fitness'] > 0.9
    assert np.linalg.norm(T[:3, 3] - T_true[:3, 3]) < 0.01
    assert np.allclose(T[:3, :3], T_true[:3, :3], atol=0.01)


def test_ate_alignment_invariance():
    gt = np.random.default_rng(2).normal(size=(50, 3))
    T = make_T(so3_exp(np.array([0.1, 0.5, -0.3])), [1, 2, 3])
    est = gt @ T[:3, :3].T + T[:3, 3]
    assert ate_rmse(est, gt) < 1e-9


def test_memory_consolidation(tmp_path):
    m = EpisodicMemory(str(tmp_path / 'm.db'))
    e1 = np.zeros(8, np.float32); e1[0] = 1
    e_sim = e1.copy(); e_sim[1] = 0.2; e_sim /= np.linalg.norm(e_sim)
    e_diff = np.zeros(8, np.float32); e_diff[3] = 1
    d, a, _ = m.consolidate(np.array([0, 0, 0.]), 0.0, 10.0, e1)
    assert d == 'novel'
    d, b, _ = m.consolidate(np.array([0.2, 0, 0.]), 0.1, 20.0, e_sim)
    assert d == 'familiar' and b == a and m.get(a).n_obs == 2
    d, c, prev = m.consolidate(np.array([0.1, 0.1, 0.]), 0.0, 30.0, e_diff)
    assert d == 'changed' and prev == a and m.get(a).status == 'changed'
    d, _, _ = m.consolidate(np.array([5, 5, 0.]), 0.0, 40.0, e1)
    assert d == 'novel'                                      # far away -> new place
    m.set_caption(c, 'a red chair', np.ones(4, np.float32) / 2, ['chair'])
    # persistence
    m2 = EpisodicMemory(str(tmp_path / 'm.db'))
    assert len(m2) == 3 and m2.get(c).caption == 'a red chair' and m2.get(a).status == 'changed'
    assert [e.id for e, _ in m2.retrieve_position([0, 0], 1.0)] != []
    q = np.ones(4, np.float32) / 2
    assert m2.retrieve_text(q, None, k=1, include_past=False)[0][0].id == c


def _wall_depth(z, h=96, w=128):
    return np.full((h, w), z, np.float32)


def test_map_integrate_carve_locate():
    g = GaussianMap(feat_dim=4, voxel_size=0.05)
    rgb = np.full((96, 128, 3), 128, np.uint8)
    feat = np.zeros((4, 6, 8), np.float32); feat[0] = 1         # everything is "class 0"
    feat[:, :, 4:] = 0; feat[1, :, 4:] = 1                       # right half is "class 1"
    st = g.integrate(np.eye(4), rgb, _wall_depth(2.0), K, feat, t=0.0, stride=2)
    n0 = len(g)
    assert st['n_new'] == n0 > 100
    # re-observing the same wall adds nothing new
    st = g.integrate(np.eye(4), rgb, _wall_depth(2.0), K, feat, t=1.0, stride=2)
    assert st['n_new'] == 0 and st['n_updated'] > 0
    assert g.coverage(np.eye(4), _wall_depth(2.0), K) > 0.9
    q = np.array([0, 1, 0, 0], np.float32)
    pos, score, _ = g.locate(q)
    assert pos[0] > 0.0                                          # right half of the image -> +x
    # the wall moved back to 3 m: carving removes it after enough misses
    for i in range(3):
        g.carve(np.eye(4), _wall_depth(3.0), K, t=2.0 + i, max_misses=3)
    assert len(g) < 0.1 * n0
    assert g.coverage(np.eye(4), _wall_depth(3.0), K) < 0.1


def test_map_save_load(tmp_path):
    g = GaussianMap(feat_dim=4)
    g.integrate(np.eye(4), np.zeros((96, 128, 3), np.uint8), _wall_depth(1.5), K, None, 0.0)
    g.save(str(tmp_path / 'map.npz'))
    g.export_ply(str(tmp_path / 'map.ply'))
    h = GaussianMap.load(str(tmp_path / 'map.npz'))
    assert len(h) == len(g) and np.allclose(h.means[:len(h)], g.means[:len(g)])


def test_planarize_keeps_xy_yaw():
    # camera looking along world +x (optical z -> world x), z-up world
    R0 = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    T_pred = make_T(R0, [1.0, 2.0, 0.25])
    full = make_T(so3_exp(np.array([0.05, -0.04, 0.2])), [0.1, -0.05, 0.07]) @ T_pred
    P = RagsSlam._planarize(T_pred, full)
    assert abs(P[2, 3] - T_pred[2, 3]) < 1e-9                    # height unchanged
    assert np.allclose(P[:2, 3], full[:2, 3], atol=1e-9)         # x-y follows G-ICP
    dT = P @ inv_T(T_pred)
    assert np.allclose(dT[2, :3], [0, 0, 1], atol=1e-9)          # rotation only about z


def test_renderer_gradients():
    torch = pytest.importorskip('torch')
    from ragslam.renderer import render
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    n = 200
    r = np.random.default_rng(0)
    means = torch.tensor(np.c_[r.uniform(-0.5, 0.5, (n, 2)), r.uniform(1.5, 2.5, n)], dtype=torch.float32,
                         device=dev, requires_grad=True)
    ls = torch.full((n, 3), math.log(0.05), device=dev, requires_grad=True)
    q = torch.tensor([[0, 0, 0, 1.0]] * n, device=dev, requires_grad=True)
    col = torch.rand(n, 3, device=dev, requires_grad=True)
    op = torch.zeros(n, device=dev, requires_grad=True)
    out = render(means, ls, q, col, op, torch.eye(4, device=dev), torch.tensor(K, dtype=torch.float32, device=dev),
                 96, 128)
    assert out['rgb'].shape == (96 * 128, 3)
    assert float(out['alpha'].max()) > 0.5
    d = out['depth'][out['alpha'][:, 0] > 0.5]
    assert 1.4 < float(d.mean()) < 2.6
    out['rgb'].sum().backward()
    assert col.grad.abs().sum() > 0 and means.grad.abs().sum() > 0


def test_silhouette_blocks_noisy_redensification():
    g = GaussianMap(feat_dim=4, voxel_size=0.04)
    rgb = np.zeros((96, 128, 3), np.uint8)
    g.integrate(np.eye(4), rgb, _wall_depth(1.0), K, None, 0.0, stride=2)
    n0 = len(g)
    noisy = _wall_depth(1.0) + np.random.default_rng(0).normal(0, 0.03, (96, 128)).astype(np.float32)
    cov, explained = g.coverage(np.eye(4), noisy, K, return_mask=True)
    assert cov > 0.9 and explained.mean() > 0.9
    st = g.integrate(np.eye(4), rgb, noisy, K, None, 1.0, stride=2, new_mask=~explained)
    assert st['n_new'] < 0.05 * n0          # noise does not grow the map


def test_corrupt_map_and_source_guard(tmp_path):
    import json as _json

    class Enc:
        dim = 4
        def text_embedding(self, t): return np.ones((len(t), 4), np.float32) / 2
    d = tmp_path / 's'
    d.mkdir()
    np.savez_compressed(d / 'map.npz', means=np.zeros((3, 3)))          # truncated archive
    cfg = {'session_dir': str(d), 'llm': {'enabled': False}, 'device': 'cpu'}
    s = RagsSlam(cfg, encoder=Enc(), log=lambda *_: None)
    assert len(s.map) == 0 and any(p.name.startswith('map.npz.corrupt') for p in d.iterdir())
    s.save()
    s.close()
    assert _json.load(open(d / 'session.json'))['source'] == 'robot'
    with pytest.raises(RuntimeError, match='built from a robot'):
        RagsSlam(cfg | {'source': 'video'}, encoder=Enc(), log=lambda *_: None)
