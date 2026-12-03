"""Offline evaluation of RAGS-SLAM on TUM-RGBD / Replica, and question answering.

  ragslam_offline tum     /data/rgbd_dataset_freiburg1_desk  --session tum_desk
  ragslam_offline replica /data/Replica/room0 --stride 2      --session replica_room0
  ragslam_offline video   ~/Downloads/office.mp4 --session office --stride 2 --fov 69
  ragslam_offline qa      --session replica_room0 --questions questions.json
  ragslam_offline qa      --session office --ask "where is the traffic cone?"

Reports ATE RMSE (tracking, constant-velocity prior: no odometry on datasets) and PSNR
of re-rendered keyframes. The QA mode runs a NaVQA-style question file:
[{"question": "...", "type": "position|time|text", "answer": [x, y] | seconds | "text"}].
It reports position error (m), time error (s) and, for text answers, keyword recall.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from ..geometry import ate_rmse, inv_T
from ..pipeline import RagsSlam
from ..renderer import psnr, render


def _seed(seed):
    import random

    import cv2
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cv2.setRNGSeed(seed)


def run_slam(args):
    _seed(args.seed)
    from .datasets import load
    ds = load(args.kind, args.root, stride=args.stride, max_frames=args.max_frames)
    cfg = {'session_dir': os.path.join('~/.ragslam', args.session),
           'depth': {'source': 'topic', 'max': 6.0},
           'tracking': {'planar': False, 'mode': 'gicp' if (args.icp and not args.gt_poses) else 'odom',
                        'max_correction_m': 0.5, 'max_correction_deg': 20.0, 'min_map_points': 500},
           'keyframe': {'trans': 0.15, 'rot_deg': 10.0, 'max_dt': 2.0},
           'mapping': {'max_depth': 6.0, 'refine_iters': args.refine_iters},
           'llm': {'enabled': not args.no_llm},
           'relocalize': False, 'source': 'dataset'}
    slam = RagsSlam(cfg)
    vo = None
    if args.prior == 'vo' and not args.gt_poses:
        from ..vo import VisualOdometry
        vo = VisualOdometry()
    T0 = ds[0]['T_gt'] if ds[0]['T_gt'] is not None else np.eye(4)
    est, gt, kfs = [], [], []
    t_start = time.time()
    for i in range(len(ds)):
        f = ds[i]
        prior = (inv_T(T0) @ f['T_gt']) if args.gt_poses and f['T_gt'] is not None else None
        if vo is not None:
            d = f['depth'].copy()
            d[(d < 0.1) | (d > 6.0)] = 0
            prior, _ = vo.step(f['rgb'], d, f['K'])
        out = slam.process(f['rgb'], f['K'], f['t'], T_prior=prior, depth=f['depth'])
        if f['T_gt'] is not None:
            est.append(out['T_wc'][:3, 3])
            gt.append((inv_T(T0) @ f['T_gt'])[:3, 3])
        if out.get('keyframe'):
            kfs.append((i, out['T_wc'].copy()))
        if i % 50 == 0:
            print(f"[{i}/{len(ds)}] G={len(slam.map)} eps={len(slam.memory)} track={out['track']} "
                  f"{out['dt'] * 1e3:.0f}ms")
    slam.drain()
    fps = len(ds) / (time.time() - t_start)
    res = {'sequence': os.path.basename(args.root.rstrip('/')), 'seed': args.seed,
           'prior': 'gt' if args.gt_poses else args.prior,
           'gicp': bool(args.icp and not args.gt_poses),
           'frames': len(ds), 'fps': round(fps, 2), 'gaussians': len(slam.map),
           'episodes': len(slam.memory), 'keyframes': len(kfs)}
    if len(est) > 3:
        res['ate_rmse_m'] = round(ate_rmse(np.array(est), np.array(gt)), 4)
    res['psnr_db'] = round(eval_psnr(slam, ds, kfs[:: max(1, len(kfs) // 20)]), 2)
    slam.save()
    slam.close()
    print(json.dumps(res, indent=2))
    with open(os.path.join(slam.dir, 'eval.json'), 'w') as fh:
        json.dump(res, fh, indent=2)


def run_video(args):
    """Monocular video (e.g. a phone walk-through): metric mono depth + ORB/PnP visual
    odometry prior + G-ICP refinement, full memory building. No ground truth."""
    import cv2
    from ..vo import VisualOdometry
    cap = cv2.VideoCapture(os.path.expanduser(args.root))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W0, H0 = int(cap.get(3)), int(cap.get(4))
    s = args.max_side / max(W0, H0)
    W, H = int(round(W0 * s)), int(round(H0 * s))
    f = (max(W, H) / 2) / np.tan(np.radians(args.fov) / 2)       # FOV spans the long side
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    t0 = os.path.getmtime(os.path.expanduser(args.root)) - n_total / fps   # wall-clock "when"
    cfg = {'session_dir': os.path.join('~/.ragslam', args.session),
           'depth': {'source': 'mono', 'max': 6.0, 'lidar_scale_correction': False},
           'tracking': {'planar': False, 'mode': 'gicp', 'min_fitness': 0.4, 'max_correction_m': 0.15,
                        'max_correction_deg': 6.0, 'min_map_points': 1500, 'stride': 6},
           'keyframe': {'trans': 0.2, 'rot_deg': 12.0, 'max_dt': 1.0},
           'mapping': {'max_depth': 5.0, 'refine_iters': args.refine_iters, 'stride': 3},
           'memory': {'place_radius': 0.8},
           'llm': {'enabled': not args.no_llm},
           'relocalize': False, 'source': 'video'}
    slam = RagsSlam(cfg)
    vo = VisualOdometry()
    i, k, stats = 0, 0, {'vo_ok': 0, 'gicp': 0, 'frames': 0}
    t_start = time.time()
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % args.stride:
            i += 1
            continue
        rgb = cv2.cvtColor(cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        depth = slam.mono.predict(rgb)
        T_vo, vinfo = vo.step(rgb, depth, K)
        out = slam.process(rgb, K, t0 + i / fps, T_prior=T_vo, depth=depth)
        stats['frames'] += 1
        stats['vo_ok'] += vinfo['ok']
        stats['gicp'] += out['track'].get('mode') == 'gicp'
        if out.get('keyframe'):
            k += 1
            print(f"[{i / fps:5.1f}s] KF {out['decision']:8s} ep={out['episode']:3d} +{out['n_new']:5d}G "
                  f"total={out['n_gaussians']:6d} carved={out['carved']:4d} vo={vinfo.get('inliers', 0):3d} "
                  f"track={out['track'].get('mode')}")
        i += 1
        if args.max_frames and stats['frames'] >= args.max_frames:
            break
    print('waiting for captions...')
    slam.drain()
    res = {'frames': stats['frames'], 'keyframes': k, 'fps': round(stats['frames'] / (time.time() - t_start), 2),
           'vo_success': round(stats['vo_ok'] / max(1, stats['frames']), 3),
           'gicp_accepted': round(stats['gicp'] / max(1, stats['frames']), 3),
           'gaussians': len(slam.map), 'memory': slam.memory.summary(),
           'intrinsics': [round(float(v), 1) for v in (K[0, 0], K[1, 1], K[0, 2], K[1, 2])]}
    slam.save()
    topdown(slam, os.path.join(slam.dir, 'topdown.png'))
    print(json.dumps(res, indent=2))
    with open(os.path.join(slam.dir, 'eval.json'), 'w') as fh:
        json.dump(res, fh, indent=2)
    slam.close()


def topdown(slam, path, px_per_m: int = 120, up_axis: int | None = None):
    """Bird's-eye image of the Gaussian map + trajectory + memory episodes.
    For a camera-started world frame the vertical is the camera's -y (gravity) axis."""
    import cv2
    g = slam.map
    if g.n == 0:
        return
    P = g.means[:g.n]
    traj = np.loadtxt(os.path.join(slam.dir, 'trajectory_tum.txt'), ndmin=2)[:, 1:4]
    # ground plane = the two axes of largest extent of the trajectory+map, excluding "up"
    if up_axis is None:
        up_axis = 1 if not slam.cfg['tracking']['planar'] else 2
    ax = [a for a in range(3) if a != up_axis]
    xy, txy = P[:, ax], traj[:, ax]
    eps = slam.memory.eps
    lo = np.percentile(xy, 1, axis=0) - 0.5
    hi = np.percentile(xy, 99, axis=0) + 0.5
    size = ((hi - lo) * px_per_m).astype(int) + 1
    img = np.full((size[1], size[0], 3), 255, np.uint8)
    to = lambda q: tuple(((q - lo) * px_per_m).astype(int))  # noqa: E731
    order = np.argsort(-P[:, up_axis]) if up_axis == 1 else np.argsort(P[:, up_axis])
    col = (np.clip(g.colors[:g.n], 0, 1) * 255).astype(np.uint8)[:, ::-1]
    for j in order:
        u, v = to(xy[j])
        if 0 <= u < size[0] and 0 <= v < size[1]:
            img[v, u] = col[j]
    img = cv2.erode(img, np.ones((3, 3), np.uint8))          # thicken points on white
    for a, b in zip(txy[:-1], txy[1:]):
        cv2.line(img, to(a), to(b), (0, 140, 255), 2)
    for e in eps:
        c = to(e.pos[ax])
        cv2.circle(img, c, 5, (255, 120, 0) if e.status == 'active' else (150, 150, 150), -1)
        cv2.putText(img, str(e.id), (c[0] + 6, c[1] - 4), 0, 0.4, (90, 0, 0), 1)
    cv2.imwrite(path, img)


@torch.no_grad()
def eval_psnr(slam, ds, kfs, res: int = 160) -> float:
    g, dev = slam.map, slam.cfg['device']
    if g.n == 0 or not kfs:
        return float('nan')
    n = g.n
    P = [torch.tensor(a[:n], device=dev, dtype=torch.float32) for a in
         (g.means, g.log_scales, g.quats, g.colors)]
    op = torch.tensor(np.log(np.clip(g.opacity[:n], 1e-3, 1 - 1e-3) / (1 - np.clip(g.opacity[:n], 1e-3, 1 - 1e-3))),
                      device=dev, dtype=torch.float32)
    vals = []
    for i, T in kfs:
        f = ds[i]
        H, W = f['rgb'].shape[:2]
        s = res / max(H, W)
        h, w = int(H * s), int(W * s)
        K = f['K'].copy()
        K[:2] *= s
        sel = np.linalg.norm(g.means[:n] - T[:3, 3], axis=1) < 6.0
        idx = torch.tensor(np.nonzero(sel)[0], device=dev)
        if len(idx) > 20000:
            idx = idx[torch.randperm(len(idx), device=dev)[:20000]]
        out = render(P[0][idx], P[1][idx], P[2][idx], P[3][idx], op[idx],
                     torch.tensor(inv_T(T), device=dev, dtype=torch.float32),
                     torch.tensor(K, device=dev, dtype=torch.float32), h, w, chunk=512)
        img = out['rgb'].reshape(h, w, 3).cpu().numpy()
        import cv2
        ref = cv2.resize(f['rgb'], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        vals.append(psnr(img, ref))
    return float(np.mean(vals))


def _session_source(session):
    try:
        with open(os.path.join(os.path.expanduser('~/.ragslam'), session, 'session.json')) as fh:
            d = json.load(fh)
        return d.get('source') or ('video' if d.get('config', {}).get('depth', {})
                                   .get('lidar_scale_correction') is False else 'robot')
    except (OSError, ValueError):
        return 'robot'


def run_qa(args):
    cfg = {'session_dir': os.path.join('~/.ragslam', args.session), 'relocalize': False,
           'source': _session_source(args.session)}
    slam = RagsSlam(cfg)
    qs = [{'question': args.ask, 'type': 'free'}] if args.ask else json.load(open(args.questions))
    pos_err, time_err, txt_hits, n_txt = [], [], 0, 0
    for q in qs:
        r = slam.ask(q['question'])
        typ = q.get('type', 'text')
        if typ == 'position' and r.get('goal'):
            pos_err.append(float(np.linalg.norm(np.array(r['goal']) - np.array(q['answer'][:2]))))
        elif typ == 'position':
            pos_err.append(float('inf'))
        elif typ == 'time':
            try:
                t = time.mktime(time.strptime(r.get('time', ''), '%Y-%m-%d %H:%M:%S'))
                time_err.append(abs(t - float(q['answer'])))
            except (ValueError, TypeError):
                time_err.append(float('inf'))
        elif typ == 'free':
            pass
        else:
            n_txt += 1
            kws = [k.lower() for k in (q['answer'] if isinstance(q['answer'], list) else [q['answer']])]
            txt_hits += all(k in r['answer'].lower() for k in kws)
        print(f"Q: {q['question']}\nA: {r['answer']}  goal={r.get('goal')}")
        for e in r.get('evidence', [])[:3]:
            print(f"   evidence ep {e['id']} @{e['position']} [{e['status']}]: {e['caption']}")
        print(f"   tools: {[c['tool'] for c in r.get('trace', [])]}\n")
    pe = np.array(pos_err) if pos_err else np.array([np.nan])
    res = {'n': len(qs),
           'position_median_err_m': float(np.median(pe)),
           'position_success@2m': float(np.mean(pe < 2.0)) if pos_err else None,
           'time_median_err_s': float(np.median(time_err)) if time_err else None,
           'text_accuracy': txt_hits / n_txt if n_txt else None}
    print(json.dumps(res, indent=2))
    slam.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['tum', 'replica', 'video', 'qa'])
    ap.add_argument('root', nargs='?')
    ap.add_argument('--session', default='offline')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--max-frames', type=int, default=None)
    ap.add_argument('--refine-iters', type=int, default=10)
    ap.add_argument('--gt-poses', action='store_true', help='mapping-only with ground-truth poses')
    ap.add_argument('--prior', choices=['cv', 'vo'], default='vo',
                    help='datasets: motion prior, constant velocity or ORB/PnP visual odometry')
    ap.add_argument('--no-icp', dest='icp', action='store_false', help='disable G-ICP refinement (ablation)')
    ap.add_argument('--seed', type=int, default=0, help='random seed (numpy, torch, OpenCV RANSAC)')
    ap.add_argument('--no-llm', action='store_true')
    ap.add_argument('--questions')
    ap.add_argument('--ask', help='single free-form question (qa mode)')
    ap.add_argument('--fov', type=float, default=69.0, help='video: horizontal FOV of the long side (deg)')
    ap.add_argument('--max-side', type=int, default=480, help='video: processing resolution (long side)')
    args = ap.parse_args()
    if args.kind == 'qa':
        run_qa(args)
    elif args.kind == 'video':
        run_video(args)
    else:
        run_slam(args)


if __name__ == '__main__':
    main()
