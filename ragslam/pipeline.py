"""RAGS-SLAM core (ROS-agnostic): Mem-LangGS-SLAM + RAG-based ReMEmbR memory.

Per frame:
  1. depth: sensor depth, or metric mono depth rescaled by the 2-D lidar
  2. tracking: odometry (or constant-velocity) prediction, refined by G-ICP between
     the frame's source points and the local map Gaussians (gated; planar on a
     ground robot)
Per keyframe:
  3. VLM features: dense 512-d CLIP/LSeg-space feature map + global image embedding
  4. consolidation: query the episodic memory before inserting (familiar / changed / novel)
  5. memory-guided map update: free-space carving (aggressive if "changed") and
     densification gated by both memory and map coverage; new Gaussians are
     initialised with geometry, colour and VLM features, linked to their episode
  6. backend thread: VLM captioning of new episodes (the "what") and windowed
     photometric/feature refinement of the Gaussians
Queries: an LLM agent with ReMEmbR-style retrieval tools + Gaussian-map lookup.
"""
from __future__ import annotations

import copy
import json
import math
import os
import queue
import threading
import time as _time
from collections import deque

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .gaussian_map import GaussianMap
from .geometry import backproject, inv_T, rot_to_quat, transform, yaw_of
from .gicp import gicp, knn_covariances
from .memory import EpisodicMemory

DEFAULTS = {
    'session_dir': '~/.ragslam/default',
    'device': 'cuda',
    'features': {'backend': 'clip', 'model': 'openai/clip-vit-base-patch32', 'image_size': 448},
    'depth': {'source': 'mono', 'mono_model': 'depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf',
              'min': 0.15, 'max': 5.0, 'lidar_scale_correction': True},
    'tracking': {'mode': 'gicp', 'planar': True, 'stride': 4, 'voxel': 0.05, 'local_radius': 5.0,
                 'max_iter': 15, 'max_corr_dist': 0.25, 'min_fitness': 0.45,
                 'max_correction_m': 0.3, 'max_correction_deg': 10.0, 'min_map_points': 2000},
    'keyframe': {'trans': 0.3, 'rot_deg': 20.0, 'max_dt': 5.0},
    'mapping': {'voxel': 0.04, 'stride': 2, 'max_depth': 4.0, 'coverage_skip': 0.85,
                'carve_margin': 0.15, 'carve_misses': {'familiar': 4, 'novel': 3, 'changed': 1},
                'refine_iters': 10, 'refine_window': 5, 'refine_res': 64},
    'memory': {'place_radius': 1.0, 'place_yaw_deg': 50.0, 'tau_same': 0.88, 'tau_change': 0.78,
               'decay_days': 3.0, 'forget_every_kf': 50},
    'llm': {'enabled': True, 'host': None, 'vlm': 'qwen3.5:4b', 'agent': 'qwen3.5:4b',
            'embedder': 'nomic-embed-text', 'max_caption_queue': 500},
    'relocalize': True,
    'source': 'robot',                 # 'robot' | 'video' | 'dataset': sessions never mix sources
    'negatives': ['object', 'things', 'stuff', 'texture'],
}


def merge(base: dict, over: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class RagsSlam:
    """The whole RAGS-SLAM system for one *session* (a persistent map + memory).

    Two coupled halves, as in the proposal's Figure 1:
      * Mem-LangGS-SLAM (top of the figure): tracking + the language Gaussian map
        (the robot's *cognitive map*), see ``process`` / ``_track`` / ``_keyframe``;
      * RAG-based ReMEmbR (bottom): the episodic memory (what/where/when), filled by a
        background captioning thread and read by the LLM agent in ``ask``.
    The dashed "consolidation" arrow of the figure is ``_keyframe``: the memory is
    queried before the map is updated, and its decision drives the update.
    The class is ROS-agnostic: the ROS node, the video runner and the dataset runner all
    just call ``process`` frame by frame.
    """

    def __init__(self, cfg: dict | None = None, log=print, encoder=None, mono=None,
                 captioner=None, embedder=None):
        # user config is merged over DEFAULTS, so any key may be omitted
        self.cfg = c = merge(DEFAULTS, cfg)
        self.log = log
        self.dir = os.path.expanduser(c['session_dir'])
        os.makedirs(os.path.join(self.dir, 'images'), exist_ok=True)
        self._check_source()
        self.lock = threading.RLock()

        # --- VLM feature encoder (LSeg's role): dense per-patch + global embeddings
        if encoder is None:
            from .features import build_encoder
            fc = c['features']
            kw = {'device': c['device']}
            if fc['backend'] == 'clip':
                kw |= {'model_name': fc['model'], 'image_size': fc['image_size']}
            encoder = build_encoder(fc['backend'], **kw)
        self.enc = encoder
        self._mono = mono
        # canonical "negative" phrases for LERF-style relevancy of map queries
        self.neg = self.enc.text_embedding(c['negatives'])

        # --- episodic memory (RAG database), persisted in SQLite inside the session
        mc = c['memory']
        self.memory = EpisodicMemory(os.path.join(self.dir, 'memory.db'), mc['place_radius'],
                                     mc['place_yaw_deg'], mc['tau_same'], mc['tau_change'],
                                     mc['decay_days'] * 86400.0)
        # --- Gaussian map (cognitive map): resumed from disk if the session exists
        map_path = os.path.join(self.dir, 'map.npz')
        for leftover in (map_path + '.tmp.npz', os.path.join(self.dir, 'map.ply.tmp')):
            if os.path.exists(leftover):          # from a save that was killed midway
                os.remove(leftover)
        self.map = None
        if os.path.exists(map_path):
            try:
                self.map = GaussianMap.load(map_path)
                self.log(f'[ragslam] loaded map: {len(self.map)} Gaussians, {len(self.memory)} episodes')
            except Exception as ex:                                     # noqa: BLE001
                bad = map_path + f'.corrupt-{int(_time.time())}'
                os.replace(map_path, bad)
                self.log(f'[ragslam] WARNING: map file unreadable ({ex}); moved to {bad}, starting a new map '
                         f'(episodic memory kept)')
        if self.map is None:
            self.map = GaussianMap(self.enc.dim, c['mapping']['voxel'])
        # an old map is in the frame of an older run: relocalise on the first frame
        self.need_reloc = bool(c['relocalize']) and len(self.map) > 0

        # --- differentiable splatting used to refine Gaussians on recent keyframes
        from .renderer import Refiner
        self.refiner = Refiner(device=c['device'], res=c['mapping']['refine_res'])

        # --- foundation models (local Ollama): VLM captioner, text embedder, query agent.
        # If Ollama is unreachable, SLAM and memory still run, only without captions.
        lc = c['llm']
        self.captioner, self.embedder, self.agent = captioner, embedder, None
        if lc['enabled']:
            try:
                from .llm import Captioner, MemoryAgent, TextEmbedder
                self.captioner = self.captioner or Captioner(lc['vlm'], lc['host'])
                self.embedder = self.embedder or TextEmbedder(lc['embedder'], lc['host'])
                self.agent = MemoryAgent(self.memory, self.enc.text_embedding, self.embedder,
                                         map_locate=self.locate, model=lc['agent'], host=lc['host'],
                                         get_pose=self.current_position)
            except Exception as ex:                                     # noqa: BLE001
                self.log(f'[ragslam] LLM components disabled: {ex}')

        # --- tracking state (all poses are 4x4 world<-camera)
        self.T_est = None             # current estimated pose
        self.T_prior_last = None      # previous odometry/VO prior (for relative motion)
        self.T_prev_est = None        # previous estimate (for constant-velocity prediction)
        self.kf_T = None              # pose of the last keyframe
        self.kf_t = -1e18             # time of the last keyframe
        self.n_kf = 0
        self.window: deque = deque(maxlen=c['mapping']['refine_window'])
        self.traj: list = []
        self.stats = {}
        # --- backend thread: VLM captions (slow, seconds each) and map refinement run
        # off the frame loop, so tracking never waits for the language models
        self.jobs: queue.Queue = queue.Queue(maxsize=lc['max_caption_queue'])
        self._stop = threading.Event()
        self._busy = False
        self._captioning: set = set()
        self._tgt_cache = None
        self._refine_pending = threading.Event()
        self.worker = threading.Thread(target=self._backend, daemon=True)
        self.worker.start()

    # ================================================================ models
    @property
    def mono(self):
        if self._mono is None:
            from .depth import MonoDepth
            self.log('[ragslam] loading monocular metric depth model...')
            self._mono = MonoDepth(self.cfg['depth']['mono_model'], self.cfg['device'])
        return self._mono

    # ================================================================ frame
    def process(self, rgb: np.ndarray, K: np.ndarray, t: float, T_prior: np.ndarray | None = None,
                depth: np.ndarray | None = None, scan_cam: np.ndarray | None = None) -> dict:
        """rgb (H,W,3) uint8 RGB; K 3x3; t seconds; T_prior world<-camera from odometry
        (None: constant velocity); depth meters (None: mono); scan_cam lidar pts in camera frame."""
        c = self.cfg
        t0 = _time.time()
        # 1) depth: sensor depth if given, else metric mono depth whose scale is
        #    corrected with the 2-D lidar points that fall inside the image
        if depth is None:
            depth = self.mono.predict(rgb)
            if scan_cam is not None and c['depth']['lidar_scale_correction']:
                self.mono.correct_scale(depth, scan_cam, K)
        depth = depth.astype(np.float32)
        depth[(depth < c['depth']['min']) | (depth > c['depth']['max'])] = 0   # 0 = invalid

        with self.lock:
            # 2) tracking: predict from odometry (or constant velocity) ...
            T_pred = self._predict(T_prior)
            img_emb = None
            if self.need_reloc:
                img_emb = self.enc.image_embedding(rgb)
                T_pred = self._relocalize(T_pred, depth, K, img_emb)
                self.need_reloc = False
            # ... then refine with G-ICP against the map Gaussians
            T, track = self._track(T_pred, depth, K)
            self.T_prev_est, self.T_est = self.T_est, T
            self.T_prior_last = T_prior
            self.traj.append((t, T.copy()))
            out = {'T_wc': T, 'track': track, 'keyframe': False}
            # 3) mapping + memory only on keyframes (enough motion or time)
            if self._is_keyframe(T, t):
                out |= self._keyframe(rgb, depth, K, T, t, img_emb)
        out['dt'] = _time.time() - t0
        self.stats = out
        return out

    def _check_source(self):
        """A session's map frame and scale belong to its source (robot odometry, a phone
        video, a dataset); continuing it from another source would corrupt it."""
        sj = os.path.join(self.dir, 'session.json')
        if not os.path.exists(sj):
            return
        try:
            with open(sj) as fh:
                prev = json.load(fh)
        except (OSError, ValueError):
            return
        old = prev.get('source') or prev.get('config', {}).get('source')
        if old is None:     # sessions written before 'source' existed: infer from depth source
            old = 'video' if prev.get('config', {}).get('depth', {}).get('lidar_scale_correction') is False else None
        if old and old != self.cfg['source']:
            raise RuntimeError(
                f"session '{self.dir}' was built from a {old}, not from a {self.cfg['source']}: its map frame "
                f"and scale are different. Use another session name (e.g. session:=turtlebot).")

    def _predict(self, T_prior):
        """Motion prediction. The prior (wheel odometry or VO) lives in its own drifting
        frame, so only its *relative* motion since the last frame is applied to our
        estimate: T_pred = T_est * (T_prior_last^-1 * T_prior)."""
        if self.T_est is None:
            return T_prior.copy() if T_prior is not None else np.eye(4)
        if T_prior is not None and self.T_prior_last is not None:
            rel = inv_T(self.T_prior_last) @ T_prior
        elif self.T_prev_est is not None:                      # constant velocity
            rel = inv_T(self.T_prev_est) @ self.T_est
        else:
            rel = np.eye(4)
        if not self._sane_motion(rel):                         # never extrapolate garbage
            rel = np.eye(4)
        return self.T_est @ rel

    @staticmethod
    def _sane_motion(rel, max_trans=0.5, max_rot_deg=45.0) -> bool:
        if not np.all(np.isfinite(rel)):
            return False
        rot = math.degrees(math.acos(np.clip((np.trace(rel[:3, :3]) - 1) / 2, -1, 1)))
        return float(np.linalg.norm(rel[:3, 3])) <= max_trans and rot <= max_rot_deg

    def _source(self, depth, K, T_cam=None):
        """Source Gaussians of the current frame for G-ICP: back-projected depth,
        voxel-downsampled, each with a k-NN covariance (camera frame)."""
        tc = self.cfg['tracking']
        pts, _ = backproject(depth, K, stride=tc['stride'], max_d=self.cfg['mapping']['max_depth'])
        if len(pts) < 50:
            return None, None
        _, keep = np.unique(np.floor(pts / tc['voxel']).astype(np.int64), axis=0, return_index=True)
        pts = pts[keep]
        return pts, knn_covariances(pts, k=10)

    def _target(self, center):
        # the map only changes at keyframes: reuse the local target until then
        c = self._tgt_cache
        if c is not None and c[0] == self.n_kf and np.linalg.norm(c[1] - center) < 1.0:
            return c[2]
        tgt = self._build_target(center)
        self._tgt_cache = (self.n_kf, center.copy(), tgt)
        return tgt

    def _build_target(self, center):
        """Target for G-ICP: map Gaussian means within local_radius of the predicted
        camera (subsampled to 30k), with k-NN covariances and a KD-tree."""
        tc = self.cfg['tracking']
        idx = self.map.local_indices(center, tc['local_radius'])
        if len(idx) < tc['min_map_points']:
            return None
        if len(idx) > 30000:
            idx = np.random.choice(idx, 30000, replace=False)
        dst = self.map.means[idx].astype(np.float64)
        tree = cKDTree(dst)
        return dst, knn_covariances(dst, k=10, tree=tree), tree

    def _track(self, T_pred, depth, K):
        """G-ICP pose refinement, accepted only if it is plausible: enough overlap
        (fitness) and a small correction relative to the prediction. Otherwise the
        prediction is kept, so a bad registration can never throw the robot away."""
        tc = self.cfg['tracking']
        info = {'mode': 'prediction'}
        if tc['mode'] != 'gicp' or len(self.map) < tc['min_map_points']:
            return T_pred, info
        src, src_cov = self._source(depth, K)
        tgt = self._target(T_pred[:3, 3])
        if src is None or tgt is None:
            return T_pred, info
        dst, dst_cov, tree = tgt
        T, gi = gicp(src, src_cov, dst, dst_cov, T_pred, max_iter=tc['max_iter'],
                     max_corr_dist=tc['max_corr_dist'], dst_tree=tree)
        if tc['planar']:
            T = self._planarize(T_pred, T)
        dT = T @ inv_T(T_pred)
        dtrans = float(np.linalg.norm(dT[:3, 3]))
        drot = math.degrees(math.acos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1)))
        ok = (np.all(np.isfinite(T)) and gi['fitness'] >= tc['min_fitness'] and dtrans <= tc['max_correction_m']
              and drot <= tc['max_correction_deg'])
        info = {'mode': 'gicp' if ok else 'gicp_rejected', 'fitness': round(gi['fitness'], 3),
                'rmse': round(gi['rmse'], 4) if math.isfinite(gi['rmse']) else None,
                'corr_m': round(dtrans, 3), 'corr_deg': round(drot, 2)}
        return (T if ok else T_pred), info

    @staticmethod
    def _planarize(T_pred, T):
        """Keep only the x, y, yaw part of the correction (ground robot, z-up world)."""
        dT = T @ inv_T(T_pred)
        yaw = math.atan2(dT[1, 0], dT[0, 0])
        D = np.eye(4)
        D[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
        # choose the x-y translation so the camera centre lands where G-ICP put it
        p = T_pred[:3, 3]
        target = dT[:3, :3] @ p + dT[:3, 3]
        D[:2, 3] = target[:2] - (D[:3, :3] @ p)[:2]
        return D @ T_pred

    def _relocalize(self, T_pred, depth, K, img_emb):
        """Memory-guided relocalisation in a previously built map (place recognition).
        Hypotheses: the odometry prediction + the poses of the most similar episodes."""
        hyps = [T_pred]
        with self.memory.lock:
            sims = [(float(self.memory.img_emb[i] @ img_emb), e) for i, e in enumerate(self.memory.eps)]
        sims.sort(key=lambda x: -x[0])
        for s, e in sims[:4]:
            dyaw = e.yaw - yaw_of(T_pred)
            Rz = np.array([[math.cos(dyaw), -math.sin(dyaw), 0], [math.sin(dyaw), math.cos(dyaw), 0], [0, 0, 1]])
            H = np.eye(4)
            H[:3, :3] = Rz @ T_pred[:3, :3]
            H[:3, 3] = e.pos
            hyps.append(H)
        src, src_cov = self._source(depth, K)
        best, best_fit = T_pred, -1.0
        for H in hyps:
            tgt = self._target(H[:3, 3])
            if src is None or tgt is None:
                continue
            dst, dst_cov, tree = tgt
            T, gi = gicp(src, src_cov, dst, dst_cov, H, max_iter=30, max_corr_dist=0.4, dst_tree=tree)
            if self.cfg['tracking']['planar']:
                T = self._planarize(H, T)
            if gi['fitness'] > best_fit:
                best, best_fit = T, gi['fitness']
        self.log(f'[ragslam] relocalisation: {len(hyps)} hypotheses, best fitness {best_fit:.2f}')
        return best if best_fit >= 0.5 else T_pred

    def _is_keyframe(self, T, t):
        """New keyframe when the camera moved/turned enough or max_dt elapsed."""
        kc = self.cfg['keyframe']
        if self.kf_T is None:
            return True
        dT = inv_T(self.kf_T) @ T
        rot = math.degrees(math.acos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1)))
        return (np.linalg.norm(dT[:3, 3]) > kc['trans'] or rot > kc['rot_deg']
                or t - self.kf_t > kc['max_dt'])

    # ================================================================ keyframe
    def _keyframe(self, rgb, depth, K, T, t, img_emb=None) -> dict:
        """Memory-guided map update for one keyframe (the core of the contribution)."""
        c, mc = self.cfg, self.cfg['mapping']
        # (a) VLM features: dense 512-d map for the Gaussians, global vector for memory
        feat = self.enc.dense(rgb).float().cpu().numpy()
        if img_emb is None:
            img_emb = self.enc.image_embedding(rgb)
        pos, yaw = T[:3, 3].copy(), yaw_of(T)
        # (b) CONSOLIDATION: query the episodic memory *before* touching the map.
        #     familiar = this place looks as remembered; changed = same place, looks
        #     different; novel = never seen from here.
        decision, eid, prev = self.memory.consolidate(pos, yaw, t, img_emb)
        # (c) silhouette: which pixels does the current map already explain?
        cov, explained = self.map.coverage(T, depth, K, return_mask=True)
        # (d) forgetting in the map: free-space carving; a "changed" place carves after
        #     a single miss, a familiar one needs several (robust to depth noise)
        removed = self.map.carve(T, depth, K, t, margin=mc['carve_margin'],
                                 max_misses=mc['carve_misses'][decision], max_depth=mc['max_depth'])
        # (e) densification: new Gaussians (geometry + colour + VLM feature + episode id)
        #     only for novel/changed places or poorly covered views
        add_new = decision != 'familiar' or cov < mc['coverage_skip']
        # densify only where the map does not already explain the view (silhouette)
        st = self.map.integrate(T, rgb, depth, K, feat, t, episode_id=eid, stride=mc['stride'],
                                max_depth=mc['max_depth'], add_new=add_new, new_mask=~explained)
        self.kf_T, self.kf_t = T.copy(), t
        self.n_kf += 1
        # (f) keyframe window for the photometric/feature refinement
        self.window.append({'T_wc': T.copy(), 'rgb': rgb, 'depth': depth, 'K': K, 'feat': feat})
        # (g) memory building: caption new/changed episodes in the background (the "what")
        ep = self.memory.get(eid)
        if eid not in self._captioning and (decision != 'familiar' or (ep is not None and not ep.caption)):
            self._captioning.add(eid)
            img_path = os.path.join(self.dir, 'images', f'{eid:06d}.jpg')
            cv2.imwrite(img_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            self._enqueue(('caption', eid, rgb, img_path))
        self._refine_pending.set()                       # coalesced: at most one pending
        # (h) forgetting in memory: archive episodes whose strength has decayed
        if self.n_kf % c['memory']['forget_every_kf'] == 0:
            self.memory.forget(t)
        return {'keyframe': True, 'decision': decision, 'episode': eid, 'previous_episode': prev,
                'coverage': round(cov, 3), 'carved': removed, **st, 'n_gaussians': len(self.map)}

    def _enqueue(self, job, block=False):
        try:
            self.jobs.put(job, block=block)
        except queue.Full:
            if job[0] == 'caption':
                self._captioning.discard(job[1])
                self.log(f'[ragslam] caption queue full, episode {job[1]} will be captioned later')

    def _backend(self):
        """Background worker. Captions have priority; one coalesced refinement runs
        whenever the caption queue is empty."""
        while not self._stop.is_set():
            try:
                job = self.jobs.get(timeout=0.2)
            except queue.Empty:
                if not self._refine_pending.is_set():
                    continue
                self._refine_pending.clear()
                job = ('refine',)
            self._busy = True
            try:
                if job[0] == 'caption' and self.captioner is not None:
                    _, eid, rgb, path = job
                    cap, objs = self.captioner(rgb)
                    doc = cap + (' Objects: ' + ', '.join(objs) if objs else '')
                    emb = self.embedder.document(doc) if self.embedder else None
                    self.memory.set_caption(eid, cap, emb, objs, path)
                    self._captioning.discard(eid)
                    self.log(f'[ragslam] episode {eid}: {cap}')
                elif job[0] == 'refine' and self.cfg['mapping']['refine_iters'] > 0:
                    with self.lock:
                        win = list(self.window)
                        self.refiner.refine(self.map, win, self.cfg['mapping']['refine_iters'])
            except Exception as ex:                                     # noqa: BLE001
                self.log(f'[ragslam] backend job {job[0]} failed: {ex}')
            finally:
                self._busy = False

    def drain(self, timeout: float = 600.0):
        """Block until queued captions/refinements are done (offline runs)."""
        t0 = _time.time()
        while (not self.jobs.empty() or self._busy or self._refine_pending.is_set()) \
                and _time.time() - t0 < timeout:
            _time.sleep(0.2)
        with self.lock:
            pass

    # ================================================================ queries
    def current_position(self):
        return None if self.T_est is None else self.T_est[:3, 3].copy()

    def locate(self, text: str):
        """Open-vocabulary lookup in the Gaussian map: (position, score) or None."""
        q = self.enc.text_embedding([text])[0]
        with self.lock:
            r = self.map.locate(q, self.neg)
        if r is None:
            return None
        pos, score, _ = r
        return pos, score

    def relevancy(self, text: str) -> np.ndarray:
        q = self.enc.text_embedding([text])[0]
        with self.lock:
            return self.map.relevancy(q, self.neg)

    def ask(self, question: str) -> dict:
        """Querying phase: the LLM agent answers from memory + map (see llm.MemoryAgent)."""
        if self.agent is None:
            # retrieval-only fallback
            res = self.memory.retrieve_text(None, self.enc.text_embedding([question])[0], k=3)
            loc = self.locate(question)
            return {'answer': 'LLM unavailable; best map match shown.',
                    'goal': None if loc is None else [float(loc[0][0]), float(loc[0][1])],
                    'evidence': [e.to_dict() for e, _ in res], 'trace': []}
        return self.agent.ask(question)

    # ================================================================ io
    def save(self):
        """Persist the session (map, point cloud, trajectory, summary); all atomic."""
        with self.lock:
            self.map.save(os.path.join(self.dir, 'map.npz'))
            self.map.export_ply(os.path.join(self.dir, 'map.ply'))
            with open(os.path.join(self.dir, 'trajectory_tum.txt'), 'a') as fh:
                for t, T in self.traj:
                    q = rot_to_quat(T[:3, :3])
                    fh.write(f'{t:.6f} ' + ' '.join(f'{v:.6f}' for v in (*T[:3, 3], *q)) + '\n')
            self.traj.clear()
            sj = os.path.join(self.dir, 'session.json')
            with open(sj + '.tmp', 'w') as fh:
                json.dump({'source': self.cfg['source'], 'saved': _time.strftime('%Y-%m-%d %H:%M:%S'),
                           'gaussians': len(self.map), 'memory': self.memory.summary(),
                           'config': self.cfg}, fh, indent=2, default=str)
            os.replace(sj + '.tmp', sj)

    def close(self):
        self._stop.set()
        self.worker.join(timeout=2)


__all__ = ['RagsSlam', 'DEFAULTS', 'merge', 'transform']
