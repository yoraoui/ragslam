"""Bio-inspired episodic memory (the RAG database, ReMEmbR-style).

Every entry ("episode") stores WHAT was perceived (a VLM caption, its text embedding
and a CLIP image embedding), WHERE (camera position and heading in the map frame) and
WHEN (first/last time seen). Retrieval is by text, position and time, as in ReMEmbR.

Consolidation (query-before-insert). Before an observation is written, memory is
queried for episodes at the same place and viewing direction:

* familiar: a matching episode exists (image similarity >= tau_same). It is
  reinforced (count, last-seen time, running-mean embedding) and no new episode is
  written. The map only updates existing Gaussians.
* changed: the place is known but looks different (similarity < tau_change). The old
  episode is kept as a past memory (status 'changed', i.e. "it was like this before")
  and a new one is written. The map carves aggressively, which lets moved objects
  disappear from it.
* novel: nothing is stored for this place and heading. A new episode is written and
  the map adds new Gaussians.

Forgetting follows a decaying memory strength, with a spacing effect: episodes seen
more often decay more slowly. Weak episodes are archived. They stay searchable but
are down-weighted.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time as _time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Episode:
    """One memory entry: WHAT (caption, objects), WHERE (camera pose), WHEN (times)."""
    id: int
    t_first: float
    t_last: float
    pos: np.ndarray
    yaw: float
    caption: str = ''
    n_obs: int = 1
    status: str = 'active'
    image_path: str = ''
    objects: list = field(default_factory=list)

    def to_dict(self, now: float | None = None) -> dict:
        d = {
            'id': self.id,
            'caption': self.caption,
            'objects': self.objects,
            'position': [round(float(v), 2) for v in self.pos[:2]],
            'heading_deg': round(math.degrees(self.yaw)),
            'first_seen': _fmt_time(self.t_first),
            'last_seen': _fmt_time(self.t_last),
            'times_seen': self.n_obs,
            'status': self.status,
        }
        if now is not None:
            d['minutes_ago'] = round((now - self.t_last) / 60.0, 1)
        return d


def _fmt_time(t: float) -> str:
    return _time.strftime('%Y-%m-%d %H:%M:%S', _time.localtime(t))


def _ang(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


class EpisodicMemory:
    SCHEMA = """
    CREATE TABLE IF NOT EXISTS episodes(
        id INTEGER PRIMARY KEY, t_first REAL, t_last REAL,
        x REAL, y REAL, z REAL, yaw REAL, caption TEXT, objects TEXT,
        n_obs INTEGER, status TEXT, image_path TEXT,
        img_emb BLOB, txt_emb BLOB);
    """

    def __init__(self, path: str | None = None, place_radius: float = 1.0,
                 place_yaw_deg: float = 50.0, tau_same: float = 0.88, tau_change: float = 0.78,
                 decay_tau_s: float = 3 * 24 * 3600.0, archive_below: float = 0.05):
        self.path = path
        self.place_radius = place_radius
        self.place_yaw = math.radians(place_yaw_deg)
        self.tau_same = tau_same
        self.tau_change = tau_change
        self.decay_tau = decay_tau_s
        self.archive_below = archive_below
        self.lock = threading.RLock()
        self.eps: list[Episode] = []
        self.img_emb: list[np.ndarray] = []
        self.txt_emb: list[np.ndarray | None] = []
        self.db = None
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.db = sqlite3.connect(path, check_same_thread=False)
            self.db.executescript(self.SCHEMA)
            self._load()

    # ------------------------------------------------------------- persistence
    def _load(self):
        rows = self.db.execute('SELECT id,t_first,t_last,x,y,z,yaw,caption,objects,n_obs,status,'
                               'image_path,img_emb,txt_emb FROM episodes ORDER BY id').fetchall()
        for r in rows:
            e = Episode(r[0], r[1], r[2], np.array(r[3:6]), r[6], r[7] or '', r[9], r[10],
                        r[11] or '', json.loads(r[8] or '[]'))
            self.eps.append(e)
            self.img_emb.append(np.frombuffer(r[12], np.float32).copy())
            self.txt_emb.append(np.frombuffer(r[13], np.float32).copy() if r[13] else None)

    def _save(self, i: int):
        if self.db is None:
            return
        e = self.eps[i]
        te = self.txt_emb[i]
        self.db.execute(
            'INSERT OR REPLACE INTO episodes VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
            (e.id, e.t_first, e.t_last, *map(float, e.pos), e.yaw, e.caption, json.dumps(e.objects),
             e.n_obs, e.status, e.image_path, self.img_emb[i].astype(np.float32).tobytes(),
             te.astype(np.float32).tobytes() if te is not None else None))
        self.db.commit()

    def __len__(self):
        return len(self.eps)

    def get(self, eid: int) -> Episode | None:
        i = self._index(eid)
        return self.eps[i] if i is not None else None

    def _index(self, eid: int):
        # ids are assigned sequentially from 0 and never deleted
        if 0 <= eid < len(self.eps) and self.eps[eid].id == eid:
            return eid
        for i, e in enumerate(self.eps):
            if e.id == eid:
                return i
        return None

    # ------------------------------------------------------------- strength
    def strength(self, e: Episode, now: float) -> float:
        """Memory strength in (0,1]: exponential decay since last seen. The time constant
        grows with log(times seen): the spacing effect, where rehearsed memories last longer."""
        tau = self.decay_tau * (1.0 + math.log1p(e.n_obs))      # spacing effect
        return math.exp(-max(0.0, now - e.t_last) / tau)

    def forget(self, now: float) -> int:
        n = 0
        with self.lock:
            for i, e in enumerate(self.eps):
                if e.status == 'active' and self.strength(e, now) < self.archive_below:
                    e.status = 'archived'
                    self._save(i)
                    n += 1
        return n

    # ------------------------------------------------------------- consolidation
    def consolidate(self, pos: np.ndarray, yaw: float, t: float, img_emb: np.ndarray) -> tuple[str, int, int]:
        """Query-before-insert. Returns (decision, episode_id, previous_id or -1)."""
        with self.lock:
            # 1) recall: episodes recorded at the same place AND looking the same way
            #    (place-cell + head-direction analogy); past ("changed") ones are excluded
            cand = [i for i, e in enumerate(self.eps)
                    if e.status != 'changed'
                    and np.linalg.norm(e.pos[:2] - pos[:2]) < self.place_radius
                    and _ang(e.yaw, yaw) < self.place_yaw]
            if cand:
                # 2) compare what is seen now with what was remembered (CLIP cosine)
                sims = np.array([float(self.img_emb[i] @ img_emb) for i in cand])
                b = int(np.argmax(sims))
                i, s = cand[b], sims[b]
                if s >= self.tau_same:
                    # FAMILIAR: reinforce the memory (count, recency, running-mean embedding)
                    e = self.eps[i]
                    e.n_obs += 1
                    e.t_last = t
                    e.status = 'active'
                    v = self.img_emb[i] * min(e.n_obs - 1, 10) + img_emb
                    self.img_emb[i] = (v / np.linalg.norm(v)).astype(np.float32)
                    self._save(i)
                    return 'familiar', e.id, -1
                if s < self.tau_change:
                    # CHANGED: same place, same heading, but it now looks different.
                    # The old episode is kept as a past memory, a new one is written.
                    old = self.eps[i]
                    if np.linalg.norm(old.pos[:2] - pos[:2]) < 0.6 * self.place_radius:
                        old.status = 'changed'
                        self._save(i)
                        eid = self._new(pos, yaw, t, img_emb)
                        return 'changed', eid, old.id
            # NOVEL: nothing comparable in memory (or in-between similarity: a new view)
            return 'novel', self._new(pos, yaw, t, img_emb), -1

    def _new(self, pos, yaw, t, img_emb) -> int:
        eid = len(self.eps)
        self.eps.append(Episode(eid, t, t, np.asarray(pos, float).copy(), float(yaw)))
        self.img_emb.append(np.asarray(img_emb, np.float32))
        self.txt_emb.append(None)
        self._save(eid)
        return eid

    def set_caption(self, eid: int, caption: str, txt_emb: np.ndarray | None,
                    objects: list | None = None, image_path: str | None = None):
        with self.lock:
            i = self._index(eid)
            if i is None:
                return
            self.eps[i].caption = caption
            if objects is not None:
                self.eps[i].objects = objects
            if image_path:
                self.eps[i].image_path = image_path
            self.txt_emb[i] = None if txt_emb is None else np.asarray(txt_emb, np.float32)
            self._save(i)

    # ------------------------------------------------------------- retrieval
    def _weight(self, e: Episode, now: float, include_past: bool) -> float:
        if e.status == 'changed':
            return 0.8 if include_past else 0.0
        if e.status == 'archived':
            return 0.6
        return 1.0

    def retrieve_text(self, txt_q: np.ndarray | None, clip_q: np.ndarray | None, k: int = 5,
                      now: float | None = None, include_past: bool = True) -> list[tuple[Episode, float]]:
        """Hybrid retrieval (ReMEmbR's text retrieval): caption-embedding cosine averaged
        with CLIP text->image cosine (rescaled), weighted by the episode's status."""
        now = now or _time.time()
        with self.lock:
            out = []
            for i, e in enumerate(self.eps):
                w = self._weight(e, now, include_past)
                if w == 0:
                    continue
                s, n = 0.0, 0
                if txt_q is not None and self.txt_emb[i] is not None and len(self.txt_emb[i]) == len(txt_q):
                    s += float(self.txt_emb[i] @ txt_q)
                    n += 1
                if clip_q is not None and len(self.img_emb[i]) == len(clip_q):
                    # CLIP text-image cosines live in ~[0.15, 0.35]; rescale to caption range
                    s += (float(self.img_emb[i] @ clip_q) - 0.15) * 3.0
                    n += 1
                if n:
                    out.append((e, w * s / n))
            out.sort(key=lambda x: -x[1])
            return out[:k]

    def retrieve_position(self, xy, radius: float = 2.0, k: int = 5) -> list[tuple[Episode, float]]:
        xy = np.asarray(xy, float)[:2]
        with self.lock:
            out = [(e, float(np.linalg.norm(e.pos[:2] - xy))) for e in self.eps]
        out = [o for o in out if o[1] <= radius]
        out.sort(key=lambda x: x[1])
        return out[:k]

    def retrieve_time(self, t0: float, t1: float, k: int = 8) -> list[Episode]:
        with self.lock:
            out = [e for e in self.eps if e.t_last >= t0 and e.t_first <= t1]
        out.sort(key=lambda e: e.t_last, reverse=True)
        return out[:k]

    def summary(self) -> dict:
        with self.lock:
            st = {}
            for e in self.eps:
                st[e.status] = st.get(e.status, 0) + 1
            return {'episodes': len(self.eps), **st,
                    'time_span': [_fmt_time(self.eps[0].t_first), _fmt_time(self.eps[-1].t_last)]
                    if self.eps else None}
