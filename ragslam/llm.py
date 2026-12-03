"""Local foundation models through Ollama.

* Captioner: a VLM (default qwen3.5:4b, which has vision + tools) turns keyframes into
  short captions plus an object list. This is the "what" of each episode.
* TextEmbedder: nomic-embed-text, used for captions and queries.
* MemoryAgent: the ReMEmbR querying phase. An LLM iteratively calls retrieval tools
  (text / position / time / Gaussian-map lookup), then returns a structured answer
  with an optional goal position for the robot.
"""
from __future__ import annotations

import json
import math
import re
import time as _time
from typing import Callable

import cv2
import numpy as np

CAPTION_PROMPT = (
    'You are the visual memory of a mobile robot. Describe this camera view in one or '
    'two short sentences: the kind of place, and the salient objects with their colour '
    'and relative position. Then list the objects. Answer ONLY as JSON: '
    '{"caption": "...", "objects": ["...", "..."]}'
)


def _client(host: str | None):
    import ollama
    return ollama.Client(host=host) if host else ollama


def _parse_json(text: str):
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
    m = re.search(r'\{.*\}', text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


class Captioner:
    """Keyframe -> (caption, objects) with a local VLM: the WHAT of an episode."""

    def __init__(self, model: str = 'qwen3.5:4b', host: str | None = None, max_side: int = 448):
        self.model = model
        self.c = _client(host)
        self.max_side = max_side

    def __call__(self, rgb: np.ndarray) -> tuple[str, list[str]]:
        h, w = rgb.shape[:2]
        s = self.max_side / max(h, w)
        img = cv2.resize(rgb, (int(w * s), int(h * s))) if s < 1 else rgb
        ok, jpg = cv2.imencode('.jpg', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        r = self.c.chat(model=self.model, think=False, format='json',
                        messages=[{'role': 'user', 'content': CAPTION_PROMPT, 'images': [jpg.tobytes()]}],
                        options={'temperature': 0.2, 'num_predict': 200})
        txt = r['message']['content']
        js = _parse_json(txt)
        if js and isinstance(js.get('caption'), str):
            objs = [str(o) for o in js.get('objects', []) if isinstance(o, (str, int, float))]
            return js['caption'].strip(), objs[:15]
        return txt.strip()[:300], []


class TextEmbedder:
    """Sentence embeddings for captions (documents) and questions (queries)."""

    def __init__(self, model: str = 'nomic-embed-text', host: str | None = None):
        self.model = model
        self.c = _client(host)
        self.nomic = 'nomic' in model

    def _emb(self, texts: list[str]) -> np.ndarray:
        r = self.c.embed(model=self.model, input=texts)
        e = np.asarray(r['embeddings'], np.float32)
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)

    def document(self, text: str) -> np.ndarray:
        return self._emb([('search_document: ' if self.nomic else '') + text])[0]

    def query(self, text: str) -> np.ndarray:
        return self._emb([('search_query: ' if self.nomic else '') + text])[0]


AGENT_SYSTEM = """You are the memory of a TurtleBot 4 mobile robot. You answer questions about what the robot has seen, where, and when.
The robot's memory is a database of episodes (caption, objects, x/y position in meters in the map frame, heading, first/last time seen, status).
Status 'changed' means the place later looked different, so the episode describes the PAST. Prefer 'active' episodes for "where is X now".
The robot also has a 3D semantic Gaussian map; locate_in_map finds where in 3D something looks like the query.
Current time: {now}. Robot current position: {pose}. {span}
Evidence priority for positions: episodes retrieved from memory (captions that mention the object) are the most reliable;
locate_in_map is a coarse dense-feature lookup, use it only to confirm or when no episode mentions the object.
For "first/at the beginning/earliest" questions call retrieve_from_time with oldest_first=true over the whole memory span.
Use the tools to gather evidence (usually 1-3 calls), then call final_answer exactly once.
For "where" questions give the position of the best supporting evidence. For "when" questions give the time. Never invent positions."""


def _tool(name, desc, props, req):
    return {'type': 'function', 'function': {'name': name, 'description': desc,
            'parameters': {'type': 'object', 'properties': props, 'required': req}}}


TOOLS = [
    _tool('retrieve_from_text', 'Semantic search of memory episodes by a short description '
          '(e.g. "red chair", "kitchen sink").',
          {'query': {'type': 'string'}}, ['query']),
    _tool('retrieve_from_position', 'Episodes recorded near a position (meters, map frame).',
          {'x': {'type': 'number'}, 'y': {'type': 'number'},
           'radius': {'type': 'number', 'description': 'meters, default 2'}}, ['x', 'y']),
    _tool('retrieve_from_time', 'Episodes recorded in a time window given in minutes before now '
          '(e.g. start=30,end=0 means the last 30 minutes). Returns the earliest and latest episodes '
          'of the window, each with first_seen/last_seen times.',
          {'minutes_ago_start': {'type': 'number'}, 'minutes_ago_end': {'type': 'number'},
           'oldest_first': {'type': 'boolean', 'description': 'sort oldest episodes first (default false)'}},
          ['minutes_ago_start', 'minutes_ago_end']),
    _tool('locate_in_map', 'Find the 3D position in the Gaussian map that best matches a short '
          'visual description (object name). Returns position and confidence.',
          {'query': {'type': 'string'}}, ['query']),
    _tool('final_answer', 'Give the final answer to the user.',
          {'answer': {'type': 'string', 'description': 'natural-language answer'},
           'x': {'type': 'number', 'description': 'goal x (meters) if the answer is a place, else omit'},
           'y': {'type': 'number', 'description': 'goal y (meters) if the answer is a place, else omit'},
           'time': {'type': 'string', 'description': 'timestamp if the answer is a time'}},
          ['answer']),
]


class MemoryAgent:
    """ReMEmbR querying phase: a tool-calling LLM that gathers evidence from the
    episodic memory and the Gaussian map, then calls final_answer."""

    def __init__(self, memory, clip_text: Callable, text_embedder: TextEmbedder | None,
                 map_locate: Callable | None = None, model: str = 'qwen3.5:4b',
                 host: str | None = None, max_steps: int = 5, get_pose: Callable | None = None):
        self.mem = memory
        self.clip_text = clip_text
        self.te = text_embedder
        self.map_locate = map_locate
        self.model = model
        self.c = _client(host)
        self.max_steps = max_steps
        self.get_pose = get_pose or (lambda: None)
        self.last_evidence: list = []

    # ---------------------------------------------------------------- tools
    def _t_text(self, query: str, **_):
        tq = self.te.query(query) if self.te else None
        cq = self.clip_text([f'a photo of {query}'])[0]
        res = self.mem.retrieve_text(tq, cq, k=5)
        self.last_evidence += [e for e, _ in res]
        return [e.to_dict(_time.time()) | {'score': round(s, 3)} for e, s in res]

    def _t_pos(self, x, y, radius=2.0, **_):
        res = self.mem.retrieve_position([x, y], radius=float(radius or 2.0))
        self.last_evidence += [e for e, _ in res]
        return [e.to_dict(_time.time()) | {'distance_m': round(d, 2)} for e, d in res]

    def _t_time(self, minutes_ago_start, minutes_ago_end=0, oldest_first=False, **_):
        now = _time.time()
        a, b = sorted([float(minutes_ago_start), float(minutes_ago_end or 0)], reverse=True)
        res = self.mem.retrieve_time(now - 60 * a, now - 60 * b, k=200)
        res = sorted(res, key=lambda e: e.t_first)           # always chronological
        if len(res) > 8:                                       # earliest 4 + latest 4
            res = res[:4] + res[-4:]
        if not oldest_first:
            res = res[::-1]
        self.last_evidence += res
        return [e.to_dict(now) for e in res]

    def _t_map(self, query, **_):
        if self.map_locate is None:
            return {'error': 'map not available'}
        r = self.map_locate(query)
        if r is None:
            return {'found': False}
        pos, score = r
        return {'found': True, 'position': [round(float(v), 2) for v in pos],
                'confidence': round(score, 3)}

    # ---------------------------------------------------------------- loop
    def ask(self, question: str) -> dict:
        """Agent loop: up to max_steps rounds of (LLM -> tool calls -> tool results)."""
        self.last_evidence = []
        pose = self.get_pose()
        pose_s = f'x={pose[0]:.2f}, y={pose[1]:.2f}' if pose is not None else 'unknown'
        with self.mem.lock:
            eps = list(self.mem.eps)
        span = ''
        if eps:
            now = _time.time()
            t0, t1 = min(e.t_first for e in eps), max(e.t_last for e in eps)
            span = (f'Memory holds {len(eps)} episodes, from {(now - t0) / 60:.1f} to '
                    f'{(now - t1) / 60:.1f} minutes ago.')
        msgs = [{'role': 'system', 'content': AGENT_SYSTEM.format(
                    now=_time.strftime('%Y-%m-%d %H:%M:%S'), pose=pose_s, span=span)},
                {'role': 'user', 'content': question}]
        # tool name -> Python implementation (see TOOLS for the schemas the LLM sees)
        fns = {'retrieve_from_text': self._t_text, 'retrieve_from_position': self._t_pos,
               'retrieve_from_time': self._t_time, 'locate_in_map': self._t_map}
        trace = []
        for _ in range(self.max_steps):
            r = self.c.chat(model=self.model, messages=msgs, tools=TOOLS, think=False,
                            options={'temperature': 0.1})
            m = r['message']
            calls = m.get('tool_calls') or []
            msgs.append({'role': 'assistant', 'content': m.get('content') or '',
                         'tool_calls': calls})
            if not calls:
                # the model answered in plain text: try to parse JSON, else wrap the text
                js = _parse_json(m.get('content') or '') or {}
                return self._finish(js.get('answer') or (m.get('content') or '').strip(),
                                    js.get('x'), js.get('y'), js.get('time'), trace)
            for c in calls:
                name = c['function']['name']
                args = c['function'].get('arguments') or {}
                if isinstance(args, str):
                    args = json.loads(args or '{}')
                if name == 'final_answer':
                    return self._finish(args.get('answer', ''), args.get('x'), args.get('y'),
                                        args.get('time'), trace)
                try:
                    out = fns[name](**args)
                except Exception as ex:                         # noqa: BLE001
                    out = {'error': str(ex)}
                trace.append({'tool': name, 'args': args, 'n_results': len(out) if isinstance(out, list) else 1})
                msgs.append({'role': 'tool', 'tool_name': name, 'content': json.dumps(out)[:6000]})
        # step budget exhausted: force a structured answer
        msgs.append({'role': 'user', 'content': 'Now call final_answer.'})
        r = self.c.chat(model=self.model, messages=msgs, tools=TOOLS[-1:], think=False)
        for c in r['message'].get('tool_calls') or []:
            a = c['function'].get('arguments') or {}
            return self._finish(a.get('answer', ''), a.get('x'), a.get('y'), a.get('time'), trace)
        return self._finish(r['message'].get('content', ''), None, None, None, trace)

    def _finish(self, answer, x, y, t, trace) -> dict:
        def num(v):
            try:
                f = float(v)
                return f if math.isfinite(f) else None
            except (TypeError, ValueError):
                return None
        x, y = num(x), num(y)
        goal = [x, y] if x is not None and y is not None else None
        ev = []
        for e in self.last_evidence:
            if e.id not in [d['id'] for d in ev]:
                ev.append(e.to_dict())
        return {'answer': answer, 'goal': goal, 'time': t, 'evidence': ev[:5], 'trace': trace}
