#!/usr/bin/env python3
"""Turn a RAGS-SLAM session into repository result artefacts.

  python scripts/make_results.py --session office --out results/office \
         --questions results/office/questions.json

Writes: topdown.png, gallery.jpg (keyframes + memory captions), episodes.md, qa.json,
qa.md, summary.json. Episodes whose caption mentions a person, plus those given with
--exclude, are kept out of the gallery so no frame showing a person is published.
"""
import argparse
import json
import os
import re
import shutil
import textwrap
import time

import cv2
import numpy as np

PERSON = re.compile(r'\b(man|men|woman|women|person|people|boy|girl|child|someone|he|she|his|her)\b', re.I)


def gallery(eps, out, cols=4, tile=(240, 300)):
    tiles = []
    for e in eps:
        img = cv2.imread(e['image_path']) if e['image_path'] and os.path.exists(e['image_path']) else None
        if img is None:
            continue
        h, w = img.shape[:2]
        s = tile[0] / w
        img = cv2.resize(img, (tile[0], int(h * s)))
        img = img[:tile[1] - 70] if img.shape[0] > tile[1] - 70 else cv2.copyMakeBorder(
            img, 0, tile[1] - 70 - img.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cap = np.full((70, tile[0], 3), 255, np.uint8)
        lines = textwrap.wrap(f"#{e['id']} ({e['position'][0]:.1f},{e['position'][1]:.1f}) {e['caption']}", 44)[:5]
        for i, ln in enumerate(lines):
            cv2.putText(cap, ln, (3, 12 + 13 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(np.vstack([img, cap]), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(200, 200, 200)))
    if not tiles:
        return 0
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return len(tiles)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--questions')
    ap.add_argument('--exclude', type=int, nargs='*', default=[])
    ap.add_argument('--gallery-max', type=int, default=12)
    a = ap.parse_args()
    sdir = os.path.expanduser(os.path.join('~/.ragslam', a.session))
    os.makedirs(a.out, exist_ok=True)

    from ragslam.memory import EpisodicMemory
    mem = EpisodicMemory(os.path.join(sdir, 'memory.db'))
    eps = [e.to_dict() | {'image_path': e.image_path} for e in mem.eps]
    keep = [e for e in eps if e['id'] not in a.exclude and not PERSON.search(e['caption'] or '')]
    dropped = sorted({e['id'] for e in eps} - {e['id'] for e in keep})
    step = max(1, len(keep) // a.gallery_max)
    n = gallery(keep[::step][:a.gallery_max], os.path.join(a.out, 'gallery.jpg'))

    with open(os.path.join(a.out, 'episodes.md'), 'w') as fh:
        fh.write('| id | position (m) | heading | first seen | status | caption |\n|---|---|---|---|---|---|\n')
        for e in eps:
            cap = '*(frame with a person — omitted)*' if e['id'] in dropped else e['caption']
            fh.write(f"| {e['id']} | ({e['position'][0]:.2f}, {e['position'][1]:.2f}) | {e['heading_deg']}° | "
                     f"{e['first_seen'][-8:]} | {e['status']} | {cap} |\n")
    if not os.path.exists(os.path.join(sdir, 'topdown.png')):
        # robot sessions: draw it here (z-up world, so the ground plane is x-y)
        from types import SimpleNamespace
        from ragslam.eval.run_offline import _session_source, topdown
        from ragslam.gaussian_map import GaussianMap
        planar = _session_source(a.session) == 'robot'
        topdown(SimpleNamespace(map=GaussianMap.load(os.path.join(sdir, 'map.npz')), memory=mem, dir=sdir,
                                cfg={'tracking': {'planar': planar}}), os.path.join(sdir, 'topdown.png'))
    shutil.copy(os.path.join(sdir, 'topdown.png'), os.path.join(a.out, 'topdown.png'))
    summary = {}
    for f in ('eval.json',):
        p = os.path.join(sdir, f)
        if os.path.exists(p):
            summary = json.load(open(p))
    summary['episodes_in_gallery'] = n
    summary['episodes_omitted_person'] = dropped

    if a.questions:
        from ragslam.eval.run_offline import _session_source
        from ragslam.pipeline import RagsSlam
        slam = RagsSlam({'session_dir': sdir, 'relocalize': False, 'source': _session_source(a.session)})
        qa = []
        for q in json.load(open(a.questions)):
            t0 = time.time()
            r = slam.ask(q['question'])
            qa.append({'question': q['question'], 'expected': q.get('expected', ''), 'answer': r['answer'],
                       'goal': r.get('goal'), 'evidence': [e['id'] for e in r.get('evidence', [])][:3],
                       'tools': [c['tool'] for c in r.get('trace', [])], 'seconds': round(time.time() - t0, 1)})
            print(f"Q: {q['question']}\nA: {r['answer']}\n")
        slam.close()
        json.dump(qa, open(os.path.join(a.out, 'qa.json'), 'w'), indent=2)
        summary['qa_mean_seconds'] = round(float(np.mean([x['seconds'] for x in qa])), 1)
    json.dump(summary, open(os.path.join(a.out, 'summary.json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
