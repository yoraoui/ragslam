# RAGS-SLAM

**Bio-Inspired Retrieval-Augmented Memory and Gaussian Splatting with Vision-Language
Models for Lifelong Robot Navigation**

RAGS-SLAM couples a language-embedded Gaussian-splatting SLAM (the robot's *cognitive
map*) with a retrieval-augmented, ReMEmbR-style *episodic memory* that stores **what**
was seen, **where** and **when**. The memory is queried *before* the map is updated,
mirroring memory consolidation in biological systems. The robot can then answer
natural-language questions ("where is the traffic cone?", "what did you see first?")
and drive to the answer. This repository is a ROS 2 Humble package that runs live on a
**TurtleBot 4** and offline on videos and on the TUM-RGBD / Replica benchmarks.

![RAGS-SLAM pipeline](docs/ragslam_pipeline.png)

*Figure 1 (from the project statement). Mem-LangGS-SLAM (top, the cognitive map) and the
RAG-based ReMEmbR memory (bottom, the episodic memory); the dashed arrow is
consolidation: memory queried before map update.*

## Team

| | Affiliation |
|---|---|
| **Younes Raoui** (lead) | Faculty of Sciences, Mohammed V University in Rabat, Morocco |
| **Cornelius Weber** | Knowledge Technology, Dept. of Informatics, University of Hamburg, Germany |
| **Stefan Wermter** | Knowledge Technology, Dept. of Informatics, University of Hamburg, Germany |
| **John J. Leonard** | CSAIL, Massachusetts Institute of Technology, USA |

Work in progress toward an IROS 2027 submission. Results below are **preliminary**.

## How it works

```
 RGB ─┬─ dense VLM features (CLIP ViT-B/32, MaskCLIP; 512-d = LSeg size) ─┐
      ├─ global CLIP embedding ──► EPISODIC MEMORY (SQLite)  ◄── VLM captions (qwen3.5:4b)
 D ───┤                           query-before-insert:                    + nomic-embed-text
      │                           familiar | changed | novel
      │                                   │ guides
 odom/VO ─► prediction ─► G-ICP (source vs map Gaussians) ─► pose
      │                                   ▼
      └──────────────► GAUSSIAN MAP: carve (free space) → densify (silhouette mask)
                        mean, cov, colour, opacity, 512-d feature, episode link
                        + windowed differentiable-splatting refinement (colour/depth/feature)
 Question ─► LLM agent ─► tools: retrieve_from_text / _position / _time, locate_in_map
          ─► answer + goal (x, y) ─► /ragslam/goal  (+ Nav2 NavigateToPose, optional)
```

| Proposal | Here |
|---|---|
| Gaussian map = cognitive map | `gaussian_map.py`: voxel-hashed 3D Gaussians with a language feature each, linked to episodes |
| LSeg VLM features | `features.py`: dense CLIP via MaskCLIP (pluggable; see *Using LSeg*) |
| G-ICP tracking | `gicp.py`, `pipeline._track`: plane-to-plane G-ICP against the local map, gated, planar on the robot |
| Gaussian splatting | `renderer.py`: differentiable EWA splatting in PyTorch for refinement and PSNR |
| ReMEmbR memory building | `memory.py` + `llm.Captioner`: episodes with caption, objects, embeddings, pose, time |
| ReMEmbR querying | `llm.MemoryAgent`: tool-calling LLM, returns answer + position/time |
| Consolidation (bio-inspired) | `EpisodicMemory.consolidate`: familiar → reinforce; changed → keep old as past + carve aggressively; novel → write + densify |
| Forgetting | strength decays with a spacing effect (`decay_days`); weak episodes are archived |
| Lifelong | sessions persist (`~/.ragslam/<session>`), memory-guided relocalisation on reload |

## Preliminary results

All numbers below were measured on a single laptop (RTX 5070 Laptop GPU, 8 GB) with local
models only (CLIP ViT-B/32, Depth Anything V2 Small, `qwen3.5:4b` and `nomic-embed-text`
through Ollama). Raw files are in [`results/`](results).

### 1. Tracking: TUM-RGBD fr1/desk (596 frames)

| Motion prior | G-ICP to map | ATE RMSE (cm) | runs | fps |
|---|---|---|---|---|
| constant velocity | – | 86.7 | 1 | 44.8 |
| constant velocity | ✓ | 85.0 | 1 | 1.4 |
| ORB+PnP visual odometry | – | **8.34** (deterministic) | 5 seeds | 14.0 |
| ORB+PnP visual odometry | ✓ | **7.70 ± 0.50** (median 8.07, range 7.03–8.14) | 5 seeds | 7.0 |

* Frame-to-map G-ICP improves on the visual-odometry prior by about 8 % on average. In 3
  further unseeded runs it gave 7.72 / 7.26 / **66.7** cm: one failure, in which map and
  trajectory drifted together. A loop-closure back-end is the next step.
* A constant-velocity prior cannot follow fr1/desk's fast hand-held motion. For reference
  only (not run here), SplaTAM reports 3.35 cm on this sequence.
* Rendering is not yet competitive: re-rendered keyframes reach 13.8 dB PSNR, and 14.5 dB
  even with ground-truth poses, so the map representation is the bottleneck (one 4 cm
  Gaussian per voxel, light refinement), not tracking.

![TUM fr1/desk trajectories](results/tum/fr1_desk_traj.png)

### 2. Episodic memory and question answering: office walk-through video

A 19.5 s hand-held phone video of an office (portrait 478×850, monocular: metric
mono depth, VO prior, no ground truth). 296 frames processed at 2.2 fps: 67 keyframes, 21
captioned episodes, about 107 k Gaussians, VO success on 99 % of frames.

| QA (8 questions, manually judged) | |
|---|---|
| correct | **6 / 8** (traffic cone, robot on the floor, backpack, printer, coats, last thing seen) |
| partially correct | 1 (floor lamp: right episode retrieved, answer led with a wrong map-lookup position) |
| wrong | 1 ("what did you see at the very beginning?": returned the 2nd-earliest episode) |
| top-1 retrieved episode correct | 7 / 8 |
| mean latency | 39.6 s per question |

Full table: [`results/office/qa.md`](results/office/qa.md) · episodes:
[`results/office/episodes.md`](results/office/episodes.md)

| Map, camera path and episodes (top view) | Keyframes with the captions stored in memory |
|---|---|
| ![office map](results/office/topdown.png) | ![office episodes](results/office/gallery.jpg) |

### 3. Live run on a TurtleBot 4

A 9-minute tele-operated run (OAK-D Pro stereo depth streamed over Wi-Fi, Create 3
odometry; the camera is close to the floor, so all views are low-angle). 174 frames were
processed: 87.8 k Gaussians and 27 episodes, 25 of them captioned.
**Consolidation at work:** 17 of the 27 episodes were *reinforced* (recognised as familiar
on revisits, up to 8 times) instead of being written again.

| QA (6 questions, manually judged) | |
|---|---|
| correct | **5 / 6** (yellow ball, laundry basket, shoes, sofa, first thing seen) |
| partially correct | 1 (traffic cone: right episodes, but the goal came from the coarse map lookup and was not verified) |
| mean latency | 39.7 s per question |

Full table: [`results/turtlebot/qa.md`](results/turtlebot/qa.md)

| Map, robot path and episodes (top view) | Keyframes with memory captions |
|---|---|
| ![turtlebot map](results/turtlebot/topdown.png) | ![turtlebot episodes](results/turtlebot/gallery.jpg) |

Frames showing people were left out of the galleries and episode tables. The radial
streaks in the robot map are noisy long-range stereo depth.

### Roadmap to the paper

- [ ] Replica: semantic fidelity (mIoU / pixel accuracy vs LERF and Feature-3DGS) with LSeg features
- [ ] A CUDA Gaussian rasteriser (gsplat) and full mapping optimisation, then PSNR / SSIM / LPIPS vs SplaTAM and LangGS-SLAM
- [ ] Loop closure / pose-graph back-end (removes the rare G-ICP slips)
- [ ] NaVQA-style long-horizon QA vs ReMEmbR and the caption-LLM / multi-frame-VLM baselines
- [ ] A changing-environment experiment (move objects between sessions) to measure "changed" detection and map forgetting
- [ ] Larger agent model for temporal questions; deployment on the RB-Y1 at MIT

## 1. Install (once)

Requirements: Ubuntu 22.04, ROS 2 Humble, an NVIDIA GPU (8 GB is enough), and
[Ollama](https://ollama.com).

```bash
mkdir -p ~/ragslam/src && cd ~/ragslam
git clone https://github.com/yoraoui/ragslam.git src/ragslam
bash src/ragslam/scripts/setup_venv.sh        # creates ./venv ('ragslam') and builds
ollama pull qwen3.5:4b && ollama pull nomic-embed-text   # already present on this machine
```

Every new terminal:

```bash
source ~/ragslam/src/ragslam/scripts/env.sh   # ROS Humble + venv + workspace
```

Notes on the venv. It uses `--system-site-packages` so that `rclpy`/`tf2_ros` from
`/opt/ros` are visible. `PYTHONNOUSERSITE=1` hides `~/.local`, where NumPy 2 and other
torch builds live. NumPy is pinned below 2 because ROS Humble's binaries need 1.x;
setuptools below 80 and pytest below 8 are pinned for colcon and `launch_testing`. Torch is
the CUDA 13 build (RTX 5070 / driver 595).

## 2. Run on the office video

```bash
ros2 run ragslam ragslam_offline video ~/Downloads/office.mp4 --session office --stride 2
ros2 run ragslam ragslam_offline qa --session office --ask "Where is the orange traffic cone?"
ros2 run ragslam ragslam_offline qa --session office --questions my_questions.json
```

Video mode uses metric monocular depth (Depth Anything V2 Indoor-Small), with
ORB + PnP visual odometry as the motion prior, refined by G-ICP. Phone intrinsics are
guessed from `--fov` (degrees across the long side, default 69). Pass the true value if
you know it. The outputs in `~/.ragslam/office/` are `map.npz` / `map.ply` (open the
`.ply` in MeshLab or CloudCompare), `topdown.png` (map, path and episodes), `memory.db`,
`images/` (one keyframe per episode), `trajectory_tum.txt` and `eval.json`.

Measured results for `office.mp4` are in [Preliminary results](#preliminary-results).
To regenerate the result files: `python scripts/make_results.py --session office
--out results/office --questions results/office/questions.json`.

## 3. Run on the TurtleBot 4

The robot must be reachable from the laptop (e.g. through a Fast DDS discovery server at `<robot-ip>:11811`,
`ROS_DOMAIN_ID=0`).

```bash
source ~/ragslam/src/ragslam/scripts/env.sh
ros2 launch ragslam ragslam.launch.py session:=turtlebot rviz:=true                   # stereo depth
ros2 launch ragslam ragslam.launch.py session:=turtlebot depth_topic:="''" rviz:=true  # mono depth
# drive with the joystick / teleop, then in another terminal:
ros2 run ragslam ask "where is the white cabinet?"
ros2 run ragslam ask -i                         # interactive
ros2 service call /ragslam/save std_srvs/srv/Trigger   # also autosaves every 2 min and on Ctrl-C
```

Using the same `session:=` again resumes the map and memory (lifelong). Keep robot sessions
and video sessions separate: their map frames and scales differ, so the node refuses to open
a session that was built from the video (e.g. `office`). Saves are atomic, and on Ctrl-C
the node saves first; give it a few seconds. On the first
frame the robot relocalises against the old map, using the most similar episodes as
pose hypotheses. Starting each session from the dock helps.

**Navigation to answers.** Run Nav2 with a map (`turtlebot4_navigation`), then:
`ros2 launch ragslam ragslam.launch.py navigate:=true nav_frame:=map`. The goal is put
`nav_standoff` (0.6 m) in front of the answer and transformed via TF from `ragslam_map`
to `nav_frame`. Without Nav2 the goal is only published on `/ragslam/goal` (visible in RViz).

**Topics.** In: `/oakd/rgb/preview/image_raw/compressed`,
`/oakd/stereo/image_raw/compressedDepth`, `/oakd/stereo/camera_info`, `/scan`, `/tf`.
Out: `/ragslam/map_cloud`, `/ragslam/query_cloud` (relevancy heat map of the last
question), `/ragslam/memory` (episode arrows; evidence for the last answer in yellow,
with its caption), `/ragslam/path`, `/ragslam/goal`, `/ragslam/answer` (JSON),
`/ragslam/status` (JSON per frame), and TF `ragslam_map → odom`.

### Things found on this robot (and handled)

* **The RGB preview's `camera_info` is wrong.** The 250×250 preview is a centre-square
  crop of the 1280×720 stereo view, so the true fx is about 349 px, not the 196 px it
  reports. This was verified by overlaying depth on RGB. The node derives the RGB
  intrinsics from `/oakd/stereo/camera_info` (`rgb_intrinsics:=center_crop_from_depth`)
  and warps depth onto the RGB grid.
* **The robot clock is about 2.7 s off the laptop's.** All pairing uses the robot's own
  header stamps (RGB↔depth match to 0.2 ms), never the laptop clock. Running chrony on
  both machines is still recommended.
* **Stereo depth backlog.** 1280×720 PNG depth over Wi-Fi arrives about 1 frame/s and
  falls up to ~70 s behind. The node buffers 150 s of RGB and TF, so mapping stays
  consistent, but the live pose lags by that much. Fix it on the robot by lowering the
  stereo output resolution and/or fps in the OAK-D (depthai_ros_driver) parameters that
  the TurtleBot 4 bringup uses (e.g. a 640×400 or smaller stereo output at ≤5 fps; check
  the parameter names for your driver version). Until then, use mono mode
  (`depth_topic:="''"`). Mono mode runs in real time (≈60 ms/frame), and its scale is
  corrected online from `/scan`: about 70 lidar points fall inside the image.

## 4. Benchmarks (proposal §3.4–3.5)

```bash
ros2 run ragslam ragslam_offline tum ~/data/rgbd_dataset_freiburg1_desk --session tum_desk
ros2 run ragslam ragslam_offline replica ~/data/Replica/room0 --stride 2 --session room0
ros2 run ragslam ragslam_offline replica ~/data/Replica/room0 --gt-poses   # mapping only
ros2 run ragslam ragslam_offline qa --session room0 --questions navqa_style.json
```

These report ATE RMSE (Umeyama-aligned), PSNR of re-rendered keyframes, and for QA the
position error / success@2 m, time error and text accuracy. The QA file format is in
`eval/run_offline.py`. `--prior cv|vo` and `--no-icp` select the tracking ablation, and
`--seed` makes a run reproducible. Datasets are not included. TUM fr1/desk results are
under Preliminary results; Replica and NaVQA have not been run yet.

## 5. Tests

```bash
cd ~/ragslam/src/ragslam && python -m pytest -q test/ -p no:cacheprovider
```

The tests cover G-ICP pose recovery, ATE, memory consolidation/persistence/retrieval,
map integrate/carve/locate/silhouette, save/load, planar correction and renderer
gradients.

## 6. Configuration

`config/turtlebot4.yaml`. Every key is optional; the defaults are `DEFAULTS` in
`ragslam/pipeline.py`. The most useful keys:
`memory.tau_same / tau_change` (consolidation thresholds on CLIP image cosine),
`memory.place_radius`, `tracking.mode: gicp|odom`, `mapping.refine_iters`,
`llm.agent` (a larger tool-calling model, e.g. `llama3.1`, answers time questions better).

### Using LSeg instead of CLIP
Write a class with `dense(rgb) -> (512,h,w) torch`, `image_embedding(rgb)` and
`text_embedding(list[str])` (see `features.DenseFeatureEncoder`), then set
`features.backend: mypkg.lseg.LSegEncoder`.

## 7. Known limitations (current state)

* Dense CLIP (MaskCLIP) on a 250×250 image is coarse (a 14×14 grid). Map lookups
  (`locate_in_map`) are approximate; episode captions are the more reliable evidence,
  and the agent is told so.
* The splatting renderer is dense PyTorch (no CUDA rasteriser, since `nvcc` is not
  installed), so refinement runs at 64 px on a local window. With `nvcc`, `gsplat` can
  replace `renderer.render`.
* On the video, G-ICP corrections were accepted for about 13 % of frames (mono depth is
  noisy), so VO carries most of the tracking.
* Frame-to-model G-ICP can occasionally slip, so that the map and trajectory drift
  together while fitness stays high (see the TUM seeds). A pose-graph back-end with loop
  closure is not implemented yet.
* Rendering quality is far below photometric GS-SLAM (TUM PSNR ≈ 14 dB vs ~22–25 dB for
  SplaTAM-class systems). The map uses one Gaussian per 4 cm voxel and only 10 refinement
  iterations at 64 px per keyframe. A CUDA rasteriser and full optimisation are needed
  before PSNR, SSIM or LPIPS comparisons.
* The 4B agent sometimes picks a poor time window (e.g. "the very beginning"), even
  though the time tool returns chronologically sorted earliest and latest episodes.
* The QA timings with qwen3.5:4b average about 40 s per question (2–3 tool rounds, local
  RTX 5070 laptop GPU).

## Citation

See [`CITATION.cff`](CITATION.cff). A paper describing RAGS-SLAM is in preparation for
IROS 2027.

## License

Apache-2.0 (see [`LICENSE`](LICENSE)).

## Acknowledgements

The project statement was prepared for the Fulbright Visiting Scholar Program (host:
MIT CSAIL). RAGS-SLAM builds on ideas from ReMEmbR, LangGS-SLAM, SplaTAM, LERF, MaskCLIP and
Depth Anything V2.
