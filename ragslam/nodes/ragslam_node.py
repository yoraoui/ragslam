"""ROS 2 node running RAGS-SLAM on a TurtleBot 4 (OAK-D + RPLIDAR + Create 3 odometry).

Synchronisation uses the robot's header stamps only: the robot and laptop clocks may
differ, and depth arrives over Wi-Fi with seconds of latency. RGB frames are buffered,
and each incoming depth frame is paired with the RGB frame whose stamp is nearest. The
odometry pose comes from TF at that stamp.

Topics (defaults for TurtleBot 4 / Humble):
  in : /oakd/rgb/preview/image_raw/compressed, /oakd/stereo/image_raw/compressedDepth,
       /oakd/stereo/camera_info, /oakd/rgb/preview/camera_info, /scan, /tf
  out: /ragslam/map_cloud (PointCloud2), /ragslam/query_cloud (PointCloud2),
       /ragslam/memory (MarkerArray), /ragslam/path (Path), /ragslam/answer (String, JSON),
       /ragslam/goal (PoseStamped), /ragslam/status (String, JSON), TF ragslam_map->odom
  in : /ragslam/question (String)      srv: /ragslam/save (std_srvs/Trigger)
"""
from __future__ import annotations

import bisect
import json
import math
import os
import queue
import threading
from collections import deque

import cv2
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Path
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, LaserScan, PointCloud2, PointField
from std_msgs.msg import Header, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformBroadcaster, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from ..depth import scan_to_points
from ..geometry import inv_T, make_T, quat_to_rot, rot_to_quat, transform
from ..pipeline import RagsSlam


def stamp_s(h) -> float:
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def to_time(t: float) -> Time:
    return Time(seconds=int(t), nanoseconds=int((t - int(t)) * 1e9))


def tf_to_T(tf) -> np.ndarray:
    q, p = tf.transform.rotation, tf.transform.translation
    return make_T(quat_to_rot([q.x, q.y, q.z, q.w]), [p.x, p.y, p.z])


def decode_depth(msg) -> np.ndarray | None:
    """CompressedImage (compressedDepth / png) or Image -> depth in meters (float32)."""
    if isinstance(msg, Image):
        if msg.encoding in ('16UC1', 'mono16'):
            d = np.frombuffer(bytes(msg.data), np.uint16).reshape(msg.height, -1)[:, :msg.width]
            return d.astype(np.float32) / 1000.0
        if msg.encoding == '32FC1':
            return np.frombuffer(bytes(msg.data), np.float32).reshape(msg.height, -1)[:, :msg.width].copy()
        return None
    raw = bytes(msg.data)
    if 'compressedDepth' in msg.format:
        if '32FC1' in msg.format:
            hdr = np.frombuffer(raw[:12], np.float32)
            inv = cv2.imdecode(np.frombuffer(raw[12:], np.uint8), cv2.IMREAD_UNCHANGED)
            if inv is None:
                return None
            a, b = float(hdr[1]), float(hdr[2])
            inv = inv.astype(np.float32)
            d = np.where(inv > 0, a / (inv - b), 0)
            return d.astype(np.float32)
        d = cv2.imdecode(np.frombuffer(raw[12:], np.uint8), cv2.IMREAD_UNCHANGED)
    else:
        d = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    return None if d is None else d.astype(np.float32) / 1000.0


class RagsSlamNode(Node):
    """Thin ROS wrapper: subscribes to the TurtleBot sensors, pairs RGB/depth/odometry
    on the robot's timestamps, calls RagsSlam.process in a worker thread, and publishes
    the map, memory, path, answers and the ragslam_map -> odom correction."""

    def __init__(self):
        super().__init__('ragslam')
        P = self.declare_parameter
        P('config', '')
        P('session', 'turtlebot')
        P('rgb_topic', '/oakd/rgb/preview/image_raw/compressed')
        P('depth_topic', '/oakd/stereo/image_raw/compressedDepth')   # '' -> monocular depth
        P('depth_info_topic', '/oakd/stereo/camera_info')
        P('rgb_info_topic', '/oakd/rgb/preview/camera_info')
        # 'center_crop_from_depth': the TB4 preview is a centre-square crop of the depth view
        # (its own camera_info is wrong); 'camera_info': trust rgb_info_topic
        P('rgb_intrinsics', 'center_crop_from_depth')
        P('scan_topic', '/scan')
        P('world_frame', 'ragslam_map')
        P('odom_frame', 'odom')
        P('base_frame', 'base_link')
        P('camera_frame', 'oakd_rgb_camera_optical_frame')
        P('max_sync_dt', 0.06)
        P('mono_rate', 2.0)                    # Hz, when depth_topic == ''
        P('cloud_period', 2.0)
        P('autosave_period', 120.0)
        P('navigate', False)
        P('nav_frame', 'map')
        P('nav_standoff', 0.6)
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        cfg = {}
        if g('config'):
            with open(os.path.expanduser(g('config'))) as fh:
                cfg = yaml.safe_load(fh) or {}
        cfg.setdefault('session_dir', os.path.join('~/.ragslam', g('session')))
        if not g('depth_topic'):
            cfg.setdefault('depth', {})['source'] = 'mono'
        self.cfg = cfg
        self.world, self.odom, self.cam_frame = g('world_frame'), g('odom_frame'), g('camera_frame')
        self.max_sync_dt = g('max_sync_dt')

        self.get_logger().info('loading models (CLIP, depth, LLM clients)...')
        self.slam = RagsSlam(cfg, log=lambda s: self.get_logger().info(s))
        self.get_logger().info(f'session: {self.slam.dir}')

        self.tf_buf = Buffer(cache_time=Duration(seconds=180))
        self.tf_listener = TransformListener(self.tf_buf, self)
        self.tf_pub = TransformBroadcaster(self)
        self.cb = ReentrantCallbackGroup()

        # RGB kept by time (not count): depth can arrive many seconds late over Wi-Fi
        self.rgb_keep_s = 150.0
        self.rgb_buf: deque = deque()                     # (stamp, CompressedImage|Image)
        self.rgb_stamps: deque = deque()
        self.scan_buf: deque = deque(maxlen=50)
        self.K_rgb = None
        self.K_depth = None
        self.depth_size = None
        self.rgb_size = None
        self.remap = None
        # one-slot work queue: if processing is slower than the sensors, only the newest
        # frame is kept (no growing backlog on the laptop side)
        self.work: queue.Queue = queue.Queue(maxsize=1)
        self.T_map_odom = np.eye(4)
        self.last_stamp = None
        self.path = Path()

        rgb_t = g('rgb_topic')
        self.create_subscription(CompressedImage if rgb_t.endswith('compressed') else Image, rgb_t,
                                 self.on_rgb, qos_profile_sensor_data, callback_group=self.cb)
        self.create_subscription(CameraInfo, g('rgb_info_topic'), self.on_rgb_info, qos_profile_sensor_data)
        self.create_subscription(LaserScan, g('scan_topic'), self.scan_buf.append, qos_profile_sensor_data)
        if g('depth_info_topic'):
            self.create_subscription(CameraInfo, g('depth_info_topic'), self.on_depth_info, qos_profile_sensor_data)
        if g('depth_topic'):
            dt = g('depth_topic')
            typ = CompressedImage if 'compressed' in dt else Image
            self.create_subscription(typ, dt, self.on_depth, qos_profile_sensor_data, callback_group=self.cb)
        else:
            self.create_timer(1.0 / g('mono_rate'), self.on_mono_tick, callback_group=self.cb)

        self.pub_cloud = self.create_publisher(PointCloud2, '/ragslam/map_cloud', 1)
        self.pub_query = self.create_publisher(PointCloud2, '/ragslam/query_cloud', 1)
        self.pub_mem = self.create_publisher(MarkerArray, '/ragslam/memory', 1)
        self.pub_path = self.create_publisher(Path, '/ragslam/path', 1)
        self.pub_ans = self.create_publisher(String, '/ragslam/answer', 10)
        self.pub_goal = self.create_publisher(PoseStamped, '/ragslam/goal', 1)
        self.pub_status = self.create_publisher(String, '/ragslam/status', 10)
        self.create_subscription(String, '/ragslam/question', self.on_question, 10, callback_group=self.cb)
        self.create_service(Trigger, '/ragslam/save', self.on_save, callback_group=self.cb)
        self.create_timer(0.1, self.publish_tf)
        self.create_timer(g('cloud_period'), self.publish_viz, callback_group=self.cb)
        self.create_timer(g('autosave_period'), lambda: self.slam.save(), callback_group=self.cb)

        self.nav = ActionClient(self, __import__('nav2_msgs.action', fromlist=['NavigateToPose']).NavigateToPose,
                                'navigate_to_pose') if g('navigate') else None
        self.worker = threading.Thread(target=self.loop, daemon=True)
        self.worker.start()
        self.get_logger().info('RAGS-SLAM ready. Ask: ros2 run ragslam ask "where is the door?"')

    # ------------------------------------------------------------ inputs
    def on_rgb(self, msg):
        t = stamp_s(msg.header)
        self.rgb_buf.append((t, msg))
        self.rgb_stamps.append(t)
        while self.rgb_stamps and t - self.rgb_stamps[0] > self.rgb_keep_s:
            self.rgb_stamps.popleft()
            self.rgb_buf.popleft()

    def on_rgb_info(self, msg):
        self.rgb_info = msg

    def on_depth_info(self, msg):
        if self.K_depth is None:
            self.K_depth = np.array(msg.k, float).reshape(3, 3)
            self.depth_size = (msg.width, msg.height)

    def on_depth(self, msg):
        self._submit(('depth', msg))

    def on_mono_tick(self):
        if self.rgb_buf:
            self._submit(('mono', None))

    def _submit(self, item):
        try:
            self.work.put_nowait(item)
        except queue.Full:                    # keep only the newest
            try:
                self.work.get_nowait()
            except queue.Empty:
                pass
            self.work.put_nowait(item)

    # ------------------------------------------------------------ intrinsics
    def rgb_K(self, w, h):
        mode = self.get_parameter('rgb_intrinsics').value
        if mode == 'center_crop_from_depth' and self.K_depth is not None:
            Wd, Hd = self.depth_size
            side = min(Wd, Hd)
            s = w / side
            fx, fy = self.K_depth[0, 0] * s, self.K_depth[1, 1] * s
            cx = (self.K_depth[0, 2] - (Wd - side) / 2) * s
            cy = (self.K_depth[1, 2] - (Hd - side) / 2) * s
            return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        info = getattr(self, 'rgb_info', None)
        if info is None:
            return None
        K = np.array(info.k, float).reshape(3, 3)
        if info.width and info.width != w:                     # scaled image
            K[:2] *= w / info.width
        return K

    def depth_to_rgb(self, depth, K_rgb, w, h):
        # Depth and RGB share the oakd_rgb_camera_optical_frame, so mapping between them
        # is a pure change of intrinsics: u_d = fx_d * (u - cx) / fx + cx_d (no parallax).
        """Warp depth (registered to the RGB optical frame) into the RGB image grid."""
        key = (w, h, depth.shape, tuple(K_rgb.ravel().round(3)))
        if self.remap is None or self.remap[0] != key:
            u, v = np.meshgrid(np.arange(w) + 0.0, np.arange(h) + 0.0)
            Kd = self.K_depth
            mx = (Kd[0, 0] * (u - K_rgb[0, 2]) / K_rgb[0, 0] + Kd[0, 2]).astype(np.float32)
            my = (Kd[1, 1] * (v - K_rgb[1, 2]) / K_rgb[1, 1] + Kd[1, 2]).astype(np.float32)
            self.remap = (key, mx, my)
        _, mx, my = self.remap
        # min-pool before nearest sampling to avoid aliasing at large downscale
        f = max(1, int(round(self.K_depth[0, 0] / K_rgb[0, 0])))
        if f > 1:
            d = depth.copy()
            d[d <= 0] = 1e3
            d = cv2.erode(d, np.ones((f, f), np.uint8))
            d[d >= 1e3] = 0
        else:
            d = depth
        return cv2.remap(d, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # ------------------------------------------------------------ processing
    def nearest_rgb(self, t):
        st = list(self.rgb_stamps)
        if not st:
            return None
        i = bisect.bisect_left(st, t)
        best = min((j for j in (i - 1, i) if 0 <= j < len(st)), key=lambda j: abs(st[j] - t))
        return self.rgb_buf[best] if abs(st[best] - t) <= self.max_sync_dt else None

    def decode_rgb(self, msg) -> np.ndarray:
        if isinstance(msg, CompressedImage):
            bgr = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
        else:
            bgr = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.width, -1)[..., :3]
            if msg.encoding.startswith('rgb'):
                return bgr.copy()
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def lookup(self, target, source, t):
        try:
            return tf_to_T(self.tf_buf.lookup_transform(target, source, to_time(t), Duration(seconds=0.3)))
        except Exception:                                              # noqa: BLE001
            return None

    def scan_in_cam(self, t):
        if not self.scan_buf:
            return None
        s = min(self.scan_buf, key=lambda m: abs(stamp_s(m.header) - t))
        if abs(stamp_s(s.header) - t) > 0.2:
            return None
        T = self.lookup(self.cam_frame, s.header.frame_id, stamp_s(s.header))
        if T is None:
            return None
        pts = scan_to_points(s.ranges, s.angle_min, s.angle_increment, s.range_min, s.range_max)
        return transform(T, pts)

    def loop(self):
        while rclpy.ok():
            try:
                kind, msg = self.work.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self.step(kind, msg)
            except Exception as ex:                                    # noqa: BLE001
                self.get_logger().error(f'processing failed: {ex!r}')

    def step(self, kind, msg):
        """Process one frame: pair it, decode, look up odometry at its stamp, run SLAM."""
        depth = None
        if kind == 'depth':
            if self.K_depth is None:
                return
            t = stamp_s(msg.header)
            if self.rgb_stamps:
                lag = self.rgb_stamps[-1] - t
                if lag > 3.0:
                    self.get_logger().warn(
                        f'depth is {lag:.1f}s behind RGB (Wi-Fi backlog). Lower the OAK-D stereo '
                        'resolution/fps on the robot (see README), or use depth_topic:=\'\' (mono).',
                        throttle_duration_sec=15.0)
            pair = self.nearest_rgb(t)
            if pair is None:
                self.get_logger().warn('no RGB frame matches depth stamp (yet)', throttle_duration_sec=5.0)
                return
            t_rgb, rgb_msg = pair
            depth_full = decode_depth(msg)
            if depth_full is None:
                return
        else:
            t_rgb, rgb_msg = self.rgb_buf[-1]
        rgb = self.decode_rgb(rgb_msg)
        h, w = rgb.shape[:2]
        K = self.rgb_K(w, h)
        if K is None:
            return
        if kind == 'depth':
            depth = self.depth_to_rgb(depth_full, K, w, h)
        frame = rgb_msg.header.frame_id or self.cam_frame
        T_odom_cam = self.lookup(self.odom, frame, t_rgb)
        if T_odom_cam is None:
            self.get_logger().warn(f'no TF {self.odom}->{frame} at image time', throttle_duration_sec=5.0)
            return
        scan = self.scan_in_cam(t_rgb)
        out = self.slam.process(rgb, K, t_rgb, T_prior=T_odom_cam, depth=depth, scan_cam=scan)
        T = out['T_wc']
        # SLAM correction published as TF ragslam_map -> odom, so that
        # ragslam_map -> odom -> base_link equals the corrected pose (standard ROS layout)
        self.T_map_odom = T @ inv_T(T_odom_cam)
        self.last_stamp = t_rgb
        ps = PoseStamped()
        ps.header = Header(frame_id=self.world, stamp=to_time(t_rgb).to_msg())
        self._fill_pose(ps.pose, T)
        self.path.header = ps.header
        self.path.poses.append(ps)
        status = {k: v for k, v in out.items() if k != 'T_wc'}
        status['position'] = [round(float(v), 3) for v in T[:3, 3]]
        status['episodes'] = len(self.slam.memory)
        status['caption_queue'] = self.slam.jobs.qsize()
        self.pub_status.publish(String(data=json.dumps(status, default=str)))
        if out.get('keyframe'):
            self.get_logger().info(
                f"KF {out.get('decision')} ep={out.get('episode')} +{out.get('n_new')}G "
                f"(total {out.get('n_gaussians')}) carved={out.get('carved')} cov={out.get('coverage')} "
                f"track={out['track'].get('mode')} {out['dt'] * 1e3:.0f}ms")

    @staticmethod
    def _fill_pose(pose, T):
        q = rot_to_quat(T[:3, :3])
        pose.position.x, pose.position.y, pose.position.z = map(float, T[:3, 3])
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, q)

    # ------------------------------------------------------------ outputs
    def publish_tf(self):
        if self.last_stamp is None:
            return
        tf = TransformStamped()
        # robot clock: newest RGB stamp (+ lead so consumers never extrapolate into the past)
        t = (self.rgb_stamps[-1] if self.rgb_stamps else self.last_stamp) + 0.2
        tf.header.stamp = to_time(t).to_msg()
        tf.header.frame_id, tf.child_frame_id = self.world, self.odom
        T = self.T_map_odom
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, T[:3, 3])
        q = rot_to_quat(T[:3, :3])
        r = tf.transform.rotation
        r.x, r.y, r.z, r.w = map(float, q)
        self.tf_pub.sendTransform(tf)

    def cloud(self, xyz, rgb01) -> PointCloud2:
        n = len(xyz)
        c = (np.clip(rgb01, 0, 1) * 255).astype(np.uint32)
        packed = (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]
        arr = np.zeros(n, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('rgb', '<u4')])
        arr['x'], arr['y'], arr['z'], arr['rgb'] = xyz[:, 0], xyz[:, 1], xyz[:, 2], packed
        msg = PointCloud2()
        msg.header = Header(frame_id=self.world, stamp=to_time(self.last_stamp or 0).to_msg())
        msg.height, msg.width = 1, n
        msg.fields = [PointField(name=k, offset=4 * i, datatype=PointField.FLOAT32 if k != 'rgb' else PointField.UINT32,
                                 count=1) for i, k in enumerate(('x', 'y', 'z', 'rgb'))]
        msg.is_bigendian, msg.point_step, msg.row_step = False, 16, 16 * n
        msg.is_dense = True
        msg.data = arr.tobytes()
        return msg

    def publish_viz(self):
        if self.last_stamp is None:
            return
        g = self.slam.map
        with self.slam.lock:
            n = g.n
            xyz, col = g.means[:n].copy(), g.colors[:n].copy()
        self.pub_cloud.publish(self.cloud(xyz, col))
        self.pub_path.publish(self.path)
        self.publish_memory()

    def publish_memory(self, highlight=()):
        ma = MarkerArray()
        ma.markers.append(Marker(action=Marker.DELETEALL))
        hdr = Header(frame_id=self.world, stamp=to_time(self.last_stamp or 0).to_msg())
        with self.slam.memory.lock:
            eps = list(self.slam.memory.eps)
        for e in eps:
            m = Marker(header=hdr, ns='episodes', id=e.id, type=Marker.ARROW, action=Marker.ADD)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, e.pos)
            m.pose.orientation.z, m.pose.orientation.w = math.sin(e.yaw / 2), math.cos(e.yaw / 2)
            m.scale.x, m.scale.y, m.scale.z = 0.25, 0.05, 0.05
            hl = e.id in highlight
            m.color.r, m.color.g, m.color.b, m.color.a = (
                (1.0, 0.8, 0.0, 1.0) if hl else
                (0.6, 0.6, 0.6, 0.6) if e.status != 'active' else (0.1, 0.6, 1.0, 0.9))
            ma.markers.append(m)
            if hl and e.caption:
                tx = Marker(header=hdr, ns='captions', id=e.id, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
                tx.pose.position.x, tx.pose.position.y, tx.pose.position.z = float(e.pos[0]), float(e.pos[1]), float(e.pos[2]) + 0.4
                tx.scale.z = 0.12
                tx.color.r = tx.color.g = tx.color.b = tx.color.a = 1.0
                tx.text = e.caption[:80]
                ma.markers.append(tx)
        self.pub_mem.publish(ma)

    # ------------------------------------------------------------ queries
    def on_question(self, msg):
        q = msg.data.strip()
        self.get_logger().info(f'question: {q}')
        try:
            res = self.slam.ask(q)
        except Exception as ex:                                        # noqa: BLE001
            res = {'answer': f'error: {ex}', 'goal': None, 'evidence': []}
        res['question'] = q
        self.get_logger().info(f"answer: {res['answer']}  goal={res.get('goal')}")
        self.pub_ans.publish(String(data=json.dumps(res, default=str)))
        self.publish_memory(highlight=[e['id'] for e in res.get('evidence', [])])
        # relevancy heat-map of the Gaussian map for the query
        try:
            rel = self.slam.relevancy(q)
            with self.slam.lock:
                xyz = self.slam.map.means[: len(rel)].copy()
            r = np.clip((rel - 0.5) * 4, 0, 1)
            col = np.stack([r, 0.2 * (1 - r), 1 - r], 1)
            self.pub_query.publish(self.cloud(xyz, col))
        except Exception:                                              # noqa: BLE001
            pass
        if res.get('goal'):
            self.send_goal(res['goal'])

    def send_goal(self, xy):
        """Turn an answer position into a navigation goal: stop nav_standoff before the
        target, facing it; optionally send it to Nav2 in nav_frame."""
        T_now = self.slam.T_est
        target = np.array([xy[0], xy[1]], float)
        here = T_now[:2, 3] if T_now is not None else target
        d = target - here
        dist = float(np.linalg.norm(d))
        yaw = math.atan2(d[1], d[0]) if dist > 1e-3 else 0.0
        stand = self.get_parameter('nav_standoff').value
        goal_xy = target - (d / dist) * min(stand, dist) if dist > 1e-3 else target
        ps = PoseStamped()
        ps.header = Header(frame_id=self.world, stamp=to_time(self.last_stamp or 0).to_msg())
        ps.pose.position.x, ps.pose.position.y = float(goal_xy[0]), float(goal_xy[1])
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pub_goal.publish(ps)
        if self.nav is None:
            return
        nav_frame = self.get_parameter('nav_frame').value
        if nav_frame != self.world:
            T = self.lookup(nav_frame, self.world, self.last_stamp or 0)
            if T is None:
                try:
                    T = tf_to_T(self.tf_buf.lookup_transform(nav_frame, self.world, Time()))
                except Exception:                                      # noqa: BLE001
                    self.get_logger().warn(f'cannot transform goal into {nav_frame}; not navigating')
                    return
            G = T @ make_T(quat_to_rot([0, 0, ps.pose.orientation.z, ps.pose.orientation.w]),
                           [goal_xy[0], goal_xy[1], 0])
            self._fill_pose(ps.pose, G)
            ps.pose.position.z = 0.0
            ps.header.frame_id = nav_frame
        ps.header.stamp = Time().to_msg()
        from nav2_msgs.action import NavigateToPose
        if not self.nav.wait_for_server(timeout_sec=2.0):
            self.get_logger().warn('Nav2 navigate_to_pose server not available')
            return
        self.nav.send_goal_async(NavigateToPose.Goal(pose=ps))
        self.get_logger().info(f'navigating to ({ps.pose.position.x:.2f}, {ps.pose.position.y:.2f}) in {ps.header.frame_id}')

    def on_save(self, req, resp):
        self.slam.save()
        resp.success, resp.message = True, self.slam.dir
        return resp


def main():
    rclpy.init()
    try:
        node = RagsSlamNode()
    except RuntimeError as ex:
        print(f'[ragslam] ERROR: {ex}')
        rclpy.shutdown()
        raise SystemExit(1)
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info('saving session...')
        node.slam.save()                  # save first: launch may escalate to SIGTERM
        node.slam.drain(timeout=10)       # finish pending captions (memory.db commits per caption)
        node.slam.close()
        node.get_logger().info(f'session saved in {node.slam.dir}')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
