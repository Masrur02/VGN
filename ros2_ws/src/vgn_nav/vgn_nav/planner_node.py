#!/usr/bin/env python3

import os
import sys
import time
import math
import heapq
import traceback
from pathlib import Path

import cv2
import yaml
import torch
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image
from geometry_msgs.msg import PoseStamped, Point
from visualization_msgs.msg import Marker


# ================= PATH =================
VGN_ROOT = os.environ.get("VGN_ROOT")

if VGN_ROOT is None:
    raise RuntimeError("Please source setup_vgn.sh first")

VGN_ROOT = Path(VGN_ROOT)

sys.path.insert(0, str(VGN_ROOT / "training"))

from VGN.trainer import TravLiteTrainer, DEFAULT_CFG


# ================= CONFIG =================
def load_planner_cfg():
    cfg_path = (
        VGN_ROOT
        / "ros2_ws"
        / "src"
        / "vgn_nav"
        / "config"
        / "planner.yaml"
    )

    if not cfg_path.exists():
        raise FileNotFoundError(f"Planner config not found:\n{cfg_path}")

    with open(cfg_path, "r") as f:
        return yaml.safe_load(f)


# ================= DEBUG =================
DEBUG = True


# ================= UTILS =================
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def fast_preprocess(img_rgb):
    """Current preprocessing logic: resize any RGB frame to 224x224."""
    img = cv2.resize(img_rgb, (224, 224))
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    img = np.transpose(img, (2, 0, 1))
    return torch.from_numpy(img).unsqueeze(0)


def rosimg_to_cv2(msg):
    """Convert common ROS Image encodings to BGR OpenCV format."""
    img = np.frombuffer(msg.data, dtype=np.uint8)

    if msg.encoding == "rgb8":
        img = img.reshape(msg.height, msg.width, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    if msg.encoding == "bgr8":
        return img.reshape(msg.height, msg.width, 3)

    if msg.encoding == "mono8":
        img = img.reshape(msg.height, msg.width)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # Preserve the original fallback behavior for 3-channel images.
    return img.reshape(msg.height, msg.width, 3)


def yaw_from_quat(q):
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    )


def fast_ros_img(msg, img, stamp, frame_id="go2_camera"):
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = img.shape[0]
    msg.width = img.shape[1]
    msg.encoding = "bgr8"
    msg.is_bigendian = False
    msg.step = img.shape[1] * 3
    msg.data = img.tobytes()
    return msg


def smooth_path(path, weight=0.5, iters=50):
    if len(path) < 3:
        return np.array(path, dtype=np.float32)

    path = np.array(path, dtype=np.float32)
    new_path = path.copy()

    for _ in range(iters):
        for i in range(1, len(path) - 1):
            new_path[i] += weight * (path[i] - new_path[i])
            new_path[i] += weight * (
                new_path[i - 1] + new_path[i + 1] - 2 * new_path[i]
            )

    return new_path


# ================= CURRENT PLANNER =================
class ValuePlanner:
    """
    Current 224x224 A* planner transplanted from the latest node.

    Actual current implementation behavior is preserved:
      - hard obstacles come from traversability
      - g(n) accumulates geometric + learned CTG + clearance + temporal cost
      - h(n) is Euclidean distance to the requested goal
      - if the exact goal is unavailable, return the closest reachable endpoint

    heuristic_gain is retained for compatibility with the current constructor,
    although the current implementation does not multiply h(n) by it.
    """

    def __init__(self, trav_thresh=0.45, heuristic_gain=2.5, logger=None):
        self.trav_thresh = float(trav_thresh)
        self.heuristic_gain = float(heuristic_gain)
        self.logger = logger

        self.dirs = [
            (-1,  0, 1.0),
            ( 1,  0, 1.0),
            ( 0, -1, 1.0),
            ( 0,  1, 1.0),
            (-1, -1, math.sqrt(2)),
            (-1,  1, math.sqrt(2)),
            ( 1, -1, math.sqrt(2)),
            ( 1,  1, math.sqrt(2)),
        ]

    def _info(self, msg):
        if self.logger is not None:
            self.logger.info(msg)
        elif DEBUG:
            print(msg)

    def _warn(self, msg):
        if self.logger is not None:
            self.logger.warning(msg)
        else:
            print(msg)

    def plan(self, ctg_map, trav_map, start, goal, temporal_cost=None):
        H, W = ctg_map.shape

        # Temporal path-consistency cost:
        #   0.0 -> on/near previous path
        #   1.0 -> far from previous path
        if temporal_cost is None:
            temporal_cost = np.zeros((H, W), dtype=np.float32)
        else:
            temporal_cost = np.asarray(temporal_cost, dtype=np.float32)
            if temporal_cost.shape != (H, W):
                temporal_cost = cv2.resize(
                    temporal_cost,
                    (W, H),
                    interpolation=cv2.INTER_LINEAR
                ).astype(np.float32)
            temporal_cost = np.nan_to_num(
                temporal_cost,
                nan=0.0,
                posinf=1.0,
                neginf=0.0
            )
            temporal_cost = np.clip(temporal_cost, 0.0, 1.0)

        sy, sx = start
        gy, gx = goal

        sy = int(np.clip(sy, 0, H - 1))
        sx = int(np.clip(sx, 0, W - 1))
        gy = int(np.clip(gy, 0, H - 1))
        gx = int(np.clip(gx, 0, W - 1))

        # 1. HARD OBSTACLE MASK FROM TRAVERSABILITY
        obstacle = trav_map < self.trav_thresh

        # 2. SOFT CLEARANCE / REPULSIVE COST
        free_u8 = (~obstacle).astype(np.uint8)
        dist_to_obs = cv2.distanceTransform(free_u8, cv2.DIST_L2, 5)

        # Current value from latest planner.
        clearance_radius = 25.0
        clearance_cost = np.exp(
            -(dist_to_obs ** 2) / (2.0 * clearance_radius ** 2)
        ).astype(np.float32)
        clearance_cost[obstacle] = 1.0

        self._info(
            "[VGN_DEBUG] A* INPUT INSIDE PLAN: start={} trav={:.3f}, "
            "goal={} trav={:.3f}, threshold={:.2f}".format(
                (sy, sx),
                float(trav_map[sy, sx]),
                (gy, gx),
                float(trav_map[gy, gx]),
                self.trav_thresh,
            )
        )

        free_ratio = float((~obstacle).mean()) if obstacle.size > 0 else 0.0
        self._info(
            "[VGN_DEBUG] A* FREE RATIO: {:.1f}%".format(100.0 * free_ratio)
        )

        # 3. START MUST BE FREE
        if obstacle[sy, sx]:
            self._warn(
                "[VGN_WARN] A* FAIL: START BLOCKED: {} trav={:.3f} "
                "< threshold={:.2f}".format(
                    (sy, sx),
                    float(trav_map[sy, sx]),
                    self.trav_thresh,
                )
            )
            return []

        # 4. CHECK GOAL
        goal_blocked = bool(obstacle[gy, gx])
        if goal_blocked:
            self._warn(
                "[VGN_WARN] A* GOAL BLOCKED: {} trav={:.3f} < threshold={:.2f}. "
                "Searching for closest reachable point.".format(
                    (gy, gx),
                    float(trav_map[gy, gx]),
                    self.trav_thresh,
                )
            )

        # 5. A* INITIALIZATION
        g_score = np.full((H, W), np.inf, dtype=np.float32)
        closed = np.zeros((H, W), dtype=np.uint8)
        parent = {}

        g_score[sy, sx] = 0.0
        parent[(sy, sx)] = None

        h_start = math.hypot(sy - gy, sx - gx)
        pq = []
        heapq.heappush(pq, (h_start, 0.0, sy, sx))

        reached = False
        expanded = 0

        # Closest reachable endpoint, used for partial paths.
        best_node = (sy, sx)
        best_goal_dist = math.hypot(sy - gy, sx - gx)
        best_ctg = float(np.clip(ctg_map[sy, sx], 0.0, 1.0))

        # Current planner weights.
        ctg_weight = 3.0
        clearance_weight = 4.0
        temporal_weight = 0.2

        # 6. A* SEARCH
        while pq:
            _, g_current, y, x = heapq.heappop(pq)

            if closed[y, x]:
                continue

            closed[y, x] = 1
            expanded += 1

            goal_dist = math.hypot(y - gy, x - gx)
            node_ctg = float(np.clip(ctg_map[y, x], 0.0, 1.0))

            if (
                goal_dist < best_goal_dist - 1e-6
                or (
                    abs(goal_dist - best_goal_dist) <= 1e-6
                    and node_ctg < best_ctg
                )
            ):
                best_goal_dist = goal_dist
                best_node = (y, x)
                best_ctg = node_ctg

            if not goal_blocked and y == gy and x == gx:
                reached = True
                best_node = (y, x)
                best_goal_dist = 0.0
                best_ctg = node_ctg
                break

            for dy, dx, step_cost in self.dirs:
                ny = y + dy
                nx = x + dx

                if ny < 0 or ny >= H or nx < 0 or nx >= W:
                    continue
                if obstacle[ny, nx]:
                    continue
                if closed[ny, nx]:
                    continue

                cell_ctg = float(np.clip(ctg_map[ny, nx], 0.0, 1.0))
                cell_clearance = float(clearance_cost[ny, nx])
                cell_temporal = float(temporal_cost[ny, nx])

                tentative_g = (
                    g_current
                    + step_cost
                    + ctg_weight * cell_ctg
                    + clearance_weight * cell_clearance
                    + temporal_weight * cell_temporal
                )

                if tentative_g >= g_score[ny, nx]:
                    continue

                g_score[ny, nx] = tentative_g
                parent[(ny, nx)] = (y, x)

                h = math.hypot(ny - gy, nx - gx)
                f = tentative_g + h
                heapq.heappush(pq, (f, tentative_g, ny, nx))

        # 7. SEARCH RESULT
        if reached:
            self._info(
                "[VGN_DEBUG] A* FULL PATH SUCCESS: "
                "expanded={} endpoint={} ctg_weight={:.2f}, "
                "clearance_weight={:.2f}, temporal_weight={:.2f}, "
                "clearance_radius={:.1f}".format(
                    expanded,
                    best_node,
                    ctg_weight,
                    clearance_weight,
                    temporal_weight,
                    clearance_radius,
                )
            )
        else:
            self._warn(
                "[VGN_WARN] A* PARTIAL PATH: exact goal unavailable. "
                "Returning closest reachable endpoint={} dist_to_goal={:.2f}px "
                "endpoint_ctg={:.3f} expanded={} free_cells={} "
                "goal_blocked={} threshold={:.2f}".format(
                    best_node,
                    best_goal_dist,
                    best_ctg,
                    expanded,
                    int((~obstacle).sum()),
                    goal_blocked,
                    self.trav_thresh,
                )
            )

        # 8. RECONSTRUCT PATH
        path = []
        cur = best_node
        while cur is not None:
            path.append(cur)
            cur = parent.get(cur)
        path.reverse()

        self._info(
            "[VGN_DEBUG] A* RETURN PATH: type={} length={} start={} "
            "endpoint={} requested_goal={}".format(
                "FULL" if reached else "PARTIAL",
                len(path),
                path[0] if len(path) > 0 else None,
                path[-1] if len(path) > 0 else None,
                (gy, gx),
            )
        )

        # Preserved from the latest planner implementation.
        path = smooth_path(path)
        return path


# ================= ROS2 NODE =================
class VGNNode(Node):

    def __init__(self):
        super().__init__("vgn_node")

        self.cfg = load_planner_cfg()
        topics = self.cfg["topics"]

        # Current-planner settings are intentionally separate from the old
        # planner.* keys so old value-map thresholds do not change new behavior.
        current_cfg = self.cfg.get("current_planner", {})
        self.trav_thresh = float(current_cfg.get("trav_thresh", 0.40))
        self.safe_goal_thresh = float(current_cfg.get("safe_goal_thresh", 0.45))
        self.temporal_corridor_radius = float(
            current_cfg.get("temporal_corridor_radius", 30.0)
        )
        self.lookahead_min = int(current_cfg.get("lookahead_min", 10))
        self.ctg_inflation_obstacle_thresh = float(
            current_cfg.get("ctg_inflation_obstacle_thresh", 0.80)
        )
        self.ctg_inflation_radius = float(
            current_cfg.get("ctg_inflation_radius", 5.0)
        )
        self.ctg_inflation_gain = float(
            current_cfg.get("ctg_inflation_gain", 0.40)
        )

        runtime_cfg = self.cfg.get("runtime", {})
        self.skip_rate = int(runtime_cfg.get("skip_rate", 3))
        self.goal_stop_dist = float(runtime_cfg.get("goal_stop_dist", 0.5))

        camera_cfg = self.cfg.get("camera", {})
        self.camera_frame = str(camera_cfg.get("frame_id", "go2_camera"))
        self.world_frame = str(self.cfg.get("world_frame", "map"))

        # ==========================================
        # SUBSCRIBERS -- preserve old ROS2 template
        # ==========================================
        self.image_sub = self.create_subscription(
            Image,
            topics["image"],
            self.image_callback,
            qos_profile_sensor_data
        )

        self.goal_sub = self.create_subscription(
            PoseStamped,
            topics["goal"],
            self.goal_callback,
            1
        )

        self.pose_sub = self.create_subscription(
            PoseStamped,
            topics["pose"],
            self.pose_callback,
            1
        )

        # ==========================================
        # PUBLISHERS -- template + current outputs
        # ==========================================
        self.img_pub = self.create_publisher(
            Image,
            topics["image_plan"],
            1
        )

        self.costmap_pub = self.create_publisher(
            Image,
            topics["costmap_vis"],
            1
        )

        self.pixel_target_pub = self.create_publisher(
            Point,
            topics["pixel_target"],
            1
        )

        self.goal_pub = self.create_publisher(
            Marker,
            topics["goal_marker"],
            1
        )

        # New/current publishers. Existing planner.yaml does not need these keys;
        # the current ROS1 topic names are used as defaults.
        self.trav_pub = self.create_publisher(
            Image,
            topics.get("visual_traversability", "/visual_traversability"),
            1
        )

        self.binary_goal_pub = self.create_publisher(
            Image,
            topics.get("binary_goal_vis", "/vgn_binary_goal_vis"),
            1
        )

        self.start_pub = self.create_publisher(
            Marker,
            topics.get("start_marker", "/start_marker"),
            1
        )

        self.traj_pub = self.create_publisher(
            Marker,
            topics.get("robot_traj", "/robot_traj"),
            1
        )

        # ==========================================
        # STATE VARIABLES
        # ==========================================
        self.goal_msg = None
        self.goal_pos = None
        self.goal_frame = self.world_frame

        self.robot_pos = None
        self.robot_yaw = None
        self.robot_frame = self.world_frame

        self.start_pos = None
        self.traj_points = []

        self.last_valid_target = None
        self.last_valid_path = None
        self.last_goal_xy_for_temporal = None

        # Preserved helper state for the optional 3-frame traversability filter.
        self.trav_history = []

        self.count = 0

        self.img_msg = Image()
        self.costmap_msg = Image()
        self.vis_img = np.zeros((224, 224, 3), dtype=np.uint8)

        # ROS2 throttle bookkeeping.
        self._last_log_times = {}

        # ==========================================
        # MODEL -- preserve old ROS2 template
        # ==========================================
        exp_name = self.cfg["experiment"]

        exp_config = (
            VGN_ROOT
            / "training"
            / "VGN"
            / "config"
            / "exp"
            / f"{exp_name}.yaml"
        )

        if not exp_config.exists():
            raise FileNotFoundError(f"Experiment config not found:\n{exp_config}")

        self.trainer = TravLiteTrainer(
            str(DEFAULT_CFG),
            exp_cfg_path=str(exp_config),
            mode="infer"
        )

        self.device = self.trainer.device

        ckpt_path = (
            VGN_ROOT
            / "checkpoints"
            / self.cfg["checkpoint"]
        )

        if not ckpt_path.exists():
            raise FileNotFoundError(f"VGN checkpoint not found:\n{ckpt_path}")

        ckpt = torch.load(
            str(ckpt_path),
            map_location=self.device
        )

        self.trainer.trav_head.load_state_dict(ckpt["trav_head"])
        self.trainer.semantic_module.load_state_dict(ckpt["semantic_module"])
        self.trainer.student_planner.load_state_dict(ckpt["student_planner"])

        self.trainer.trav_head.eval()
        self.trainer.semantic_module.eval()
        self.trainer.student_planner.eval()

        # Current planner. Do NOT reuse the old planner.obstacle_thresh key.
        self.planner = ValuePlanner(
            trav_thresh=self.trav_thresh,
            heuristic_gain=2.5,
            logger=self.get_logger()
        )

        self.get_logger().info("FAST NODE READY - current 224x224 planner loaded")

    # ================= LOGGING =================
    def dbg(self, msg):
        if DEBUG:
            self.get_logger().info("[VGN_DEBUG] " + str(msg))

    def warn(self, msg):
        self.get_logger().warning("[VGN_WARN] " + str(msg))

    def err(self, msg):
        self.get_logger().error("[VGN_ERROR] " + str(msg))

    def log_throttle(self, key, period_s, level, msg):
        now = time.monotonic()
        last = self._last_log_times.get(key, -1e18)
        if now - last < float(period_s):
            return

        self._last_log_times[key] = now
        logger = self.get_logger()
        if level == "warn":
            logger.warning(msg)
        elif level == "error":
            logger.error(msg)
        else:
            logger.info(msg)

    # ================= GOAL / POSE CALLBACKS =================
    def reset_temporal_path_if_new_goal(self, x, y, reset_dist=1.0):
        current = (float(x), float(y))

        if self.last_goal_xy_for_temporal is None:
            self.last_goal_xy_for_temporal = current
            return

        px, py = self.last_goal_xy_for_temporal
        changed = math.hypot(current[0] - px, current[1] - py)

        if changed > float(reset_dist):
            self.last_valid_path = None
            self.last_valid_target = None
            self.dbg(
                "TEMPORAL RESET: global goal changed by {:.2f} m".format(changed)
            )

        self.last_goal_xy_for_temporal = current

    def goal_callback(self, msg):
        self.goal_msg = msg
        self.goal_pos = msg.pose.position
        self.goal_frame = msg.header.frame_id if msg.header.frame_id else self.world_frame

        self.reset_temporal_path_if_new_goal(
            self.goal_pos.x,
            self.goal_pos.y
        )

        self.dbg(
            "GOAL PoseStamped received: x={:.3f}, y={:.3f}, z={:.3f}, frame={}".format(
                self.goal_pos.x,
                self.goal_pos.y,
                self.goal_pos.z,
                self.goal_frame,
            )
        )
        self.publish_goal_marker()

    def pose_callback(self, msg):
        self.robot_pos = msg.pose.position
        self.robot_yaw = yaw_from_quat(msg.pose.orientation)
        self.robot_frame = msg.header.frame_id if msg.header.frame_id else self.world_frame

        self.log_throttle(
            "pose",
            1.0,
            "info",
            "[VGN_DEBUG] POSE PoseStamped received: x={:.3f}, y={:.3f}, "
            "yaw={:.3f}, frame={}".format(
                self.robot_pos.x,
                self.robot_pos.y,
                self.robot_yaw,
                self.robot_frame,
            )
        )

        self.update_traj()

    # ================= SAFE GOAL =================
    def choose_safe_goal(self, goal_px, trav_map, obstacle_thresh=0.45):
        """
        Minimal binary-map goal correction from the current code.

        trav < obstacle_thresh -> obstacle.
        If the projected goal is blocked, move it to the nearest free pixel.
        """
        H, W = trav_map.shape

        gy = int(np.clip(goal_px[0], 0, H - 1))
        gx = int(np.clip(goal_px[1], 0, W - 1))

        obstacle = (trav_map < obstacle_thresh).astype(np.uint8)
        free = obstacle == 0

        if free[gy, gx]:
            self.dbg(
                "BINARY GOAL: raw projected goal is FREE: ({}, {}), trav={:.3f}".format(
                    gy, gx, float(trav_map[gy, gx])
                )
            )
            return gy, gx

        self.warn(
            "BINARY GOAL: raw projected goal ({}, {}) is on OBSTACLE, "
            "trav={:.3f}. Searching nearest free pixel.".format(
                gy, gx, float(trav_map[gy, gx])
            )
        )

        ys, xs = np.where(free)
        if len(xs) == 0:
            self.warn("BINARY GOAL: no free pixel exists in the current map.")
            return None

        d2 = (
            (ys.astype(np.float32) - float(gy)) ** 2
            + (xs.astype(np.float32) - float(gx)) ** 2
        )

        idx = int(np.argmin(d2))
        safe_goal = (int(ys[idx]), int(xs[idx]))
        sy, sx = safe_goal

        if obstacle[sy, sx] != 0 or float(trav_map[sy, sx]) < obstacle_thresh:
            self.err(
                "BINARY GOAL ASSERTION FAILED: selected goal {} has trav={:.3f}".format(
                    safe_goal, float(trav_map[sy, sx])
                )
            )
            return None

        self.dbg(
            "BINARY GOAL: raw=({}, {}) -> selected=({}, {}), "
            "trav={:.3f}, pixel_dist={:.2f}".format(
                gy,
                gx,
                sy,
                sx,
                float(trav_map[sy, sx]),
                math.sqrt(float(d2[idx])),
            )
        )

        return safe_goal

    # Kept for source compatibility. Native 224x224 planning no longer uses it.
    def nearest_free_small_goal(self, goal_small, trav_small, thresh=0.45):
        H, W = trav_small.shape
        gy = int(np.clip(goal_small[0], 0, H - 1))
        gx = int(np.clip(goal_small[1], 0, W - 1))

        if float(trav_small[gy, gx]) >= thresh:
            return gy, gx

        ys, xs = np.where(trav_small >= thresh)
        if len(xs) == 0:
            return None

        d2 = (
            (ys.astype(np.float32) - float(gy)) ** 2
            + (xs.astype(np.float32) - float(gx)) ** 2
        )
        idx = int(np.argmin(d2))
        return int(ys[idx]), int(xs[idx])

    def publish_binary_goal_vis(
        self,
        trav_map,
        raw_goal_px,
        selected_goal_px,
        stamp,
        frame_id,
        obstacle_thresh=0.45,
    ):
        H, W = trav_map.shape

        obstacle = trav_map < obstacle_thresh
        binary_u8 = np.where(obstacle, 0, 255).astype(np.uint8)
        vis = cv2.cvtColor(binary_u8, cv2.COLOR_GRAY2BGR)

        if raw_goal_px is not None:
            ry = int(np.clip(raw_goal_px[0], 0, H - 1))
            rx = int(np.clip(raw_goal_px[1], 0, W - 1))
            cv2.circle(vis, (rx, ry), 7, (255, 0, 0), 2)

        if selected_goal_px is not None:
            sy = int(np.clip(selected_goal_px[0], 0, H - 1))
            sx = int(np.clip(selected_goal_px[1], 0, W - 1))
            cv2.circle(vis, (sx, sy), 6, (0, 0, 255), -1)

            if obstacle[sy, sx]:
                self.err(
                    "BINARY VIS ASSERTION: selected subgoal ({}, {}) is on obstacle!".format(
                        sy, sx
                    )
                )

        vis_msg = Image()
        vis_msg.header.stamp = stamp
        vis_msg.header.frame_id = frame_id
        vis_msg.height = H
        vis_msg.width = W
        vis_msg.encoding = "bgr8"
        vis_msg.is_bigendian = False
        vis_msg.step = W * 3
        vis_msg.data = vis.tobytes()
        self.binary_goal_pub.publish(vis_msg)

    # ================= TRAJECTORY / TEMPORAL STATE =================
    def update_traj(self):
        if self.robot_pos is None:
            return

        p = Point()
        p.x = self.robot_pos.x
        p.y = self.robot_pos.y
        p.z = 0.05

        if (
            len(self.traj_points) == 0
            or abs(p.x - self.traj_points[-1].x) > 0.02
            or abs(p.y - self.traj_points[-1].y) > 0.02
        ):
            self.traj_points.append(p)

        if len(self.traj_points) > 1000:
            self.traj_points.pop(0)

        if self.start_pos is None:
            self.start_pos = Point()
            self.start_pos.x = self.robot_pos.x
            self.start_pos.y = self.robot_pos.y
            self.start_pos.z = 0.1
            self.dbg("Start position initialized at robot current pose")
            self.publish_start_marker()

        self.publish_traj_marker()

    def build_temporal_path_cost(self, shape, corridor_radius=30.0):
        H, W = shape

        if self.last_valid_path is None or len(self.last_valid_path) < 2:
            return np.zeros((H, W), dtype=np.float32)

        path_mask = np.zeros((H, W), dtype=np.uint8)
        prev = np.asarray(self.last_valid_path, dtype=np.float32)

        for i in range(len(prev) - 1):
            y1, x1 = prev[i]
            y2, x2 = prev[i + 1]

            p1 = (
                int(np.clip(round(float(x1)), 0, W - 1)),
                int(np.clip(round(float(y1)), 0, H - 1)),
            )
            p2 = (
                int(np.clip(round(float(x2)), 0, W - 1)),
                int(np.clip(round(float(y2)), 0, H - 1)),
            )
            cv2.line(path_mask, p1, p2, 1, 1)

        inv = (1 - path_mask).astype(np.uint8)
        dist_prev = cv2.distanceTransform(inv, cv2.DIST_L2, 5).astype(np.float32)

        radius = max(float(corridor_radius), 1.0)
        temporal_cost = np.clip(
            dist_prev / radius,
            0.0,
            1.0
        ).astype(np.float32)

        self.log_throttle(
            "temporal_path_cost",
            1.0,
            "info",
            "[VGN_DEBUG] TEMPORAL PATH COST: prev_path_points={}, "
            "corridor_radius={:.1f}, min={:.3f}, max={:.3f}".format(
                len(prev),
                radius,
                float(temporal_cost.min()),
                float(temporal_cost.max()),
            )
        )

        return temporal_cost

    def suppress_unstable_free(
        self,
        trav_np,
        free_thresh=0.4,
        suppressed_value=0.2,
    ):
        """Optional 3-frame filter preserved from the current code."""
        current = np.asarray(trav_np, dtype=np.float32).copy()

        if len(self.trav_history) < 2:
            self.trav_history.append(current.copy())
            if len(self.trav_history) > 2:
                self.trav_history.pop(0)

            self.log_throttle(
                "trav_history_warmup",
                1.0,
                "info",
                "[VGN_DEBUG] 3-FRAME TEMP TRAV: warming up history {}/2".format(
                    len(self.trav_history)
                )
            )
            return current

        prev1 = self.trav_history[-1]
        prev2 = self.trav_history[-2]

        curr_free = current >= free_thresh
        prev1_free = prev1 >= free_thresh
        prev2_free = prev2 >= free_thresh

        stable_free = curr_free & prev1_free & prev2_free
        unstable_free = curr_free & (~stable_free)

        filtered = current.copy()
        filtered[unstable_free] = np.minimum(
            filtered[unstable_free],
            float(suppressed_value)
        )

        self.trav_history.append(current.copy())
        if len(self.trav_history) > 2:
            self.trav_history.pop(0)

        self.log_throttle(
            "trav_filter",
            1.0,
            "info",
            "[VGN_DEBUG] 3-FRAME TEMP TRAV: unstable_free={} stable_free={}".format(
                int(unstable_free.sum()),
                int(stable_free.sum()),
            )
        )

        return filtered

    # ================= IMAGE CALLBACK =================
    def image_callback(self, msg):
        total_start = time.time()

        self.log_throttle(
            "image_callback",
            1.0,
            "info",
            "[VGN_DEBUG] IMAGE callback received"
        )

        if self.goal_pos is None or self.robot_pos is None:
            self.log_throttle(
                "waiting_inputs",
                2.0,
                "warn",
                "[VGN_WARN] Waiting for inputs: goal_pos={}, robot_pos={}".format(
                    self.goal_pos is not None,
                    self.robot_pos is not None,
                )
            )
            return

        self.count += 1
        if self.count < self.skip_rate:
            self.log_throttle(
                "skip_frame",
                1.0,
                "info",
                "[VGN_DEBUG] Skipping frame: count={}/{}".format(
                    self.count,
                    self.skip_rate,
                )
            )
            return

        self.count = 0

        try:
            self.dbg("IMG 01: Starting image processing")
            self.dbg(
                "Image msg: height={}, width={}, encoding={}, frame={}".format(
                    msg.height,
                    msg.width,
                    msg.encoding,
                    msg.header.frame_id,
                )
            )

            img = rosimg_to_cv2(msg)
            self.dbg("IMG 02: ROS image converted to cv2, shape={}".format(img.shape))

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_tensor = fast_preprocess(img_rgb).float().to(self.device)

            infer_start = time.time()

            with torch.no_grad():
                self.dbg("MODEL 01: Running loftup")
                _, _, hr_feats = self.trainer.loftup(img_tensor)

                self.dbg("MODEL 03: Running semantic_module")
                F_proj, _ = self.trainer.semantic_module(hr_feats)

                self.dbg("MODEL 05: Running trav_head")
                trav = torch.sigmoid(
                    self.trainer.trav_head(F_proj, out_size=(224, 224))
                )

                costmap = 1.0 - trav
                trav_np = trav[0, 0].detach().cpu().numpy()

                # Optional current 3-frame traversability filter remains disabled,
                # exactly as in the latest source. Enable only if intentionally testing it.
                # trav_np = self.suppress_unstable_free(
                #     trav_np,
                #     free_thresh=0.4,
                #     suppressed_value=0.2,
                # )

                # Publish float traversability at the incoming camera resolution.
                # The ROS1 current code used CameraInfo width/height; this ROS2
                # template already receives the actual image dimensions here.
                trav_publish = cv2.resize(
                    trav_np,
                    (msg.width, msg.height),
                    interpolation=cv2.INTER_LINEAR
                ).astype(np.float32)

                trav_msg = Image()
                trav_msg.header.stamp = msg.header.stamp
                trav_msg.header.frame_id = (
                    msg.header.frame_id if msg.header.frame_id else self.camera_frame
                )
                trav_msg.height = trav_publish.shape[0]
                trav_msg.width = trav_publish.shape[1]
                trav_msg.encoding = "32FC1"
                trav_msg.is_bigendian = False
                trav_msg.step = trav_publish.shape[1] * 4
                trav_msg.data = trav_publish.tobytes()
                self.trav_pub.publish(trav_msg)

                mh, mw = trav.shape[-2:]

                dxg = self.goal_pos.x - self.robot_pos.x
                dyg = self.goal_pos.y - self.robot_pos.y
                dist_goal = math.sqrt(dxg * dxg + dyg * dyg)

                self.dbg(
                    "GOAL CHECK: goal=({:.3f},{:.3f}), robot=({:.3f},{:.3f}), "
                    "dx={:.3f}, dy={:.3f}, dist={:.3f}".format(
                        self.goal_pos.x,
                        self.goal_pos.y,
                        self.robot_pos.x,
                        self.robot_pos.y,
                        dxg,
                        dyg,
                        dist_goal,
                    )
                )

                if dist_goal < self.goal_stop_dist:
                    self.warn("Goal is very close. Publishing center target only.")
                    self.publish_pixel_target((mh - 1, mw // 2))
                    return

                # -------- current safe goal selection --------
                raw_goal_px = self.compute_image_goal(mh, mw)
                goal_px = self.choose_safe_goal(
                    raw_goal_px,
                    trav_np,
                    obstacle_thresh=self.safe_goal_thresh,
                )

                self.publish_binary_goal_vis(
                    trav_np,
                    raw_goal_px,
                    goal_px,
                    msg.header.stamp,
                    msg.header.frame_id if msg.header.frame_id else self.camera_frame,
                    obstacle_thresh=self.safe_goal_thresh,
                )

                if goal_px is None:
                    self.warn("PLANNER: No free subgoal available. Not planning this frame.")
                    return

                self.dbg(
                    "PLANNER 02: raw goal={} -> binary-safe goal={}".format(
                        raw_goal_px,
                        goal_px,
                    )
                )

                goal_norm = np.array(
                    [goal_px[0] / mh, goal_px[1] / mw],
                    dtype=np.float32
                )
                start_norm = np.array(
                    [(mh - 1) / mh, (mw // 2) / mw],
                    dtype=np.float32
                )

                goal_t = torch.from_numpy(goal_norm).unsqueeze(0).to(self.device)
                start_t = torch.from_numpy(start_norm).unsqueeze(0).to(self.device)

                self.dbg("MODEL 08: Running student_planner")
                out = self.trainer.student_planner(costmap, start_t, goal_t)

            infer_time = time.time() - infer_start

            # -------- current CTG post-processing --------
            cost_pred = out[0, 0].detach().cpu().numpy()
            cost_pred = np.nan_to_num(cost_pred)
            cost_pred = self.inflate_costmap(
                cost_pred,
                obstacle_thresh=self.ctg_inflation_obstacle_thresh,
                inflation_radius=self.ctg_inflation_radius,
                inflation_gain=self.ctg_inflation_gain,
            )

            self.dbg(
                "POST 01: cost_pred ready, shape={}, min={:.3f}, max={:.3f}".format(
                    cost_pred.shape,
                    float(cost_pred.min()),
                    float(cost_pred.max()),
                )
            )

            # -------- costmap visualization --------
            vis_cost = cv2.normalize(
                cost_pred.copy(),
                None,
                0,
                255,
                cv2.NORM_MINMAX
            ).astype(np.uint8)
            vis_cost = cv2.applyColorMap(vis_cost, cv2.COLORMAP_JET)
            vis_cost = cv2.resize(
                vis_cost,
                (448, 448),
                interpolation=cv2.INTER_CUBIC
            )

            cost_msg = fast_ros_img(
                self.costmap_msg,
                vis_cost,
                msg.header.stamp,
                frame_id=msg.header.frame_id if msg.header.frame_id else self.camera_frame,
            )
            self.costmap_pub.publish(cost_msg)

            # =========================================================
            # CURRENT NATIVE 224x224 A* PLANNING
            # =========================================================
            ctg_plan = cost_pred.astype(np.float32)
            trav_plan = trav_np.astype(np.float32)

            start_plan = (mh - 1, mw // 2)
            goal_plan = (
                int(np.clip(goal_px[0], 0, mh - 1)),
                int(np.clip(goal_px[1], 0, mw - 1)),
            )

            self.dbg(
                "PLANNER 04: 224x224 start_plan={}, goal_plan={}".format(
                    start_plan,
                    goal_plan,
                )
            )

            self.dbg(
                "A* INPUT BEFORE PLAN: start={} trav={:.3f}, goal={} "
                "trav={:.3f}, threshold={:.2f}".format(
                    start_plan,
                    float(trav_plan[start_plan[0], start_plan[1]]),
                    goal_plan,
                    float(trav_plan[goal_plan[0], goal_plan[1]]),
                    self.planner.trav_thresh,
                )
            )

            temporal_cost = self.build_temporal_path_cost(
                ctg_plan.shape,
                corridor_radius=self.temporal_corridor_radius,
            )

            path = self.planner.plan(
                ctg_plan,
                trav_plan,
                start_plan,
                goal_plan,
                temporal_cost=temporal_cost,
            )

            self.dbg("PLANNER 05: 224x224 RAW path length={}".format(len(path)))

            if len(path) < 2:
                self.warn(
                    "A* RETURNED NO VALID PATH THIS FRAME. "
                    "Direct-goal fallback is DISABLED so the robot is not commanded "
                    "straight at the obstacle."
                )

                if self.last_valid_target is not None:
                    self.warn(
                        "Holding previous valid target logically (not publishing a new "
                        "direct goal): {}".format(self.last_valid_target)
                    )
                else:
                    self.warn("No previous valid target exists yet.")

                self.publish_visual_image(img, goal_px, None, msg, mh, mw)
                return

            # Current callback intentionally does not apply a second smoothing pass;
            # ValuePlanner.plan() already returns the smoothed path.
            lookahead = min(
                max(self.lookahead_min, len(path) // 4),
                len(path) - 1,
            )
            target = path[lookahead]

            self.dbg(
                "PLANNER 06: lookahead={}, target={}".format(lookahead, target)
            )

            self.last_valid_target = (float(target[0]), float(target[1]))
            self.last_valid_path = np.array(path, copy=True)

            self.publish_pixel_target(target)
            self.publish_visual_image(img, goal_px, path, msg, mh, mw)
            self.publish_start_marker()
            self.publish_goal_marker()

            total_time = time.time() - total_start
            hz = 1.0 / max(total_time, 1e-9)

            if torch.cuda.is_available():
                gpu_alloc = torch.cuda.memory_allocated() / 1024 ** 2
                gpu_reserved = torch.cuda.memory_reserved() / 1024 ** 2
                self.log_throttle(
                    "gpu",
                    1.0,
                    "info",
                    "[VGN] GPU allocated={:.1f} MB reserved={:.1f} MB".format(
                        gpu_alloc,
                        gpu_reserved,
                    )
                )

            self.log_throttle(
                "timing",
                1.0,
                "info",
                "[VGN] HZ={:.2f} | TOTAL={:.1f} ms | INFER={:.1f} ms".format(
                    hz,
                    total_time * 1000.0,
                    infer_time * 1000.0,
                )
            )

        except Exception as e:
            self.err("Exception inside image_callback: {}".format(str(e)))
            traceback.print_exc()

    # ================= GOAL PROJECTION =================
    def compute_image_goal(self, mh, mw):
        """
        Current ground-projection behavior fitted into the old ROS2 template.

        The left/right handling for goals behind the robot is preserved from the
        current code. Camera intrinsics/height come from planner.yaml instead of
        being hard-coded.
        """
        cam = self.cfg["camera"]

        gx = self.goal_pos.x
        gy = self.goal_pos.y
        rx = self.robot_pos.x
        ry = self.robot_pos.y

        dx = gx - rx
        dy = gy - ry
        yaw = self.robot_yaw

        forward = math.cos(yaw) * dx + math.sin(yaw) * dy
        lateral = -math.sin(yaw) * dx + math.cos(yaw) * dy

        self.dbg(
            "compute_image_goal: forward={:.3f}, lateral={:.3f}".format(
                forward,
                lateral,
            )
        )

        if forward <= 0.05:
            self.warn("Goal behind robot. Using side/bottom target for turning.")
            if lateral > 0.0:
                return mh // 2, 8
            return mh // 2, mw - 9

        fx = float(cam["fx"])
        fy = float(cam["fy"])
        cx = float(cam["cx"])
        cy = float(cam["cy"])
        orig_w = float(cam["orig_width"])
        orig_h = float(cam["orig_height"])
        camera_height = float(cam["height"])
        camera_pitch = float(cam.get("pitch", 0.0))

        X = -lateral
        Y = camera_height
        Z = forward

        Yc = math.cos(camera_pitch) * Y - math.sin(camera_pitch) * Z
        Zc = math.sin(camera_pitch) * Y + math.cos(camera_pitch) * Z
        Zc = max(Zc, 0.1)

        u = fx * (X / Zc) + cx
        v = fy * (Yc / Zc) + cy

        px = int(u * mw / orig_w)
        py = int(v * mh / orig_h)

        margin = int(cam.get("projection_margin", 8))
        px = int(np.clip(px, margin, mw - 1 - margin))
        py = int(np.clip(py, margin, mh - 1 - margin))

        self.dbg("compute_image_goal: projected py={}, px={}".format(py, px))
        return py, px

    # ================= VISUALIZATION =================
    def publish_visual_image(self, img, goal_px, path, msg, mh, mw):
        cv2.resize(img, (224, 224), dst=self.vis_img)
        vis_img = self.vis_img
        H, W = vis_img.shape[:2]

        if path is not None:
            for i in range(len(path) - 1):
                y1, x1 = path[i]
                y2, x2 = path[i + 1]

                x1 = int(x1 * W / mw)
                y1 = int(y1 * H / mh)
                x2 = int(x2 * W / mw)
                y2 = int(y2 * H / mh)

                cv2.line(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        gx = int(goal_px[1] * W / mw)
        gy = int(goal_px[0] * H / mh)
        cv2.circle(vis_img, (gx, gy), 8, (0, 0, 255), -1)

        msg_out = fast_ros_img(
            self.img_msg,
            vis_img,
            msg.header.stamp,
            frame_id=msg.header.frame_id if msg.header.frame_id else self.camera_frame,
        )
        self.img_pub.publish(msg_out)

    # ================= MARKER / PUBLISH FUNCTIONS =================
    def publish_traj_marker(self):
        if len(self.traj_points) == 0:
            return

        marker = Marker()
        marker.header.frame_id = self.world_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "traj"
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.05
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 1.0
        marker.points = self.traj_points
        self.traj_pub.publish(marker)

    def publish_start_marker(self):
        if self.start_pos is None:
            return

        marker = Marker()
        marker.header.frame_id = self.world_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "start"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = self.start_pos.x
        marker.pose.position.y = self.start_pos.y
        marker.pose.position.z = 0.15
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.25
        marker.scale.y = 0.25
        marker.scale.z = 0.25
        marker.color.r = 0.0
        marker.color.g = 0.0
        marker.color.b = 1.0
        marker.color.a = 1.0
        self.start_pub.publish(marker)

    def publish_pixel_target(self, target):
        ty, tx = target
        out = Point()
        out.x = float(tx)
        out.y = float(ty)
        out.z = 0.0
        self.pixel_target_pub.publish(out)

    def publish_goal_marker(self):
        if self.goal_pos is None:
            return

        marker = Marker()
        marker.header.frame_id = self.world_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "goal"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = self.goal_pos.x
        marker.pose.position.y = self.goal_pos.y
        marker.pose.position.z = 0.2
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.3
        marker.scale.y = 0.3
        marker.scale.z = 0.3
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 1.0
        self.goal_pub.publish(marker)

    def inflate_costmap(
        self,
        costmap,
        obstacle_thresh=0.60,
        inflation_radius=5,
        inflation_gain=0.4,
    ):
        obs = (costmap > obstacle_thresh).astype(np.uint8)
        free = 1 - obs

        dist = cv2.distanceTransform(free, cv2.DIST_L2, 5)
        inflation = np.exp(
            -(dist ** 2) / (2.0 * inflation_radius ** 2)
        )
        inflation = inflation_gain * inflation

        inflated = costmap + inflation
        return np.clip(inflated, 0.0, 1.0)


# ================= MAIN =================
def main(args=None):
    rclpy.init(args=args)
    node = VGNNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
