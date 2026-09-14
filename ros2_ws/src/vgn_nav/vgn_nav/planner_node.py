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


# Set True only when detailed console diagnostics are needed.
DEBUG = False


# ================= UTILS =================
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def fast_preprocess_224(img_rgb_224):
    """Normalize an RGB image that has already been resized to 224x224."""
    img = img_rgb_224.astype(np.float32) / 255.0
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

    return img.reshape(msg.height, msg.width, 3)


def yaw_from_quat(q):
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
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

class ValuePlanner:
    """
    A* planner with the same cost formulation used in simulation:

      g(n) = geometric travel
             + lambda_V * learned CTG
             + lambda_C * clearance cost
             + lambda_P * temporal path-consistency cost

      h(n) = Euclidean distance to the requested goal.

    Hard obstacles come from the traversability threshold. If the exact goal
    is blocked or disconnected, the planner returns the reachable endpoint
    closest to the requested goal, using CTG to break equal-distance ties.

    For real-robot deployment, this planner is called on a smaller search grid
    (64x64 by default). The learned traversability and CTG representations are
    still predicted at 224x224 and are downsampled only for A* search.
    """

    def __init__(
        self,
        trav_thresh=0.40,
        ctg_weight=3.0,
        clearance_weight=4.0,
        temporal_weight=0.2,
        clearance_radius=25.0,
        smoothing_iterations=50,
        native_resolution=224,
        logger=None,
    ):
        self.trav_thresh = float(trav_thresh)
        self.ctg_weight = float(ctg_weight)
        self.clearance_weight = float(clearance_weight)
        self.temporal_weight = float(temporal_weight)

        # This radius is specified in native 224x224 image-space pixels.
        # It is scaled automatically when A* runs on a smaller grid.
        self.clearance_radius_native = float(clearance_radius)
        self.native_resolution = float(native_resolution)

        self.smoothing_iterations = int(smoothing_iterations)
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
        if not DEBUG:
            return
        if self.logger is not None:
            self.logger.info(msg)
        else:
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
                    interpolation=cv2.INTER_LINEAR,
                ).astype(np.float32)

            temporal_cost = np.nan_to_num(
                temporal_cost,
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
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

        # Preserve the same spatial proportion as radius=25 at 224x224.
        clearance_radius = (
            self.clearance_radius_native
            * float(W)
            / self.native_resolution
        )
        clearance_radius = max(clearance_radius, 1e-6)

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
                    + self.ctg_weight * cell_ctg
                    + self.clearance_weight * cell_clearance
                    + self.temporal_weight * cell_temporal
                )

                if tentative_g >= g_score[ny, nx]:
                    continue

                g_score[ny, nx] = tentative_g
                parent[(ny, nx)] = (y, x)

                # Same Euclidean A* heuristic as simulation.
                h = math.hypot(ny - gy, nx - gx)
                f = tentative_g + h
                heapq.heappush(pq, (f, tentative_g, ny, nx))

        # 7. SEARCH RESULT
        if reached:
            self._info(
                "[VGN_DEBUG] A* FULL PATH SUCCESS: "
                "expanded={} endpoint={} ctg_weight={:.2f}, "
                "clearance_weight={:.2f}, temporal_weight={:.2f}, "
                "clearance_radius_grid={:.2f}".format(
                    expanded,
                    best_node,
                    self.ctg_weight,
                    self.clearance_weight,
                    self.temporal_weight,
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

        path = smooth_path(
            path,
            weight=0.5,
            iters=self.smoothing_iterations,
        )
        return path


# ================= ROS2 NODE =================
class VGNNode(Node):

    def __init__(self):
        super().__init__("vgn_node")

        self.cfg = load_planner_cfg()
        topics = self.cfg["topics"]

        # ---------------- Planner parameters ----------------
        planner_cfg = self.cfg.get("planner", {})
        inflation_cfg = self.cfg.get("inflation", {})
        runtime_cfg = self.cfg.get("runtime", {})
        camera_cfg = self.cfg.get("camera", {})

        # Learned traversability and CTG remain 224x224.
        # Only A* search is performed on this smaller grid.
        self.planner_size = int(planner_cfg.get("small_size", 64))
        self.trav_thresh = float(planner_cfg.get("trav_thresh", 0.40))
        self.safe_goal_thresh = float(planner_cfg.get("safe_goal_thresh", 0.45))
        self.ctg_weight = float(planner_cfg.get("ctg_weight", 3.0))
        self.clearance_weight = float(planner_cfg.get("clearance_weight", 4.0))
        self.temporal_weight = float(planner_cfg.get("temporal_weight", 0.2))
        self.clearance_radius = float(planner_cfg.get("clearance_radius", 25.0))
        self.temporal_corridor_radius = float(
            planner_cfg.get("temporal_corridor_radius", 30.0)
        )
        self.smoothing_iterations = int(
            planner_cfg.get("smoothing_iterations", 50)
        )
        self.lookahead_min = int(planner_cfg.get("lookahead_min", 10))

        self.ctg_inflation_obstacle_thresh = float(
            inflation_cfg.get("obstacle_thresh", 0.80)
        )
        self.ctg_inflation_radius = float(inflation_cfg.get("radius", 5.0))
        self.ctg_inflation_gain = float(inflation_cfg.get("gain", 0.40))

        self.skip_rate = max(1, int(runtime_cfg.get("skip_rate", 1)))
        self.goal_stop_dist = float(runtime_cfg.get("goal_stop_dist", 0.5))

        self.camera_frame = str(camera_cfg.get("frame_id", "go2_camera"))
        self.world_frame = str(self.cfg.get("world_frame", "map"))

        # ---------------- Subscribers ----------------
        self.image_sub = self.create_subscription(
            Image,
            topics["image"],
            self.image_callback,
            qos_profile_sensor_data,
        )
        self.goal_sub = self.create_subscription(
            PoseStamped,
            topics["goal"],
            self.goal_callback,
            1,
        )
        self.pose_sub = self.create_subscription(
            PoseStamped,
            topics["pose"],
            self.pose_callback,
            1,
        )

        # ---------------- Publishers ----------------
        # Navigation output used by the controller.
        self.pixel_target_pub = self.create_publisher(
            Point,
            topics["pixel_target"],
            1,
        )

        # Public visualization outputs.
        self.costmap_pub = self.create_publisher(
            Image,
            topics["costmap_vis"],
            1,
        )
        self.img_pub = self.create_publisher(
            Image,
            topics["image_plan"],
            1,
        )

        # Traversability is intentionally NOT published. It remains an
        # internal representation used by safe-goal selection and A*.

        # ---------------- State ----------------
        self.goal_pos = None
        self.goal_frame = self.world_frame
        self.robot_pos = None
        self.robot_yaw = None
        self.robot_frame = self.world_frame

        self.last_valid_target = None
        self.last_valid_path = None
        self.last_goal_xy_for_temporal = None

        self.count = 0
        self.img_msg = Image()
        self.costmap_msg = Image()
        self.vis_img = np.zeros((224, 224, 3), dtype=np.uint8)
        self._last_log_times = {}

        # ---------------- Model ----------------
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
            mode="infer",
        )
        self.device = self.trainer.device

        ckpt_path = VGN_ROOT / "checkpoints" / self.cfg["checkpoint"]
        if not ckpt_path.exists():
            raise FileNotFoundError(f"VGN checkpoint not found:\n{ckpt_path}")

        ckpt = torch.load(str(ckpt_path), map_location=self.device)
        self.trainer.trav_head.load_state_dict(ckpt["trav_head"])
        self.trainer.semantic_module.load_state_dict(ckpt["semantic_module"])
        self.trainer.student_planner.load_state_dict(ckpt["student_planner"])

        self.trainer.trav_head.eval()
        self.trainer.semantic_module.eval()
        self.trainer.student_planner.eval()

        self.planner = ValuePlanner(
            trav_thresh=self.trav_thresh,
            ctg_weight=self.ctg_weight,
            clearance_weight=self.clearance_weight,
            temporal_weight=self.temporal_weight,
            clearance_radius=self.clearance_radius,
            smoothing_iterations=self.smoothing_iterations,
            native_resolution=224,
            logger=self.get_logger(),
        )

        self.get_logger().info(
            "VGN NODE READY - 224x224 representations + {}x{} A* | "
            "skip_rate={} | publishing CTG + image plan".format(
                self.planner_size,
                self.planner_size,
                self.skip_rate,
            )
        )

    # ================= LOGGING =================
    def dbg(self, msg):
        if DEBUG:
            self.get_logger().info("[VGN_DEBUG] " + str(msg))

    def warn(self, msg):
        self.get_logger().warning("[VGN_WARN] " + str(msg))

    def err(self, msg):
        self.get_logger().error("[VGN_ERROR] " + str(msg))

    def log_throttle(self, key, period_s, level, msg):
        if not DEBUG and level == "info":
            return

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
        self.goal_pos = msg.pose.position
        self.goal_frame = (
            msg.header.frame_id if msg.header.frame_id else self.world_frame
        )
        self.reset_temporal_path_if_new_goal(
            self.goal_pos.x,
            self.goal_pos.y,
        )

    def pose_callback(self, msg):
        self.robot_pos = msg.pose.position
        self.robot_yaw = yaw_from_quat(msg.pose.orientation)
        self.robot_frame = (
            msg.header.frame_id if msg.header.frame_id else self.world_frame
        )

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

    # Final feasibility correction on the actual real-robot planner grid.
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


    # ================= IMAGE CALLBACK =================
    def image_callback(self, msg):
        """
        Run the real-robot VGN pipeline.

        Learned traversability and goal-conditioned CTG are predicted at
        224x224. Traversability is kept internal. CTG is published for
        visualization. A* runs on planner_size x planner_size (64x64 by
        default), and the resulting path is mapped back to 224x224 before
        publishing the local image-space target.
        """
        if self.goal_pos is None or self.robot_pos is None:
            self.log_throttle(
                "waiting_inputs",
                2.0,
                "warn",
                "[VGN_WARN] Waiting for inputs: goal_pos={}, robot_pos={}".format(
                    self.goal_pos is not None,
                    self.robot_pos is not None,
                ),
            )
            return

        self.count += 1
        if self.count < self.skip_rate:
            return
        self.count = 0

        try:
            # ---------------------------------------------------------
            # 1. Camera image -> 224x224 model input
            # ---------------------------------------------------------
            img = rosimg_to_cv2(msg)
            small_bgr = cv2.resize(
                img,
                (224, 224),
                interpolation=cv2.INTER_LINEAR,
            )
            img_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
            img_tensor = fast_preprocess_224(img_rgb).float().to(self.device)

            # ---------------------------------------------------------
            # 2. DINO/LoftUp -> semantic features -> traversability
            # ---------------------------------------------------------
            with torch.no_grad():
                _, _, hr_feats = self.trainer.loftup(img_tensor)
                F_proj, _ = self.trainer.semantic_module(hr_feats)
                trav = torch.sigmoid(
                    self.trainer.trav_head(F_proj, out_size=(224, 224))
                )
                costmap = 1.0 - trav

            # Traversability is used internally only; it is not published.
            trav_np = trav[0, 0].detach().cpu().numpy().astype(np.float32)
            mh, mw = trav_np.shape

            # ---------------------------------------------------------
            # 3. Project global goal into image space and make it safe
            # ---------------------------------------------------------
            dxg = self.goal_pos.x - self.robot_pos.x
            dyg = self.goal_pos.y - self.robot_pos.y
            dist_goal = math.hypot(dxg, dyg)

            if dist_goal < self.goal_stop_dist:
                self.publish_pixel_target((mh - 1, mw // 2))
                return

            raw_goal_px = self.compute_image_goal(mh, mw)
            goal_px = self.choose_safe_goal(
                raw_goal_px,
                trav_np,
                obstacle_thresh=self.safe_goal_thresh,
            )

            if goal_px is None:
                self.warn("No free image-space subgoal available this frame.")
                return

            goal_norm = np.array(
                [goal_px[0] / mh, goal_px[1] / mw],
                dtype=np.float32,
            )
            start_norm = np.array(
                [(mh - 1) / mh, (mw // 2) / mw],
                dtype=np.float32,
            )

            goal_t = torch.from_numpy(goal_norm).unsqueeze(0).to(self.device)
            start_t = torch.from_numpy(start_norm).unsqueeze(0).to(self.device)

            # ---------------------------------------------------------
            # 4. Goal-conditioned CTG
            # ---------------------------------------------------------
            with torch.no_grad():
                out = self.trainer.student_planner(costmap, start_t, goal_t)

            cost_pred = out[0, 0].detach().cpu().numpy().astype(np.float32)
            cost_pred = np.nan_to_num(cost_pred)
            cost_pred = self.inflate_costmap(
                cost_pred,
                obstacle_thresh=self.ctg_inflation_obstacle_thresh,
                inflation_radius=self.ctg_inflation_radius,
                inflation_gain=self.ctg_inflation_gain,
            )

            # Publish CTG visualization at native 224x224 resolution.
            # Low CTG -> blue, high CTG -> red with COLORMAP_JET.
            self.publish_ctg_visualization(cost_pred, msg)

            # ---------------------------------------------------------
            # 5. Prepare 64x64 A* search grid
            # ---------------------------------------------------------
            planner_size = self.planner_size
            ctg_full = cost_pred
            trav_full = trav_np
            full_h, full_w = ctg_full.shape

            ctg_plan = cv2.resize(
                ctg_full,
                (planner_size, planner_size),
                interpolation=cv2.INTER_AREA,
            ).astype(np.float32)
            trav_plan = cv2.resize(
                trav_full,
                (planner_size, planner_size),
                interpolation=cv2.INTER_AREA,
            ).astype(np.float32)

            start_plan = (planner_size - 1, planner_size // 2)

            goal_small = (
                int(round(
                    float(goal_px[0])
                    * float(planner_size - 1)
                    / float(full_h - 1)
                )),
                int(round(
                    float(goal_px[1])
                    * float(planner_size - 1)
                    / float(full_w - 1)
                )),
            )
            goal_small = (
                int(np.clip(goal_small[0], 0, planner_size - 1)),
                int(np.clip(goal_small[1], 0, planner_size - 1)),
            )

            goal_plan = self.nearest_free_small_goal(
                goal_small,
                trav_plan,
                thresh=self.safe_goal_thresh,
            )
            if goal_plan is None:
                self.warn(
                    "No feasible goal available on {}x{} A* grid.".format(
                        planner_size,
                        planner_size,
                    )
                )
                self.publish_visual_image(
                    small_bgr,
                    goal_px,
                    None,
                    None,
                    msg,
                )
                return

            # Temporal path consistency is defined in native 224x224 pixels,
            # then downsampled for the A* search grid.
            temporal_full = self.build_temporal_path_cost(
                ctg_full.shape,
                corridor_radius=self.temporal_corridor_radius,
            )
            temporal_plan = cv2.resize(
                temporal_full,
                (planner_size, planner_size),
                interpolation=cv2.INTER_AREA,
            ).astype(np.float32)

            # ---------------------------------------------------------
            # 6. A* search
            # ---------------------------------------------------------
            path_small = self.planner.plan(
                ctg_plan,
                trav_plan,
                start_plan,
                goal_plan,
                temporal_cost=temporal_plan,
            )

            if len(path_small) < 2:
                self.warn(
                    "A* returned no valid path this frame. "
                    "Direct-goal fallback is disabled."
                )
                self.publish_visual_image(
                    small_bgr,
                    goal_px,
                    None,
                    None,
                    msg,
                )
                return

            # ---------------------------------------------------------
            # 7. Map path back to 224x224 and publish local target
            # ---------------------------------------------------------
            scale_y = float(full_h - 1) / float(planner_size - 1)
            scale_x = float(full_w - 1) / float(planner_size - 1)

            path = np.asarray(path_small, dtype=np.float32).copy()
            path[:, 0] *= scale_y
            path[:, 1] *= scale_x

            lookahead = min(
                max(self.lookahead_min, len(path) // 4),
                len(path) - 1,
            )
            target = path[lookahead]

            self.last_valid_target = (float(target[0]), float(target[1]))
            self.last_valid_path = np.array(path, copy=True)

            self.publish_pixel_target(target)
            self.publish_visual_image(
                small_bgr,
                goal_px,
                path,
                target,
                msg,
            )

        except Exception as e:
            self.err("Exception inside image_callback: {}".format(str(e)))
            traceback.print_exc()

    # ================= VISUALIZATION =================
    def publish_ctg_visualization(self, cost_pred, msg):
        """Publish a colorized 224x224 CTG map on /costmap_vis."""
        vis_cost = cv2.normalize(
            cost_pred,
            None,
            0,
            255,
            cv2.NORM_MINMAX,
        ).astype(np.uint8)
        vis_cost = cv2.applyColorMap(vis_cost, cv2.COLORMAP_JET)

        cost_msg = fast_ros_img(
            self.costmap_msg,
            vis_cost,
            msg.header.stamp,
            frame_id=(
                msg.header.frame_id
                if msg.header.frame_id
                else self.camera_frame
            ),
        )
        self.costmap_pub.publish(cost_msg)

    def publish_visual_image(self, small_bgr, goal_px, path, target, msg):
        """
        Publish the 224x224 camera image with the planned path overlaid.

        Green: planned path
        Red:   selected image-space goal
        Yellow: controller lookahead target
        """
        vis_img = small_bgr.copy()
        H, W = vis_img.shape[:2]

        if path is not None and len(path) >= 2:
            for i in range(len(path) - 1):
                y1, x1 = path[i]
                y2, x2 = path[i + 1]
                p1 = (
                    int(np.clip(round(float(x1)), 0, W - 1)),
                    int(np.clip(round(float(y1)), 0, H - 1)),
                )
                p2 = (
                    int(np.clip(round(float(x2)), 0, W - 1)),
                    int(np.clip(round(float(y2)), 0, H - 1)),
                )
                cv2.line(vis_img, p1, p2, (0, 255, 0), 2)

        if goal_px is not None:
            gy = int(np.clip(round(float(goal_px[0])), 0, H - 1))
            gx = int(np.clip(round(float(goal_px[1])), 0, W - 1))
            cv2.circle(vis_img, (gx, gy), 6, (0, 0, 255), -1)

        if target is not None:
            ty = int(np.clip(round(float(target[0])), 0, H - 1))
            tx = int(np.clip(round(float(target[1])), 0, W - 1))
            cv2.circle(vis_img, (tx, ty), 5, (0, 255, 255), -1)

        out_msg = fast_ros_img(
            self.img_msg,
            vis_img,
            msg.header.stamp,
            frame_id=(
                msg.header.frame_id
                if msg.header.frame_id
                else self.camera_frame
            ),
        )
        self.img_pub.publish(out_msg)

    def publish_pixel_target(self, target):
        ty, tx = target
        out = Point()
        out.x = float(tx)
        out.y = float(ty)
        out.z = 0.0
        self.pixel_target_pub.publish(out)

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

    def inflate_costmap(
        self,
        costmap,
        obstacle_thresh=0.80,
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
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
