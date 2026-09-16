


#!/usr/bin/env python3

import rospy
import rostopic
import tf
import os
import sys
import cv2
import torch
import numpy as np
import heapq
import math
import traceback

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped, PointStamped, Point
from visualization_msgs.msg import Marker
from nav_msgs.msg import Odometry


# ============================================================
# VGN REPOSITORY PATH
# ============================================================
# setup_vgn.sh defines VGN_ROOT. This keeps the ROS1 stack
# portable across host machines and Docker containers.
VGN_ROOT = os.environ.get("VGN_ROOT")

if not VGN_ROOT:
    raise RuntimeError(
        "VGN_ROOT is not set. Run 'source setup_vgn.sh' from the VGN root."
    )

VGN_TRAINING_ROOT = os.path.join(
    VGN_ROOT,
    "training"
)

if VGN_TRAINING_ROOT not in sys.path:
    sys.path.insert(0, VGN_TRAINING_ROOT)

from VGN.trainer import TravLiteTrainer


# ================= DEBUG UTILS =================
DEBUG = True

def dbg(msg):
    if DEBUG:
        rospy.loginfo("[VGN_DEBUG] " + str(msg))

def warn(msg):
    rospy.logwarn("[VGN_WARN] " + str(msg))

def err(msg):
    rospy.logerr("[VGN_ERROR] " + str(msg))


# ================= UTILS =================
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def fast_preprocess(img_rgb):
    img = cv2.resize(img_rgb, (224, 224))
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    img = np.transpose(img, (2, 0, 1))
    return torch.from_numpy(img).unsqueeze(0)

def rosimg_to_cv2(msg):
    img = np.frombuffer(msg.data, dtype=np.uint8)

    if msg.encoding == "rgb8":
        img = img.reshape(msg.height, msg.width, 3)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img

    if msg.encoding == "bgr8":
        return img.reshape(msg.height, msg.width, 3)

    if msg.encoding == "mono8":
        img = img.reshape(msg.height, msg.width)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img

    return img.reshape(msg.height, msg.width, 3)

def yaw_from_quat(q):
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    )

def fast_ros_img(msg, img, stamp, frame_id="rgbd_camera"):
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = img.shape[0]
    msg.width = img.shape[1]
    msg.encoding = "bgr8"
    msg.is_bigendian = False
    msg.step = img.shape[1] * 3
    msg.data = memoryview(img.ravel()).tobytes()
    return msg
def smooth_path(path, weight=0.5, iters=50):
    if len(path) < 3:
        return np.array(path, dtype=np.float32)

    path = np.array(path, dtype=np.float32)
    new_path = path.copy()

    for _ in range(iters):
        for i in range(1, len(path) - 1):
            new_path[i] += weight * (path[i] - new_path[i])
            new_path[i] += weight * (new_path[i - 1] + new_path[i + 1] - 2 * new_path[i])

    return new_path

# ================= PLANNER =================
class ValuePlanner:
    """
    Standard A* where ONLY the heuristic is replaced by learned VGN CTG.

    f(n) = g(n) + h(n)

    g(n): standard accumulated geometric path cost
          (1 for cardinal, sqrt(2) for diagonal)

    h(n): learned VGN CTG scaled to the same rough magnitude as g
          h(n) = heuristic_gain * CTG(n) * start_to_goal_distance

    If the exact goal is blocked or disconnected, the search does NOT return
    an empty path. It returns the path to the reachable node that gets closest
    to the requested goal pixel. This is useful for receding-horizon replanning.

    Hard obstacles come only from traversability threshold.
    """

    def __init__(self, trav_thresh=0.45, heuristic_gain=2.5):
        self.trav_thresh = float(trav_thresh)
        self.heuristic_gain = float(heuristic_gain)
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

    def plan(self, ctg_map, trav_map, start, goal, temporal_cost=None):
        H, W = ctg_map.shape

        # Temporal path-consistency cost:
        #   0.0 -> on/near previous path
        #   1.0 -> far from previous path
        # If no previous path exists, this term is disabled.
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

        # ============================================================
        # 1. HARD OBSTACLE MASK FROM TRAVERSABILITY
        # ============================================================
        obstacle = (trav_map < self.trav_thresh)

        # ============================================================
        # 2. SOFT CLEARANCE / REPULSIVE COST
        #
        # obstacle itself = hard blocked
        # near obstacle   = high soft cost
        # far obstacle    = low soft cost
        # ============================================================
        free_u8 = (~obstacle).astype(np.uint8)

        dist_to_obs = cv2.distanceTransform(
            free_u8,
            cv2.DIST_L2,
            5
        )

        # First values to test
        clearance_radius = 25.0

        clearance_cost = np.exp(
            -(dist_to_obs ** 2) /
            (2.0 * clearance_radius ** 2)
        ).astype(np.float32)

        # Hard obstacles themselves should remain maximally costly
        clearance_cost[obstacle] = 1.0

        rospy.loginfo(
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

        rospy.loginfo(
            "[VGN_DEBUG] A* FREE RATIO: {:.1f}%".format(
                100.0 * free_ratio
            )
        )

        # ============================================================
        # 3. START MUST BE FREE
        # ============================================================
        if obstacle[sy, sx]:
            rospy.logwarn(
                "[VGN_WARN] A* FAIL: START BLOCKED: {} trav={:.3f} "
                "< threshold={:.2f}".format(
                    (sy, sx),
                    float(trav_map[sy, sx]),
                    self.trav_thresh,
                )
            )
            return []

        # ============================================================
        # 4. CHECK GOAL
        # ============================================================
        goal_blocked = bool(obstacle[gy, gx])

        if goal_blocked:
            rospy.logwarn(
                "[VGN_WARN] A* GOAL BLOCKED: {} trav={:.3f} < threshold={:.2f}. "
                "Searching for closest reachable point.".format(
                    (gy, gx),
                    float(trav_map[gy, gx]),
                    self.trav_thresh,
                )
            )

        # ============================================================
        # 5. A* INITIALIZATION
        # ============================================================
        g_score = np.full(
            (H, W),
            np.inf,
            dtype=np.float32
        )

        closed = np.zeros(
            (H, W),
            dtype=np.uint8
        )

        parent = {}

        g_score[sy, sx] = 0.0
        parent[(sy, sx)] = None

        # Standard Euclidean heuristic
        h_start = math.hypot(
            sy - gy,
            sx - gx
        )

        pq = []

        heapq.heappush(
            pq,
            (
                h_start,
                0.0,
                sy,
                sx
            )
        )

        reached = False
        expanded = 0

        # ============================================================
        # Keep best reachable endpoint in case exact goal unavailable
        # ============================================================
        best_node = (sy, sx)

        best_goal_dist = math.hypot(
            sy - gy,
            sx - gx
        )

        best_ctg = float(
            np.clip(
                ctg_map[sy, sx],
                0.0,
                1.0
            )
        )

        # ============================================================
        # COST WEIGHTS
        # ============================================================

        # Learned VGN cost influence
        ctg_weight = 3.0

        # Obstacle-clearance influence
        clearance_weight = 4.0

        # Previous-path consistency influence.
        # This is intentionally moderate: it should suppress left-right
        # flip-flopping caused by small CTG changes, but it should NOT lock
        # the robot onto an unsafe old path.
        temporal_weight =0.2

        # ============================================================
        # 6. A* SEARCH
        # ============================================================
        while pq:

            f_current, g_current, y, x = heapq.heappop(pq)

            if closed[y, x]:
                continue

            closed[y, x] = 1
            expanded += 1

            # --------------------------------------------------------
            # Track closest reachable node to requested goal
            # --------------------------------------------------------
            goal_dist = math.hypot(
                y - gy,
                x - gx
            )

            node_ctg = float(
                np.clip(
                    ctg_map[y, x],
                    0.0,
                    1.0
                )
            )

            if (
                goal_dist < best_goal_dist - 1e-6
                or
                (
                    abs(goal_dist - best_goal_dist) <= 1e-6
                    and node_ctg < best_ctg
                )
            ):
                best_goal_dist = goal_dist
                best_node = (y, x)
                best_ctg = node_ctg

            # --------------------------------------------------------
            # Exact goal reached
            # --------------------------------------------------------
            if not goal_blocked and y == gy and x == gx:

                reached = True

                best_node = (y, x)
                best_goal_dist = 0.0
                best_ctg = node_ctg

                break

            # ========================================================
            # EXPAND NEIGHBORS
            # ========================================================
            for dy, dx, step_cost in self.dirs:

                ny = y + dy
                nx = x + dx

                # Bounds check
                if (
                    ny < 0
                    or ny >= H
                    or nx < 0
                    or nx >= W
                ):
                    continue

                # Hard obstacle
                if obstacle[ny, nx]:
                    continue

                if closed[ny, nx]:
                    continue

                # ----------------------------------------------------
                # Learned CTG at candidate cell
                # ----------------------------------------------------
                cell_ctg = float(
                    np.clip(
                        ctg_map[ny, nx],
                        0.0,
                        1.0
                    )
                )

                # ----------------------------------------------------
                # Obstacle proximity / clearance cost
                # ----------------------------------------------------
                cell_clearance = float(
                    clearance_cost[ny, nx]
                )

                # ----------------------------------------------------
                # Temporal consistency cost relative to previous path
                # ----------------------------------------------------
                cell_temporal = float(
                    temporal_cost[ny, nx]
                )

                # ----------------------------------------------------
                # ACCUMULATED ROUTE COST
                #
                # This is the important change.
                #
                # g =
                #   geometric travel
                # + VGN learned cost
                # + obstacle proximity cost
                # ----------------------------------------------------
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

                # ----------------------------------------------------
                # Standard Euclidean heuristic
                # ----------------------------------------------------
                h = math.hypot(
                    ny - gy,
                    nx - gx
                )

                f = tentative_g + h

                heapq.heappush(
                    pq,
                    (
                        f,
                        tentative_g,
                        ny,
                        nx
                    )
                )

        # ============================================================
        # 7. SEARCH RESULT
        # ============================================================
        if reached:

            rospy.loginfo(
                "[VGN_DEBUG] A* FULL PATH SUCCESS: "
                "expanded={} endpoint={} "
                "ctg_weight={:.2f}, "
                "clearance_weight={:.2f}, "
                "temporal_weight={:.2f}, "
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

            rospy.logwarn(
                "[VGN_WARN] A* PARTIAL PATH: exact goal unavailable. "
                "Returning closest reachable endpoint={} "
                "dist_to_goal={:.2f}px "
                "endpoint_ctg={:.3f} "
                "expanded={} "
                "free_cells={} "
                "goal_blocked={} "
                "threshold={:.2f}".format(
                    best_node,
                    best_goal_dist,
                    best_ctg,
                    expanded,
                    int((~obstacle).sum()),
                    goal_blocked,
                    self.trav_thresh,
                )
            )

        # ============================================================
        # 8. RECONSTRUCT PATH
        # ============================================================
        path = []

        cur = best_node

        while cur is not None:
            path.append(cur)
            cur = parent.get(cur)

        path.reverse()

        rospy.loginfo(
            "[VGN_DEBUG] A* RETURN PATH: "
            "type={} "
            "length={} "
            "start={} "
            "endpoint={} "
            "requested_goal={}".format(
                "FULL" if reached else "PARTIAL",
                len(path),
                path[0] if len(path) > 0 else None,
                path[-1] if len(path) > 0 else None,
                (gy, gx),
            )
        )

        # ============================================================
        # IMPORTANT:
        # Keep smoothing OFF while testing early-detour behaviour.
        # ============================================================

        path = smooth_path(path)

        return path
# ================= SMOOTH =================
def smooth_path(path, weight=0.5, iters=50):
    if len(path) < 3:
        return np.array(path, dtype=np.float32)

    path = np.array(path, dtype=np.float32)
    new_path = path.copy()

    for _ in range(iters):
        for i in range(1, len(path) - 1):
            new_path[i] += weight * (path[i] - new_path[i])
            new_path[i] += weight * (new_path[i - 1] + new_path[i + 1] - 2 * new_path[i])

    return new_path


# ================= NODE =================
class VGNNode:

    def __init__(self):
        rospy.init_node("vgn_node", anonymous=False)
        dbg("01: ROS node initialized")

        # ================= TOPIC NAMES =================
        self.image_topic = "/rgbd_camera/color/image"
        self.camera_info_topic = "/rgbd_camera/color/camera_info"
        self.goal_topic = "/way_point"
        self.pose_topic = "/state_estimation"

        # ================= STATE VARIABLES =================
        self.goal_msg = None
        self.goal_pos = None
        self.goal_frame = "map"

        self.robot_pos = None
        self.robot_yaw = None
        self.robot_frame = "map"

        self.start_pos = None
        self.traj_points = []

        self.skip_rate = 3
        self.count = 0

        # Keep diagnostics for intermittent A* failures.
        self.last_valid_target = None
        self.last_valid_path = None
        self.last_goal_xy_for_temporal = None

        # 3-frame traversability temporal memory.
        # Stores the previous 2 RAW traversability predictions.
        self.trav_history = []

        self.costmap_msg = Image()
        self.img_msg = Image()
        self.vis_img = np.zeros((224, 224, 3), dtype=np.uint8)

        # Camera intrinsics from /rgbd_camera/color/camera_info
        self.cam_fx = None
        self.cam_fy = None
        self.cam_cx = None
        self.cam_cy = None
        self.cam_w = None
        self.cam_h = None
        self.camera_frame = "rgbd_camera"

        # TF listener
        self.tf_listener = tf.TransformListener()

        dbg("02: State variables initialized")

        # ================= PUBLISHERS =================
        self.costmap_pub = rospy.Publisher("/costmap_vis", Image, queue_size=10)
        self.img_pub = rospy.Publisher("/image_plan", Image, queue_size=10)
        self.goal_pub = rospy.Publisher("/goal_marker", Marker, queue_size=10)
        self.trav_pub = rospy.Publisher("/visual_traversability", Image, queue_size=1)  # NEW
        self.binary_goal_pub = rospy.Publisher("/vgn_binary_goal_vis", Image, queue_size=1)
        self.pixel_target_pub = rospy.Publisher("/vgn_target_pixel", Point, queue_size=10)
        self.start_pub = rospy.Publisher("/start_marker", Marker, queue_size=10)
        self.traj_pub = rospy.Publisher("/robot_traj", Marker, queue_size=10)

        dbg("03: Publishers created")

        # ================= MODEL =================
        base_cfg_path = os.path.join(
            VGN_ROOT,
            "training",
            "VGN",
            "config",
            "base.yaml"
        )

        exp_cfg_path = os.path.join(
            VGN_ROOT,
            "training",
            "VGN",
            "config",
            "exp",
            "rugd2rugd.yaml"
        )

        ckpt_path = os.path.join(
            VGN_ROOT,
            "checkpoints",
            "vgn_latest_rugd.pth"
        )

        dbg("04: Starting TravLiteTrainer loading")
        dbg("Base config: {}".format(base_cfg_path))
        dbg("Experiment config: {}".format(exp_cfg_path))

        self.trainer = TravLiteTrainer(
	    base_cfg_path,
	    exp_cfg_path=exp_cfg_path,
	    mode="test"
	)

        dbg("05: TravLiteTrainer loaded")

        self.device = self.trainer.device
        dbg("06: Device = {}".format(self.device))

        dbg("07: Loading checkpoint from: {}".format(ckpt_path))

        ckpt = torch.load(
            ckpt_path,
            map_location=self.device
        )

        dbg("08: Checkpoint loaded")

        self.trainer.trav_head.load_state_dict(ckpt["trav_head"])
        dbg("09: trav_head weights loaded")

        self.trainer.semantic_module.load_state_dict(ckpt["semantic_module"])
        dbg("10: semantic_module weights loaded")

        self.trainer.student_planner.load_state_dict(ckpt["student_planner"])
        dbg("11: student_planner weights loaded")

        self.trainer.trav_head.eval()
        self.trainer.semantic_module.eval()
        self.trainer.student_planner.eval()

        dbg("12: Model set to eval mode")

        self.planner = ValuePlanner(trav_thresh=0.4, heuristic_gain=2.5)
        dbg("13: ValuePlanner initialized")

        # Give TF buffer a tiny bit of time
        rospy.sleep(0.5)

        # ================= SUBSCRIBERS LAST =================
        self.create_subscribers()

        rospy.loginfo("FAST NODE READY")

    # ================= DYNAMIC SUBSCRIBERS =================
    def get_topic_type_safe(self, topic_name):
        try:
            topic_type, real_topic, _ = rostopic.get_topic_type(topic_name)
            return topic_type
        except Exception as e:
            warn("Could not get type for {}: {}".format(topic_name, e))
            return None

    def create_subscribers(self):
        dbg("14: Checking topic types before subscribing")

        image_type = self.get_topic_type_safe(self.image_topic)
        goal_type = self.get_topic_type_safe(self.goal_topic)
        pose_type = self.get_topic_type_safe(self.pose_topic)

        dbg("Image topic {} type = {}".format(self.image_topic, image_type))
        dbg("Goal topic {} type = {}".format(self.goal_topic, goal_type))
        dbg("Pose topic {} type = {}".format(self.pose_topic, pose_type))

        self.image_sub = rospy.Subscriber(
            self.image_topic,
            Image,
            self.image_callback,
            queue_size=1 # before it was 10
        )
        dbg("Subscribed image topic: {}".format(self.image_topic))

        self.camera_info_sub = rospy.Subscriber(
            self.camera_info_topic,
            CameraInfo,
            self.camera_info_callback,
            queue_size=1
        )
        dbg("Subscribed camera info topic: {}".format(self.camera_info_topic))

        if goal_type == "geometry_msgs/PointStamped":
            self.goal_sub = rospy.Subscriber(
                self.goal_topic,
                PointStamped,
                self.goal_point_callback,
                queue_size=10
            )
            dbg("Subscribed goal as PointStamped: {}".format(self.goal_topic))

        elif goal_type == "geometry_msgs/PoseStamped":
            self.goal_sub = rospy.Subscriber(
                self.goal_topic,
                PoseStamped,
                self.goal_pose_callback,
                queue_size=10
            )
            dbg("Subscribed goal as PoseStamped: {}".format(self.goal_topic))

        else:
            warn("Unknown goal topic type {}. Trying PointStamped by default.".format(goal_type))
            self.goal_sub = rospy.Subscriber(
                self.goal_topic,
                PointStamped,
                self.goal_point_callback,
                queue_size=10
            )

        if pose_type == "geometry_msgs/PoseStamped":
            self.pose_sub = rospy.Subscriber(
                self.pose_topic,
                PoseStamped,
                self.pose_stamped_callback,
                queue_size=10
            )
            dbg("Subscribed pose as PoseStamped: {}".format(self.pose_topic))

        elif pose_type == "nav_msgs/Odometry":
            self.pose_sub = rospy.Subscriber(
                self.pose_topic,
                Odometry,
                self.odom_callback,
                queue_size=10
            )
            dbg("Subscribed pose as Odometry: {}".format(self.pose_topic))

        else:
            warn("Unknown pose topic type {}. Trying Odometry by default.".format(pose_type))
            self.pose_sub = rospy.Subscriber(
                self.pose_topic,
                Odometry,
                self.odom_callback,
                queue_size=10
            )

        dbg("15: Subscribers created")

    # ================= CAMERA INFO CALLBACK =================
    def camera_info_callback(self, msg):
        self.cam_w = msg.width
        self.cam_h = msg.height

        self.cam_fx = msg.K[0]
        self.cam_fy = msg.K[4]
        self.cam_cx = msg.K[2]
        self.cam_cy = msg.K[5]

        if msg.header.frame_id:
            self.camera_frame = msg.header.frame_id

        rospy.loginfo_throttle(
            5.0,
            "[VGN_DEBUG] CameraInfo: frame={}, w={}, h={}, fx={:.2f}, fy={:.2f}, cx={:.2f}, cy={:.2f}".format(
                self.camera_frame,
                self.cam_w,
                self.cam_h,
                self.cam_fx,
                self.cam_fy,
                self.cam_cx,
                self.cam_cy
            )
        )

    def reset_temporal_path_if_new_goal(self, x, y, reset_dist=1.0):
        """
        Clear previous-path bias when a substantially different world goal
        arrives. This prevents a path from one episode/task from influencing
        the next one.
        """
        current = (float(x), float(y))

        if self.last_goal_xy_for_temporal is None:
            self.last_goal_xy_for_temporal = current
            return

        px, py = self.last_goal_xy_for_temporal
        changed = math.hypot(current[0] - px, current[1] - py)

        if changed > float(reset_dist):
            self.last_valid_path = None
            self.last_valid_target = None
            dbg(
                "TEMPORAL RESET: global goal changed by {:.2f} m".format(
                    changed
                )
            )

        self.last_goal_xy_for_temporal = current

    # ================= GOAL CALLBACKS =================
    def goal_point_callback(self, msg):
        self.goal_msg = msg
        self.goal_pos = msg.point
        self.goal_frame = msg.header.frame_id if msg.header.frame_id else "map"
        self.reset_temporal_path_if_new_goal(
            self.goal_pos.x,
            self.goal_pos.y
        )

        dbg("GOAL PointStamped received")
        dbg("Goal position: x={:.3f}, y={:.3f}, z={:.3f}, frame={}".format(
            self.goal_pos.x,
            self.goal_pos.y,
            self.goal_pos.z,
            self.goal_frame
        ))

        self.publish_goal_marker()

    def goal_pose_callback(self, msg):
        self.goal_msg = msg
        self.goal_pos = msg.pose.position
        self.goal_frame = msg.header.frame_id if msg.header.frame_id else "map"
        self.reset_temporal_path_if_new_goal(
            self.goal_pos.x,
            self.goal_pos.y
        )

        dbg("GOAL PoseStamped received")
        dbg("Goal position: x={:.3f}, y={:.3f}, z={:.3f}, frame={}".format(
            self.goal_pos.x,
            self.goal_pos.y,
            self.goal_pos.z,
            self.goal_frame
        ))

        self.publish_goal_marker()

    # ================= POSE CALLBACKS =================
    def pose_stamped_callback(self, msg):
        self.robot_pos = msg.pose.position
        self.robot_yaw = yaw_from_quat(msg.pose.orientation)
        self.robot_frame = msg.header.frame_id if msg.header.frame_id else "map"

        rospy.loginfo_throttle(
            1.0,
            "[VGN_DEBUG] POSE PoseStamped received: x={:.3f}, y={:.3f}, yaw={:.3f}, frame={}".format(
                self.robot_pos.x,
                self.robot_pos.y,
                self.robot_yaw,
                self.robot_frame
            )
        )

        self.update_traj()

    def odom_callback(self, msg):
        self.robot_pos = msg.pose.pose.position
        self.robot_yaw = yaw_from_quat(msg.pose.pose.orientation)
        self.robot_frame = msg.header.frame_id if msg.header.frame_id else "map"

        rospy.loginfo_throttle(
            1.0,
            "[VGN_DEBUG] POSE Odometry received: x={:.3f}, y={:.3f}, yaw={:.3f}, frame={}".format(
                self.robot_pos.x,
                self.robot_pos.y,
                self.robot_yaw,
                self.robot_frame
            )
        )

        self.update_traj()

    def choose_safe_goal(
        self,
        goal_px,
        trav_map,
        obstacle_thresh=0.45,
    ):
        """
        Minimal binary-map goal correction.

        Rule:
          - trav < obstacle_thresh  -> obstacle
          - if projected goal is free, keep it unchanged
          - if projected goal is on an obstacle, move it to the nearest FREE
            pixel in image space
          - if no free pixel exists, return None

        No inflation, clearance threshold, Pareto optimization, or corridor
        constraint is used here.
        """
        H, W = trav_map.shape

        gy = int(np.clip(goal_px[0], 0, H - 1))
        gx = int(np.clip(goal_px[1], 0, W - 1))

        obstacle = (trav_map < obstacle_thresh).astype(np.uint8)
        free = (obstacle == 0)

        # Raw projection is already on a free pixel -> keep it exactly.
        if free[gy, gx]:
            dbg(
                "BINARY GOAL: raw projected goal is FREE: "
                "({}, {}), trav={:.3f}".format(
                    gy, gx, float(trav_map[gy, gx])
                )
            )
            return gy, gx

        # Raw projection lies on a binary obstacle.
        warn(
            "BINARY GOAL: raw projected goal ({}, {}) is on OBSTACLE, "
            "trav={:.3f}. Searching nearest free pixel.".format(
                gy, gx, float(trav_map[gy, gx])
            )
        )

        ys, xs = np.where(free)

        if len(xs) == 0:
            warn("BINARY GOAL: no free pixel exists in the current map.")
            return None

        # Nearest free pixel to the raw projected goal in 2-D image space.
        d2 = (ys.astype(np.float32) - float(gy)) ** 2 + \
             (xs.astype(np.float32) - float(gx)) ** 2

        idx = int(np.argmin(d2))
        safe_goal = (int(ys[idx]), int(xs[idx]))

        sy, sx = safe_goal

        # Final hard assertion: selected subgoal must never be on binary obstacle.
        if obstacle[sy, sx] != 0 or float(trav_map[sy, sx]) < obstacle_thresh:
            err(
                "BINARY GOAL ASSERTION FAILED: selected goal {} has trav={:.3f}".format(
                    safe_goal, float(trav_map[sy, sx])
                )
            )
            return None

        dbg(
            "BINARY GOAL: raw=({}, {}) -> selected=({}, {}), "
            "trav={:.3f}, pixel_dist={:.2f}".format(
                gy, gx,
                sy, sx,
                float(trav_map[sy, sx]),
                math.sqrt(float(d2[idx])),
            )
        )

        return safe_goal


    def nearest_free_small_goal(
        self,
        goal_small,
        trav_small,
        thresh=0.45,
    ):
        """Final legality correction on the actual 64x64 planner grid.

        If the mapped goal lands on a blocked cell after downsampling, move it
        to the nearest free cell in the 64x64 traversability map.
        """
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
            +
            (xs.astype(np.float32) - float(gx)) ** 2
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
        """
        Publish binary traversability with goal projections overlaid.

        /vgn_binary_goal_vis:
          black = non-traversable (trav < 0.45)
          white = free
          blue  = raw projected goal
          red   = selected/actually-used subgoal
        """
        H, W = trav_map.shape

        obstacle = (trav_map < obstacle_thresh)
        binary_u8 = np.where(obstacle, 0, 255).astype(np.uint8)
        vis = cv2.cvtColor(binary_u8, cv2.COLOR_GRAY2BGR)

        if raw_goal_px is not None:
            ry = int(np.clip(raw_goal_px[0], 0, H - 1))
            rx = int(np.clip(raw_goal_px[1], 0, W - 1))
            cv2.circle(vis, (rx, ry), 7, (255, 0, 0), 2)  # blue

        if selected_goal_px is not None:
            sy = int(np.clip(selected_goal_px[0], 0, H - 1))
            sx = int(np.clip(selected_goal_px[1], 0, W - 1))

            # Red filled dot = the goal actually passed to CTG.
            cv2.circle(vis, (sx, sy), 6, (0, 0, 255), -1)

            # Log a hard diagnostic every time the selected goal is unsafe.
            if obstacle[sy, sx]:
                err(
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

    def update_traj(self):
        if self.robot_pos is None:
            return

        p = Point()
        p.x = self.robot_pos.x
        p.y = self.robot_pos.y
        p.z = 0.05

        if len(self.traj_points) == 0 or \
           abs(p.x - self.traj_points[-1].x) > 0.02 or \
           abs(p.y - self.traj_points[-1].y) > 0.02:
            self.traj_points.append(p)

        if len(self.traj_points) > 1000:
            self.traj_points.pop(0)

        if self.start_pos is None:
            self.start_pos = Point()
            self.start_pos.x = self.robot_pos.x
            self.start_pos.y = self.robot_pos.y
            self.start_pos.z = 0.1
            dbg("Start position initialized at robot current pose")
            self.publish_start_marker()

        self.publish_traj_marker()

    def build_temporal_path_cost(
        self,
        shape,
        corridor_radius=30.0,
    ):
        """
        Build a soft consistency cost from self.last_valid_path.

        The previous valid path is rasterized into the current 224x224 planner
        grid. Pixels on the old path receive temporal cost 0.0; cost increases
        smoothly with distance and saturates at 1.0 after corridor_radius.

        This does NOT average old and new targets. It only gives A* a preference
        for staying near the previously chosen side of an obstacle when the
        current CTG difference between left and right is small.

        If there is no previous valid path, return all zeros.
        """
        H, W = shape

        if self.last_valid_path is None or len(self.last_valid_path) < 2:
            return np.zeros((H, W), dtype=np.float32)

        path_mask = np.zeros((H, W), dtype=np.uint8)

        prev = np.asarray(self.last_valid_path, dtype=np.float32)

        # Draw connected line segments rather than isolated pixels so the
        # distance transform sees one continuous previous-path corridor.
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

        # distanceTransform computes distance to zero pixels, so invert:
        # previous path -> 0
        # everything else -> 1
        inv = (1 - path_mask).astype(np.uint8)

        dist_prev = cv2.distanceTransform(
            inv,
            cv2.DIST_L2,
            5
        ).astype(np.float32)

        radius = max(float(corridor_radius), 1.0)

        temporal_cost = np.clip(
            dist_prev / radius,
            0.0,
            1.0
        ).astype(np.float32)

        rospy.loginfo_throttle(
            1.0,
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
        suppressed_value=0.2
    ):
        """
        3-frame traversability consistency filter.

        A pixel is accepted as traversable only if it has been traversable
        in 3 consecutive processed frames:

            t-2 >= free_thresh
            t-1 >= free_thresh
            t   >= free_thresh

        If the current frame says FREE but either of the previous two RAW
        frames said OBSTACLE, the current value is suppressed.

        Obstacle predictions are accepted immediately; only obstacle->free
        transitions require temporal confirmation.

        IMPORTANT:
        The history stores RAW model predictions, not filtered predictions.
        """

        current = np.asarray(trav_np, dtype=np.float32).copy()

        # Need two previous frames before a 3-frame decision is possible.
        if len(self.trav_history) < 2:
            self.trav_history.append(current.copy())

            if len(self.trav_history) > 2:
                self.trav_history.pop(0)

            rospy.loginfo_throttle(
                1.0,
                "[VGN_DEBUG] 3-FRAME TEMP TRAV: warming up history {}/2".format(
                    len(self.trav_history)
                )
            )

            return current

        # Previous RAW traversability predictions.
        prev1 = self.trav_history[-1]   # t-1
        prev2 = self.trav_history[-2]   # t-2

        curr_free = current >= free_thresh
        prev1_free = prev1 >= free_thresh
        prev2_free = prev2 >= free_thresh

        # A current free pixel is stable only when all three frames agree.
        stable_free = curr_free & prev1_free & prev2_free

        # Current prediction is free, but temporal agreement is missing.
        unstable_free = curr_free & (~stable_free)

        filtered = current.copy()

        # Push unstable free predictions below the active planner threshold.
        filtered[unstable_free] = np.minimum(
            filtered[unstable_free],
            float(suppressed_value)
        )

        # Store RAW current prediction for the next processed frame.
        self.trav_history.append(current.copy())

        # Keep exactly the last two RAW frames.
        if len(self.trav_history) > 2:
            self.trav_history.pop(0)

        rospy.loginfo_throttle(
            1.0,
            "[VGN_DEBUG] 3-FRAME TEMP TRAV: unstable_free={} stable_free={}".format(
                int(unstable_free.sum()),
                int(stable_free.sum())
            )
        )

        return filtered


    # ================= IMAGE CALLBACK =================
    def image_callback(self, msg):
        rospy.loginfo_throttle(1.0, "[VGN_DEBUG] IMAGE callback received")

        if self.goal_pos is None or self.robot_pos is None:
            rospy.logwarn_throttle(
                2.0,
                "[VGN_WARN] Waiting for inputs: goal_pos={}, robot_pos={}".format(
                    self.goal_pos is not None,
                    self.robot_pos is not None
                )
            )
            return

        if self.cam_fx is None:
            rospy.logwarn_throttle(
                2.0,
                "[VGN_WARN] Waiting for /rgbd_camera/color/camera_info"
            )
            return

        self.count += 1
        if self.count < self.skip_rate:
            rospy.loginfo_throttle(
                1.0,
                "[VGN_DEBUG] Skipping frame: count={}/{}".format(
                    self.count,
                    self.skip_rate
                )
            )
            return

        self.count = 0

        try:
            dbg("IMG 01: Starting image processing")
            dbg("Image msg: height={}, width={}, encoding={}, frame={}".format(
                msg.height,
                msg.width,
                msg.encoding,
                msg.header.frame_id
            ))

            img = rosimg_to_cv2(msg)
            dbg("IMG 02: ROS image converted to cv2, shape={}".format(img.shape))

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            dbg("IMG 03: BGR to RGB done")

            img_tensor = fast_preprocess(img_rgb).float().to(self.device)
            dbg("IMG 04: Preprocess done, tensor shape={}, device={}".format(
                tuple(img_tensor.shape),
                img_tensor.device
            ))

            with torch.no_grad():
                dbg("MODEL 01: Running loftup")
                _, _, hr_feats = self.trainer.loftup(img_tensor)
                dbg("MODEL 02: loftup done")

                dbg("MODEL 03: Running semantic_module")
                F_proj, _ = self.trainer.semantic_module(hr_feats)
                dbg("MODEL 04: semantic_module done")

                dbg("MODEL 05: Running trav_head")
                trav = torch.sigmoid(
                    self.trainer.trav_head(F_proj, out_size=(224, 224))
                )
                dbg("MODEL 06: trav_head done, trav shape={}".format(tuple(trav.shape)))

                costmap = 1.0 - trav
                # =====================================================
                # PUBLISH RAW TRAVERSABILITY
                # =====================================================
                trav_np = trav[0, 0].detach().cpu().numpy()

                # =====================================================
                # 3-FRAME TRAVERSABILITY CONSISTENCY
                # A pixel must be free in t-2, t-1 and t before a new
                # obstacle->free transition is trusted by the planner.
                # =====================================================
                '''trav_np = self.suppress_unstable_free(
                    trav_np,
                    free_thresh=0.4,
                    suppressed_value=0.2
                )

                trav_u8 = np.clip(
                    trav_np * 255.0,
                    0,
                    255
                ).astype(np.uint8)

                trav_msg = Image()
                trav_msg.header.stamp = msg.header.stamp
                trav_msg.header.frame_id = (
                    msg.header.frame_id
                    if msg.header.frame_id
                    else self.camera_frame
                )

                trav_msg.height = trav_u8.shape[0]
                trav_msg.width = trav_u8.shape[1]
                trav_msg.encoding = "mono8"
                trav_msg.is_bigendian = False
                trav_msg.step = trav_u8.shape[1]
                trav_msg.data = trav_u8.tobytes()

                self.trav_pub.publish(trav_msg)''' # original till here

                ############ trav exp ###############
                trav_publish = cv2.resize(
                    trav_np,
                    (self.cam_w, self.cam_h),
                    interpolation=cv2.INTER_LINEAR
                ).astype(np.float32)

                trav_msg = Image()
                trav_msg.header.stamp = msg.header.stamp
                trav_msg.header.frame_id = (
                    msg.header.frame_id
                    if msg.header.frame_id
                    else self.camera_frame
                )

                trav_msg.height = trav_publish.shape[0]
                trav_msg.width = trav_publish.shape[1]
                trav_msg.encoding = "32FC1"
                trav_msg.is_bigendian = False
                trav_msg.step = trav_publish.shape[1] * 4
                trav_msg.data = trav_publish.tobytes()

                self.trav_pub.publish(trav_msg)
                mh, mw = trav.shape[-2:]
                dbg("MODEL 07: costmap generated, mh={}, mw={}".format(mh, mw))

                dxg = self.goal_pos.x - self.robot_pos.x
                dyg = self.goal_pos.y - self.robot_pos.y
                dist_goal = math.sqrt(dxg * dxg + dyg * dyg)

                dbg("GOAL CHECK: goal=({:.3f},{:.3f}), robot=({:.3f},{:.3f}), dx={:.3f}, dy={:.3f}, dist={:.3f}".format(
                    self.goal_pos.x,
                    self.goal_pos.y,
                    self.robot_pos.x,
                    self.robot_pos.y,
                    dxg,
                    dyg,
                    dist_goal
                ))

                if dist_goal < 0.5:
                    warn("Goal is very close. Publishing center target only.")
                    self.publish_pixel_target((mh - 1, mw // 2))
                    return

                dbg("PLANNER 01: Computing image goal")
                raw_goal_px = self.compute_image_goal(mh, mw)

                # Minimal binary-map correction:
                # selected subgoal can never lie on trav < 0.45.
                goal_px = self.choose_safe_goal(
                    raw_goal_px,
                    trav_np,
                    obstacle_thresh=0.45,
                )

                # Always publish the binary map with both raw and selected goals
                # so we can verify whether the selected subgoal ever touches an obstacle.
                self.publish_binary_goal_vis(
                    trav_np,
                    raw_goal_px,
                    goal_px,
                    msg.header.stamp,
                    msg.header.frame_id if msg.header.frame_id else self.camera_frame,
                    obstacle_thresh=0.45,
                )

                if goal_px is None:
                    warn("PLANNER: No free subgoal available. Not planning this frame.")
                    return

                dbg(
                    "PLANNER 02: raw goal={} -> binary-safe goal={}".format(
                        raw_goal_px, goal_px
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

                dbg("PLANNER 03: start_norm={}, goal_norm={}".format(
                    start_norm,
                    goal_norm
                ))

                goal_t = torch.from_numpy(goal_norm).unsqueeze(0).to(self.device)
                start_t = torch.from_numpy(start_norm).unsqueeze(0).to(self.device)

                dbg("MODEL 08: Running student_planner")
                out = self.trainer.student_planner(costmap, start_t, goal_t)
                dbg("MODEL 09: student_planner done, out shape={}".format(tuple(out.shape)))

            cost_pred = out[0, 0].detach().cpu().numpy()
            cost_pred = np.nan_to_num(cost_pred)
            cost_pred=self.inflate_costmap(
                cost_pred,
                obstacle_thresh=0.80,
                inflation_radius=5,
                inflation_gain=0.4
            )

            dbg("POST 01: cost_pred ready, shape={}, min={:.3f}, max={:.3f}".format(
                cost_pred.shape,
                float(cost_pred.min()),
                float(cost_pred.max())
            ))

            # ================= COSTMAP VISUALIZATION =================
            vis_cost = cost_pred.copy()
            vis_cost = cv2.normalize(
                vis_cost,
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
                frame_id=msg.header.frame_id if msg.header.frame_id else self.camera_frame
            )
            self.costmap_pub.publish(cost_msg)
            dbg("PUB 01: Published /costmap_vis")

            # ================= LEARNED-CTG A* PLANNER =================
            # Plan directly at the native 224x224 prediction resolution.
            # Learned CTG is used ONLY as the A* heuristic h(n).
            ctg_plan = cost_pred.astype(np.float32)

            # Traversability is used only to define hard obstacles.
            # No 64x64 downsampling -> no topology / goal-cell mismatch.
            trav_plan = trav_np.astype(np.float32)

            start_plan = (
                mh - 1,
                mw // 2
            )

            goal_plan = (
                int(np.clip(goal_px[0], 0, mh - 1)),
                int(np.clip(goal_px[1], 0, mw - 1))
            )

            dbg(
                "PLANNER 04: 224x224 start_plan={}, goal_plan={}".format(
                    start_plan,
                    goal_plan
                )
            )

            dbg(
                "A* INPUT BEFORE PLAN: start={} trav={:.3f}, goal={} trav={:.3f}, threshold={:.2f}".format(
                    start_plan,
                    float(trav_plan[start_plan[0], start_plan[1]]),
                    goal_plan,
                    float(trav_plan[goal_plan[0], goal_plan[1]]),
                    self.planner.trav_thresh,
                )
            )

            dbg(
                "A* CTG INPUT: start_ctg={:.3f}, goal_ctg={:.3f}, min={:.3f}, max={:.3f}".format(
                    float(ctg_plan[start_plan[0], start_plan[1]]),
                    float(ctg_plan[goal_plan[0], goal_plan[1]]),
                    float(ctg_plan.min()),
                    float(ctg_plan.max()),
                )
            )

            # ================= TEMPORAL PATH CONSISTENCY =================
            # Prefer the previously chosen route corridor to suppress
            # left-right flip-flopping from small frame-to-frame CTG changes.
            # Hard obstacles still dominate, so an unsafe old path is never
            # forced.
            temporal_cost = self.build_temporal_path_cost(
                ctg_plan.shape,
                corridor_radius=30.0,
            )


            

            path = self.planner.plan(
                ctg_plan,
                trav_plan,
                start_plan,
                goal_plan,
                temporal_cost=temporal_cost
            )
            dbg("PLANNER 05: 224x224 RAW path length={}".format(len(path)))

            if len(path) < 2:
                warn(
                    "A* RETURNED NO VALID PATH THIS FRAME. "
                    "Direct-goal fallback is DISABLED so the robot is not commanded straight at the obstacle."
                )
                if self.last_valid_target is not None:
                    warn(
                        "Holding previous valid target logically (not publishing a new direct goal): {}".format(
                            self.last_valid_target
                        )
                    )
                else:
                    warn("No previous valid target exists yet.")

                # Visualize the failure frame; do NOT send goal_px directly to controller.
                self.publish_visual_image(img, goal_px, None, msg, mh, mw)
                return

            dbg(
                "PLANNER RAW PATH: first={} mid={} last={}".format(
                    path[:5],
                    path[max(0, len(path)//2 - 2): min(len(path), len(path)//2 + 3)],
                    path[-5:]
                )
            )

            # Preserve more of the A* detour shape. Heavy smoothing made paths too straight.
            #path = smooth_path(path, weight=0.25, iters=20)
            dbg("PLANNER 05b: SMOOTH path length={}".format(len(path)))

            lookahead = min(max(10, len(path) // 4), len(path) - 1)
            target = path[lookahead]

            dbg("PLANNER 06: lookahead={}, target={}".format(
                lookahead,
                target
            ))

            self.last_valid_target = (float(target[0]), float(target[1]))
            self.last_valid_path = np.array(path, copy=True)

            self.publish_pixel_target(target)
            dbg("PUB 02: Published /vgn_target_pixel")

            self.publish_visual_image(img, goal_px, path, msg, mh, mw)

            self.publish_start_marker()
            self.publish_goal_marker()

            dbg("DONE: Full image callback completed successfully")

        except Exception as e:
            err("Exception inside image_callback: {}".format(str(e)))
            traceback.print_exc()

    # ================= TF-BASED GOAL PROJECTION =================
    '''def compute_image_goal(self, mh, mw):
        dbg("compute_image_goal TF-based: mh={}, mw={}".format(mh, mw))

        if self.goal_pos is None:
            warn("No goal_pos available.")
            return mh - 1, mw // 2

        if self.cam_fx is None:
            warn("CameraInfo not received yet. Returning bottom center.")
            return mh - 1, mw // 2

        try:
            goal_ps = PointStamped()
            goal_ps.header.frame_id = self.goal_frame if self.goal_frame else "map"
            goal_ps.header.stamp = rospy.Time(0)

            goal_ps.point.x = self.goal_pos.x
            goal_ps.point.y = self.goal_pos.y
            goal_ps.point.z = self.goal_pos.z

            goal_cam = self.tf_listener.transformPoint(self.camera_frame, goal_ps)

            X = goal_cam.point.x
            Y = goal_cam.point.y
            Z = goal_cam.point.z

            dbg("Goal in {} frame: X={:.3f}, Y={:.3f}, Z={:.3f}".format(
                self.camera_frame,
                X,
                Y,
                Z
            ))

            # Optical frame convention:
            # X = right, Y = down, Z = forward
            if Z <= 0.05:
                warn("Goal behind camera frame. Using edge target for turning.")

                if X < 0.0:
                    return mh - 1, 0
                else:
                    return mh - 1, mw - 1

            fx = self.cam_fx
            fy = self.cam_fy
            cx = self.cam_cx
            cy = self.cam_cy

            orig_w = float(self.cam_w)
            orig_h = float(self.cam_h)

            u = fx * (X / Z) + cx
            v = fy * (Y / Z) + cy

            px = int(u * mw / orig_w)
            py = int(v * mh / orig_h)

            px = int(np.clip(px, 0, mw - 1))
            py = int(np.clip(py, 0, mh - 1))

            dbg("Projected goal pixel: py={}, px={}".format(py, px))

            return py, px

        except Exception as e:
            warn("TF goal projection failed: {}".format(str(e)))
            return mh - 1, mw // 2'''
    

    def compute_image_goal(self, mh, mw):
        dbg("compute_image_goal old-style ground projection: mh={}, mw={}".format(mh, mw))

        gx = self.goal_pos.x
        gy = self.goal_pos.y

        rx = self.robot_pos.x
        ry = self.robot_pos.y

        dx = gx - rx
        dy = gy - ry

        yaw = self.robot_yaw

        # World/map -> robot frame
        forward = math.cos(yaw) * dx + math.sin(yaw) * dy
        lateral = -math.sin(yaw) * dx + math.cos(yaw) * dy

        dbg("compute_image_goal: forward={:.3f}, lateral={:.3f}".format(
            forward, lateral
        ))

        # If goal is behind/side, send edge target so controller rotates
        if forward <= 0.05:
            warn("Goal behind robot. Using side/bottom target for turning.")
            if lateral > 0.0:
                return mh // 2, 8          # goal left
            else:
                return mh // 2, mw - 9     # goal right

        # Simulator RGB-D camera intrinsics
        fx = 205.46963709898583
        fy = 205.46963709898583
        cx = 320.5
        cy = 180.5

        orig_w = 640.0
        orig_h = 360.0

        # Simulator camera height from TF map->rgbd_camera z
        camera_height = 0.713

        # If needed later, tune this. Start with 0.0.
        camera_pitch = 0.0

        # Ground point in camera-like frame
        X = -lateral
        Y = camera_height
        Z = forward

        Yc = np.cos(camera_pitch) * Y - np.sin(camera_pitch) * Z
        Zc = np.sin(camera_pitch) * Y + np.cos(camera_pitch) * Z
        Zc = max(Zc, 0.1)

        u = fx * (X / Zc) + cx
        v = fy * (Yc / Zc) + cy

        px = int(u * mw / orig_w)
        py = int(v * mh / orig_h)

        margin = 8
        px = int(np.clip(px, margin, mw - 1 - margin))
        py = int(np.clip(py, margin, mh - 1 - margin))

        dbg("compute_image_goal: projected py={}, px={}".format(py, px))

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
            frame_id=msg.header.frame_id if msg.header.frame_id else self.camera_frame
        )
        self.img_pub.publish(msg_out)
        dbg("PUB 03: Published /image_plan")

    # ================= MARKER / PUBLISH FUNCTIONS =================
    def publish_traj_marker(self):
        if len(self.traj_points) == 0:
            return

        marker = Marker()

        marker.header.frame_id = "map"
        marker.header.stamp = rospy.Time.now()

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
        marker.header.frame_id = "map"
        marker.header.stamp = rospy.Time.now()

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

        msg = Point()
        msg.x = float(tx)
        msg.y = float(ty)
        msg.z = 0.0

        self.pixel_target_pub.publish(msg)

    def publish_goal_marker(self):
        if self.goal_pos is None:
            return

        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = rospy.Time.now()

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
        inflation_gain=0.4
    ):
        obs = (costmap > obstacle_thresh).astype(np.uint8)
        free = 1 - obs

        dist = cv2.distanceTransform(free, cv2.DIST_L2, 5)

        inflation = np.exp(-(dist ** 2) / (2 * inflation_radius ** 2))
        inflation = inflation_gain * inflation

        inflated = costmap + inflation
        inflated = np.clip(inflated, 0.0, 1.0)

        return inflated


def main():
    dbg("MAIN: Creating VGNNode")
    node = VGNNode()
    dbg("MAIN: Entering rospy.spin()")
    rospy.spin()


if __name__ == "__main__":
    main()








































