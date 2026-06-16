import os
import sys
import time
import math
import heapq
from pathlib import Path
from math import cos, sin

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


# ================= UTILS =================
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def fast_preprocess_224(img_rgb_224):
    img = img_rgb_224.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    img = np.transpose(img, (2, 0, 1))
    return torch.from_numpy(img).unsqueeze(0)


def rosimg_to_cv2(msg):
    img = np.frombuffer(msg.data, dtype=np.uint8)
    return img.reshape(msg.height, msg.width, 3)


def yaw_from_quat(q):
    return math.atan2(
        2 * (q.w * q.z + q.x * q.y),
        1 - 2 * (q.y * q.y + q.z * q.z)
    )


def fast_ros_img(msg, img, stamp):
    msg.header.stamp = stamp
    msg.header.frame_id = "go2_camera"
    msg.height = img.shape[0]
    msg.width = img.shape[1]
    msg.encoding = "bgr8"
    msg.is_bigendian = False
    msg.step = img.shape[1] * 3
    msg.data = memoryview(img.ravel())
    return msg


# ================= PLANNER =================
class ValuePlanner:

    def __init__(self, obstacle_thresh=0.80):
        self.obstacle_thresh = obstacle_thresh
        self.dirs = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1)
        ]

    def plan(self, value_map, start, goal):
        H, W = value_map.shape

        visited = np.zeros((H, W), dtype=np.uint8)
        parent = {}

        sy, sx = start
        gy, gx = goal

        pq = []
        heapq.heappush(pq, (value_map[sy, sx], sy, sx))

        parent[(sy, sx)] = None

        best_node = (sy, sx)
        best_dist = abs(sy - gy) + abs(sx - gx)

        while pq:
            val, y, x = heapq.heappop(pq)

            if visited[y, x]:
                continue

            visited[y, x] = 1

            dist = abs(y - gy) + abs(x - gx)

            if dist < best_dist:
                best_dist = dist
                best_node = (y, x)

            for dy, dx in self.dirs:
                ny = y + dy
                nx = x + dx

                if ny < 0 or ny >= H:
                    continue
                if nx < 0 or nx >= W:
                    continue
                if visited[ny, nx]:
                    continue
                if value_map[ny, nx] > self.obstacle_thresh:
                    continue

                parent[(ny, nx)] = (y, x)
                heapq.heappush(pq, (value_map[ny, nx], ny, nx))

        path = []
        cur = best_node

        while cur is not None:
            path.append(cur)
            cur = parent.get(cur)

        path.reverse()
        return path


def smooth_path(path, weight=0.5, iters=50):
    path = np.array(path, dtype=np.float32)
    new_path = path.copy()

    for _ in range(iters):
        for i in range(1, len(path) - 1):
            new_path[i] += weight * (path[i] - new_path[i])
            new_path[i] += weight * (
                new_path[i - 1] + new_path[i + 1] - 2 * new_path[i]
            )

    return new_path


# ================= NODE =================
class VGNNode(Node):

    def __init__(self):
        super().__init__("vgn_node")

        self.cfg = load_planner_cfg()
        topics = self.cfg["topics"]

        # ==========================================
        # SUBSCRIBERS
        # ==========================================
        self.create_subscription(
            Image,
            topics["image"],
            self.image_callback,
            qos_profile_sensor_data
        )

        self.create_subscription(
            PoseStamped,
            topics["goal"],
            self.goal_callback,
            1
        )

        self.create_subscription(
            PoseStamped,
            topics["pose"],
            self.pose_callback,
            1
        )

        # ==========================================
        # PUBLISHERS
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

        # ==========================================
        # VARIABLES
        # ==========================================
        self.goal_msg = None
        self.robot_pos = None
        self.robot_yaw = None

        self.skip_rate = int(self.cfg["runtime"]["skip_rate"])
        self.goal_stop_dist = float(self.cfg["runtime"]["goal_stop_dist"])

        self.count = 0

        self.img_msg = Image()
        self.costmap_msg = Image()

        # ==========================================
        # MODEL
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

        self.planner = ValuePlanner(
            obstacle_thresh=float(self.cfg["planner"]["obstacle_thresh"])
        )

        self.get_logger().info("FAST NODE READY")

    # ==========================================
    # GOAL CALLBACK
    # ==========================================
    def goal_callback(self, msg):
        self.goal_msg = msg

    # ==========================================
    # POSE CALLBACK
    # ==========================================
    def pose_callback(self, msg):
        self.robot_pos = msg.pose.position
        self.robot_yaw = yaw_from_quat(msg.pose.orientation)

    # ==========================================
    # TARGET PUBLISH
    # ==========================================
    def publish_pixel_target(self, target):
        ty, tx = target

        msg = Point()
        msg.x = float(tx)
        msg.y = float(ty)
        msg.z = 0.0

        self.pixel_target_pub.publish(msg)

    # ==========================================
    # GOAL COMPUTE
    # ==========================================
    def compute_image_goal(self, mh, mw):
        cam = self.cfg["camera"]

        gx = self.goal_msg.pose.position.x
        gy = self.goal_msg.pose.position.y

        rx = self.robot_pos.x
        ry = self.robot_pos.y

        dx = gx - rx
        dy = gy - ry

        yaw = self.robot_yaw

        forward = cos(yaw) * dx + sin(yaw) * dy
        lateral = -sin(yaw) * dx + cos(yaw) * dy

        if forward <= 0.05:
            return mh - 1, mw // 2

        fx = float(cam["fx"])
        fy = float(cam["fy"])
        cx = float(cam["cx"])
        cy = float(cam["cy"])

        orig_w = float(cam["orig_width"])
        orig_h = float(cam["orig_height"])

        camera_height = float(cam["height"])

        X = -lateral
        Y = camera_height
        Z = forward

        u = fx * (X / Z) + cx
        v = fy * (Y / Z) + cy

        px = int(u * mw / orig_w)
        py = int(v * mh / orig_h)

        px = np.clip(px, 0, mw - 1)
        py = np.clip(py, 0, mh - 1)

        return int(py), int(px)

    # ==========================================
    # INFLATION
    # ==========================================
    def inflate_costmap(
        self,
        costmap,
        obstacle_thresh=0.65,
        inflation_radius=4,
        inflation_gain=0.4
    ):
        obs = (costmap > obstacle_thresh).astype(np.uint8)
        free = 1 - obs

        dist = cv2.distanceTransform(
            free,
            cv2.DIST_L2,
            5
        )

        inflation = np.exp(
            -(dist ** 2) / (2 * inflation_radius ** 2)
        )

        inflation = inflation_gain * inflation

        inflated = costmap + inflation
        inflated = np.clip(inflated, 0.0, 1.0)

        return inflated

    # ==========================================
    # IMAGE CALLBACK
    # ==========================================
    def image_callback(self, msg):
        total_start = time.time()

        if self.goal_msg is None:
            print("No goal")
            return

        if self.robot_pos is None:
            print("no pose")
            return

        self.count += 1

        '''if self.count < self.skip_rate:
            return'''

        self.count = 0

        img = rosimg_to_cv2(msg)

        small_bgr = cv2.resize(
            img,
            (224, 224)
        )

        vis_img = small_bgr.copy()

        img_rgb = cv2.cvtColor(
            small_bgr,
            cv2.COLOR_BGR2RGB
        )

        img_tensor = fast_preprocess_224(
            img_rgb
        ).float().to(self.device)

        infer_start = time.time()

        with torch.no_grad():
            _, _, hr_feats = self.trainer.loftup(img_tensor)

            F_proj, _ = self.trainer.semantic_module(hr_feats)

            trav = torch.sigmoid(
                self.trainer.trav_head(
                    F_proj,
                    out_size=(224, 224)
                )
            )

            costmap = 1.0 - trav

            mh, mw = trav.shape[-2:]

            dxg = self.goal_msg.pose.position.x - self.robot_pos.x
            dyg = self.goal_msg.pose.position.y - self.robot_pos.y

            dist_goal = math.sqrt(dxg * dxg + dyg * dyg)

            if dist_goal < self.goal_stop_dist:
                self.publish_pixel_target((mh - 1, mw // 2))
                return

            goal_px = self.compute_image_goal(mh, mw)

            goal_norm = np.array(
                [
                    goal_px[0] / mh,
                    goal_px[1] / mw
                ],
                dtype=np.float32
            )

            start_norm = np.array(
                [
                    (mh - 1) / mh,
                    (mw // 2) / mw
                ],
                dtype=np.float32
            )

            goal_t = torch.from_numpy(goal_norm).unsqueeze(0).to(self.device)
            start_t = torch.from_numpy(start_norm).unsqueeze(0).to(self.device)

            out = self.trainer.student_planner(
                costmap,
                start_t,
                goal_t
            )

        infer_time = time.time() - infer_start

        cost_pred = out[0, 0].detach().cpu().numpy()
        cost_pred = np.nan_to_num(cost_pred)

        small_size = int(self.cfg["planner"]["small_size"])

        small = cv2.resize(
            cost_pred,
            (small_size, small_size)
        )

        inflation_cfg = self.cfg["inflation"]

        small = self.inflate_costmap(
            small,
            obstacle_thresh=float(inflation_cfg["obstacle_thresh"]),
            inflation_radius=float(inflation_cfg["radius"]),
            inflation_gain=float(inflation_cfg["gain"])
        )

        start_small = (
            small_size - 1,
            small_size // 2
        )

        goal_small = (
            int(goal_px[0] * small_size / mh),
            int(goal_px[1] * small_size / mw)
        )

        path_small = self.planner.plan(
            small,
            start_small,
            goal_small
        )

        path = [
            (
                int(y * mh / small_size),
                int(x * mw / small_size)
            )
            for y, x in path_small
        ]

        path = smooth_path(path)

        lookahead_min = int(self.cfg["planner"]["lookahead_min"])

        lookahead = min(
            max(lookahead_min, len(path) // 4),
            len(path) - 1
        )

        target = path[lookahead]
        self.publish_pixel_target(target)

        # ==========================================
        # VISUALIZATION
        # ==========================================
        H, W = vis_img.shape[:2]

        for i in range(len(path) - 1):
            y1, x1 = path[i]
            y2, x2 = path[i + 1]

            x1 = int(x1 * W / mw)
            y1 = int(y1 * H / mh)

            x2 = int(x2 * W / mw)
            y2 = int(y2 * H / mh)

            cv2.line(
                vis_img,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        gx = int(goal_px[1] * W / mw)
        gy = int(goal_px[0] * H / mh)

        cv2.circle(
            vis_img,
            (gx, gy),
            8,
            (0, 0, 255),
            -1
        )

        msg_out = fast_ros_img(
            self.img_msg,
            vis_img,
            msg.header.stamp
        )

        self.img_pub.publish(msg_out)

        total_time = time.time() - total_start
        hz = 1.0 / total_time

        print(
            "GPU:",
            torch.cuda.memory_allocated() / 1024 ** 2,
            torch.cuda.memory_reserved() / 1024 ** 2,
            flush=True
        )

        print(
            f"[VGN] "
            f"HZ={hz:.2f} | "
            f"TOTAL={total_time * 1000:.1f} ms | "
            f"INFER={infer_time * 1000:.1f} ms"
        )


# ==========================================
# MAIN
# ==========================================
def main():
    rclpy.init()

    node = VGNNode()

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == "__main__":
    main()
