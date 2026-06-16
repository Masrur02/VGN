#!/usr/bin/env python3

import math

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Point
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import Twist


class ControllerNode(Node):

    def __init__(self):

        super().__init__('controller_node')

        # Subscribers
        self.create_subscription(
            Point,
            '/vgn_target_pixel',
            self.target_cb,
            10
        )

        self.create_subscription(
            PoseStamped,
            '/map_pose',
            self.pose_cb,
            10
        )

        self.create_subscription(
            PoseStamped,
            '/goal_pose',
            self.goal_cb,
            10
        )

        # Publisher
        self.cmd_pub = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )

        # State
        self.target_x = None
        self.target_y = None

        self.robot_pose = None
        self.robot_yaw = None

        self.goal = None

        # Image size
        self.W = 224
        self.H = 224

        # Control parameters
        self.v_max = 0.6
        self.k_w = 1.0
        self.goal_thresh = 0.5
        self.deadband = 0.05

        # Timer: 20 Hz
        self.timer = self.create_timer(
            0.05,
            self.control_loop
        )

        self.get_logger().info("Improved controller started")

    # =====================================================
    # Utils
    # =====================================================

    def angle_wrap(self, a):

        while a > math.pi:
            a -= 2.0 * math.pi

        while a < -math.pi:
            a += 2.0 * math.pi

        return a

    def debug_print(self, dist, v, w, mode, extra=""):

        msg = (
            f"[{mode}] "
            f"dist={dist:.2f} "
            f"v={v:.2f} "
            f"w={w:.2f}"
        )

        if extra:
            msg += " | " + extra

        self.get_logger().info(msg)

    # =====================================================
    # Callbacks
    # =====================================================

    def target_cb(self, msg):

        self.target_x = float(msg.x)
        self.target_y = float(msg.y)

    def pose_cb(self, msg):

        self.robot_pose = msg.pose.position

        q = msg.pose.orientation

        self.robot_yaw = math.atan2(
            2 * (q.w * q.z + q.x * q.y),
            1 - 2 * (q.y * q.y + q.z * q.z)
        )

    def goal_cb(self, msg):

        self.goal = msg.pose.position

    # =====================================================
    # Control loop
    # =====================================================

    def control_loop(self):

        if self.target_x is None:
            return

        if self.robot_pose is None:
            return

        if self.robot_yaw is None:
            return

        if self.goal is None:
            return

        # Goal distance
        dxg = self.goal.x - self.robot_pose.x
        dyg = self.goal.y - self.robot_pose.y

        dist_goal = math.sqrt(dxg * dxg + dyg * dyg)

        cmd = Twist()

        # =================================================
        # Final stop
        # =================================================

        if dist_goal < self.goal_thresh:

            # tiny reverse brake
            for _ in range(5):

                cmd.linear.x = -0.03
                cmd.angular.z = 0.0
                self.cmd_pub.publish(cmd)

            # full stop
            cmd.linear.x = 0.0
            cmd.angular.z = 0.0

            # clear target
            self.target_x = None
            self.target_y = None

            # publish stop several times
            for _ in range(10):
                self.cmd_pub.publish(cmd)

            self.debug_print(
                dist_goal,
                0.0,
                0.0,
                "STOP"
            )

            return

        # =================================================
        # Near-goal heading stabilization
        # =================================================

        if dist_goal < 1.0:

            desired_yaw = math.atan2(
                dyg,
                dxg
            )

            yaw_error = self.angle_wrap(
                desired_yaw - self.robot_yaw
            )

            w = 1.2 * yaw_error
            w = max(-1.0, min(1.0, w))

            v = 0.4 * dist_goal

            cmd.linear.x = v
            cmd.angular.z = w

            self.cmd_pub.publish(cmd)

            self.debug_print(
                dist_goal,
                v,
                w,
                "NEAR",
                extra=f"yaw_err={yaw_error:.2f}"
            )

            return

        # =================================================
        # Pixel following
        # =================================================

        cx = self.W / 2.0

        ex = (self.target_x - cx) / cx

        # Angular control
        if abs(ex) < self.deadband:
            w = 0.0
        else:
            w = -self.k_w * ex

        # Linear control
        v = self.v_max * (
            1.0 - min(abs(ex) * 1.5, 0.9)
        )

        # Clamp
        v = max(0.0, min(self.v_max, v))
        w = max(-1.0, min(1.0, w))

        # Publish
        cmd.linear.x = v
        cmd.angular.z = w

        self.cmd_pub.publish(cmd)

        self.debug_print(
            dist_goal,
            v,
            w,
            "TRACK",
            extra=f"ex={ex:.2f} target=({self.target_x:.1f},{self.target_y:.1f})"
        )


def main():

    rclpy.init()

    node = ControllerNode()

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == '__main__':

    main()
