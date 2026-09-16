#!/usr/bin/env python3

import math
import rospy

from geometry_msgs.msg import Point
from geometry_msgs.msg import PointStamped
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry


class ControllerNode:

    def __init__(self):
        rospy.init_node("vgn_controller", anonymous=False)

        # =================================================
        # TOPICS
        # =================================================
        self.target_topic = rospy.get_param(
            "~target_topic",
            "/vgn_target_pixel"
        )

        self.goal_topic = rospy.get_param(
            "~goal_topic",
            "/way_point"
        )

        self.pose_topic = rospy.get_param(
            "~pose_topic",
            "/state_estimation"
        )

        self.cmd_topic = rospy.get_param(
            "~cmd_topic",
            "/cmd_vel"
        )

        # =================================================
        # STATE
        # =================================================
        self.target_x = None
        self.target_y = None
        self.last_target_time = None

        self.robot_pose = None
        self.robot_yaw = None

        self.goal = None

        # =================================================
        # VGN OUTPUT IMAGE SIZE
        # =================================================
        self.W = int(rospy.get_param("~image_width", 224))
        self.H = int(rospy.get_param("~image_height", 224))

        # =================================================
        # CONTROL PARAMETERS
        # Defaults preserve the original controller behavior.
        # =================================================
        self.v_max = float(
            rospy.get_param("~v_max", 0.6)
        )

        self.k_w = float(
            rospy.get_param("~k_w", 0.8)
        )

        self.goal_thresh = float(
            rospy.get_param("~goal_threshold", 0.5)
        )

        self.deadband = float(
            rospy.get_param("~deadband", 0.05)
        )

        self.target_timeout = float(
            rospy.get_param("~target_timeout", 0.4)
        )

        self.control_frequency = float(
            rospy.get_param("~control_frequency", 20.0)
        )

        self.near_goal_distance = float(
            rospy.get_param("~near_goal_distance", 1.0)
        )

        self.near_goal_yaw_gain = float(
            rospy.get_param("~near_goal_yaw_gain", 1.2)
        )

        self.near_goal_max_yaw_rate = float(
            rospy.get_param("~near_goal_max_yaw_rate", 1.0)
        )

        self.near_goal_speed_gain = float(
            rospy.get_param("~near_goal_speed_gain", 0.4)
        )

        self.near_goal_max_speed = float(
            rospy.get_param("~near_goal_max_speed", 0.3)
        )

        # =================================================
        # PUBLISHER
        # vehicleSimulator runtime expects TwistStamped.
        # =================================================
        self.cmd_pub = rospy.Publisher(
            self.cmd_topic,
            TwistStamped,
            queue_size=10
        )

        # =================================================
        # SUBSCRIBERS
        # =================================================
        rospy.Subscriber(
            self.target_topic,
            Point,
            self.target_cb,
            queue_size=1
        )

        rospy.Subscriber(
            self.goal_topic,
            PointStamped,
            self.goal_cb,
            queue_size=10
        )

        rospy.Subscriber(
            self.pose_topic,
            Odometry,
            self.odom_cb,
            queue_size=10
        )

        # =================================================
        # TIMER
        # =================================================
        self.timer = rospy.Timer(
            rospy.Duration(1.0 / self.control_frequency),
            self.control_loop
        )

        rospy.on_shutdown(self.on_shutdown)

        rospy.loginfo("VGN ROS1 controller started")
        rospy.loginfo(
            "Subscribing target: %s [geometry_msgs/Point]",
            self.target_topic
        )
        rospy.loginfo(
            "Subscribing goal:   %s [geometry_msgs/PointStamped]",
            self.goal_topic
        )
        rospy.loginfo(
            "Subscribing pose:   %s [nav_msgs/Odometry]",
            self.pose_topic
        )
        rospy.loginfo(
            "Publishing cmd:     %s [geometry_msgs/TwistStamped]",
            self.cmd_topic
        )

    # =====================================================
    # UTILS
    # =====================================================
    @staticmethod
    def angle_wrap(a):
        while a > math.pi:
            a -= 2.0 * math.pi

        while a < -math.pi:
            a += 2.0 * math.pi

        return a

    @staticmethod
    def yaw_from_quat(q):
        return math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )

    def publish_cmd(self, v, w):
        cmd = TwistStamped()

        cmd.header.stamp = rospy.Time.now()
        cmd.header.frame_id = "vehicle"

        cmd.twist.linear.x = float(v)
        cmd.twist.linear.y = 0.0
        cmd.twist.linear.z = 0.0

        cmd.twist.angular.x = 0.0
        cmd.twist.angular.y = 0.0
        cmd.twist.angular.z = float(w)

        self.cmd_pub.publish(cmd)

    def publish_stop(self, repeat=1):
        for _ in range(repeat):
            self.publish_cmd(0.0, 0.0)

            if repeat > 1:
                rospy.sleep(0.02)

    def on_shutdown(self):
        try:
            self.publish_stop(repeat=3)
        except Exception:
            pass

    # =====================================================
    # CALLBACKS
    # =====================================================
    def target_cb(self, msg):
        self.target_x = msg.x
        self.target_y = msg.y
        self.last_target_time = rospy.Time.now()

        rospy.loginfo_throttle(
            1.0,
            "[CTRL_DEBUG] target received: x=%.2f, y=%.2f",
            self.target_x,
            self.target_y
        )

    def goal_cb(self, msg):
        self.goal = msg.point

        rospy.loginfo(
            "[CTRL_DEBUG] goal received: "
            "x=%.3f, y=%.3f, z=%.3f, frame=%s",
            self.goal.x,
            self.goal.y,
            self.goal.z,
            msg.header.frame_id
        )

    def odom_cb(self, msg):
        self.robot_pose = msg.pose.pose.position
        self.robot_yaw = self.yaw_from_quat(
            msg.pose.pose.orientation
        )

        rospy.loginfo_throttle(
            1.0,
            "[CTRL_DEBUG] odom received: "
            "x=%.3f, y=%.3f, yaw=%.3f",
            self.robot_pose.x,
            self.robot_pose.y,
            self.robot_yaw
        )

    # =====================================================
    # CONTROL LOOP
    # =====================================================
    def control_loop(self, _event):

        if self.target_x is None:
            rospy.logwarn_throttle(
                2.0,
                "[CTRL_WARN] Waiting for /vgn_target_pixel"
            )
            self.publish_stop()
            return

        if self.robot_pose is None or self.robot_yaw is None:
            rospy.logwarn_throttle(
                2.0,
                "[CTRL_WARN] Waiting for /state_estimation"
            )
            self.publish_stop()
            return

        if self.goal is None:
            rospy.logwarn_throttle(
                2.0,
                "[CTRL_WARN] Waiting for /way_point"
            )
            self.publish_stop()
            return

        # =================================================
        # TARGET TIMEOUT SAFETY
        # =================================================
        if self.last_target_time is not None:
            dt = (
                rospy.Time.now()
                - self.last_target_time
            ).to_sec()

            if dt > self.target_timeout:
                rospy.logwarn_throttle(
                    1.0,
                    "[CTRL_WARN] /vgn_target_pixel timeout "
                    "%.2fs. Stopping.",
                    dt
                )
                self.publish_stop()
                return

        # =================================================
        # GOAL DISTANCE
        # =================================================
        dxg = self.goal.x - self.robot_pose.x
        dyg = self.goal.y - self.robot_pose.y

        dist_goal = math.sqrt(
            dxg * dxg + dyg * dyg
        )

        # =================================================
        # FINAL STOP
        # =================================================
        if dist_goal < self.goal_thresh:
            rospy.loginfo(
                "[CTRL_INFO] Goal reached. "
                "dist=%.3f. Stopping.",
                dist_goal
            )

            # Preserve original small reverse command at the goal.
            for _ in range(5):
                self.publish_cmd(-0.03, 0.0)
                rospy.sleep(0.02)

            self.publish_stop(repeat=10)

            self.target_x = None
            self.target_y = None

            return

        # =================================================
        # NEAR GOAL: USE GLOBAL GOAL HEADING
        # =================================================
        if dist_goal < self.near_goal_distance:

            desired_yaw = math.atan2(
                dyg,
                dxg
            )

            yaw_error = self.angle_wrap(
                desired_yaw - self.robot_yaw
            )

            w = (
                self.near_goal_yaw_gain
                * yaw_error
            )

            w = max(
                -self.near_goal_max_yaw_rate,
                min(
                    self.near_goal_max_yaw_rate,
                    w
                )
            )

            v = (
                self.near_goal_speed_gain
                * dist_goal
            )

            v = max(
                0.0,
                min(
                    self.near_goal_max_speed,
                    v
                )
            )

            self.publish_cmd(
                v,
                w
            )

            rospy.loginfo_throttle(
                0.5,
                "[NEAR GOAL] dist=%.2f | "
                "yaw_err=%.2f | v=%.2f | w=%.2f",
                dist_goal,
                yaw_error,
                v,
                w
            )

            return

        # =================================================
        # PIXEL FOLLOWING CONTROL
        # =================================================
        cx = self.W / 2.0

        ex = (
            self.target_x - cx
        ) / cx

        if abs(ex) < self.deadband:
            w = 0.0
        else:
            w = -self.k_w * ex

        v = self.v_max * (
            1.0
            - min(
                abs(ex) * 1.5,
                0.9
            )
        )

        v = max(
            0.0,
            min(
                self.v_max,
                v
            )
        )

        w = max(
            -1.0,
            min(
                1.0,
                w
            )
        )

        self.publish_cmd(
            v,
            w
        )

        rospy.loginfo_throttle(
            0.5,
            "[CTRL] dist=%.2f | "
            "target=(%.1f, %.1f) | "
            "ex=%.2f | v=%.2f | w=%.2f",
            dist_goal,
            self.target_x,
            self.target_y,
            ex,
            v,
            w
        )


def main():
    ControllerNode()
    rospy.spin()


if __name__ == "__main__":
    main()
