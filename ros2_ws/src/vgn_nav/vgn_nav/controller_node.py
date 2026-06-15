import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Point
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import Twist

import math


class ControllerNode(Node):

    def __init__(self):

        super().__init__('controller_node')

        # =================================================
        # SUBSCRIBERS
        # =================================================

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

        # =================================================
        # PUBLISHER
        # =================================================

        self.cmd_pub = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )

        # =================================================
        # STATE
        # =================================================

        self.target_x = None
        self.target_y = None

        self.robot_pose = None
        self.robot_yaw = None

        self.goal = None

        # image size
        self.W = 224
        self.H = 224

        # =================================================
        # CONTROL PARAMETERS
        # =================================================

        self.v_max = 0.6

        self.k_w = 1.0

        self.goal_thresh = 0.5

        self.deadband = 0.05

        # =================================================
        # TIMER
        # =================================================

        self.timer = self.create_timer(
            0.05,
            self.control_loop
        )

        self.get_logger().info(
            "Improved controller started"
        )

    # =====================================================
    # UTILS
    # =====================================================

    def angle_wrap(self, a):

        while a > math.pi:
            a -= 2.0 * math.pi

        while a < -math.pi:
            a += 2.0 * math.pi

        return a

    # =====================================================
    # CALLBACKS
    # =====================================================

    def target_cb(self, msg):

        self.target_x = msg.x
        self.target_y = msg.y

    def pose_cb(self, msg):

        self.robot_pose = msg.pose.position

        q = msg.pose.orientation

        self.robot_yaw = math.atan2(
            2*(q.w*q.z + q.x*q.y),
            1 - 2*(q.y*q.y + q.z*q.z)
        )

    def goal_cb(self, msg):

        self.goal = msg.pose.position

    # =====================================================
    # CONTROL LOOP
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

        # =================================================
        # GOAL DISTANCE
        # =================================================

        dxg = self.goal.x - self.robot_pose.x
        dyg = self.goal.y - self.robot_pose.y

        dist_goal = math.sqrt(
            dxg*dxg + dyg*dyg
        )

        cmd = Twist()

        # =================================================
        # FINAL STOP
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

            # clear targets
            self.target_x = None
            self.target_y = None

            # publish stop several times
            for _ in range(10):

                self.cmd_pub.publish(cmd)

            self.get_logger().info(
                f"Goal reached | dist={dist_goal:.3f}"
            )

            return

        # =================================================
        # NEAR GOAL:
        # HEADING STABILIZATION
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

            # very slow near goal
            v = 0.4 * dist_goal

            cmd.linear.x = v
            cmd.angular.z = w

            self.cmd_pub.publish(cmd)

            print(
                f"[NEAR GOAL] "
                f"dist={dist_goal:.2f} "
                f"yaw_err={yaw_error:.2f}"
            )

            return

        # =================================================
        # PIXEL FOLLOWING
        # =================================================

        cx = self.W / 2.0

        ex = (self.target_x - cx) / cx

        # =================================================
        # ANGULAR CONTROL
        # =================================================

        if abs(ex) < self.deadband:

            w = 0.0

        else:

            w = -self.k_w * ex

        # =================================================
        # LINEAR CONTROL
        # =================================================

        v = self.v_max * (
            1.0 - min(abs(ex) * 1.5, 0.9)
        )

        # =================================================
        # CLAMP
        # =================================================

        v = max(0.0, min(self.v_max, v))

        w = max(-1.0, min(1.0, w)) # it was 0.8

        # =================================================
        # PUBLISH
        # =================================================

        cmd.linear.x = v
        cmd.angular.z = w

        self.cmd_pub.publish(cmd)

        # =================================================
        # DEBUG
        # =================================================

        print(
            f"dist={dist_goal:.2f} | "
            f"ex={ex:.2f} | "
            f"v={v:.2f} | "
            f"w={w:.2f}"
        )


# =========================================================
# MAIN
# =========================================================

def main():

    rclpy.init()

    node = ControllerNode()

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == '__main__':

    main()



#---- Pure vision control -------------
'''import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Point
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import Twist

import math


class ControllerNode(Node):

    def __init__(self):

        super().__init__('hybrid_visual_servo_controller')

        # =================================================
        # SUBSCRIBERS
        # =================================================

        self.create_subscription(
            Point,
            '/vgn_target_pixel',
            self.target_cb,
            10
        )

        # ONLY for global monitoring
        self.create_subscription(
            PoseStamped,
            '/map_pose',
            self.pose_cb,
            10
        )

        # ONLY for global monitoring
        self.create_subscription(
            PoseStamped,
            '/goal_pose',
            self.goal_cb,
            10
        )

        # =================================================
        # PUBLISHER
        # =================================================

        self.cmd_pub = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )

        # =================================================
        # STATE
        # =================================================

        self.target_x = None
        self.target_y = None

        # ONLY for global monitor
        self.robot_pose = None
        self.goal_pose = None

        # =================================================
        # IMAGE SIZE
        # =================================================

        self.W = 224
        self.H = 224

        # desired image configuration
        self.cx_des = self.W / 2.0
        self.cy_des = self.H * 0.88

        # =================================================
        # CONTROL PARAMETERS
        # =================================================

        self.v_max = 0.35
        self.w_max = 0.8

        self.k_w = 1.0
        self.k_v = 1.2

        self.deadband_x = 0.05

        # global monitor threshold
        self.goal_thresh = 0.5

        # =================================================
        # TIMER
        # =================================================

        self.timer = self.create_timer(
            0.05,
            self.control_loop
        )

        self.get_logger().info(
            "Hybrid visual servo controller started"
        )

    # =====================================================
    # CALLBACKS
    # =====================================================

    def target_cb(self, msg):

        self.target_x = float(msg.x)
        self.target_y = float(msg.y)

    def pose_cb(self, msg):

        self.robot_pose = msg.pose.position

    def goal_cb(self, msg):

        self.goal_pose = msg.pose.position

    # =====================================================
    # HELPER
    # =====================================================

    def clamp(self, val, low, high):

        return max(low, min(high, val))

    # =====================================================
    # CONTROL LOOP
    # =====================================================

    def control_loop(self):

        # =================================================
        # CHECK REQUIRED DATA
        # =================================================

        if self.target_x is None:
            return

        if self.target_y is None:
            return

        if self.robot_pose is None:
            return

        if self.goal_pose is None:
            return

        # =================================================
        # GLOBAL GOAL MONITOR
        # =================================================

        dx = self.goal_pose.x - self.robot_pose.x
        dy = self.goal_pose.y - self.robot_pose.y

        dist_goal = math.sqrt(dx*dx + dy*dy)

        # =================================================
        # FINAL STOP
        # =================================================

        if dist_goal < self.goal_thresh:

            cmd = Twist()

            cmd.linear.x = 0.0
            cmd.angular.z = 0.0

            # publish stop multiple times
            for _ in range(10):

                self.cmd_pub.publish(cmd)

            self.get_logger().info(
                f"Goal reached | dist={dist_goal:.2f}"
            )

            return

        # =================================================
        # PURE VISUAL SERVOING
        # =================================================

        # normalized image errors

        ex = (
            (self.target_x - self.cx_des)
            / (self.W / 2.0)
        )

        ey = (
            (self.cy_des - self.target_y)
            / self.H
        )

        # =================================================
        # ANGULAR VELOCITY
        # =================================================

        if abs(ex) < self.deadband_x:

            w = 0.0

        else:

            w = -self.k_w * ex

        # =================================================
        # LINEAR VELOCITY
        # =================================================

        # move faster when goal is high
        # slow when goal approaches bottom

        v = self.k_v * max(0.0, ey)

        # =================================================
        # TURN SLOWDOWN
        # =================================================

        # slow robot during sharp turns

        turn_scale = 1.0 - min(abs(ex), 0.85)

        v *= turn_scale

        # =================================================
        # CLAMP
        # =================================================

        v = self.clamp(v, 0.0, self.v_max)

        w = self.clamp(w, -self.w_max, self.w_max)

        # =================================================
        # PUBLISH
        # =================================================

        cmd = Twist()

        cmd.linear.x = float(v)
        cmd.angular.z = float(w)

        self.cmd_pub.publish(cmd)

        # =================================================
        # DEBUG
        # =================================================

        print(
            f"dist={dist_goal:.2f} | "
            f"tx={self.target_x:.1f} | "
            f"ty={self.target_y:.1f} | "
            f"ex={ex:.2f} | "
            f"ey={ey:.2f} | "
            f"v={v:.2f} | "
            f"w={w:.2f}"
        )


# =========================================================
# MAIN
# =========================================================

def main():

    rclpy.init()

    node = ControllerNode()

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == '__main__':

    main()'''
