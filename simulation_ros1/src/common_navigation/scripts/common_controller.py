#!/usr/bin/python3

"""
Common 2D image-space traversability controller.

Designed for fair comparison of dense traversability estimators:
    - VGN
    - CHUNGUS
    - WVN
    - W-RIZZ

Inputs
------
/visual_traversability
    sensor_msgs/Image
    encoding: 32FC1
    convention:
        0.0 = non-traversable
        1.0 = highly traversable

/way_point
    geometry_msgs/PointStamped
    expected frame: map

/state_estimation
    nav_msgs/Odometry

/rgbd_camera/color/camera_info
    sensor_msgs/CameraInfo

Output
------
/cmd_vel
    geometry_msgs/TwistStamped


Controller concept
------------------
The controller DOES NOT require an entire tall rectangular corridor
to have high traversability.

For each steering candidate it measures:

    1. Mean traversability around that direction
    2. Fraction of pixels that are sufficiently traversable
    3. Goal-direction alignment

Near-ground pixels receive more weight because they correspond to
terrain the robot will encounter sooner.

The same controller and parameters should be used for every
traversability estimator.
"""

import math
import threading

import numpy as np
import rospy
import tf.transformations as transformations

from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped, TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image


class CommonTraversabilityController:

    def __init__(self):

        self.lock = threading.Lock()
        self.bridge = CvBridge()

        # ======================================================
        # State
        # ======================================================

        self.goal = None
        self.pose = None

        self.traversability = None
        self.prediction_stamp = rospy.Time(0)

        self.fx = None
        self.cx = None

        # ======================================================
        # Topics
        # ======================================================

        self.goal_topic = rospy.get_param(
            "~goal_topic",
            "/way_point"
        )

        self.odom_topic = rospy.get_param(
            "~odom_topic",
            "/state_estimation"
        )

        self.prediction_topic = rospy.get_param(
            "~prediction_topic",
            "/visual_traversability"
        )

        self.camera_info_topic = rospy.get_param(
            "~camera_info_topic",
            "/rgbd_camera/color/camera_info"
        )

        self.cmd_vel_topic = rospy.get_param(
            "~cmd_vel_topic",
            "/cmd_vel"
        )

        # ======================================================
        # Motion parameters
        # ======================================================

        self.max_speed = rospy.get_param(
            "~max_speed",
            1.0
        )

        self.max_yaw_rate = rospy.get_param(
            "~max_yaw_rate",
            1.2
        )

        self.goal_tolerance = rospy.get_param(
            "~goal_tolerance",
            0.6
        )

        # ======================================================
        # Steering candidates
        # ======================================================

        self.max_steering_angle = math.radians(
            rospy.get_param(
                "~max_steering_angle_deg",
                60.0
            )
        )

        self.candidate_count = rospy.get_param(
            "~candidate_count",
            31
        )

        # Width around each steering direction.
        #
        # 0.12 on a 640 px image corresponds to ~77 pixels.
        self.direction_width_fraction = rospy.get_param(
            "~direction_width_fraction",
            0.12
        )

        # ======================================================
        # Image region
        # ======================================================
        #
        # We exclude only the very top of the image because it
        # normally contains sky / canopy and provides little
        # immediate navigation information.
        #
        # We still use a large portion of the image.
        # ======================================================

        self.image_top_fraction = rospy.get_param(
            "~image_top_fraction",
            0.30
        )

        self.image_bottom_fraction = rospy.get_param(
            "~image_bottom_fraction",
            0.97
        )

        # ======================================================
        # Traversability parameters
        # ======================================================

        # A pixel >= this value contributes to traversable-area
        # support.
        #
        # IMPORTANT:
        # This is NOT the old "corridor must exceed 0.35" rule.
        # Individual lower-valued pixels do not automatically
        # stop the robot.
        self.pixel_traversability_threshold = rospy.get_param(
            "~pixel_traversability_threshold",
            0.35
        )

        # Minimum amount of traversable support needed before
        # moving.
        #
        # Example:
        # 0.18 means only 18% weighted support is required.
        self.min_traversable_support = rospy.get_param(
            "~min_traversable_support",
            0.18
        )

        # ======================================================
        # Candidate scoring weights
        # ======================================================
        #
        # final score =
        #
        #   traversability_weight * weighted mean traversability
        # + support_weight        * traversable-area support
        # + goal_weight           * goal alignment
        #
        # Sum = 1.0
        # ======================================================

        self.traversability_weight = rospy.get_param(
            "~traversability_weight",
            0.40
        )

        self.support_weight = rospy.get_param(
            "~support_weight",
            0.30
        )

        self.goal_weight = rospy.get_param(
            "~goal_weight",
            0.30
        )

        # ======================================================
        # Perspective weighting
        # ======================================================
        #
        # Bottom pixels receive more influence than distant
        # pixels.
        #
        # Weight:
        #
        # top of usable image    ~ 0.20
        # bottom                 ~ 1.00
        #
        # This still uses the whole usable image.
        # ======================================================

        self.minimum_depth_weight = rospy.get_param(
            "~minimum_depth_weight",
            0.20
        )

        self.depth_weight_power = rospy.get_param(
            "~depth_weight_power",
            1.5
        )

        # ======================================================
        # Speed parameters
        # ======================================================

        self.minimum_motion_speed = rospy.get_param(
            "~minimum_motion_speed",
            0.20
        )

        # ======================================================
        # Timing
        # ======================================================

        self.prediction_timeout = rospy.get_param(
            "~prediction_timeout",
            3.0
        )

        self.controller_frequency = rospy.get_param(
            "~controller_frequency",
            10.0
        )

        # Used only if CameraInfo is missing.
        self.default_horizontal_fov = rospy.get_param(
            "~default_horizontal_fov",
            2.0
        )

        # ======================================================
        # Publisher
        # ======================================================

        self.cmd_pub = rospy.Publisher(
            self.cmd_vel_topic,
            TwistStamped,
            queue_size=5
        )

        # ======================================================
        # Subscribers
        # ======================================================

        rospy.Subscriber(
            self.goal_topic,
            PointStamped,
            self.goal_callback,
            queue_size=1
        )

        rospy.Subscriber(
            self.odom_topic,
            Odometry,
            self.odom_callback,
            queue_size=1
        )

        rospy.Subscriber(
            self.prediction_topic,
            Image,
            self.prediction_callback,
            queue_size=1,
            buff_size=2**24
        )

        rospy.Subscriber(
            self.camera_info_topic,
            CameraInfo,
            self.camera_info_callback,
            queue_size=1
        )

        # ======================================================
        # Control timer
        # ======================================================

        self.timer = rospy.Timer(
            rospy.Duration(
                1.0 / self.controller_frequency
            ),
            self.control
        )

        rospy.on_shutdown(
            self.stop
        )

        rospy.loginfo(
            "==============================================="
        )
        rospy.loginfo(
            "Common traversable-area controller ready"
        )
        rospy.loginfo(
            "Traversability: %s",
            self.prediction_topic
        )
        rospy.loginfo(
            "Goal:           %s",
            self.goal_topic
        )
        rospy.loginfo(
            "Odometry:       %s",
            self.odom_topic
        )
        rospy.loginfo(
            "Command:        %s",
            self.cmd_vel_topic
        )
        rospy.loginfo(
            "Pixel threshold: %.2f",
            self.pixel_traversability_threshold
        )
        rospy.loginfo(
            "Min support:     %.2f",
            self.min_traversable_support
        )
        rospy.loginfo(
            "==============================================="
        )

    # ==========================================================
    # Goal callback
    # ==========================================================

    def goal_callback(self, msg):

        if msg.header.frame_id not in (
            "",
            "map"
        ):

            rospy.logwarn_throttle(
                5.0,
                "Expected goal in map frame, got '%s'",
                msg.header.frame_id
            )

            return

        with self.lock:

            self.goal = np.array(
                [
                    msg.point.x,
                    msg.point.y
                ],
                dtype=np.float32
            )

        rospy.loginfo(
            "Goal received: %.2f %.2f",
            msg.point.x,
            msg.point.y
        )

    # ==========================================================
    # Odometry callback
    # ==========================================================

    def odom_callback(self, msg):

        q = msg.pose.pose.orientation

        yaw = transformations.euler_from_quaternion(
            [
                q.x,
                q.y,
                q.z,
                q.w
            ]
        )[2]

        p = msg.pose.pose.position

        with self.lock:

            self.pose = np.array(
                [
                    p.x,
                    p.y,
                    yaw
                ],
                dtype=np.float32
            )

    # ==========================================================
    # Traversability callback
    # ==========================================================

    def prediction_callback(self, msg):

        try:

            image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="passthrough"
            )

            image = np.asarray(
                image,
                dtype=np.float32
            )

            image = np.squeeze(
                image
            )

            if image.ndim != 2:

                rospy.logerr_throttle(
                    2.0,
                    "Traversability image must be HxW. Shape=%s",
                    str(image.shape)
                )

                return

            image = np.nan_to_num(
                image,
                nan=0.0,
                posinf=1.0,
                neginf=0.0
            )

            image = np.clip(
                image,
                0.0,
                1.0
            )

            with self.lock:

                self.traversability = image

                # Use arrival time.
                self.prediction_stamp = rospy.Time.now()

            rospy.loginfo_throttle(
                5.0,
                "Traversability received: "
                "%dx%d | min=%.3f max=%.3f mean=%.3f",
                image.shape[1],
                image.shape[0],
                float(image.min()),
                float(image.max()),
                float(image.mean())
            )

        except CvBridgeError as e:

            rospy.logerr_throttle(
                2.0,
                "CvBridge error: %s",
                str(e)
            )

        except Exception as e:

            rospy.logerr_throttle(
                2.0,
                "Traversability callback failed: %s",
                str(e)
            )

    # ==========================================================
    # Camera callback
    # ==========================================================

    def camera_info_callback(self, msg):

        with self.lock:

            self.fx = float(
                msg.K[0]
            )

            self.cx = float(
                msg.K[2]
            )

    # ==========================================================
    # Utility
    # ==========================================================

    @staticmethod
    def wrap_angle(angle):

        return math.atan2(
            math.sin(angle),
            math.cos(angle)
        )

    # ==========================================================
    # Perspective weights
    # ==========================================================

    def make_vertical_weights(
        self,
        region_height
    ):

        if region_height <= 1:

            return np.ones(
                (region_height, 1),
                dtype=np.float32
            )

        normalized_y = np.linspace(
            0.0,
            1.0,
            region_height,
            dtype=np.float32
        )

        weights = (
            self.minimum_depth_weight
            +
            (
                1.0
                - self.minimum_depth_weight
            )
            * np.power(
                normalized_y,
                self.depth_weight_power
            )
        )

        return weights[:, None]

    # ==========================================================
    # Candidate scoring
    # ==========================================================

    def score_candidates(
        self,
        image,
        goal_bearing,
        fx,
        cx
    ):

        height, width = image.shape

        # ------------------------------------------------------
        # Large usable region
        # ------------------------------------------------------

        y0 = int(
            self.image_top_fraction
            * height
        )

        y1 = int(
            self.image_bottom_fraction
            * height
        )

        y0 = max(
            0,
            min(
                height - 1,
                y0
            )
        )

        y1 = max(
            y0 + 1,
            min(
                height,
                y1
            )
        )

        region_height = (
            y1 - y0
        )

        vertical_weights = (
            self.make_vertical_weights(
                region_height
            )
        )

        # ------------------------------------------------------
        # Camera intrinsics
        # ------------------------------------------------------

        if fx is None or fx <= 0:

            fx = width / (
                2.0
                * math.tan(
                    self.default_horizontal_fov
                    / 2.0
                )
            )

        if cx is None or cx <= 0:

            cx = (
                width / 2.0
            )

        # Scale intrinsics if necessary.
        #
        # Normally both CameraInfo and prediction are 640x360.
        if cx > width:

            scale = (
                width
                /
                (2.0 * cx)
            )

            fx *= scale
            cx *= scale

        # ------------------------------------------------------
        # Candidate directions
        # ------------------------------------------------------

        candidates = np.linspace(
            -self.max_steering_angle,
            self.max_steering_angle,
            self.candidate_count
        )

        half_width = max(
            2,
            int(
                self.direction_width_fraction
                * width
                / 2.0
            )
        )

        best = None

        for steering in candidates:

            # --------------------------------------------------
            # Project steering direction into image
            # --------------------------------------------------

            center_x = int(
                round(
                    cx
                    - fx
                    * math.tan(
                        steering
                    )
                )
            )

            x0 = max(
                0,
                center_x - half_width
            )

            x1 = min(
                width,
                center_x + half_width + 1
            )

            if x1 <= x0:

                continue

            patch = image[
                y0:y1,
                x0:x1
            ]

            if patch.size == 0:

                continue

            # --------------------------------------------------
            # Perspective weight matrix
            # --------------------------------------------------

            weights = np.broadcast_to(
                vertical_weights,
                patch.shape
            )

            weight_sum = float(
                np.sum(weights)
            )

            if weight_sum <= 0:

                continue

            # --------------------------------------------------
            # 1. Weighted mean traversability
            # --------------------------------------------------

            weighted_traversability = float(
                np.sum(
                    patch * weights
                )
                /
                weight_sum
            )

            # --------------------------------------------------
            # 2. Traversable-area support
            # --------------------------------------------------
            #
            # Convert each pixel to:
            #
            #   traversable = 1
            #   not traversable = 0
            #
            # Then measure the weighted fraction of the candidate
            # direction that is traversable.
            # --------------------------------------------------

            traversable_mask = (
                patch
                >=
                self.pixel_traversability_threshold
            ).astype(
                np.float32
            )

            support = float(
                np.sum(
                    traversable_mask
                    * weights
                )
                /
                weight_sum
            )

            # --------------------------------------------------
            # 3. Goal alignment
            # --------------------------------------------------

            heading_error = abs(
                self.wrap_angle(
                    goal_bearing
                    - steering
                )
            )

            heading_score = max(
                0.0,
                1.0
                -
                heading_error
                / math.pi
            )

            # --------------------------------------------------
            # Final candidate score
            # --------------------------------------------------

            score = (
                self.traversability_weight
                * weighted_traversability

                +

                self.support_weight
                * support

                +

                self.goal_weight
                * heading_score
            )

            candidate = (
                score,
                float(steering),
                weighted_traversability,
                support,
                heading_score
            )

            if (
                best is None
                or score > best[0]
            ):

                best = candidate

        return best

    # ==========================================================
    # Main controller
    # ==========================================================

    def control(self, _event):

        with self.lock:

            goal = (
                None
                if self.goal is None
                else self.goal.copy()
            )

            pose = (
                None
                if self.pose is None
                else self.pose.copy()
            )

            image = (
                None
                if self.traversability is None
                else self.traversability.copy()
            )

            stamp = (
                self.prediction_stamp
            )

            fx = self.fx
            cx = self.cx

        # ------------------------------------------------------
        # Required data
        # ------------------------------------------------------

        if goal is None:

            rospy.logwarn_throttle(
                3.0,
                "Waiting for /way_point"
            )

            self.publish_command(
                0.0,
                0.0
            )

            return

        if pose is None:

            rospy.logwarn_throttle(
                3.0,
                "Waiting for /state_estimation"
            )

            self.publish_command(
                0.0,
                0.0
            )

            return

        if image is None:

            rospy.logwarn_throttle(
                3.0,
                "Waiting for /visual_traversability"
            )

            self.publish_command(
                0.0,
                0.0
            )

            return

        # ------------------------------------------------------
        # Prediction freshness
        # ------------------------------------------------------

        if stamp != rospy.Time(0):

            age = (
                rospy.Time.now()
                - stamp
            ).to_sec()

            if (
                age
                >
                self.prediction_timeout
            ):

                rospy.logwarn_throttle(
                    2.0,
                    "Stopping: prediction stale %.2f sec",
                    age
                )

                self.publish_command(
                    0.0,
                    0.0
                )

                return

        # ------------------------------------------------------
        # Goal distance
        # ------------------------------------------------------

        delta = (
            goal
            - pose[:2]
        )

        distance = float(
            np.linalg.norm(
                delta
            )
        )

        if (
            distance
            <=
            self.goal_tolerance
        ):

            rospy.loginfo(
                "Goal reached! distance=%.2f",
                distance
            )

            with self.lock:

                self.goal = None

            self.publish_command(
                0.0,
                0.0
            )

            return

        # ------------------------------------------------------
        # Goal bearing
        # ------------------------------------------------------

        global_goal_angle = math.atan2(
            delta[1],
            delta[0]
        )

        goal_bearing = self.wrap_angle(
            global_goal_angle
            - pose[2]
        )

        # ------------------------------------------------------
        # Find best direction
        # ------------------------------------------------------

        best = self.score_candidates(
            image,
            goal_bearing,
            fx,
            cx
        )

        if best is None:

            rospy.logwarn_throttle(
                1.0,
                "STOP: no valid steering candidate"
            )

            self.publish_command(
                0.0,
                0.0
            )

            return

        (
            score,
            steering,
            traversability,
            support,
            heading_score
        ) = best

        # ------------------------------------------------------
        # Safety check
        # ------------------------------------------------------
        #
        # Unlike old controller:
        #
        # we DO NOT require the 30th percentile of a tall
        # rectangle to exceed 0.35.
        #
        # We require enough traversable AREA around the chosen
        # direction.
        # ------------------------------------------------------

        if (
            support
            <
            self.min_traversable_support
        ):

            rospy.logwarn_throttle(
                1.0,
                "STOP | support=%.3f | "
                "trav=%.3f | score=%.3f",
                support,
                traversability,
                score
            )

            self.publish_command(
                0.0,
                0.0
            )

            return

        # ------------------------------------------------------
        # Speed
        # ------------------------------------------------------
        #
        # Speed depends on both:
        #
        #   traversability quality
        #   amount of traversable area
        # ------------------------------------------------------

        confidence = np.clip(
            0.5
            * traversability
            +
            0.5
            * support,
            0.0,
            1.0
        )

        speed_scale = (
            self.minimum_motion_speed
            +
            (
                1.0
                - self.minimum_motion_speed
            )
            * confidence
        )

        # Slow down during sharp turns.
        steering_scale = max(
            0.25,
            1.0
            -
            abs(steering)
            /
            self.max_steering_angle
        )

        linear_speed = (
            self.max_speed
            * speed_scale
            * steering_scale
        )

        # ------------------------------------------------------
        # Angular velocity
        # ------------------------------------------------------

        yaw_rate = float(
            np.clip(
                1.8 * steering,
                -self.max_yaw_rate,
                self.max_yaw_rate
            )
        )

        # ------------------------------------------------------
        # Debug output
        # ------------------------------------------------------

        rospy.loginfo_throttle(
            1.0,

            "dist=%.2f | "
            "goal=%.1fdeg | "
            "steer=%.1fdeg | "
            "trav=%.3f | "
            "support=%.3f | "
            "heading=%.3f | "
            "score=%.3f | "
            "cmd=[%.2f %.2f]",

            distance,
            math.degrees(
                goal_bearing
            ),
            math.degrees(
                steering
            ),
            traversability,
            support,
            heading_score,
            score,
            linear_speed,
            yaw_rate
        )

        self.publish_command(
            float(linear_speed),
            yaw_rate
        )

    # ==========================================================
    # Command publisher
    # ==========================================================

    def publish_command(
        self,
        speed,
        yaw_rate
    ):

        command = TwistStamped()

        command.header.stamp = (
            rospy.Time.now()
        )

        command.header.frame_id = (
            "sensor"
        )

        command.twist.linear.x = (
            speed
        )

        command.twist.angular.z = (
            yaw_rate
        )

        self.cmd_pub.publish(
            command
        )

    # ==========================================================
    # Shutdown
    # ==========================================================

    def stop(self):

        self.publish_command(
            0.0,
            0.0
        )


if __name__ == "__main__":

    rospy.init_node(
        "common_traversability_controller"
    )

    CommonTraversabilityController()

    rospy.spin()
