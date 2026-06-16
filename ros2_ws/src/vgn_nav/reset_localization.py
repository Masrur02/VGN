#!/usr/bin/env python3

import math
import threading

import rclpy

from rclpy.node import Node

from tf2_ros import (
    TransformBroadcaster,
    Buffer,
    TransformListener
)

from geometry_msgs.msg import (
    TransformStamped,
    PoseStamped
)

from nav_msgs.msg import Odometry

import tf_transformations


class LocalizationReset(Node):

    def __init__(self):

        super().__init__('localization_reset')

        # =====================================================
        # TF
        # =====================================================

        self.tf_buffer = Buffer()

        self.tf_listener = TransformListener(
            self.tf_buffer,
            self
        )

        self.br = TransformBroadcaster(self)

        self.first_tf_sent = False

        # =====================================================
        # TIMESTAMP
        # =====================================================

        self.last_stamp = None

        # =====================================================
        # PUBLISHERS
        # =====================================================

        self.odom_pub = self.create_publisher(
            Odometry,
            '/map_odom',
            10
        )

        self.pose_pub = self.create_publisher(
            PoseStamped,
            '/map_pose',
            10
        )

        # =====================================================
        # RESET OFFSETS
        # =====================================================

        self.offset_x = 0.0
        self.offset_y = 0.0
        self.offset_yaw = 0.0

        # =====================================================
        # TIMER
        # =====================================================

        self.timer = self.create_timer(
            0.05,
            self.publish_everything
        )

        self.get_logger().info(
            'Localization reset node started.'
        )

    # =====================================================
    # RESET LOCALIZATION
    # =====================================================

    def reset_pose(self):

        try:

            tf = self.tf_buffer.lookup_transform(
                'odom',
                'base_link',
                rclpy.time.Time()
            )

            x = tf.transform.translation.x
            y = tf.transform.translation.y

            q = tf.transform.rotation

            _, _, yaw = (
                tf_transformations.euler_from_quaternion([
                    q.x,
                    q.y,
                    q.z,
                    q.w
                ])
            )

            # =================================================
            # COMPUTE INVERSE TRANSFORM
            # =================================================

            self.offset_x = -(
                math.cos(yaw) * x
                +
                math.sin(yaw) * y
            )

            self.offset_y = -(
                -math.sin(yaw) * x
                +
                math.cos(yaw) * y
            )

            self.offset_yaw = -yaw

            self.get_logger().info(
                'Localization reset applied.'
            )

        except Exception as e:
            self.get_logger().error(str(e))

            

    # =====================================================
    # MAIN LOOP
    # =====================================================

    def publish_everything(self):

        try:

            # =================================================
            # GET ODOM -> BASE_LINK
            # =================================================

            tf = self.tf_buffer.lookup_transform(
                'odom',
                'base_link',
                rclpy.time.Time()
            )

            # =================================================
            # SAVE TIMESTAMP
            # =================================================

            self.last_stamp = tf.header.stamp

            x = tf.transform.translation.x
            y = tf.transform.translation.y

            q_in = tf.transform.rotation

            _, _, yaw = (
                tf_transformations.euler_from_quaternion([
                    q_in.x,
                    q_in.y,
                    q_in.z,
                    q_in.w
                ])
            )

            # =================================================
            # PUBLISH MAP -> ODOM TF
            # =================================================

            t = TransformStamped()

            t.header.stamp = self.last_stamp

            t.header.frame_id = 'map'

            t.child_frame_id = 'odom'

            t.transform.translation.x = (
                self.offset_x
            )

            t.transform.translation.y = (
                self.offset_y
            )

            t.transform.translation.z = 0.0

            q_map = (
                tf_transformations.quaternion_from_euler(
                    0.0,
                    0.0,
                    self.offset_yaw
                )
            )

            t.transform.rotation.x = q_map[0]
            t.transform.rotation.y = q_map[1]
            t.transform.rotation.z = q_map[2]
            t.transform.rotation.w = q_map[3]

            self.br.sendTransform(t)

            # =================================================
            # DEBUG
            # =================================================

            if not self.first_tf_sent:

                self.first_tf_sent = True

                self.get_logger().info(
                    'FIRST TF PUBLISHED: map -> odom'
                )

            # =================================================
            # TRANSFORM INTO MAP FRAME
            # =================================================

            new_x = (
                math.cos(self.offset_yaw) * x
                -
                math.sin(self.offset_yaw) * y
                +
                self.offset_x
            )

            new_y = (
                math.sin(self.offset_yaw) * x
                +
                math.cos(self.offset_yaw) * y
                +
                self.offset_y
            )

            new_yaw = yaw + self.offset_yaw

            q_new = (
                tf_transformations.quaternion_from_euler(
                    0.0,
                    0.0,
                    new_yaw
                )
            )

            # =================================================
            # PUBLISH MAP ODOM
            # =================================================

            odom = Odometry()

            odom.header.stamp = self.last_stamp

            odom.header.frame_id = 'map'

            odom.child_frame_id = 'base_link'

            odom.pose.pose.position.x = new_x
            odom.pose.pose.position.y = new_y
            odom.pose.pose.position.z = 0.0

            odom.pose.pose.orientation.x = q_new[0]
            odom.pose.pose.orientation.y = q_new[1]
            odom.pose.pose.orientation.z = q_new[2]
            odom.pose.pose.orientation.w = q_new[3]

            self.odom_pub.publish(odom)

            # =================================================
            # PUBLISH MAP POSE
            # =================================================

            pose_msg = PoseStamped()

            pose_msg.header.stamp = self.last_stamp

            pose_msg.header.frame_id = 'map'

            pose_msg.pose.position.x = new_x
            pose_msg.pose.position.y = new_y
            pose_msg.pose.position.z = 0.0

            pose_msg.pose.orientation.x = q_new[0]
            pose_msg.pose.orientation.y = q_new[1]
            pose_msg.pose.orientation.z = q_new[2]
            pose_msg.pose.orientation.w = q_new[3]

            self.pose_pub.publish(pose_msg)

        except Exception as e:

            self.get_logger().error(str(e))


# =========================================================
# MAIN
# =========================================================

def main():

    rclpy.init()

    node = LocalizationReset()

    print('\n')
    print('====================================')
    print('Press ENTER to reset localization')
    print('====================================')
    print('\n')

    def keyboard_loop():

        while rclpy.ok():

            input()

            node.reset_pose()

    threading.Thread(
        target=keyboard_loop,
        daemon=True
    ).start()

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == '__main__':

    main()
