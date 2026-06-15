#!/usr/bin/env python3

import sys
import rclpy
import cv2

from rclpy.node import Node

from sensor_msgs.msg import Image
from cv_bridge import CvBridge

# add ViPlanner planner path
sys.path.append('/home/unitree/viplanner/ros/planner')

from src.m2f_inference import Mask2FormerInference


class M2FNode(Node):

    def __init__(self):

        super().__init__('m2f_node')

        self.bridge = CvBridge()

        self.get_logger().info('Loading Mask2Former...')

        self.m2f = Mask2FormerInference(
            config_file='/root/git/mmdetection/configs/mask2former/mask2former_r50_8xb2-lsj-50e_coco-panoptic.py',
            checkpoint_file='/home/unitree/viplanner/ros/planner/models/sem_model.pth'
        )

        self.get_logger().info('Mask2Former loaded.')

        self.sub = self.create_subscription(
            Image,
            '/camera/color/image_raw',
            self.image_callback,
            1
        )

        self.pub = self.create_publisher(
            Image,
            '/segmentation/image',
            1
        )

    def image_callback(self, msg):

        try:

            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )

            seg = self.m2f.predict(frame)

            seg_msg = self.bridge.cv2_to_imgmsg(
                seg,
                encoding='bgr8'
            )

            seg_msg.header = msg.header

            self.pub.publish(seg_msg)

        except Exception as e:

            self.get_logger().error(str(e))


def main(args=None):

    rclpy.init(args=args)

    node = M2FNode()

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == '__main__':
    main()
