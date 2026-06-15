import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster


class OdomToTF(Node):

    def __init__(self):
        super().__init__('odom_to_tf_broadcaster')

        # TF broadcaster
        self.tf_broadcaster = TransformBroadcaster(self)

        # Subscribe to odom
        self.subscription = self.create_subscription(
            Odometry,
            '/utlidar/robot_odom',
            self.odom_callback,
            10
        )

        self.get_logger().info("Odom → TF broadcaster started")

    def odom_callback(self, msg: Odometry):

        t = TransformStamped()

        # Header
        t.header.stamp = msg.header.stamp
        t.header.frame_id = msg.header.frame_id  # "odom"

        # Child frame
        t.child_frame_id = msg.child_frame_id    # "base_link"

        # Translation
        t.transform.translation.x = msg.pose.pose.position.x
        t.transform.translation.y = msg.pose.pose.position.y
        t.transform.translation.z = msg.pose.pose.position.z

        # Rotation (quaternion)
        t.transform.rotation = msg.pose.pose.orientation

        # Broadcast TF
        self.tf_broadcaster.sendTransform(t)


def main(args=None):
    rclpy.init(args=args)
    node = OdomToTF()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()