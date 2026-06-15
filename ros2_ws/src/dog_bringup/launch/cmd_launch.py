from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():

    return LaunchDescription([

        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=[
                '0.3', '0', '0.1',
                '0', '0', '0','1',
                'base_link',
                'camera_link'
            ]
        ),

        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=[
                '0.3', '0', '0.0',
                '0', '0', '0',,'1',
                'base_link',
                'lidar_link'
            ]
        ),  # bug here: comma

        Node(
            package='go2_video_publisher',
            executable='go2_video_publisher_node',
            output='screen',
            parameters=[
                {
                    "network_interface": "eth0",
                    "publish_raw": True,
                    "publish_compressed": True,
                    "jpeg_quality": 50,
                    "qos_reliability": "reliable"
                }
            ]
        ),

        Node(
            package='go2_video_publisher',
            executable='go2_cmd_vel_node',
            name='go2_cmd_vel_bridge',
            output='screen',
            parameters=[
                {
                    "cmd_topic": "cmd_vel",
                    "network_interface": "eth0"
                }
            ]
        ),

        Node(
            package='dog_bringup',
            executable='odom_to_tf',
            output='screen'
        ),

    ])