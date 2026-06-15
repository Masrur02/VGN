from launch import LaunchDescription

from launch_ros.actions import Node

from launch.actions import IncludeLaunchDescription

from launch.launch_description_sources import (
    PythonLaunchDescriptionSource
)

from ament_index_python.packages import (
    get_package_share_directory
)

import os


def generate_launch_description():

    # =====================================================
    # INCLUDE D435I LAUNCH
    # =====================================================

    d435i_launch = IncludeLaunchDescription(

        PythonLaunchDescriptionSource(

            os.path.join(
                get_package_share_directory(
                    'dog_bringup'
                ),
                'launch',
                'd435i.launch.py'
            )

        )

    )

    return LaunchDescription([

        # =================================================
        # D435I
        # =================================================

        d435i_launch,

        # =================================================
        # CAMERA TF
        # =================================================
        
        
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=[
                '0.3', '0', '0.1',
                '0', '0', '0', '1',
                'base_link',
                'camera_link'
            ]
        ),

        # =================================================
        # LIDAR TF
        # =================================================

        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=[
                '0.3', '0', '0.0',
                '0', '0', '0', '1',
                'base_link',
                'lidar_link'
            ]
        ),

        

        # =================================================
        # GO2 VIDEO PUBLISHER
        # =================================================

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
                }
            ]
        ),

        # =================================================
        # CMD_VEL BRIDGE
        # =================================================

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

        # =================================================
        # ODOM -> TF
        # =================================================

        Node(
            package='dog_bringup',
            executable='odom_to_tf',
            output='screen'
        ),

    ])
