from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():

    return LaunchDescription([

        Node(
            package='vgn_nav',
            executable='controller_node',
            name='controller_node',
            output='screen'
        ),

    ])
