
'''from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    return LaunchDescription([

        DeclareLaunchArgument("network_interface", default_value="eth0")
        DeclareLaunchArgument("frame_id", default_value="go2_camera"),
        DeclareLaunchArgument("raw_topic", default_value="image_raw"),
        DeclareLaunchArgument("compressed_topic", default_value="image_raw/compressed"),
        DeclareLaunchArgument("cmd_topic", default_value="cmd_vel"),
        DeclareLaunchArgument("helper_path", default_value=""),
        DeclareLaunchArgument("control_helper_path", default_value=""),
        DeclareLaunchArgument("qos_reliability", default_value="reliable"),
        DeclareLaunchArgument("qos_depth", default_value="5"),
        DeclareLaunchArgument("publish_raw", default_value="false"),
        DeclareLaunchArgument("publish_compressed", default_value="true"),
        DeclareLaunchArgument("auto_exposure_compensation", default_value="true"),
        DeclareLaunchArgument("target_mean_luma", default_value="140.0"),
        DeclareLaunchArgument("target_p95_luma", default_value="230.0"),
        DeclareLaunchArgument("min_exposure_scale", default_value="0.55"),
        DeclareLaunchArgument("jpeg_quality", default_value="90"),
        DeclareLaunchArgument("timeout_sec", default_value="1.0"),
        DeclareLaunchArgument("retry_delay_ms", default_value="100"),
        DeclareLaunchArgument("cmd_timeout_sec", default_value="1.0"),
        DeclareLaunchArgument("control_period_ms", default_value="50"),
        DeclareLaunchArgument("control_retry_delay_ms", default_value="200"),
        DeclareLaunchArgument("stand_up_on_start", default_value="false"),
        DeclareLaunchArgument("max_linear_x", default_value="0.5"),
        DeclareLaunchArgument("max_linear_y", default_value="0.5"),
        DeclareLaunchArgument("max_angular_z", default_value="1.0"),

        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=['0.3', '0', '0.4', '0', '0', '0', 'base_link', 'camera_link']
        ),

        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=['0.2', '0', '0.3', '0', '0', '0', 'base_link', 'lidar_link']
        ),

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
                package="go2_video_publisher",
                executable="go2_cmd_vel_node",
                name="go2_cmd_vel_bridge",
                output="screen",
                parameters=[
                    {
                        "cmd_topic": LaunchConfiguration("cmd_topic"),
                        "network_interface": LaunchConfiguration("network_interface"),
                        
                        "helper_path": LaunchConfiguration("control_helper_path"),
                        "helper_cyclonedds_uri": "/home/unitree/cyclonedds_ws/cyclonedds.xml",
                        "cmd_timeout_sec": LaunchConfiguration("cmd_timeout_sec"),
                        "control_period_ms": LaunchConfiguration("control_period_ms"),
                        "retry_delay_ms": LaunchConfiguration("control_retry_delay_ms"),
                        "stand_up_on_start": LaunchConfiguration("stand_up_on_start"),
                        "max_linear_x": LaunchConfiguration("max_linear_x"),
                        "max_linear_y": LaunchConfiguration("max_linear_y"),
                        "max_angular_z": LaunchConfiguration("max_angular_z"),
                    }
                ],
            ),

        # 🔥 ADD THIS
        Node(
            package='dog_bringup',
            executable='odom_to_tf',
            output='screen'
        ),
    ])'''


from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    return LaunchDescription([
        # === Launch Arguments ===
        '''DeclareLaunchArgument("network_interface", default_value="eth0"),
        DeclareLaunchArgument("frame_id", default_value="go2_camera"),
        DeclareLaunchArgument("raw_topic", default_value="image_raw"),
        DeclareLaunchArgument("compressed_topic", default_value="image_raw/compressed"),
        DeclareLaunchArgument("cmd_topic", default_value="cmd_vel"),
        DeclareLaunchArgument("helper_path", default_value=""),
        DeclareLaunchArgument("control_helper_path", default_value=""),
        DeclareLaunchArgument("qos_reliability", default_value="reliable"),
        DeclareLaunchArgument("qos_depth", default_value="5"),
        DeclareLaunchArgument("publish_raw", default_value="false"),
        DeclareLaunchArgument("publish_compressed", default_value="true"),
        DeclareLaunchArgument("auto_exposure_compensation", default_value="true"),
        DeclareLaunchArgument("target_mean_luma", default_value="140.0"),
        DeclareLaunchArgument("target_p95_luma", default_value="230.0"),
        DeclareLaunchArgument("min_exposure_scale", default_value="0.55"),
        DeclareLaunchArgument("jpeg_quality", default_value="90"),
        DeclareLaunchArgument("timeout_sec", default_value="1.0"),
        DeclareLaunchArgument("retry_delay_ms", default_value="100"),
        DeclareLaunchArgument("cmd_timeout_sec", default_value="1.0"),
        DeclareLaunchArgument("control_period_ms", default_value="50"),
        DeclareLaunchArgument("control_retry_delay_ms", default_value="200"),
        DeclareLaunchArgument("stand_up_on_start", default_value="false"),
        DeclareLaunchArgument("max_linear_x", default_value="0.5"),
        DeclareLaunchArgument("max_linear_y", default_value="0.5"),
        DeclareLaunchArgument("max_angular_z", default_value="1.0"),'''

        # === Static Transforms ===
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=['0.3', '0', '0.4', '0', '0', '0', 'base_link', 'camera_link']
        ),
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=['0.2', '0', '0.3', '0', '0', '0', 'base_link', 'lidar_link']
        ),

        # === Video Publisher ===
        Node(
            package='go2_video_publisher',
            executable='go2_video_publisher_node',
            output='screen',
            parameters=[{
                "network_interface": "eth0",
                "publish_raw": True,
                "publish_compressed": True,
                "jpeg_quality": 50,
                "qos_reliability": "reliable"
            }]
        ),

        # === Cmd Vel Bridge (FIXED) ===
        Node(
            package='go2_video_publisher',
            executable='go2_cmd_vel_node',
            name='go2_cmd_vel_bridge',
            output='screen',
            parameters=[
                {
                    "cmd_topic": "cmd_vel",
                    "network_interface": "eth0",
                }
            ]
        ),

        # === Odom to TF ===
        Node(
            package='dog_bringup',
            executable='odom_to_tf',
            output='screen'
        ),
    ])