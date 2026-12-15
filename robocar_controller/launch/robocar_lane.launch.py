from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'camera_timeout_s',
            default_value='0.4',
            description='Stop if no camera frame arrives within this many seconds.',
        ),
        DeclareLaunchArgument(
            'lookahead_m',
            default_value='0.28',
            description='Distance to the target point on the detected lane center.',
        ),
        DeclareLaunchArgument(
            'wait_for_green',
            default_value='false',
            description='Hold at the start until the camera confirms green.',
        ),
        DeclareLaunchArgument('cmd_vel_topic', default_value='/cmd_vel'),
        DeclareLaunchArgument(
            'white_value_min',
            default_value='170',
            description='Minimum HSV brightness for white lane paint (0–255).',
        ),
        Node(
            package='robocar_controller',
            executable='lane_follower',
            name='lane_follower',
            output='screen',
            remappings=[('/cmd_vel', LaunchConfiguration('cmd_vel_topic'))],
            parameters=[{
                'use_sim_time': True,
                'max_speed': 0.12,
                'min_turn_speed': 0.06,
                'max_angular_speed': 0.8,
                'lookahead_m': LaunchConfiguration('lookahead_m'),
                'max_angular_acceleration': 1.6,
                'camera_timeout_s': LaunchConfiguration('camera_timeout_s'),
                'white_value_min': ParameterValue(LaunchConfiguration('white_value_min'), value_type=int),
                'wait_for_green': ParameterValue(LaunchConfiguration('wait_for_green'), value_type=bool),
            }],
        ),
    ])
