import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, IfElseSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_bringup = get_package_share_directory('robot_bringup')
    pkg_description = get_package_share_directory('robot_description')
    pkg_ros_gz_sim = get_package_share_directory('ros_gz_sim')

    xacro_path = os.path.join(pkg_description, 'urdf', 'robocar.urdf.xacro')
    robot_desc = ParameterValue(Command(['xacro ', xacro_path]), value_type=str)

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_ros_gz_sim, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': LaunchConfiguration('gz_args')}.items(),
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='both',
        parameters=[
            {'robot_description': robot_desc},
            {'use_sim_time': True},
        ],
    )

    spawn_robocar = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name', 'robocar',
            '-topic', 'robot_description',
            '-x', LaunchConfiguration('spawn_x'),
            '-y', LaunchConfiguration('spawn_y'),
            '-z', '0.043',
            '-Y', LaunchConfiguration('spawn_yaw'),
        ],
        output='screen',
    )

    reduce_clock = LaunchConfiguration('reduce_clock')
    relay = ExecuteProcess(
        cmd=[os.path.join(pkg_bringup, 'scripts', 'clock_relay.py')],
        condition=IfCondition(reduce_clock), output='screen',
    )
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        remappings=[('/clock', IfElseSubstitution(
            reduce_clock, if_value='/gazebo/raw_clock', else_value='/clock'))],
        parameters=[{
            'config_file': os.path.join(pkg_bringup, 'config', 'robocar_bridge.yaml'),
            'qos_overrides./tf_static.publisher.durability': 'transient_local',
            'use_sim_time': True,
        }],
        output='screen',
    )

    cmd_vel_adapter = Node(
        package='referee_console',
        executable='cmd_vel_adapter',
        name='cmd_vel_adapter',
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', os.path.join(pkg_bringup, 'config', 'autorace_2026.rviz')],
        condition=IfCondition(LaunchConfiguration('rviz')),
        parameters=[{'use_sim_time': True}],
    )

    follow_robocar = ExecuteProcess(
        cmd=[os.path.join(pkg_bringup, 'scripts', 'follow_robocar.py')],
        output='screen',
        condition=IfCondition(LaunchConfiguration('chase_camera')),
    )

    return LaunchDescription([
        DeclareLaunchArgument('reduce_clock', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='true', description='Open RViz2.'),
        DeclareLaunchArgument('chase_camera', default_value='true'),
        DeclareLaunchArgument('spawn_x', default_value='-1.42'),
        DeclareLaunchArgument('spawn_y', default_value='-1.74'),
        DeclareLaunchArgument('spawn_yaw', default_value='0.0'),
        DeclareLaunchArgument(
            'gz_args',
            default_value='-r autorace_2026.sdf',
            description='Arguments passed to gz sim.',
        ),
        gz_sim,
        relay,
        bridge,
        robot_state_publisher,
        cmd_vel_adapter,
        rviz,
        TimerAction(period=1.0, actions=[spawn_robocar]),
        TimerAction(period=2.0, actions=[follow_robocar]),
    ])
