from pathlib import Path

from ament_index_python.packages import PackageNotFoundError, get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EqualsSubstitution, IfElseSubstitution, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import yaml


def selected_controller(context):
    controller = LaunchConfiguration('controller').perform(context)
    share = Path(get_package_share_directory('robocar_controller'))
    enable_mppi = controller == 'mppi'
    profile = LaunchConfiguration('motion_profile').perform(context)
    cruise = profile in ('cruise', 'smooth', 'steady', 'flow', 'fast')
    if cruise and (not enable_mppi or LaunchConfiguration('reference_mode').perform(context) != 'local_road'):
        raise RuntimeError('cruise requires MPPI with local_road')
    if cruise and LaunchConfiguration('params_file').perform(context):
        raise RuntimeError('cruise requires the bundled MPPI parameters')
    options = LaunchConfiguration('params_file').perform(context)
    params = options or str(share / 'config' / 'mppi.yaml')
    with open(params, encoding='utf-8') as config:
        costmap = yaml.safe_load(config)['local_costmap']['local_costmap']['ros__parameters']
    wait = ParameterValue(LaunchConfiguration('wait_for_green'), value_type=bool)
    sim = {'use_sim_time': True}
    reliable = ParameterValue(LaunchConfiguration('reliable_images'), value_type=bool)
    candidate = '/robocar/mppi/candidate_cmd_vel'
    if enable_mppi:
        for package in ('nav2_controller', 'nav2_mppi_controller', 'nav2_lifecycle_manager', 'nav2_msgs'):
            try:
                get_package_prefix(package)
            except PackageNotFoundError as error:
                raise RuntimeError(f'MPPI requires {package} from the ROS 2 Lyrical Nav2 packages') from error
        parameters = [params]
        if cruise:
            parameters.append(str(share / 'config' / 'cruise.yaml'))
        if profile in ('smooth', 'steady', 'flow', 'fast'):
            parameters.append(str(share / 'config' / 'smooth.yaml'))
        if profile in ('flow', 'fast'):
            parameters.append(str(share / 'config' / 'flow.yaml'))
        if profile == 'fast':
            parameters.append({'MPPI.vx_max': 0.22, 'MPPI.iteration_count': 2,
                               'MPPI.vx_std': 0.08})
        nodes = [
            Node(package='nav2_controller', executable='controller_server', name='controller_server',
                 output='screen', parameters=parameters,
                 remappings=[('cmd_vel', candidate)]),
            Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='mppi_lifecycle',
                 output='screen', parameters=[sim, {'autostart': True, 'node_names': ['controller_server']}]),
        ]
    else:
        if LaunchConfiguration('reference_mode').perform(context) != 'camera':
            raise RuntimeError('Pure Pursuit requires camera mode')
        nodes = [IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(share / 'launch' / 'robocar_lane.launch.py')),
            launch_arguments={
                'camera_timeout_s': LaunchConfiguration('camera_timeout_s'),
                'wait_for_green': LaunchConfiguration('wait_for_green'),
                'white_value_min': LaunchConfiguration('white_value_min'),
                'cmd_vel_topic': candidate,
            }.items(),
        )]
    return nodes + [
        Node(package='robocar_controller', executable='mppi_reference', output='screen', parameters=[sim, {
            'follow_path_enabled': enable_mppi,
            'reliable_images': reliable,
            'reference_mode': LaunchConfiguration('reference_mode'),
            'fixture_route': ParameterValue(LaunchConfiguration('fixture_route'), value_type=str),
            'fixture_width': ParameterValue(LaunchConfiguration('fixture_width'), value_type=float),
            'grid_resolution': float(costmap['resolution']),
            'image_timeout': ParameterValue(LaunchConfiguration('camera_timeout_s'), value_type=float),
            'white_value_min': ParameterValue(LaunchConfiguration('white_value_min'), value_type=int),
        }]),
        Node(package='robocar_controller', executable='mppi_guard', output='screen', parameters=[sim, {
            'footprint': costmap['footprint'],
            'require_planning_hold': enable_mppi,
            'cruise': cruise,
            'steady_motion': profile in ('steady', 'flow', 'fast'),
            'flow_motion': profile in ('flow', 'fast'),
            'fast_motion': profile == 'fast',
            'max_linear': 0.22 if profile == 'fast' else (0.18 if cruise else 0.12),
        }]),
        Node(package='robocar_controller', executable='mppi_mission', output='screen', parameters=[sim, {
            'wait_for_green': wait,
            'reliable_images': reliable,
            'fast_approach': profile == 'fast',
            'auto_gate': ParameterValue(LaunchConfiguration('auto_gate'), value_type=bool),
            'auto_finish': ParameterValue(LaunchConfiguration('auto_finish'), value_type=bool),
            'start_with_gate_hold': ParameterValue(LaunchConfiguration('start_with_gate_hold'), value_type=bool),
        }]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('controller', default_value='pure_pursuit', choices=['pure_pursuit', 'mppi']),
        DeclareLaunchArgument('wait_for_green', default_value='true'),
        DeclareLaunchArgument('reliable_images', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('auto_gate', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('auto_finish', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('start_with_gate_hold', default_value='false'),
        DeclareLaunchArgument('camera_timeout_s', default_value='0.4'),
        DeclareLaunchArgument('white_value_min', default_value='170'),
        DeclareLaunchArgument('reference_mode', default_value='camera', choices=['camera', 'unet', 'local_road', 'fixture']),
        DeclareLaunchArgument('fixture_route', default_value='[]', description='Test-only path in odom as JSON [[x,y],...]'),
        DeclareLaunchArgument('fixture_width', default_value='0.65'),
        DeclareLaunchArgument('params_file', default_value='', description='Override the bundled MPPI YAML'),
        DeclareLaunchArgument(
            'motion_profile',
            default_value=IfElseSubstitution(
                EqualsSubstitution(LaunchConfiguration('reference_mode'), 'local_road'),
                IfElseSubstitution(EqualsSubstitution(LaunchConfiguration('params_file'), ''),
                                   'fast', 'baseline'),
                'baseline'),
            choices=['baseline', 'cruise', 'smooth', 'steady', 'flow', 'fast']),
        OpaqueFunction(function=selected_controller),
    ])
