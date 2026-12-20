from glob import glob
from setuptools import setup

package_name = 'robocar_controller'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='AutoRace team',
    maintainer_email='student@example.com',
    description='AutoRace 2026 navigation with Pure Pursuit, Nav2 MPPI, camera missions and braking guard.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'lane_follower = robocar_controller.lane_follower:main',
            'mppi_reference = robocar_controller.mppi_reference:main',
            'mppi_guard = robocar_controller.mppi_safety:guard_main',
            'mppi_mission = robocar_controller.mppi_safety:mission_main',
        ],
    },
)
