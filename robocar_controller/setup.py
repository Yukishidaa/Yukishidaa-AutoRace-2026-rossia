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
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='AutoRace team',
    maintainer_email='student@example.com',
    description='Baseline camera lane follower and safety stop for AutoRace 2026.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'lane_follower = robocar_controller.lane_follower:main',
        ],
    },
)
