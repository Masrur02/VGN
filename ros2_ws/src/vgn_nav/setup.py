from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'vgn_nav'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        (
            'share/ament_index/resource_index/packages',
            ['resource/' + package_name]
        ),
        (
            'share/' + package_name,
            ['package.xml']
        ),
        (
            os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')
        ),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='soicroot',
    maintainer_email='almasrurkhan@gmail.com',
    description='VGN ROS2 navigation package',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'planner_node = vgn_nav.planner_node:main',
            'controller_node = vgn_nav.controller_node:main',
            'reset_localization = vgn_nav.reset_localization:main',
        ],
    },
)