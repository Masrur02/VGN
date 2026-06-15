from setuptools import setup, find_packages
from glob import glob

package_name = 'dog_bringup'

setup(
    name=package_name,
    version='0.0.0',

    packages=find_packages(),   # 🔥 IMPORTANT CHANGE

    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),

        ('share/' + package_name, ['package.xml']),

        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],

    install_requires=['setuptools'],
    zip_safe=True,

    maintainer='unitree',
    maintainer_email='unitree@todo.todo',

    description='Dog bringup (camera + tf only)',
    license='TODO',

    tests_require=['pytest'],

    entry_points={
        'console_scripts': [
            'odom_to_tf = dog_bringup.odom2tf:main',
        ],
    },
)







