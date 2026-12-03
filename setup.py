from glob import glob

from setuptools import find_packages, setup

package_name = 'ragslam'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md', 'requirements.txt']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
        ('share/' + package_name + '/scripts', glob('scripts/*.sh')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Younes Raoui',
    description='RAGS-SLAM for TurtleBot 4',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'ragslam_node = ragslam.nodes.ragslam_node:main',
            'ask = ragslam.nodes.ask:main',
            'ragslam_offline = ragslam.eval.run_offline:main',
        ],
    },
)
