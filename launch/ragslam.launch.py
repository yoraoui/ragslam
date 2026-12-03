"""Launch RAGS-SLAM against a running TurtleBot 4.

  ros2 launch ragslam ragslam.launch.py                       # stereo depth, session 'default'
  ros2 launch ragslam ragslam.launch.py session:=lab rviz:=true
  ros2 launch ragslam ragslam.launch.py depth_topic:=''       # monocular depth + lidar scale
  ros2 launch ragslam ragslam.launch.py navigate:=true nav_frame:=map   # with Nav2 running

Run it from a shell where the 'ragslam' venv is activated (see README), so the node
uses the venv's torch/transformers.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration as LC
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('ragslam')
    args = [
        DeclareLaunchArgument('config', default_value=os.path.join(share, 'config', 'turtlebot4.yaml')),
        DeclareLaunchArgument('session', default_value='turtlebot'),
        DeclareLaunchArgument('rgb_topic', default_value='/oakd/rgb/preview/image_raw/compressed'),
        DeclareLaunchArgument('depth_topic', default_value='/oakd/stereo/image_raw/compressedDepth'),
        DeclareLaunchArgument('rgb_intrinsics', default_value='center_crop_from_depth'),
        DeclareLaunchArgument('navigate', default_value='false'),
        DeclareLaunchArgument('nav_frame', default_value='map'),
        DeclareLaunchArgument('rviz', default_value='false'),
    ]
    node = Node(
        package='ragslam', executable='ragslam_node', name='ragslam', output='screen',
        sigterm_timeout='30',      # time to save the map on Ctrl-C before launch escalates
        parameters=[{
            'config': LC('config'), 'session': LC('session'),
            'rgb_topic': LC('rgb_topic'), 'depth_topic': LC('depth_topic'),
            'rgb_intrinsics': LC('rgb_intrinsics'),
            'navigate': LC('navigate'), 'nav_frame': LC('nav_frame'),
        }],
        # use the interpreter of the current shell (the activated venv)
        prefix=os.path.join(os.environ['VIRTUAL_ENV'], 'bin', 'python') if os.environ.get('VIRTUAL_ENV') else None,
    )
    rviz = Node(package='rviz2', executable='rviz2', name='ragslam_rviz', output='log',
                arguments=['-d', os.path.join(share, 'rviz', 'ragslam.rviz')],
                condition=IfCondition(LC('rviz')))
    return LaunchDescription(args + [node, rviz])
