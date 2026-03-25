import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    package_share_dir = get_package_share_directory("paligemma")
    main_param_path = os.path.join(package_share_dir, "config", "main_params.yaml")

    params_file = LaunchConfiguration("params_file")
    declare_params_file = DeclareLaunchArgument(
        "params_file",
        default_value=main_param_path,
        description="Path to parameter file for paligemma_caption_node",
    )

    paligemma_caption_node = Node(
        package="paligemma",
        executable="paligemma_caption_node",
        name="paligemma_caption_node",
        output="screen",
        parameters=[params_file],
    )

    launch_description = LaunchDescription()
    launch_description.add_entity(declare_params_file)
    launch_description.add_entity(paligemma_caption_node)
    return launch_description
