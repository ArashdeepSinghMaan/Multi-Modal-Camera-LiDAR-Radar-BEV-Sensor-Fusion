"""Launch the BEV fusion stack. Static TFs publish base_link -> sensor extrinsics (match config/default.yaml)."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cfg = LaunchConfiguration("config")
    sensors = LaunchConfiguration("sensors")
    tf = lambda child, xyz: Node(package="tf2_ros", executable="static_transform_publisher",
                                 arguments=["--x", xyz[0], "--y", xyz[1], "--z", xyz[2],
                                            "--frame-id", "base_link", "--child-frame-id", child])
    p = [{"config": cfg}]
    return LaunchDescription([
        DeclareLaunchArgument("config", default_value=""),
        DeclareLaunchArgument("sensors", default_value="['camera','lidar','radar']"),
        tf("camera_link", ("1.6", "0.0", "1.5")),
        tf("lidar_link", ("1.0", "0.0", "1.9")),
        tf("radar_link", ("3.7", "0.0", "0.5")),
        Node(package="bev_fusion_ros", executable="lidar_bev_node", parameters=p),
        Node(package="bev_fusion_ros", executable="radar_bev_node", parameters=p),
        Node(package="bev_fusion_ros", executable="camera_bev_node", parameters=p),
        Node(package="bev_fusion_ros", executable="bev_fusion_node", parameters=p + [{"sensors": sensors}]),
        Node(package="bev_fusion_ros", executable="tracker_node", parameters=p),
    ])
