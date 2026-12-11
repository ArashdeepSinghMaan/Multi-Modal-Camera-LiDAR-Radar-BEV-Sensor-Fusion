from setuptools import setup

setup(
    name="bev_fusion_ros",
    version="0.1.0",
    packages=["bev_fusion_ros"],
    data_files=[("share/ament_index/resource_index/packages", ["resource/bev_fusion_ros"]),
                ("share/bev_fusion_ros", ["package.xml"]),
                ("share/bev_fusion_ros/launch", ["launch/bev_fusion.launch.py"])],
    install_requires=["setuptools", "numpy", "scipy", "scikit-learn", "pyyaml"],
    entry_points={"console_scripts": [
        "lidar_bev_node = bev_fusion_ros.nodes:lidar_main",
        "radar_bev_node = bev_fusion_ros.nodes:radar_main",
        "camera_bev_node = bev_fusion_ros.nodes:camera_main",
        "bev_fusion_node = bev_fusion_ros.nodes:fusion_main",
        "tracker_node = bev_fusion_ros.nodes:tracker_main",
    ]},
)
