"""ROS 2 (rclpy) wrappers around the bevfusion core library.

Nodes (see launch/bev_fusion.launch.py):
  lidar_bev_node   /lidar/points (PointCloud2)            -> /bev/lidar_features (Image 32FC5), /bev/lidar_detections
  radar_bev_node   /radar/points (PointCloud2 x,y,z,v_r,rcs,snr) + /odom -> /bev/radar_features, /bev/radar_detections
  camera_bev_node  /camera/detections_2d (vision_msgs/Detection2DArray) + /camera/camera_info
                                                          -> /bev/camera_features, /bev/camera_detections
  bev_fusion_node  ApproximateTimeSynchronizer over the three detection topics -> /bev/detections
  tracker_node     /bev/detections + /odom                 -> /tracked_objects

Detections travel as vision_msgs/Detection3DArray: class and score in results[0], the 2x2 BEV
position covariance in results[0].pose.covariance, and (when radar velocity exists) a second
hypothesis results[1] whose class_id is "v:<vx>:<vy>". A custom msg would be cleaner for production.

Extrinsics come from /tf_static (base_link -> {camera,lidar,radar}_link); the YAML
config is the fallback. NOTE: written against ROS 2 Humble APIs; not executed in
the environment where the offline results were produced (no ROS 2 installed there).
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, Image
from sensor_msgs_py import point_cloud2
from nav_msgs.msg import Odometry
from vision_msgs.msg import Detection3DArray, Detection3D, ObjectHypothesisWithPose, Detection2DArray
from message_filters import Subscriber, ApproximateTimeSynchronizer

from bevfusion import load_config
from bevfusion.bev import (BEVGrid, lidar_to_base, lidar_bev, radar_to_base, radar_bev,
                           CameraBEVProjector, camera_bev)
from bevfusion.detectors import lidar_detect, radar_detect, camera_detect
from bevfusion.fusion import late_fusion
from bevfusion.tracker import MultiObjectTracker, to_odom
from bevfusion.geometry import extrinsic_T


def _stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def _pack(dets, header, id_key=None):
    arr = Detection3DArray()
    arr.header = header
    arr.header.frame_id = "base_link" if id_key is None else "odom"
    for d in dets:
        m = Detection3D()
        m.header = arr.header
        m.bbox.center.position.x, m.bbox.center.position.y, m.bbox.center.position.z = d["x"], d["y"], d["z"]
        m.bbox.center.orientation.z, m.bbox.center.orientation.w = np.sin(d["yaw"] / 2), np.cos(d["yaw"] / 2)
        m.bbox.size.x, m.bbox.size.y, m.bbox.size.z = d["l"], d["w"], d["h"]
        h = ObjectHypothesisWithPose()
        h.hypothesis.class_id, h.hypothesis.score = d["cls"], float(d["score"])
        h.pose.covariance[0], h.pose.covariance[1] = d["cov"][0, 0], d["cov"][0, 1]
        h.pose.covariance[6], h.pose.covariance[7] = d["cov"][1, 0], d["cov"][1, 1]
        m.results.append(h)
        if d.get("vel") is not None:
            hv = ObjectHypothesisWithPose()
            hv.hypothesis.class_id, hv.hypothesis.score = f"v:{d['vel'][0]:.3f}:{d['vel'][1]:.3f}", 1.0
            m.results.append(hv)
        if id_key:
            m.id = str(d[id_key])
        arr.detections.append(m)
    return arr


def _unpack(arr, sensor, priors):
    out = []
    for m in arr.detections:
        h = m.results[0]
        c = h.pose.covariance
        q = m.bbox.center.orientation
        d = dict(sensor=sensor, x=m.bbox.center.position.x, y=m.bbox.center.position.y,
                 z=m.bbox.center.position.z, l=m.bbox.size.x, w=m.bbox.size.y, h=m.bbox.size.z,
                 yaw=2 * np.arctan2(q.z, q.w), yaw_valid=sensor == "lidar", cls=h.hypothesis.class_id,
                 score=h.hypothesis.score, cov=np.array([[c[0], c[1]], [c[6], c[7]]]), vel=None, vel_cov=None)
        if len(m.results) > 1 and m.results[1].hypothesis.class_id.startswith("v:"):
            _, vx, vy = m.results[1].hypothesis.class_id.split(":")
            d["vel"] = np.array([float(vx), float(vy)])
            d["vel_cov"] = np.diag([0.05, 4.0])
        out.append(d)
    return out


def _feature_image(F, header):
    img = Image()
    img.header = header
    img.height, img.width = F.shape[1], F.shape[2]
    img.encoding = f"32FC{F.shape[0]}"
    img.step = 4 * F.shape[0] * F.shape[2]
    img.data = np.ascontiguousarray(F.transpose(1, 2, 0), np.float32).tobytes()
    return img


class LidarBEVNode(Node):
    def __init__(self):
        super().__init__("lidar_bev_node")
        self.cfg = load_config(self.declare_parameter("config", "").value or None)
        self.grid = BEVGrid(self.cfg["bev"])
        self.origin = extrinsic_T(self.cfg["sensors"]["lidar"]["extrinsic"])[:3, 3]
        self.create_subscription(PointCloud2, "/lidar/points", self.cb, qos_profile_sensor_data)
        self.pub_f = self.create_publisher(Image, "/bev/lidar_features", 2)
        self.pub_d = self.create_publisher(Detection3DArray, "/bev/lidar_detections", 10)

    def cb(self, msg):
        pts = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z", "intensity"))
        P = lidar_to_base(pts, self.cfg)
        self.pub_f.publish(_feature_image(lidar_bev(P, self.grid, self.cfg), msg.header))
        self.pub_d.publish(_pack(lidar_detect(P, self.grid, self.cfg, self.origin), msg.header))


class RadarBEVNode(Node):
    def __init__(self):
        super().__init__("radar_bev_node")
        self.cfg = load_config(self.declare_parameter("config", "").value or None)
        self.grid = BEVGrid(self.cfg["bev"])
        self.origin = extrinsic_T(self.cfg["sensors"]["radar"]["extrinsic"])[:3, 3]
        self.ego_vel = np.zeros(2)
        self.create_subscription(Odometry, "/odom", self.odom_cb, 10)
        self.create_subscription(PointCloud2, "/radar/points", self.cb, qos_profile_sensor_data)
        self.pub_f = self.create_publisher(Image, "/bev/radar_features", 2)
        self.pub_d = self.create_publisher(Detection3DArray, "/bev/radar_detections", 10)

    def odom_cb(self, msg):
        self.ego_vel = np.array([msg.twist.twist.linear.x, msg.twist.twist.linear.y])

    def cb(self, msg):
        pts = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z", "v_r", "rcs", "snr"))
        R = radar_to_base(pts, self.ego_vel, self.cfg)
        self.pub_f.publish(_feature_image(radar_bev(R, self.grid), msg.header))
        self.pub_d.publish(_pack(radar_detect(R, self.cfg, self.origin), msg.header))


class CameraBEVNode(Node):
    """Consumes 2D detections from any YOLO node (e.g. yolo_ros) and lifts them to BEV."""

    def __init__(self):
        super().__init__("camera_bev_node")
        self.cfg = load_config(self.declare_parameter("config", "").value or None)
        self.grid = BEVGrid(self.cfg["bev"])
        self.proj = CameraBEVProjector(self.cfg)
        self.create_subscription(Detection2DArray, "/camera/detections_2d", self.cb, 10)
        self.pub_f = self.create_publisher(Image, "/bev/camera_features", 2)
        self.pub_d = self.create_publisher(Detection3DArray, "/bev/camera_detections", 10)

    def cb(self, msg):
        dets = []
        for d in msg.detections:
            b = d.bbox
            cx, cy = b.center.position.x, b.center.position.y
            dets.append(dict(box=np.array([cx - b.size_x / 2, cy - b.size_y / 2, cx + b.size_x / 2, cy + b.size_y / 2]),
                             cls=d.results[0].hypothesis.class_id, score=d.results[0].hypothesis.score))
        cb = self.proj.project([d for d in dets if d["cls"] in self.cfg["classes"]])
        self.pub_f.publish(_feature_image(camera_bev(cb, self.grid, self.cfg["classes"]), msg.header))
        self.pub_d.publish(_pack(camera_detect(cb, self.cfg), msg.header))


class BEVFusionNode(Node):
    def __init__(self):
        super().__init__("bev_fusion_node")
        self.cfg = load_config(self.declare_parameter("config", "").value or None)
        self.sensors = tuple(self.declare_parameter("sensors", ["camera", "lidar", "radar"]).value)
        subs = [Subscriber(self, Detection3DArray, f"/bev/{s}_detections") for s in self.sensors]
        self.sync = ApproximateTimeSynchronizer(subs, queue_size=10, slop=self.cfg["sync"]["tolerance_s"])
        self.sync.registerCallback(self.cb)
        self.pub = self.create_publisher(Detection3DArray, "/bev/detections", 10)

    def cb(self, *msgs):
        pri = self.cfg["class_priors"]
        dets = {s: _unpack(m, s, pri) for s, m in zip(self.sensors, msgs)}
        self.pub.publish(_pack(late_fusion(dets, self.sensors, self.cfg), msgs[0].header))


class TrackerNode(Node):
    def __init__(self):
        super().__init__("tracker_node")
        self.cfg = load_config(self.declare_parameter("config", "").value or None)
        self.trk = MultiObjectTracker(self.cfg)
        self.ego = dict(x=0.0, y=0.0, yaw=0.0)
        self.create_subscription(Odometry, "/odom", self.odom_cb, 10)
        self.create_subscription(Detection3DArray, "/bev/detections", self.cb, 10)
        self.pub = self.create_publisher(Detection3DArray, "/tracked_objects", 10)

    def odom_cb(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.ego = dict(x=p.x, y=p.y, yaw=2 * np.arctan2(q.z, q.w))

    def cb(self, msg):
        dets = [to_odom(d, self.ego) for d in _unpack(msg, "fused", self.cfg["class_priors"])]
        for d in dets:
            d["yaw_valid"] = True
        tracks = self.trk.step(dets, _stamp(msg))
        for t in tracks:
            t["cov"] = np.eye(2) * 0.1
        self.pub.publish(_pack(tracks, msg.header, id_key="track_id"))


def _spin(cls):
    rclpy.init()
    n = cls()
    try:
        rclpy.spin(n)
    finally:
        n.destroy_node()
        rclpy.shutdown()


def lidar_main(): _spin(LidarBEVNode)
def radar_main(): _spin(RadarBEVNode)
def camera_main(): _spin(CameraBEVNode)
def fusion_main(): _spin(BEVFusionNode)
def tracker_main(): _spin(TrackerNode)
