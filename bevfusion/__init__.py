"""Multi-modal Camera-LiDAR-Radar BEV sensor fusion."""
from .config import load_config

SENSORS = ("camera", "lidar", "radar")
__all__ = ["load_config", "SENSORS"]
