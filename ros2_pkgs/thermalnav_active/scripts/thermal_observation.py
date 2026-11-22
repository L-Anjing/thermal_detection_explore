"""Thermal-only image validation and calibrated heading-frame camera views."""
import math
import numpy as np
from thermal_core import thermal_gray


def thermal_display(raw, encoding, cfg):
    if encoding not in ('mono16', '16UC1'):
        raise ValueError('coverage accepts native thermal L16 only')
    raw=np.asarray(raw)
    if raw.dtype.kind!='u' or raw.dtype.itemsize!=2 or raw.ndim!=2 or raw.size==0 or not np.isfinite(raw).all() or np.any(raw<=0):
        raise ValueError('invalid thermal temperature buffer')
    kelvin=raw.astype(np.float32)*cfg['kelvin_per_count']
    if np.any(kelvin<cfg.get('min_kelvin',250.)-.02) or np.any(kelvin>cfg.get('max_kelvin',350.)+.02):
        raise ValueError('thermal counts outside calibrated sensor temperature range')
    return thermal_gray(kelvin,cfg.get('display_low_kelvin',289.15),cfg.get('display_high_kelvin',311.15))


def heading_view(world_rotation, body_offset, body_rotation, K, width, height):
    """Keep measured body tilt when existing NBV replaces the heading yaw.

    Both offset and optical rotation are in the same heading frame, so no
    optical axes become BEV axes. Actual projections still use full image TF.
    """
    body_world=world_rotation@body_rotation.T
    yaw=math.atan2(body_world[1,0],body_world[0,0]);c,s=math.cos(yaw),math.sin(yaw)
    heading=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    tilt=heading.T@body_world
    return tilt@body_offset,tilt@body_rotation,K,width,height
