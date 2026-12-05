"""Motion input liveness is independent of delayed coverage projection commits."""
import math
import numpy as np
from rclpy.time import Time

def stamp(message):
    return message.header.stamp.sec+message.header.stamp.nanosec*1e-9

def valid_camera_input(node):
    """Newest decoded, synchronized, calibrated input with measured TF.

    The image queues contain only temperature-validated images. This does not
    observe any cell, confirm a LOOK, or certify a collision-free path.
    """
    if not all(node.images.values()):return None
    if node.monocular:pairs=[(m,) for m in node.images[0]]
    else:pairs=[(a,b) for a in node.images[0] for b in node.images[1] if abs(stamp(a)-stamp(b))<=.03]
    pairs.sort(key=lambda group:min(map(stamp,group)),reverse=True)
    for group in pairs:
        valid=True
        for i,image in enumerate(group):
            info=node.infos.get(i);K=np.asarray(info.k,float).reshape(3,3) if info is not None else None
            if (info is None or image.width!=info.width or image.height!=info.height or image.header.frame_id!=info.header.frame_id
                or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0):valid=False;break
            when=Time.from_msg(image.header.stamp)
            if not node.tf.can_transform(node.frame,image.header.frame_id,when) or not node.tf.can_transform(node.body,image.header.frame_id,when):valid=False;break
        if valid:return min(map(stamp,group))
    return None

def motion_camera_stamp(node,ros_now):
    """Retain the one-second bound, now on both camera input and geometry.

    Legacy mode keeps its original fused-pair gate. Leased control explicitly
    bounds committed geometry age instead of using projection delay as a proxy.
    """
    if not getattr(node,'command_lease',False):return node.last_pair
    camera=getattr(node,'last_thermal_input',-math.inf)
    geometry=node.grid.last_scan
    # /clock, TF and sensor callbacks are asynchronous. Preserve the original
    # symmetric one-second stamp bound; a small source lead is not stale data.
    if not (abs(ros_now-camera)<=1. and abs(ros_now-geometry)<=1.):return -math.inf
    return camera

def control_dt(previous,now):
    # ROS-time physics remains bounded even though watchdog feeding uses wall time.
    return max(0.,min(.2,now-previous)) if previous is not None else 0.
