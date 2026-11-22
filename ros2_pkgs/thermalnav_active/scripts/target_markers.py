"""RViz target locations in odom; display state never changes target evidence."""
import math
import numpy as np
from visualization_msgs.msg import Marker, MarkerArray


class TargetMarkers:
    def __init__(self):
        self.ids = {}
        self.visible = set()

    def build(self, targets, now, stamp, reliable_sigma=.8, fresh_seconds=60., retention_seconds=300.):
        output = MarkerArray()
        visible = set()
        for target in targets:
            position = target.get('position')
            covariance = target.get('covariance')
            measured = target.get('last_position_stamp')
            if position is None or covariance is None or measured is None:
                continue
            age = now - measured
            p, cov = np.asarray(position, float), np.asarray(covariance, float)
            if p.shape != (3,) or cov.shape != (3, 3) or not np.isfinite(p).all() or not np.isfinite(cov).all():
                continue
            if not 0 <= age <= retention_seconds or np.linalg.eigvalsh(cov).min() < -1e-8:
                continue
            sigma = math.sqrt(max(0., float(np.linalg.eigvalsh(cov).max())))
            reliable = target.get('state') == 'localized_candidate' and sigma < reliable_sigma
            historical = age > fresh_seconds
            # Reliability survives leaving the view. Age changes presentation,
            # never detector/association/planning evidence or human confirmation.
            rgb = (0., 1., 0.) if reliable else (1., 1., 0.)
            key = target['target_id']
            if key not in self.ids:
                self.ids[key] = len(self.ids)
            marker_id = self.ids[key]
            visible.add(marker_id)

            def marker(namespace, kind):
                m = Marker()
                m.header.frame_id = 'odom'
                m.header.stamp = stamp
                m.ns, m.id, m.type, m.action = namespace, marker_id, kind, Marker.ADD
                m.pose.orientation.w = 1.
                m.color.r, m.color.g, m.color.b, m.color.a = *rgb, .55 if historical else 1.
                m.lifetime.sec = 3
                return m

            dot = marker('thermal_target_position', Marker.SPHERE)
            dot.pose.position.x, dot.pose.position.y, dot.pose.position.z = map(float, p)
            dot.scale.x = dot.scale.y = dot.scale.z = .24
            output.markers.append(dot)
            text = marker('thermal_target_label', Marker.TEXT_VIEW_FACING)
            text.pose.position.x, text.pose.position.y, text.pose.position.z = float(p[0]), float(p[1]), float(p[2]+.45)
            text.scale.z = .19
            state = 'localized' if reliable else 'uncertain'
            if historical:state += f' history ({age:.0f}s)'
            text.text = f"{key} {state}\n({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"
            output.markers.append(text)
            # Explicitly remove an outline left by an older running version.
            outline = marker('thermal_target_uncertainty', Marker.LINE_STRIP)
            outline.action = Marker.DELETE
            output.markers.append(outline)
        for old in self.visible - visible:
            for namespace in ('thermal_target_position', 'thermal_target_label', 'thermal_target_uncertainty'):
                m = Marker()
                m.header.frame_id, m.header.stamp = 'odom', stamp
                m.ns, m.id, m.action = namespace, old, Marker.DELETE
                output.markers.append(m)
        self.visible = visible
        return output
