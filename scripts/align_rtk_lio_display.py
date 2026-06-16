#!/usr/bin/env python3
import math
from collections import deque

import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from sensor_msgs.msg import NavSatFix, NavSatStatus


WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3


def lla_to_ecef(lat_deg, lon_deg, alt):
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lon = math.sin(lon)
    cos_lon = math.cos(lon)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (n + alt) * cos_lat * cos_lon
    y = (n + alt) * cos_lat * sin_lon
    z = (n * (1.0 - WGS84_E2) + alt) * sin_lat
    return x, y, z


def ecef_to_enu(x, y, z, origin):
    ox, oy, oz, lat0, lon0 = origin
    dx = x - ox
    dy = y - oy
    dz = z - oz
    sin_lat = math.sin(lat0)
    cos_lat = math.cos(lat0)
    sin_lon = math.sin(lon0)
    cos_lon = math.cos(lon0)
    east = -sin_lon * dx + cos_lon * dy
    north = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz
    up = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz
    return east, north, up


def dist2d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class RtkLioDisplayAligner:
    def __init__(self):
        self.lio_topic = rospy.get_param("~lio_path_topic", "/path")
        self.gps_topic = rospy.get_param("~gps_topic", "/gps/fix")
        self.frame_id = rospy.get_param("~frame_id", "camera_init")
        self.min_status = rospy.get_param("~min_status", 1)
        self.max_pair_dt = rospy.get_param("~max_pair_dt", 0.5)
        self.init_samples = rospy.get_param("~init_samples", 40)
        self.init_time = rospy.get_param("~init_time", 50.0)
        self.min_distance = rospy.get_param("~min_distance", 15.0)
        self.use_altitude = rospy.get_param("~use_altitude", False)
        self.continuous_update = rospy.get_param("~continuous_update", True)
        self.max_pairs = rospy.get_param("~max_pairs", 2000)
        self.max_fit_residual = rospy.get_param("~max_fit_residual", 8.0)
        self.min_inlier_ratio = rospy.get_param("~min_inlier_ratio", 0.5)

        self.origin = None
        self.lio_buffer = deque(maxlen=5000)
        self.pairs = []
        self.raw_gps_samples = []
        self.aligned = False
        self.yaw = 0.0
        self.tx = 0.0
        self.ty = 0.0
        self.tz = 0.0

        self.lio_display_pub = rospy.Publisher("/lio_path_display", Path, queue_size=1, latch=True)
        self.rtk_display_pub = rospy.Publisher("/rtk_path_display_aligned", Path, queue_size=1, latch=True)
        self.rtk_path_msg = Path()
        self.rtk_path_msg.header.frame_id = self.frame_id

        rospy.Subscriber(self.lio_topic, Path, self.lio_cb, queue_size=10)
        rospy.Subscriber(self.gps_topic, NavSatFix, self.gps_cb, queue_size=2000)

        rospy.loginfo("RTK/LIO display aligner: lio=%s gps=%s frame=%s",
                      self.lio_topic, self.gps_topic, self.frame_id)

    def lio_cb(self, msg):
        if not msg.poses:
            return

        display_msg = Path()
        display_msg.header.stamp = msg.header.stamp
        display_msg.header.frame_id = self.frame_id
        display_msg.poses = list(msg.poses)
        for pose in display_msg.poses:
            pose.header.frame_id = self.frame_id
        self.lio_display_pub.publish(display_msg)

        pose = msg.poses[-1]
        stamp = pose.header.stamp.to_sec()
        p = pose.pose.position
        self.lio_buffer.append((stamp, (p.x, p.y, p.z)))

    def gps_cb(self, msg):
        if msg.status.status < self.min_status:
            return
        if math.isnan(msg.latitude) or math.isnan(msg.longitude) or math.isnan(msg.altitude):
            return

        if self.origin is None:
            ox, oy, oz = lla_to_ecef(msg.latitude, msg.longitude, msg.altitude)
            self.origin = (ox, oy, oz, math.radians(msg.latitude), math.radians(msg.longitude))
            rospy.loginfo("RTK display origin initialized: lat=%.9f lon=%.9f alt=%.3f",
                          msg.latitude, msg.longitude, msg.altitude)
            return

        ecef = lla_to_ecef(msg.latitude, msg.longitude, msg.altitude)
        enu = ecef_to_enu(ecef[0], ecef[1], ecef[2], self.origin)
        if not self.use_altitude:
            enu = (enu[0], enu[1], 0.0)

        stamp = msg.header.stamp.to_sec()
        self.raw_gps_samples.append((stamp, enu))
        lio = self.find_lio_pose(stamp)
        if lio is not None:
            self.pairs.append((stamp, enu, lio))
            if len(self.pairs) > self.max_pairs:
                self.pairs = self.pairs[-self.max_pairs:]

        if not self.aligned:
            self.try_initialize()
        elif self.continuous_update:
            self.update_transform()

        if self.aligned:
            self.rebuild_and_publish_rtk_path()

    def find_lio_pose(self, stamp):
        if not self.lio_buffer:
            return None
        best = None
        best_dt = None
        for t, pose in reversed(self.lio_buffer):
            dt = abs(t - stamp)
            if best_dt is None or dt < best_dt:
                best_dt = dt
                best = pose
            if t < stamp - self.max_pair_dt:
                break
        if best_dt is None or best_dt > self.max_pair_dt:
            return None
        return best

    def try_initialize(self):
        if len(self.pairs) < self.init_samples:
            return
        elapsed = self.pairs[-1][0] - self.pairs[0][0]
        gps_disp = dist2d(self.pairs[0][1], self.pairs[-1][1])
        lio_disp = dist2d(self.pairs[0][2], self.pairs[-1][2])
        if elapsed < self.init_time or gps_disp < self.min_distance or lio_disp < self.min_distance:
            rospy.loginfo_throttle(
                1.0,
                "RTK display align waiting: samples=%d/%d time=%.1f/%.1f gps=%.2f/%.2f lio=%.2f/%.2f",
                len(self.pairs), self.init_samples, elapsed, self.init_time,
                gps_disp, self.min_distance, lio_disp, self.min_distance,
            )
            return

        self.yaw, self.tx, self.ty, self.tz, inliers = self.estimate_transform_robust(self.pairs)
        self.aligned = True
        rospy.loginfo("RTK display align ready: yaw=%.3f deg tx=%.3f ty=%.3f tz=%.3f pairs=%d inliers=%d",
                      math.degrees(self.yaw), self.tx, self.ty, self.tz, len(self.pairs), inliers)

    def update_transform(self):
        yaw, tx, ty, tz, inliers = self.estimate_transform_robust(self.pairs)
        if inliers < max(self.init_samples, int(len(self.pairs) * self.min_inlier_ratio)):
            rospy.logwarn_throttle(1.0, "RTK display align update skipped: inliers=%d pairs=%d",
                                   inliers, len(self.pairs))
            return
        self.yaw = yaw
        self.tx = tx
        self.ty = ty
        self.tz = tz
        rospy.loginfo_throttle(2.0, "RTK display align update: yaw=%.3f deg tx=%.3f ty=%.3f pairs=%d inliers=%d",
                               math.degrees(self.yaw), self.tx, self.ty, len(self.pairs), inliers)

    def estimate_transform_robust(self, pairs):
        yaw, tx, ty, tz = self.estimate_transform(pairs)
        inliers = []
        c = math.cos(yaw)
        s = math.sin(yaw)
        for pair in pairs:
            gps = pair[1]
            lio = pair[2]
            x = c * gps[0] - s * gps[1] + tx
            y = s * gps[0] + c * gps[1] + ty
            if math.hypot(x - lio[0], y - lio[1]) <= self.max_fit_residual:
                inliers.append(pair)

        if len(inliers) >= 3:
            yaw, tx, ty, tz = self.estimate_transform(inliers)
        return yaw, tx, ty, tz, len(inliers)

    def estimate_transform(self, pairs):
        n = float(len(pairs))
        gps_mean_x = sum(p[1][0] for p in pairs) / n
        gps_mean_y = sum(p[1][1] for p in pairs) / n
        lio_mean_x = sum(p[2][0] for p in pairs) / n
        lio_mean_y = sum(p[2][1] for p in pairs) / n
        lio_mean_z = sum(p[2][2] for p in pairs) / n

        a = 0.0
        b = 0.0
        for _, gps, lio in pairs:
            dx = gps[0] - gps_mean_x
            dy = gps[1] - gps_mean_y
            qx = lio[0] - lio_mean_x
            qy = lio[1] - lio_mean_y
            a += dx * qx + dy * qy
            b += dx * qy - dy * qx

        yaw = math.atan2(b, a)
        c = math.cos(yaw)
        s = math.sin(yaw)
        tx = lio_mean_x - (c * gps_mean_x - s * gps_mean_y)
        ty = lio_mean_y - (s * gps_mean_x + c * gps_mean_y)
        tz = lio_mean_z
        return yaw, tx, ty, tz

    def transform_gps(self, enu):
        c = math.cos(self.yaw)
        s = math.sin(self.yaw)
        x = c * enu[0] - s * enu[1] + self.tx
        y = s * enu[0] + c * enu[1] + self.ty
        z = enu[2] + self.tz if self.use_altitude else self.tz
        return x, y, z

    def rebuild_and_publish_rtk_path(self):
        path_msg = Path()
        path_msg.header.stamp = rospy.Time.now()
        path_msg.header.frame_id = self.frame_id
        for stamp, enu in self.raw_gps_samples:
            x, y, z = self.transform_gps(enu)
            pose = PoseStamped()
            pose.header.stamp = rospy.Time.from_sec(stamp)
            pose.header.frame_id = self.frame_id
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = z
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)
        self.rtk_display_pub.publish(path_msg)


if __name__ == "__main__":
    rospy.init_node("align_rtk_lio_display")
    RtkLioDisplayAligner()
    rospy.spin()
