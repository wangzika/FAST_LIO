#!/usr/bin/env python3
import rosbag
import numpy as np
import os
import sys

def euler_to_R(roll_deg, pitch_deg, yaw_deg):
    r = roll_deg * np.pi / 180.0
    p = pitch_deg * np.pi / 180.0
    y = yaw_deg * np.pi / 180.0
    Rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(r), -np.sin(r)],
        [0.0, np.sin(r), np.cos(r)]
    ])
    Ry = np.array([
        [np.cos(p), 0.0, np.sin(p)],
        [0.0, 1.0, 0.0],
        [-np.sin(p), 0.0, np.cos(p)]
    ])
    Rz = np.array([
        [np.cos(y), -np.sin(y), 0.0],
        [np.sin(y), np.cos(y), 0.0],
        [0.0, 0.0, 1.0]
    ])
    return np.dot(Rz, np.dot(Ry, Rx))

def llh_to_ecef(lat_deg, lon_deg, alt):
    lat = lat_deg * np.pi / 180.0
    lon = lon_deg * np.pi / 180.0
    a = 6378137.0
    f = 1.0 / 298.257223563
    b = a * (1.0 - f)
    e_sq = (a**2 - b**2) / a**2
    N = a / np.sqrt(1.0 - e_sq * np.sin(lat)**2)
    x = (N + alt) * np.cos(lat) * np.cos(lon)
    y = (N + alt) * np.cos(lat) * np.sin(lon)
    z = (N * (1.0 - e_sq) + alt) * np.sin(lat)
    return np.array([x, y, z])

def ecef_to_enu(ecef, ref_lat, ref_lon, ref_ecef):
    d = ecef - ref_ecef
    sin_lat = np.sin(ref_lat)
    cos_lat = np.cos(ref_lat)
    sin_lon = np.sin(ref_lon)
    cos_lon = np.cos(ref_lon)
    e = -sin_lon * d[0] + cos_lon * d[1]
    n = -sin_lat * cos_lon * d[0] - sin_lat * sin_lon * d[1] + cos_lat * d[2]
    u = cos_lat * cos_lon * d[0] + cos_lat * sin_lon * d[1] + sin_lat * d[2]
    return np.array([e, n, u])

def main():
    if len(sys.argv) < 3:
        print("Usage: python3 calibrate_yaw.py <bag_file_path> <mat_pre_log_path>")
        print("Example: python3 calibrate_yaw.py /home/ys/fastlio_ws/2026-06-12-17-49-16.bag /home/ys/fastlio_ws/src/FAST_LIO/Log/mat_pre.txt")
        sys.exit(1)

    bag_path = sys.argv[1]
    log_path = sys.argv[2]

    if not os.path.exists(bag_path):
        print(f"Error: Bag file {bag_path} does not exist")
        sys.exit(1)
    if not os.path.exists(log_path):
        print(f"Error: FAST-LIO log file {log_path} does not exist")
        sys.exit(1)

    # 1. Load VIO (LIO) trajectory from mat_pre.txt
    print("Loading VIO/LIO trajectory...")
    vio_pts = []
    vio_times = []
    grav_vec = None

    with open(log_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 25:
                continue
            t = float(parts[0])
            x = float(parts[4])
            y = float(parts[5])
            z = float(parts[6])
            vio_times.append(t)
            vio_pts.append([x, y, z])

            if grav_vec is None:
                gx = float(parts[22])
                gy = float(parts[23])
                gz = float(parts[24])
                if abs(gx) > 0.01 or abs(gy) > 0.01 or abs(gz) > 0.01:
                    grav_vec = np.array([gx, gy, gz])

    vio_times = np.array(vio_times)
    vio_pts = np.array(vio_pts)

    if grav_vec is None:
        print("Error: Gravity vector not found in log file")
        sys.exit(1)
    print(f"Gravity vector found: {grav_vec}")

    # 2. Align VIO with gravity (project to gravity-aligned horizontal plane)
    g_dir = -grav_vec / np.linalg.norm(grav_vec)
    v1 = np.array([0.0, 0.0, 1.0])
    v = np.cross(v1, g_dir)
    c = np.dot(v1, g_dir)
    R_align = np.identity(3)
    if np.abs(c + 1.0) > 1e-4:
        vx = np.array([
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0]
        ])
        R_align = np.identity(3) + vx + np.dot(vx, vx) * (1.0 - c) / (1.0 - c**2)
    else:
        R_align = -np.identity(3)

    vio_aligned = np.dot(vio_pts, R_align)

    # 3. Load RTK GPS from rosbag
    print("Loading GPS data from bag...")
    bag = rosbag.Bag(bag_path)
    gps_times = []
    gps_llh = []
    gps_statuses = []

    for topic, msg, t in bag.read_messages(topics=['/gps/fix']):
        if msg.status.status >= 0:
            gps_times.append(msg.header.stamp.to_sec())
            gps_llh.append([msg.latitude, msg.longitude, msg.altitude])
            gps_statuses.append(msg.status.status)

    bag.close()
    gps_times = np.array(gps_times)
    gps_llh = np.array(gps_llh)
    gps_statuses = np.array(gps_statuses)

    if len(gps_times) == 0:
        print("Error: No GPS messages found with status >= 0")
        sys.exit(1)

    # 4. Project GPS LLH to ENU relative to first message
    ref_lat = gps_llh[0, 0] * np.pi / 180.0
    ref_lon = gps_llh[0, 1] * np.pi / 180.0
    ref_ecef = llh_to_ecef(gps_llh[0, 0], gps_llh[0, 1], gps_llh[0, 2])

    gps_enu = []
    for i in range(len(gps_llh)):
        ecef = llh_to_ecef(gps_llh[i,0], gps_llh[i,1], gps_llh[i,2])
        enu = ecef_to_enu(ecef, ref_lat, ref_lon, ref_ecef)
        gps_enu.append(enu)
    gps_enu = np.array(gps_enu)

    # Use RTK-only for high accuracy yaw calculation
    rtk_mask = (gps_statuses == 2)
    gps_times_rtk = gps_times[rtk_mask]
    gps_enu_rtk = gps_enu[rtk_mask]

    if len(gps_times_rtk) < 10:
        print("Warning: Few RTK-fix points, falling back to all status>=0 GPS points")
        gps_times_rtk = gps_times
        gps_enu_rtk = gps_enu

    # 5. Extract first lidar time for sync
    print("Aligning timestamps...")
    bag = rosbag.Bag(bag_path)
    lidar_times = []
    for topic, msg, t in bag.read_messages(topics=['/livox/lidar']):
        lidar_times.append(msg.header.stamp.to_sec())
        break
    bag.close()
    lidar_start_time = lidar_times[0]
    vio_abs_times = vio_times + lidar_start_time

    # 6. Match GPS and VIO points in time
    matched_vio = []
    matched_gps = []
    for i, gt in enumerate(gps_times_rtk):
        idx = np.argmin(np.abs(vio_abs_times - gt))
        if np.abs(vio_abs_times[idx] - gt) < 0.1: # 100ms tolerance
            matched_vio.append(vio_aligned[idx])
            matched_gps.append(gps_enu_rtk[i])

    matched_vio = np.array(matched_vio)
    matched_gps = np.array(matched_gps)

    if len(matched_vio) < 5:
        print("Error: Not enough time-matched trajectory points")
        sys.exit(1)

    # 7. SVD Trajectory Alignment (Yaw only)
    centroid_vio = np.mean(matched_vio[:, :2], axis=0)
    centroid_gps = np.mean(matched_gps[:, :2], axis=0)
    vio_centered = matched_vio[:, :2] - centroid_vio
    gps_centered = matched_gps[:, :2] - centroid_gps

    H = np.dot(gps_centered.T, vio_centered)
    U, S, Vt = np.linalg.svd(H)
    R_2d = np.dot(Vt.T, U.T)
    if np.linalg.det(R_2d) < 0:
        Vt[1, :] *= -1
        R_2d = np.dot(Vt.T, U.T)

    yaw_rad = np.arctan2(R_2d[1, 0], R_2d[0, 0])
    yaw_deg = yaw_rad * 180.0 / np.pi

    print("\n" + "="*50)
    print("           YAW CALIBRATION RESULTS               ")
    print("="*50)
    print(f"Total matched trajectory points: {len(matched_vio)}")
    print(f"Computed 3D Gravity-Aligned Yaw:  {yaw_deg:.4f} degrees")
    print(f"Recommended configuration value:  {yaw_deg:.3f}")
    print("="*50)

if __name__ == "__main__":
    main()
