#!/usr/bin/env python3
import rosbag
import numpy as np
import matplotlib.pyplot as plt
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
    bag_path = "/home/ys/fastlio_ws/2026-06-12-17-49-16.bag"
    log_path = "/home/ys/fastlio_ws/src/FAST_LIO/Log/mat_pre.txt"
    align_path = "/home/ys/fastlio_ws/src/FAST_LIO/Log/gnss_align.txt"
    save_path = "/home/ys/.gemini/antigravity-cli/brain/a1c45a8d-dcae-4fd5-b364-f320c97162be/trajectory_comparison.png"

    if not os.path.exists(log_path):
        print("Error: LIO log file mat_pre.txt not found. Run mapping first.")
        sys.exit(1)
    if not os.path.exists(align_path):
        print("Error: GNSS alignment file gnss_align.txt not found. Run mapping with GNSS enabled first.")
        sys.exit(1)

    # 1. Load VIO/LIO points
    print("Loading VIO/LIO trajectory...")
    vio_pts = []
    vio_times = []
    gnss_extrin_T = np.array([-0.6, 0.1, 0.1])
    with open(log_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 25:
                continue
            t = float(parts[0])
            pos = np.array([float(parts[4]), float(parts[5]), float(parts[6])])
            R = euler_to_R(float(parts[1]), float(parts[2]), float(parts[3]))
            pos_antenna = pos + np.dot(R, gnss_extrin_T)
            vio_times.append(t)
            vio_pts.append(pos_antenna)
    vio_times = np.array(vio_times)
    vio_pts = np.array(vio_pts)

    # 2. Load GPS ENU points from bag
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

    # Convert to ENU using the first RTK GPS message (status == 2) as origin
    rtk_indices = np.where(gps_statuses == 2)[0]
    if len(rtk_indices) == 0:
        print("Error: No status 2 messages found")
        sys.exit(1)
    first_rtk_idx = rtk_indices[0]

    ref_lat = gps_llh[first_rtk_idx, 0] * np.pi / 180.0
    ref_lon = gps_llh[first_rtk_idx, 1] * np.pi / 180.0
    ref_ecef = llh_to_ecef(gps_llh[first_rtk_idx, 0], gps_llh[first_rtk_idx, 1], gps_llh[first_rtk_idx, 2])
    gps_enu = []
    for i in range(len(gps_llh)):
        ecef = llh_to_ecef(gps_llh[i,0], gps_llh[i,1], gps_llh[i,2])
        enu = ecef_to_enu(ecef, ref_lat, ref_lon, ref_ecef)
        gps_enu.append(enu)
    gps_enu = np.array(gps_enu)

    # Load R_enu_to_map and gnss_map_offset
    gnss_map_offset = np.zeros(3)
    with open(align_path, "r") as f:
        line1 = f.readline().strip()
        R_enu_to_map = np.array([float(x) for x in line1.split()]).reshape(3, 3)
        line2 = f.readline().strip()
        if line2:
            gnss_map_offset = np.array([float(x) for x in line2.split()])

    # Map GPS to mapping frame
    gps_mapped = np.dot(gps_enu, R_enu_to_map.T) + gnss_map_offset

    # Sync timestamps for matched points
    bag = rosbag.Bag(bag_path)
    lidar_times = []
    for topic, msg, t in bag.read_messages(topics=['/livox/lidar']):
        lidar_times.append(msg.header.stamp.to_sec())
        break
    bag.close()
    lidar_start_time = lidar_times[0]
    vio_abs_times = vio_times + lidar_start_time

    # Filter out jumpy GPS points for plotting clarity
    gps_mapped_filtered = []
    gps_times_filtered = []
    for i in range(len(gps_times)):
        is_jumpy = False
        if i > 0:
            dt = gps_times[i] - gps_times[i - 1]
            if dt < 5.0 and abs(gps_llh[i, 2] - gps_llh[i - 1, 2]) / dt > 0.5:
                is_jumpy = True
        if i < len(gps_times) - 1:
            dt = gps_times[i + 1] - gps_times[i]
            if dt < 5.0 and abs(gps_llh[i + 1, 2] - gps_llh[i, 2]) / dt > 0.5:
                is_jumpy = True
        if not is_jumpy:
            gps_mapped_filtered.append(gps_mapped[i])
            gps_times_filtered.append(gps_times[i])
    gps_mapped_filtered = np.array(gps_mapped_filtered)
    gps_times_filtered = np.array(gps_times_filtered)

    # 3. Create Plots
    print("Generating trajectory plot...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Plot 1: 2D Horizontal plane (X-Y)
    ax1.plot(vio_pts[:, 0], vio_pts[:, 1], 'b-', label='FAST-LIO Trajectory', linewidth=2)
    rtk_mask = (gps_statuses == 2)
    # Filter out jumpy ones from RTK mask for plotting
    rtk_filtered_mask = np.isin(gps_times, gps_times_filtered) & rtk_mask
    ax1.scatter(gps_mapped[rtk_filtered_mask, 0], gps_mapped[rtk_filtered_mask, 1], c='r', marker='o', s=10, label='RTK GPS Fix (Mapped)')
    ax1.set_xlabel('X (meters)')
    ax1.set_ylabel('Y (meters)')
    ax1.set_title('2D Trajectory Comparison (X-Y Plane)')
    ax1.grid(True)
    ax1.legend()
    ax1.axis('equal')

    # Plot 2: Altitude over time (Z-Time)
    ax2.plot(vio_abs_times - lidar_start_time, vio_pts[:, 2], 'b-', label='FAST-LIO Z', linewidth=2)
    ax2.scatter(gps_times_filtered[gps_statuses[np.isin(gps_times, gps_times_filtered)] == 2] - lidar_start_time, 
                gps_mapped_filtered[gps_statuses[np.isin(gps_times, gps_times_filtered)] == 2, 2], 
                c='r', marker='o', s=10, label='RTK GPS Z')
    ax2.set_xlabel('Time (seconds)')
    ax2.set_ylabel('Z / Altitude (meters)')
    ax2.set_title('Z Coordinate Comparison over Time')
    ax2.grid(True)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Trajectory comparison plot saved to: {save_path}")

if __name__ == "__main__":
    main()
