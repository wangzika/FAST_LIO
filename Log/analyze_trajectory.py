#!/usr/bin/env python3
import os
import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Button
import rosbag

def find_files():
    # Find mat_out.txt
    mat_file = "mat_out.txt"
    if not os.path.exists(mat_file):
        mat_file = "/home/ys/fastlio_ws/src/FAST_LIO/Log/mat_out.txt"
    
    # Find rosout.log
    rosout_file = "/home/ys/.ros/log/latest/rosout.log"
    if not os.path.exists(rosout_file):
        log_base = "/home/ys/.ros/log"
        if os.path.exists(log_base):
            dirs = [os.path.join(log_base, d) for d in os.listdir(log_base) if os.path.isdir(os.path.join(log_base, d))]
            if dirs:
                latest_dir = max(dirs, key=os.path.getmtime)
                rosout_file = os.path.join(latest_dir, "rosout.log")
                
    # Find bag file
    bag_file = "/home/ys/fastlio_ws/2026-06-12-17-49-16.bag"
    if not os.path.exists(bag_file):
        bag_file = "2026-06-12-17-49-16.bag"
    
    return mat_file, rosout_file, bag_file

def parse_trajectory(mat_file):
    try:
        data = np.loadtxt(mat_file)
        print(f"[Info] Loaded {len(data)} trajectory points from {mat_file}")
        
        # Determine format based on number of columns
        cols = data.shape[1]
        print(f"[Info] Trajectory data shape: {data.shape}")
        
        # Default raw coordinates
        x_coords = data[:, 4]
        y_coords = data[:, 5]
        z_coords = data[:, 6]
        
        # Try to load gnss_align.txt to transform coordinates to ENU frame
        align_file = os.path.join(os.path.dirname(mat_file), "gnss_align.txt")
        if os.path.exists(align_file):
            try:
                with open(align_file, 'r') as f:
                    lines = f.readlines()
                R_flat = [float(val) for val in lines[0].strip().split()]
                R = np.array(R_flat).reshape(3, 3)
                t = np.array([float(val) for val in lines[1].strip().split()])
                print(f"[Info] Loaded GNSS alignment from {align_file}")
                
                # Transform each point: p_enu = R.T * (p_map - t)
                p_map = np.stack([data[:, 4], data[:, 5], data[:, 6]], axis=1)
                p_enu = (p_map - t) @ R
                
                x_coords = p_enu[:, 0]
                y_coords = p_enu[:, 1]
                z_coords = p_enu[:, 2]
                print("[Info] Successfully transformed trajectory to ENU frame.")
            except Exception as e:
                print(f"[Warning] Failed to load alignment matrix: {e}")

        traj = {
            'time': data[:, 0],
            'roll': data[:, 1],
            'pitch': data[:, 2],
            'yaw': data[:, 3],
            'x': x_coords,
            'y': y_coords,
            'z': z_coords,
            'vx': data[:, 13],
            'vy': data[:, 14],
            'vz': data[:, 15],
            'feats_undistort': data[:, 25],
            'effct_feat_num': data[:, 26],
            'P_pos_x': data[:, 27],
            'P_pos_y': data[:, 28],
            'P_pos_z': data[:, 29],
            'P_att_x': data[:, 30],
            'P_att_y': data[:, 31],
            'P_att_z': data[:, 32],
            'P_vel_x': data[:, 33],
            'P_vel_y': data[:, 34],
            'P_vel_z': data[:, 35],
            'P_gyr_x': data[:, 36],
            'P_gyr_y': data[:, 37],
            'P_gyr_z': data[:, 38],
            'P_acc_x': data[:, 39],
            'P_acc_y': data[:, 40],
            'P_acc_z': data[:, 41]
        }
        return traj
    except Exception as e:
        print(f"[Error] Failed to load {mat_file}: {e}")
        return None

def parse_rosbag(bag_file):
    if not os.path.exists(bag_file):
        print(f"[Warning] ROS bag file not found at {bag_file}")
        return None
    
    print(f"[Info] Reading ROS bag: {bag_file}...")
    gps_data = []
    imu_data = []
    
    try:
        with rosbag.Bag(bag_file, 'r') as bag:
            # 1. Read /gps/fix
            for topic, msg, t in bag.read_messages(topics=['/gps/fix']):
                gps_data.append({
                    'time': msg.header.stamp.to_sec(),
                    'lat': msg.latitude,
                    'lon': msg.longitude,
                    'alt': msg.altitude,
                    'status': msg.status.status,
                    'cov_x': msg.position_covariance[0],
                    'cov_y': msg.position_covariance[4],
                    'cov_z': msg.position_covariance[8]
                })
            
            # 2. Read /livox/imu
            count = 0
            for topic, msg, t in bag.read_messages(topics=['/livox/imu']):
                count += 1
                if count % 10 == 0:  # Take every 10th message (~40Hz)
                    imu_data.append({
                        'time': msg.header.stamp.to_sec(),
                        'acc_x': msg.linear_acceleration.x,
                        'acc_y': msg.linear_acceleration.y,
                        'acc_z': msg.linear_acceleration.z,
                        'gyr_x': msg.angular_velocity.x,
                        'gyr_y': msg.angular_velocity.y,
                        'gyr_z': msg.angular_velocity.z
                    })
        print(f"[Info] Loaded {len(gps_data)} GPS points and {len(imu_data)} IMU messages from bag.")
        return {'gps': gps_data, 'imu': imu_data}
    except Exception as e:
        print(f"[Error] Failed to read ROS bag: {e}")
        return None

def parse_rosout(rosout_file):
    if not os.path.exists(rosout_file):
        print(f"[Warning] rosout.log not found at {rosout_file}")
        return None
    
    print(f"[Info] Parsing {rosout_file}...")
    gps_applied = []
    gps_details = []
    gps_rejected = []
    
    pattern_applied = re.compile(
        r'(\d+\.\d+)\s+INFO\s+/laserMapping.*GNSS update applied at t=([\d.]+), meas\.time=([\d.]+), dt=([\d.-]+), pos=([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)'
    )
    pattern_details = re.compile(
        r'(\d+\.\d+)\s+INFO\s+/laserMapping.*GPS RTK: resid = ([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)\s+\|\s+dx\s+=\s+([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)\s+\(pos_raw=([\d.]+)\)'
    )
    pattern_rejected = re.compile(
        r'(\d+\.\d+)\s+WARN\s+/laserMapping.*GPS update rejected: horizontal residual ([\d.]+) exceeds threshold 5\.0m'
    )
    
    with open(rosout_file, 'r', errors='ignore') as f:
        for line in f:
            m = pattern_applied.search(line)
            if m:
                gps_applied.append({
                    'log_time': float(m.group(1)),
                    't': float(m.group(2)),
                    'meas_time': float(m.group(3)),
                    'dt': float(m.group(4)),
                    'x': float(m.group(5)),
                    'y': float(m.group(6)),
                    'z': float(m.group(7))
                })
                continue
            
            m = pattern_details.search(line)
            if m:
                gps_details.append({
                    'log_time': float(m.group(1)),
                    'rx': float(m.group(2)),
                    'ry': float(m.group(3)),
                    'rz': float(m.group(4)),
                    'dx': float(m.group(5)),
                    'dy': float(m.group(6)),
                    'dz': float(m.group(7)),
                    'pos_raw_norm': float(m.group(8))
                })
                continue
                
            m = pattern_rejected.search(line)
            if m:
                gps_rejected.append({
                    'log_time': float(m.group(1)),
                    'residual': float(m.group(2))
                })
                
    print(f"[Info] Parsed {len(gps_applied)} GPS applied updates and {len(gps_rejected)} rejections from rosout.")
    return {
        'applied': gps_applied,
        'details': gps_details,
        'rejected': gps_rejected
    }

class DiagnosticDashboard:
    def __init__(self, traj, logs, bag, output_img):
        self.traj = traj
        self.logs = logs
        self.bag = bag
        self.output_img = output_img
        
        self.t_start = traj['time'][0]
        self.time_rel = traj['time'] - self.t_start
        
        # State
        self.current_tab = 1
        self.maximized_ax = None
        self.cursor_lines = []
        self.traj_marker = None
        self.orig_positions = {}
        
        # Colors
        self.colors = {
            'x': '#e74c3c',
            'y': '#2ecc71',
            'z': '#3498db',
            'gps': '#f1c40f',
            'line': '#34495e',
            'grid': '#dfe6e9',
            'bg_panel': '#f8f9fa'
        }
        
        self.setup_ui()
        
    def setup_ui(self):
        self.fig = plt.figure(figsize=(24, 14))
        plt.suptitle("FAST-LIO Multi-Sensor Diagnostics Dashboard", 
                     fontsize=18, fontweight='bold', color='#2c3e50', y=0.98)
        
        # GridSpec: 4 rows, 3 columns. Rightmost col is sidebar panel
        self.gs = gridspec.GridSpec(4, 3, width_ratios=[1.1, 1.1, 0.75], wspace=0.18, hspace=0.25)
        
        # 1. Initialize Tab Axes (arranged in same GridSpec grids)
        
        # --- TAB 1: System Overview & Observations ---
        self.ax_xy = self.fig.add_subplot(self.gs[0:2, 0], label='xy')
        self.ax_z = self.fig.add_subplot(self.gs[0:2, 1], label='z')
        self.ax_icp = self.fig.add_subplot(self.gs[2:4, 0], sharex=self.ax_z, label='icp')
        self.ax_gps_res = self.fig.add_subplot(self.gs[2:4, 1], sharex=self.ax_z, label='gps_res')
        
        self.tab1_axes = [self.ax_xy, self.ax_z, self.ax_icp, self.ax_gps_res]
        
        # --- TAB 2: EKF State Covariances (Uncertainty) ---
        self.ax_p_cov = self.fig.add_subplot(self.gs[0:2, 0], sharex=self.ax_z, label='p_cov')
        self.ax_v_cov = self.fig.add_subplot(self.gs[0:2, 1], sharex=self.ax_z, label='v_cov')
        self.ax_att_cov = self.fig.add_subplot(self.gs[2:4, 0], sharex=self.ax_z, label='att_cov')
        self.ax_bias_cov = self.fig.add_subplot(self.gs[2:4, 1], sharex=self.ax_z, label='bias_cov')
        
        self.tab2_axes = [self.ax_p_cov, self.ax_v_cov, self.ax_att_cov, self.ax_bias_cov]
        
        # Group time axes
        self.time_axes = [self.ax_z, self.ax_icp, self.ax_gps_res, self.ax_p_cov, self.ax_v_cov, self.ax_att_cov, self.ax_bias_cov]
        
        # Render Plots
        self.plot_xy()
        self.plot_z()
        self.plot_icp()
        self.plot_gps_res()
        self.plot_p_cov()
        self.plot_v_cov()
        self.plot_att_cov()
        self.plot_bias_cov()
        
        # Customize Subplots
        all_axes = self.tab1_axes + self.tab2_axes
        for ax in all_axes:
            ax.grid(True, linestyle='--', color=self.colors['grid'], alpha=0.7)
            ax.set_facecolor('#ffffff')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color('#7f8c8d')
            ax.spines['bottom'].set_color('#7f8c8d')
            ax.tick_params(colors='#2c3e50', labelsize=9.5)
            ax.title.set_fontsize(11.5)
            ax.title.set_fontweight('bold')
            ax.title.set_color('#2c3e50')
            
        # Draw Tab Selection Buttons at the top
        self.ax_tab1_btn = plt.axes([0.05, 0.93, 0.18, 0.035])
        self.ax_tab2_btn = plt.axes([0.24, 0.93, 0.18, 0.035])
        
        self.btn_tab1 = Button(self.ax_tab1_btn, '1. Overview & Observations', color='#74b9ff', hovercolor='#9abfff')
        self.btn_tab2 = Button(self.ax_tab2_btn, '2. EKF Covariances', color='#dfe6e9', hovercolor='#b2bec3')
        
        self.btn_tab1.on_clicked(self.show_tab1)
        self.btn_tab2.on_clicked(self.show_tab2)
        
        # Initialize visibility (Default: Tab 1 active)
        for ax in self.tab2_axes:
            ax.set_visible(False)
            
        # 2. Draw Report Sidebar (Right Panel)
        self.ax_sidebar = self.fig.add_subplot(self.gs[:, 2])
        self.ax_sidebar.axis('off')
        
        rect = plt.Rectangle((0, 0), 1, 1, facecolor=self.colors['bg_panel'], edgecolor='#cfd8dc', transform=self.ax_sidebar.transAxes, zorder=-1)
        self.ax_sidebar.add_patch(rect)
        
        self.render_sidebar()
        
        # 3. Connect Events
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.ax_z.callbacks.connect('xlim_changed', self.on_xlim_changed)
        
    def plot_xy(self):
        self.ax_xy.plot(self.traj['x'], self.traj['y'], color=self.colors['line'], label='FAST-LIO Path', linewidth=2.0)
        if self.logs and self.logs['applied']:
            gps_x = [pt['x'] for pt in self.logs['applied']]
            gps_y = [pt['y'] for pt in self.logs['applied']]
            self.ax_xy.scatter(gps_x, gps_y, c=self.colors['gps'], s=5, alpha=0.4, label='Fused GPS')
        if self.logs and self.logs['rejected']:
            rej_times = np.array([pt['log_time'] for pt in self.logs['rejected']])
            rej_x = np.interp(rej_times, self.traj['time'], self.traj['x'])
            rej_y = np.interp(rej_times, self.traj['time'], self.traj['y'])
            self.ax_xy.scatter(rej_x, rej_y, c='#c0392b', marker='x', s=12, alpha=0.5, label='Rejected GPS')
        self.ax_xy.set_xlabel("X (meters)")
        self.ax_xy.set_ylabel("Y (meters)")
        self.ax_xy.set_title("Planar Trajectory View (X-Y) [Double-click to expand]")
        self.ax_xy.legend(frameon=True, facecolor='#ffffff', edgecolor='none')
        self.ax_xy.axis('equal')
        
    def plot_z(self):
        self.ax_z.plot(self.time_rel, self.traj['z'], color=self.colors['line'], label='FAST-LIO Est. Z', linewidth=1.5)
        if self.logs and self.logs['applied']:
            gps_t_rel = [pt['log_time'] - self.t_start for pt in self.logs['applied']]
            gps_z = [pt['z'] for pt in self.logs['applied']]
            self.ax_z.scatter(gps_t_rel, gps_z, c=self.colors['gps'], s=5, alpha=0.4, label='GPS Z')
        self.ax_z.set_xlabel("Time (s)")
        self.ax_z.set_ylabel("Z (m)")
        self.ax_z.set_title("Altitude (Z) Drift Analysis")
        self.ax_z.legend()
        
    def plot_icp(self):
        self.ax_icp.plot(self.time_rel, self.traj['feats_undistort'], color='#95a5a6', alpha=0.5, label='Raw features')
        self.ax_icp.plot(self.time_rel, self.traj['effct_feat_num'], color=self.colors['y'], label='ICP Effective Points', linewidth=1.5)
        mean_eff = np.mean(self.traj['effct_feat_num'])
        self.ax_icp.axhline(mean_eff, color='#16a085', linestyle='--', label=f'Mean: {mean_eff:.1f}')
        self.ax_icp.set_xlabel("Time (s)")
        self.ax_icp.set_ylabel("ICP Points")
        self.ax_icp.set_title("ICP Matching Valid Features")
        self.ax_icp.legend()
        
    def plot_gps_res(self):
        if self.logs:
            if self.logs['rejected']:
                rej_t = [pt['log_time'] - self.t_start for pt in self.logs['rejected']]
                rej_r = [pt['residual'] for pt in self.logs['rejected']]
                self.ax_gps_res.scatter(rej_t, rej_r, c='#c0392b', marker='x', s=12, alpha=0.6, label='Rejected GPS (Res > 5m)')
            if self.logs['details']:
                det_t = [pt['log_time'] - self.t_start for pt in self.logs['details']]
                rx = np.array([pt['rx'] for pt in self.logs['details']])
                ry = np.array([pt['ry'] for pt in self.logs['details']])
                rz = np.array([pt['rz'] for pt in self.logs['details']])
                h_res = np.sqrt(rx**2 + ry**2)
                self.ax_gps_res.plot(det_t, h_res, color=self.colors['y'], alpha=0.5, label='Horizontal Residual')
                self.ax_gps_res.plot(det_t, np.abs(rz), color=self.colors['z'], alpha=0.5, label='Vertical Residual')
        
        self.ax_gps_res.axhline(5.0, color='#c0392b', linestyle='--', label='Rejection threshold (5m)')
        self.ax_gps_res.set_xlabel("Time (s)")
        self.ax_gps_res.set_ylabel("Residual (m)")
        self.ax_gps_res.set_title("GPS Residuals & Rejection Boundaries")
        self.ax_gps_res.legend()
        
    def plot_p_cov(self):
        self.ax_p_cov.plot(self.time_rel, np.sqrt(self.traj['P_pos_x']), color=self.colors['x'], label='Pos X StdDev')
        self.ax_p_cov.plot(self.time_rel, np.sqrt(self.traj['P_pos_y']), color=self.colors['y'], label='Pos Y StdDev')
        self.ax_p_cov.plot(self.time_rel, np.sqrt(self.traj['P_pos_z']), color=self.colors['z'], label='Pos Z StdDev')
        if self.bag and self.bag['gps']:
            gps_t_rel = np.array([pt['time'] for pt in self.bag['gps']]) - self.t_start
            gps_std_x = np.sqrt([pt['cov_x'] for pt in self.bag['gps']])
            self.ax_p_cov.scatter(gps_t_rel, gps_std_x, c=self.colors['gps'], s=4, alpha=0.4, label='GPS X StdDev')
        self.ax_p_cov.set_yscale('log')
        self.ax_p_cov.set_xlabel("Time (s)")
        self.ax_p_cov.set_ylabel("StdDev (m)")
        self.ax_p_cov.set_title("EKF Position Uncertainty vs GPS noise")
        self.ax_p_cov.legend()
        
    def plot_v_cov(self):
        self.ax_v_cov.plot(self.time_rel, np.sqrt(self.traj['P_vel_x']), color=self.colors['x'], label='Vel X StdDev')
        self.ax_v_cov.plot(self.time_rel, np.sqrt(self.traj['P_vel_y']), color=self.colors['y'], label='Vel Y StdDev')
        self.ax_v_cov.plot(self.time_rel, np.sqrt(self.traj['P_vel_z']), color=self.colors['z'], label='Vel Z StdDev')
        self.ax_v_cov.set_yscale('log')
        self.ax_v_cov.set_xlabel("Time (s)")
        self.ax_v_cov.set_ylabel("StdDev (m/s)")
        self.ax_v_cov.set_title("EKF Velocity Uncertainty")
        self.ax_v_cov.legend()
        
    def plot_att_cov(self):
        std_r = np.degrees(np.sqrt(self.traj['P_att_x']))
        std_p = np.degrees(np.sqrt(self.traj['P_att_y']))
        std_y = np.degrees(np.sqrt(self.traj['P_att_z']))
        self.ax_att_cov.plot(self.time_rel, std_r, color=self.colors['x'], label='Roll StdDev')
        self.ax_att_cov.plot(self.time_rel, std_p, color=self.colors['y'], label='Pitch StdDev')
        self.ax_att_cov.plot(self.time_rel, std_y, color=self.colors['z'], label='Yaw StdDev')
        self.ax_att_cov.set_yscale('log')
        self.ax_att_cov.set_xlabel("Time (s)")
        self.ax_att_cov.set_ylabel("StdDev (deg)")
        self.ax_att_cov.set_title("EKF Attitude / Rotation Uncertainty")
        self.ax_att_cov.legend()
        
    def plot_bias_cov(self):
        std_bg = np.sqrt(self.traj['P_gyr_x'] + self.traj['P_gyr_y'] + self.traj['P_gyr_z'])
        self.ax_bias_cov.plot(self.time_rel, std_bg, 'm-', label='Gyro Bias')
        self.ax_bias_cov.set_ylabel("Gyro Bias (rad/s)", color='m')
        self.ax_bias_cov.tick_params(axis='y', labelcolor='m')
        self.ax_bias_cov.set_yscale('log')
        
        self.ax_bias_right = self.ax_bias_cov.twinx()
        std_ba = np.sqrt(self.traj['P_acc_x'] + self.traj['P_acc_y'] + self.traj['P_acc_z'])
        self.ax_bias_right.plot(self.time_rel, std_ba, 'c-', label='Acc Bias')
        self.ax_bias_right.set_ylabel("Acc Bias (m/s²)", color='c')
        self.ax_bias_right.tick_params(axis='y', labelcolor='c')
        self.ax_bias_right.set_yscale('log')
        self.ax_bias_right.spines['top'].set_visible(False)
        self.ax_bias_right.spines['right'].set_color('#7f8c8d')
        
        self.ax_bias_cov.set_xlabel("Time (s)")
        self.ax_bias_cov.set_title("EKF IMU Sensor Bias Uncertainty")

    def show_tab1(self, event):
        if self.maximized_ax:
            self.toggle_maximize(self.maximized_ax)
        self.current_tab = 1
        self.btn_tab1.color = '#74b9ff'
        self.btn_tab2.color = '#dfe6e9'
        
        for ax in self.tab2_axes:
            ax.set_visible(False)
            if hasattr(ax, 'ax_bias_right'):
                ax.ax_bias_right.set_visible(False)
        self.ax_bias_right.set_visible(False)
            
        for ax in self.tab1_axes:
            ax.set_visible(True)
            
        # Trigger Y autoscale on active tab
        self.on_xlim_changed(self.ax_z)
        self.fig.canvas.draw_idle()

    def show_tab2(self, event):
        if self.maximized_ax:
            self.toggle_maximize(self.maximized_ax)
        self.current_tab = 2
        self.btn_tab1.color = '#dfe6e9'
        self.btn_tab2.color = '#74b9ff'
        
        for ax in self.tab1_axes:
            ax.set_visible(False)
            
        for ax in self.tab2_axes:
            ax.set_visible(True)
        self.ax_bias_right.set_visible(True)
            
        # Trigger Y autoscale on active tab
        self.on_xlim_changed(self.ax_z)
        self.fig.canvas.draw_idle()

    def toggle_maximize(self, ax):
        if self.maximized_ax is None:
            # Save original positions of current visible subplots
            self.orig_positions = {}
            active_axes = self.tab1_axes if self.current_tab == 1 else self.tab2_axes
            for a in active_axes:
                self.orig_positions[a] = a.get_position()
                
            # Hide all other subplots
            for a in active_axes:
                if a != ax:
                    a.set_visible(False)
            if ax == self.ax_bias_cov:
                self.ax_bias_right.set_visible(True)
            else:
                self.ax_bias_right.set_visible(False)
            
            # Reposition clicked axis to span full grid
            ax.set_position([0.05, 0.08, 0.65, 0.82])
            if ax == self.ax_bias_cov:
                self.ax_bias_right.set_position([0.05, 0.08, 0.65, 0.82])
            self.maximized_ax = ax
        else:
            # Restore all positions
            active_axes = self.tab1_axes if self.current_tab == 1 else self.tab2_axes
            for a in active_axes:
                a.set_position(self.orig_positions[a])
                a.set_visible(True)
            if self.current_tab == 2:
                self.ax_bias_right.set_position(self.orig_positions[self.ax_bias_cov])
                self.ax_bias_right.set_visible(True)
            else:
                self.ax_bias_right.set_visible(False)
            self.maximized_ax = None
            
        # Recalculate Y limits for active axes
        self.on_xlim_changed(self.ax_z)
        self.fig.canvas.draw_idle()

    def on_click(self, event):
        if event.inaxes is None:
            return
            
        ax_clicked = event.inaxes
        
        # Double click to maximize/minimize
        if event.dblclick:
            if ax_clicked in [self.ax_sidebar, self.ax_tab1_btn, self.ax_tab2_btn]:
                return
            # Handle clicking double Y-axis right spine
            if ax_clicked == self.ax_bias_right:
                self.toggle_maximize(self.ax_bias_cov)
            else:
                self.toggle_maximize(ax_clicked)
            return
            
        # Single click handles coordinate brushing
        t_click = None
        if ax_clicked == self.ax_xy:
            x_click, y_click = event.xdata, event.ydata
            dists = (self.traj['x'] - x_click)**2 + (self.traj['y'] - y_click)**2
            idx = np.argmin(dists)
            t_click = self.time_rel[idx]
        elif ax_clicked in self.time_axes or ax_clicked == self.ax_bias_right:
            t_click = event.xdata
            
        if t_click is not None:
            self.update_cursors(t_click)
            
    def update_cursors(self, t_click):
        t_click = max(0.0, min(self.time_rel[-1], t_click))
        idx = np.argmin(np.abs(self.time_rel - t_click))
        t_actual = self.time_rel[idx]
        x_val = self.traj['x'][idx]
        y_val = self.traj['y'][idx]
        z_val = self.traj['z'][idx]
        
        # Remove old lines
        for line in self.cursor_lines:
            try:
                line.remove()
            except:
                pass
        self.cursor_lines.clear()
        
        if self.traj_marker:
            try:
                self.traj_marker.remove()
            except:
                pass
                
        # Draw new cursors on all time axes
        for ax in self.time_axes:
            line = ax.axvline(t_actual, color='#e74c3c', linestyle='--', linewidth=1.5, alpha=0.8)
            self.cursor_lines.append(line)
            
        # Draw new marker on XY
        self.traj_marker = self.ax_xy.scatter([x_val], [y_val], color='#e74c3c', edgecolor='black', s=80, zorder=10)
        
        # Compute EKF uncertainty norms
        std_p = np.sqrt(self.traj['P_pos_x'][idx] + self.traj['P_pos_y'][idx] + self.traj['P_pos_z'][idx])
        std_att = np.degrees(np.sqrt(self.traj['P_att_x'][idx] + self.traj['P_att_y'][idx] + self.traj['P_att_z'][idx]))
        
        # Format sidebar info text
        info_str = (
            f"Epoch Time: {t_actual:.2f} s\n"
            f"Pos: X={x_val:.2f}m, Y={y_val:.2f}m, Z={z_val:.2f}m\n"
            f"Vel: Vx={self.traj['vx'][idx]:.2f}m/s, Vy={self.traj['vy'][idx]:.2f}m/s\n"
            f"Euler: R={self.traj['roll'][idx]:.1f}°, P={self.traj['pitch'][idx]:.1f}°, Y={self.traj['yaw'][idx]:.1f}°\n"
            f"Uncertainty: Pos={std_p:.3f}m, Att={std_att:.3f}°\n"
            f"ICP features: {self.traj['feats_undistort'][idx]:.0f} raw, {self.traj['effct_feat_num'][idx]:.0f} active\n"
        )
        self.epoch_info_text.set_text(info_str)
        self.fig.canvas.draw_idle()

    def on_xlim_changed(self, ax):
        if getattr(self, '_updating_lims', False):
            return
        self._updating_lims = True
        
        xmin, xmax = ax.get_xlim()
        
        # Autoscale visible subplots' Y-axis based on current X-axis window
        active_axes = self.tab1_axes if self.current_tab == 1 else self.tab2_axes
        
        for a in active_axes:
            if a == self.ax_xy:
                continue
                
            y_mins, y_maxs = [], []
            for line in a.get_lines():
                if line in self.cursor_lines:
                    continue
                xdata = line.get_xdata()
                ydata = line.get_ydata()
                
                indices = (xdata >= xmin) & (xdata <= xmax)
                if np.any(indices):
                    visible_y = ydata[indices]
                    visible_y = visible_y[np.isfinite(visible_y)]
                    if len(visible_y) > 0:
                        y_mins.append(np.min(visible_y))
                        y_maxs.append(np.max(visible_y))
                        
            # Handle special dual Y-axis for bias_cov
            if a == self.ax_bias_cov:
                # Left (gyro bias)
                if y_mins and y_maxs:
                    ymin, ymax = min(y_mins), max(y_maxs)
                    ymin = max(1e-12, ymin)
                    a.set_ylim(ymin / 1.5, ymax * 1.5)
                # Right (acc bias)
                y_right_mins, y_right_maxs = [], []
                for line in self.ax_bias_right.get_lines():
                    if line in self.cursor_lines:
                        continue
                    xdata = line.get_xdata()
                    ydata = line.get_ydata()
                    indices = (xdata >= xmin) & (xdata <= xmax)
                    if np.any(indices):
                        visible_y = ydata[indices]
                        visible_y = visible_y[np.isfinite(visible_y)]
                        if len(visible_y) > 0:
                            y_right_mins.append(np.min(visible_y))
                            y_right_maxs.append(np.max(visible_y))
                if y_right_mins and y_right_maxs:
                    ymin_r, ymax_r = min(y_right_mins), max(y_right_maxs)
                    ymin_r = max(1e-12, ymin_r)
                    self.ax_bias_right.set_ylim(ymin_r / 1.5, ymax_r * 1.5)
                continue
                        
            if y_mins and y_maxs:
                ymin, ymax = min(y_mins), max(y_maxs)
                if a.get_yscale() == 'log':
                    ymin = max(1e-12, ymin)
                    ymax = max(1e-12, ymax)
                    a.set_ylim(ymin / 1.5, ymax * 1.5)
                else:
                    pad = (ymax - ymin) * 0.1 if ymax != ymin else 1.0
                    a.set_ylim(ymin - pad, ymax + pad)
                    
        self._updating_lims = False

    def render_sidebar(self):
        total_time = self.traj['time'][-1] - self.t_start
        pos_coords = np.column_stack((self.traj['x'], self.traj['y'], self.traj['z']))
        diffs = np.linalg.norm(np.diff(pos_coords, axis=0), axis=1)
        max_jump = np.max(diffs)
        
        n_applied = len(self.logs['applied']) if self.logs else 0
        n_rejected = len(self.logs['rejected']) if self.logs else 0
        total_gps = n_applied + n_rejected
        rej_rate = (n_rejected / total_gps * 100.0) if total_gps > 0 else 0
        
        gps_covs_x = [pt['cov_x'] for pt in self.bag['gps']] if (self.bag and self.bag['gps']) else [0.0]
        mean_std_x = np.sqrt(np.mean(gps_covs_x))
        
        mean_eff = np.mean(self.traj['effct_feat_num'])
        z_range = np.max(self.traj['z']) - np.min(self.traj['z'])
        
        ax = self.ax_sidebar
        ax.text(0.05, 0.96, "DIAGNOSTIC DASHBOARD PANEL", fontsize=14, fontweight='bold', color='#2c3e50')
        ax.text(0.05, 0.94, "=" * 32, fontsize=12, color='#7f8c8d')
        
        # Run Summary
        y = 0.91
        ax.text(0.05, y, "[1] RUN METRICS", fontsize=11, fontweight='bold', color='#34495e')
        y -= 0.025
        ax.text(0.08, y, f"• Run Duration: {total_time:.2f} seconds", fontsize=10)
        y -= 0.022
        ax.text(0.08, y, f"• LiDAR Frame Count: {len(self.traj['time'])}", fontsize=10)
        y -= 0.022
        ax.text(0.08, y, f"• Max Step Jump: {max_jump:.3f} m", fontsize=10)
        
        # Sensor Status
        y -= 0.04
        ax.text(0.05, y, "[2] SENSOR STATUS", fontsize=11, fontweight='bold', color='#34495e')
        
        y -= 0.025
        lidar_status = "HEALTHY" if mean_eff >= 150 else "FAULT"
        lidar_color = '#27ae60' if mean_eff >= 150 else '#c0392b'
        ax.text(0.08, y, "• LiDAR配准: ", fontsize=10)
        ax.text(0.35, y, lidar_status, fontsize=10, fontweight='bold', color=lidar_color)
        y -= 0.02
        ax.text(0.12, y, f"ICP points (avg): {mean_eff:.1f}", fontsize=9, color='#7f8c8d')
        
        y -= 0.025
        vibration_val = 0.0
        if self.bag and self.bag['imu']:
            acc_x = np.array([pt['acc_x'] for pt in self.bag['imu']])
            acc_y = np.array([pt['acc_y'] for pt in self.bag['imu']])
            acc_z = np.array([pt['acc_z'] for pt in self.bag['imu']])
            acc_norm = np.sqrt(acc_x**2 + acc_y**2 + acc_z**2)
            vibration_val = np.std(acc_norm)
            
        imu_status = "HEALTHY" if vibration_val < 3.0 else "FAULT"
        imu_color = '#27ae60' if vibration_val < 3.0 else '#c0392b'
        ax.text(0.08, y, "• IMU振动: ", fontsize=10)
        ax.text(0.35, y, imu_status, fontsize=10, fontweight='bold', color=imu_color)
        y -= 0.02
        ax.text(0.12, y, f"Acc Noise StdDev: {vibration_val:.3f} g", fontsize=9, color='#7f8c8d')
        
        y -= 0.025
        gps_status = "FAULT" if mean_std_x > 1.0 else "HEALTHY"
        gps_color = '#c0392b' if mean_std_x > 1.0 else '#27ae60'
        ax.text(0.08, y, "• GNSS/GPS信道: ", fontsize=10)
        ax.text(0.35, y, gps_status, fontsize=10, fontweight='bold', color=gps_color)
        y -= 0.02
        ax.text(0.12, y, f"Raw Uncertainty: ±{mean_std_x:.2f} m", fontsize=9, color='#7f8c8d')
        y -= 0.02
        ax.text(0.12, y, f"GPS Reject Rate: {rej_rate:.2f}%", fontsize=9, color='#7f8c8d')
        
        # Diagnosis Conclusion
        y -= 0.05
        ax.text(0.05, y, "[3] DIAGNOSIS CONCLUSION", fontsize=11, fontweight='bold', color='#c0392b')
        y -= 0.022
        text_conclusion = (
            "[GNSS FAULT: Lacks RTK Lock]\n"
            f"Raw GPS uncertainty (±{mean_std_x:.2f}m) indicates standard GPS\n"
            "or DGPS mode instead of centimeter-level RTK Fix.\n\n"
            "[STATE FAULT: Vertical Drift]\n"
            f"Z-axis drifted by {z_range:.1f}m. Due to tilted sensor (26.8°),\n"
            "the huge vertical error leaked into horizontal components.\n"
            "Once horizontal error exceeded 5m, GPS updates\n"
            "were permanently rejected. This caused FAST-LIO to\n"
            "diverge from raw GPS, causing the path to split."
        )
        ax.text(0.08, y, text_conclusion, fontsize=9.5, linespacing=1.2, color='#2c3e50', va='top')
        
        # Dynamic Info Card
        y -= 0.28
        ax.text(0.05, y, "[4] EPOCH DETAILS (CLICK ANY PLOT)", fontsize=11, fontweight='bold', color='#1e3a8a')
        y -= 0.025
        self.epoch_info_text = ax.text(0.08, y, 
                                       "• Click on trajectory or timeline\n  to inspect state variables at any epoch.",
                                       fontsize=9.5, linespacing=1.3, color='#34495e', va='top',
                                       bbox=dict(boxstyle="round,pad=0.4", facecolor='#ffffff', edgecolor='#dcdde1', alpha=0.9))
        
        # Recommendations
        y -= 0.16
        ax.text(0.05, y, "[5] RECOMMENDATIONS", fontsize=11, fontweight='bold', color='#2c3e50')
        y -= 0.022
        text_rec = (
            "1. Fix GPS RTK connection to achieve < 0.05m noise.\n"
            "2. If path splits, increase GPS rejection threshold:\n"
            "   In laserMapping.cpp, change 'horiz_err > 5.0' to 15.0.\n"
            "3. Bind Z-axis to ground plane (pseudo floor constraint)\n"
            "   to stop vertical drift if moving on flat ground.\n"
            "4. Set 'gnss_use_altitude: true' in config if vertical\n"
            "   RTK fix is available."
        )
        ax.text(0.08, y, text_rec, fontsize=9.5, linespacing=1.25, color='#2c3e50', va='top')

def main():
    mat_file, rosout_file, bag_file = find_files()
    
    # Parse data
    traj = parse_trajectory(mat_file)
    if traj is None:
        return
        
    logs = parse_rosout(rosout_file)
    bag = parse_rosbag(bag_file)
    
    # Run dashboard GUI
    output_img = "/home/ys/fastlio_ws/src/FAST_LIO/Log/trajectory_analysis.png"
    dashboard = DiagnosticDashboard(traj, logs, bag, output_img)
    
    # Save the dashboard image first so it is updated even in headless mode
    try:
        plt.savefig(output_img, dpi=120, bbox_inches='tight')
        print(f"[Info] Saved diagnostic dashboard image to {output_img}")
    except Exception as e:
        print(f"[Warning] Could not save diagnostic dashboard image: {e}")
        
    print("[Info] Opening interactive diagnostic dashboard GUI with tabs and autoscaling...")
    try:
        plt.show()
    except Exception as e:
        print(f"[Warning] Could not display GUI window: {e}")
        print("This is normal if running in a headless SSH or Docker session without X11 forwarding.")
        print(f"You can still inspect the generated dashboard image at: {output_img}")

if __name__ == '__main__':
    main()
