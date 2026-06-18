// This is an advanced implementation of the algorithm described in the
// following paper:
//   J. Zhang and S. Singh. LOAM: Lidar Odometry and Mapping in Real-time.
//     Robotics: Science and Systems Conference (RSS). Berkeley, CA, July 2014.

// Modifier: Livox               dev@livoxtech.com

// Copyright 2013, Ji Zhang, Carnegie Mellon University
// Further contributions copyright (c) 2016, Southwest Research Institute
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from this
//    software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
#include <omp.h>
#include <mutex>
#include <math.h>
#include <thread>
#include <fstream>
#include <csignal>
#include <unistd.h>
#include <Python.h>
#include <so3_math.h>
#include <ros/ros.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include "IMU_Processing.hpp"
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <visualization_msgs/Marker.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/NavSatFix.h>
#include <std_msgs/Float64.h>
#include <tf/transform_datatypes.h>
#include <tf/transform_broadcaster.h>
#include <geometry_msgs/Vector3.h>
#include <livox_ros_driver2/CustomMsg.h>
#include "preprocess.h"
#include <ikd-Tree/ikd_Tree.h>

#define INIT_TIME           (1.5)
#define LASER_POINT_COV     (0.001)
#define MAXN                (720000)
#define PUBFRAME_PERIOD     (20)

/*** Time Log Variables ***/
double kdtree_incremental_time = 0.0, kdtree_search_time = 0.0, kdtree_delete_time = 0.0;
double T1[MAXN], s_plot[MAXN], s_plot2[MAXN], s_plot3[MAXN], s_plot4[MAXN], s_plot5[MAXN], s_plot6[MAXN], s_plot7[MAXN], s_plot8[MAXN], s_plot9[MAXN], s_plot10[MAXN], s_plot11[MAXN];
double match_time = 0, solve_time = 0, solve_const_H_time = 0;
int    kdtree_size_st = 0, kdtree_size_end = 0, add_point_size = 0, kdtree_delete_counter = 0;
bool   runtime_pos_log = false, pcd_save_en = false, time_sync_en = false, extrinsic_est_en = true, path_en = true;
/**************************/

float res_last[100000] = {0.0};
float DET_RANGE = 300.0f;
const float MOV_THRESHOLD = 1.5f;
double time_diff_lidar_to_imu = 0.0;

mutex mtx_buffer;
condition_variable sig_buffer;

string root_dir = ROOT_DIR;
string map_file_path, lid_topic, imu_topic, gnss_topic;

double res_mean_last = 0.05, total_residual = 0.0;
double last_timestamp_lidar = 0, last_timestamp_imu = -1.0;
double gyr_cov = 0.1, acc_cov = 0.1, b_gyr_cov = 0.0001, b_acc_cov = 0.0001;
double filter_size_corner_min = 0, filter_size_surf_min = 0, filter_size_map_min = 0, fov_deg = 0;
double cube_len = 0, HALF_FOV_COS = 0, FOV_DEG = 0, total_distance = 0, lidar_end_time = 0, first_lidar_time = 0.0;
int    effct_feat_num = 0, time_log_counter = 0, scan_count = 0, publish_count = 0;
int    iterCount = 0, feats_down_size = 0, NUM_MAX_ITERATIONS = 0, laserCloudValidNum = 0, pcd_save_interval = -1, pcd_index = 0;
bool   point_selected_surf[100000] = {0};
bool   lidar_pushed, flg_first_scan = true, flg_exit = false, flg_EKF_inited;
bool   scan_pub_en = false, dense_pub_en = false, scan_body_pub_en = false;
bool   gnss_en = false, gnss_origin_set = false, gnss_use_altitude = true, gnss_map_align_set = false;
bool   compass_en = false;
int    gps_update_count = 0;
int    gnss_min_status = 2;
int lidar_type;

vector<vector<int>>  pointSearchInd_surf; 
vector<BoxPointType> cub_needrm;
vector<PointVector>  Nearest_Points; 
vector<double>       extrinT(3, 0.0);
vector<double>       extrinR(9, 0.0);
deque<double>                     time_buffer;
deque<PointCloudXYZI::Ptr>        lidar_buffer;
deque<sensor_msgs::Imu::ConstPtr> imu_buffer;

struct GnssMeasure
{
    double time = 0.0;
    V3D pos = Zero3d;
    M3D cov = Eye3d;
    M3D raw_cov = Eye3d;
    int status = 0;
    int cov_type = 0;
    double lat = 0.0;
    double lon = 0.0;
    double alt = 0.0;
};

deque<GnssMeasure> gnss_buffer;

struct CompassMeasure
{
    double time = 0.0;
    double yaw = 0.0;
};

deque<CompassMeasure> compass_buffer;

struct AlignmentPair
{
    V3D gps_enu;
    V3D lio_map;
};
deque<AlignmentPair> alignment_buffer;

struct InitialAlignmentSample
{
    double time;
    V3D gps_enu;
    V3D lio_map;      // Predicted GNSS antenna position in camera_init.
    V3D lio_body_map; // Body/IMU position in camera_init.
    M3D lio_rot;
};
deque<InitialAlignmentSample> initial_alignment_buffer;

V3D gnss_origin_ecef = Zero3d;
V3D gnss_map_offset = Zero3d;
M3D gnss_R_enu_to_map = Eye3d;
double gnss_origin_lat = 0.0, gnss_origin_lon = 0.0;
double gnss_pos_noise = 1.0, gnss_min_cov = 0.01, gnss_max_age = 0.2, gnss_time_offset = 0.0, gnss_yaw_deg = 0.0, gnss_pitch_deg = 0.0;
double gnss_start_delay = 0.0;
double gnss_reject_horiz_thresh = 30.0, gnss_reject_vert_thresh = 30.0;
bool gnss_fusion_update_en = false;
bool gnss_update_attitude_en = false;
string gnss_align_mode = "trajectory";
int gnss_align_init_samples = 40;
double gnss_align_init_time = 50.0, gnss_align_min_distance = 15.0;
double gnss_compass_init_yaw_refine_deg = 10.0;
string compass_topic, compass_msg_type = "imu";
double compass_time_offset = 0.0, compass_max_age = 0.2, compass_yaw_offset_deg = 0.0;
double compass_max_step_deg = 5.0, compass_yaw_gain = 0.2;
bool compass_yaw_in_degrees = false, compass_heading_clockwise_north = false;
vector<double> gnss_extrinT(3, 0.0);
V3D Gnss_T_wrt_IMU(Zero3d);

PointCloudXYZI::Ptr featsFromMap(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_undistort(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_body(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_world(new PointCloudXYZI());
PointCloudXYZI::Ptr normvec(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr laserCloudOri(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr corr_normvect(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr _featsArray;

pcl::VoxelGrid<PointType> downSizeFilterSurf;
pcl::VoxelGrid<PointType> downSizeFilterMap;

KD_TREE<PointType> ikdtree;

V3F XAxisPoint_body(LIDAR_SP_LEN, 0.0, 0.0);
V3F XAxisPoint_world(LIDAR_SP_LEN, 0.0, 0.0);
V3D euler_cur;
V3D position_last(Zero3d);
V3D Lidar_T_wrt_IMU(Zero3d);
M3D Lidar_R_wrt_IMU(Eye3d);

/*** EKF inputs and output ***/
MeasureGroup Measures;
esekfom::esekf<state_ikfom, 12, input_ikfom> kf;
state_ikfom state_point;
vect3 pos_lid;

nav_msgs::Path path;
nav_msgs::Path gnss_path_msg;
nav_msgs::Path rtk_path_msg;
nav_msgs::Path rtk_antenna_path_msg;
nav_msgs::Odometry odomAftMapped;
nav_msgs::Odometry rtkOdom;
geometry_msgs::Quaternion geoQuat;
geometry_msgs::PoseStamped msg_body_pose;
ofstream fout_rtk_path;
ofstream fout_runtime_status;
ros::Publisher pubRtkOdom;

struct RuntimeStatusLogRow
{
    string record;
    double t = NAN;
    double lidar_time = NAN;
    double gnss_time = NAN;
    double compass_time = NAN;
    int status = -999999;
    int cov_type = -999999;
    int accepted = -999999;
    int align_set = -999999;
    int gps_update_count = -999999;
    int lidar_buffer_size = -999999;
    int imu_buffer_size = -999999;
    int gnss_buffer_size = -999999;
    int compass_buffer_size = -999999;
    int feats_undistort_size = -999999;
    int feats_down_size = -999999;
    int map_points = -999999;
    double lat = NAN;
    double lon = NAN;
    double alt = NAN;
    double raw_e = NAN;
    double raw_n = NAN;
    double raw_u = NAN;
    double raw_cov_x = NAN;
    double raw_cov_y = NAN;
    double raw_cov_z = NAN;
    double used_cov_x = NAN;
    double used_cov_y = NAN;
    double used_cov_z = NAN;
    double raw_yaw_deg = NAN;
    double yaw_deg = NAN;
    double compass_body_yaw_deg = NAN;
    double align_yaw_deg = NAN;
    double align_pitch_deg = NAN;
    double state_x = NAN;
    double state_y = NAN;
    double state_z = NAN;
    double roll_deg = NAN;
    double pitch_deg = NAN;
    double yaw_state_deg = NAN;
    double vel_x = NAN;
    double vel_y = NAN;
    double vel_z = NAN;
    double meas_x = NAN;
    double meas_y = NAN;
    double meas_z = NAN;
    double residual_x = NAN;
    double residual_y = NAN;
    double residual_z = NAN;
    double residual_h = NAN;
    double gnss_age = NAN;
    double dx_x = NAN;
    double dx_y = NAN;
    double dx_z = NAN;
    double pos_dx_norm = NAN;
    double rot_dx_x = NAN;
    double rot_dx_y = NAN;
    double rot_dx_z = NAN;
    double p_pos_x = NAN;
    double p_pos_y = NAN;
    double p_pos_z = NAN;
    double p_rot_x = NAN;
    double p_rot_y = NAN;
    double p_rot_z = NAN;
    double process_time = NAN;
    double icp_time = NAN;
};

void write_runtime_csv_double(ofstream &out, const double value)
{
    if (isfinite(value)) out << fixed << setprecision(9) << value;
}

void write_runtime_csv_int(ofstream &out, const int value)
{
    if (value != -999999) out << value;
}

void write_runtime_status_header()
{
    if (!fout_runtime_status) return;
    fout_runtime_status
        << "record,t,lidar_time,gnss_time,compass_time,status,cov_type,accepted,align_set,gps_update_count,"
        << "lidar_buffer_size,imu_buffer_size,gnss_buffer_size,compass_buffer_size,feats_undistort_size,feats_down_size,map_points,"
        << "lat,lon,alt,raw_e,raw_n,raw_u,raw_cov_x,raw_cov_y,raw_cov_z,used_cov_x,used_cov_y,used_cov_z,"
        << "raw_yaw_deg,yaw_deg,compass_body_yaw_deg,align_yaw_deg,align_pitch_deg,state_x,state_y,state_z,roll_deg,pitch_deg,yaw_state_deg,"
        << "vel_x,vel_y,vel_z,meas_x,meas_y,meas_z,residual_x,residual_y,residual_z,residual_h,gnss_age,"
        << "dx_x,dx_y,dx_z,pos_dx_norm,rot_dx_x,rot_dx_y,rot_dx_z,p_pos_x,p_pos_y,p_pos_z,p_rot_x,p_rot_y,p_rot_z,"
        << "process_time,icp_time" << endl;
}

void write_runtime_status_row(const RuntimeStatusLogRow &row)
{
    if (!fout_runtime_status) return;
    fout_runtime_status << row.record << ",";
    write_runtime_csv_double(fout_runtime_status, row.t); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.lidar_time); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.gnss_time); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.compass_time); fout_runtime_status << ",";
    write_runtime_csv_int(fout_runtime_status, row.status); fout_runtime_status << ",";
    write_runtime_csv_int(fout_runtime_status, row.cov_type); fout_runtime_status << ",";
    write_runtime_csv_int(fout_runtime_status, row.accepted); fout_runtime_status << ",";
    write_runtime_csv_int(fout_runtime_status, row.align_set); fout_runtime_status << ",";
    write_runtime_csv_int(fout_runtime_status, row.gps_update_count); fout_runtime_status << ",";
    write_runtime_csv_int(fout_runtime_status, row.lidar_buffer_size); fout_runtime_status << ",";
    write_runtime_csv_int(fout_runtime_status, row.imu_buffer_size); fout_runtime_status << ",";
    write_runtime_csv_int(fout_runtime_status, row.gnss_buffer_size); fout_runtime_status << ",";
    write_runtime_csv_int(fout_runtime_status, row.compass_buffer_size); fout_runtime_status << ",";
    write_runtime_csv_int(fout_runtime_status, row.feats_undistort_size); fout_runtime_status << ",";
    write_runtime_csv_int(fout_runtime_status, row.feats_down_size); fout_runtime_status << ",";
    write_runtime_csv_int(fout_runtime_status, row.map_points); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.lat); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.lon); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.alt); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.raw_e); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.raw_n); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.raw_u); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.raw_cov_x); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.raw_cov_y); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.raw_cov_z); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.used_cov_x); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.used_cov_y); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.used_cov_z); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.raw_yaw_deg); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.yaw_deg); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.compass_body_yaw_deg); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.align_yaw_deg); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.align_pitch_deg); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.state_x); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.state_y); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.state_z); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.roll_deg); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.pitch_deg); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.yaw_state_deg); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.vel_x); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.vel_y); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.vel_z); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.meas_x); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.meas_y); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.meas_z); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.residual_x); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.residual_y); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.residual_z); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.residual_h); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.gnss_age); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.dx_x); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.dx_y); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.dx_z); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.pos_dx_norm); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.rot_dx_x); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.rot_dx_y); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.rot_dx_z); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.p_pos_x); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.p_pos_y); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.p_pos_z); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.p_rot_x); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.p_rot_y); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.p_rot_z); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.process_time); fout_runtime_status << ",";
    write_runtime_csv_double(fout_runtime_status, row.icp_time); fout_runtime_status << endl;
}

void append_raw_gnss_path(const double stamp, const V3D &enu_pos)
{
    geometry_msgs::PoseStamped pose_stamped;
    pose_stamped.header.stamp = ros::Time().fromSec(stamp);
    // Keep camera_init so RViz can display the raw ENU track without an extra TF.
    pose_stamped.header.frame_id = "camera_init";
    pose_stamped.pose.position.x = enu_pos(0);
    pose_stamped.pose.position.y = enu_pos(1);
    pose_stamped.pose.position.z = gnss_use_altitude ? enu_pos(2) : 0.0;
    pose_stamped.pose.orientation.w = 1.0;

    gnss_path_msg.header.stamp = pose_stamped.header.stamp;
    gnss_path_msg.header.frame_id = pose_stamped.header.frame_id;
    gnss_path_msg.poses.push_back(pose_stamped);
}

shared_ptr<Preprocess> p_pre(new Preprocess());
shared_ptr<ImuProcess> p_imu(new ImuProcess());

void SigHandle(int sig)
{
    flg_exit = true;
    ROS_WARN("catch sig %d", sig);
    sig_buffer.notify_all();
}

inline void dump_lio_state_to_log(FILE *fp)  
{
    V3D rot_ang(Log(state_point.rot.toRotationMatrix()));
    fprintf(fp, "%lf ", Measures.lidar_beg_time - first_lidar_time);
    fprintf(fp, "%lf %lf %lf ", rot_ang(0), rot_ang(1), rot_ang(2));                   // Angle
    fprintf(fp, "%lf %lf %lf ", state_point.pos(0), state_point.pos(1), state_point.pos(2)); // Pos  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // omega  
    fprintf(fp, "%lf %lf %lf ", state_point.vel(0), state_point.vel(1), state_point.vel(2)); // Vel  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // Acc  
    fprintf(fp, "%lf %lf %lf ", state_point.bg(0), state_point.bg(1), state_point.bg(2));    // Bias_g  
    fprintf(fp, "%lf %lf %lf ", state_point.ba(0), state_point.ba(1), state_point.ba(2));    // Bias_a  
    fprintf(fp, "%lf %lf %lf ", state_point.grav[0], state_point.grav[1], state_point.grav[2]); // Bias_a  
    fprintf(fp, "\r\n");  
    fflush(fp);
}

void pointBodyToWorld_ikfom(PointType const * const pi, PointType * const po, state_ikfom &s)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}


void pointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

template<typename T>
void pointBodyToWorld(const Matrix<T, 3, 1> &pi, Matrix<T, 3, 1> &po)
{
    V3D p_body(pi[0], pi[1], pi[2]);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po[0] = p_global(0);
    po[1] = p_global(1);
    po[2] = p_global(2);
}

void RGBpointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

void RGBpointBodyLidarToIMU(PointType const * const pi, PointType * const po)
{
    V3D p_body_lidar(pi->x, pi->y, pi->z);
    V3D p_body_imu(state_point.offset_R_L_I*p_body_lidar + state_point.offset_T_L_I);

    po->x = p_body_imu(0);
    po->y = p_body_imu(1);
    po->z = p_body_imu(2);
    po->intensity = pi->intensity;
}

void points_cache_collect()
{
    PointVector points_history;
    ikdtree.acquire_removed_points(points_history);
    // for (int i = 0; i < points_history.size(); i++) _featsArray->push_back(points_history[i]);
}

BoxPointType LocalMap_Points;
bool Localmap_Initialized = false;
void lasermap_fov_segment()
{
    cub_needrm.clear();
    kdtree_delete_counter = 0;
    kdtree_delete_time = 0.0;    
    pointBodyToWorld(XAxisPoint_body, XAxisPoint_world);
    V3D pos_LiD = pos_lid;
    if (!Localmap_Initialized){
        for (int i = 0; i < 3; i++){
            LocalMap_Points.vertex_min[i] = pos_LiD(i) - cube_len / 2.0;
            LocalMap_Points.vertex_max[i] = pos_LiD(i) + cube_len / 2.0;
        }
        Localmap_Initialized = true;
        return;
    }
    float dist_to_map_edge[3][2];
    bool need_move = false;
    for (int i = 0; i < 3; i++){
        dist_to_map_edge[i][0] = fabs(pos_LiD(i) - LocalMap_Points.vertex_min[i]);
        dist_to_map_edge[i][1] = fabs(pos_LiD(i) - LocalMap_Points.vertex_max[i]);
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE || dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE) need_move = true;
    }
    if (!need_move) return;
    BoxPointType New_LocalMap_Points, tmp_boxpoints;
    New_LocalMap_Points = LocalMap_Points;
    float mov_dist = max((cube_len - 2.0 * MOV_THRESHOLD * DET_RANGE) * 0.5 * 0.9, double(DET_RANGE * (MOV_THRESHOLD -1)));
    for (int i = 0; i < 3; i++){
        tmp_boxpoints = LocalMap_Points;
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] -= mov_dist;
            New_LocalMap_Points.vertex_min[i] -= mov_dist;
            tmp_boxpoints.vertex_min[i] = LocalMap_Points.vertex_max[i] - mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        } else if (dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] += mov_dist;
            New_LocalMap_Points.vertex_min[i] += mov_dist;
            tmp_boxpoints.vertex_max[i] = LocalMap_Points.vertex_min[i] + mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        }
    }
    LocalMap_Points = New_LocalMap_Points;

    points_cache_collect();
    double delete_begin = omp_get_wtime();
    if(cub_needrm.size() > 0) kdtree_delete_counter = ikdtree.Delete_Point_Boxes(cub_needrm);
    kdtree_delete_time = omp_get_wtime() - delete_begin;
}

void standard_pcl_cbk(const sensor_msgs::PointCloud2::ConstPtr &msg) 
{
    mtx_buffer.lock();
    scan_count ++;
    double preprocess_start_time = omp_get_wtime();
    if (msg->header.stamp.toSec() < last_timestamp_lidar)
    {
        ROS_ERROR("lidar loop back, clear buffer");
        lidar_buffer.clear();
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(msg->header.stamp.toSec());
    last_timestamp_lidar = msg->header.stamp.toSec();
    s_plot11[scan_count] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

double timediff_lidar_wrt_imu = 0.0;
bool   timediff_set_flg = false;
void livox_pcl_cbk(const livox_ros_driver2::CustomMsg::ConstPtr &msg) 
{
    mtx_buffer.lock();
    double preprocess_start_time = omp_get_wtime();
    scan_count ++;
    if (msg->header.stamp.toSec() < last_timestamp_lidar)
    {
        ROS_ERROR("lidar loop back, clear buffer");
        lidar_buffer.clear();
    }
    last_timestamp_lidar = msg->header.stamp.toSec();
    
    if (!time_sync_en && abs(last_timestamp_imu - last_timestamp_lidar) > 10.0 && !imu_buffer.empty() && !lidar_buffer.empty() )
    {
        printf("IMU and LiDAR not Synced, IMU time: %lf, lidar header time: %lf \n",last_timestamp_imu, last_timestamp_lidar);
    }

    if (time_sync_en && !timediff_set_flg && abs(last_timestamp_lidar - last_timestamp_imu) > 1 && !imu_buffer.empty())
    {
        timediff_set_flg = true;
        timediff_lidar_wrt_imu = last_timestamp_lidar + 0.1 - last_timestamp_imu;
        printf("Self sync IMU and LiDAR, time diff is %.10lf \n", timediff_lidar_wrt_imu);
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(last_timestamp_lidar);
    
    s_plot11[scan_count] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

void imu_cbk(const sensor_msgs::Imu::ConstPtr &msg_in) 
{
    publish_count ++;
    // cout<<"IMU got at: "<<msg_in->header.stamp.toSec()<<endl;
    sensor_msgs::Imu::Ptr msg(new sensor_msgs::Imu(*msg_in));

    msg->header.stamp = ros::Time().fromSec(msg_in->header.stamp.toSec() - time_diff_lidar_to_imu);
    if (abs(timediff_lidar_wrt_imu) > 0.1 && time_sync_en)
    {
        msg->header.stamp = \
        ros::Time().fromSec(timediff_lidar_wrt_imu + msg_in->header.stamp.toSec());
    }

    double timestamp = msg->header.stamp.toSec();

    mtx_buffer.lock();

    if (timestamp < last_timestamp_imu)
    {
        ROS_WARN("imu loop back, clear buffer");
        imu_buffer.clear();
    }

    last_timestamp_imu = timestamp;

    imu_buffer.push_back(msg);
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

V3D llh_to_ecef(const double lat_rad, const double lon_rad, const double alt)
{
    constexpr double a = 6378137.0;
    constexpr double e2 = 6.69437999014e-3;
    const double sin_lat = sin(lat_rad);
    const double cos_lat = cos(lat_rad);
    const double sin_lon = sin(lon_rad);
    const double cos_lon = cos(lon_rad);
    const double n = a / sqrt(1.0 - e2 * sin_lat * sin_lat);

    V3D ecef;
    ecef << (n + alt) * cos_lat * cos_lon,
            (n + alt) * cos_lat * sin_lon,
            (n * (1.0 - e2) + alt) * sin_lat;
    return ecef;
}

V3D ecef_to_enu(const V3D &ecef)
{
    const double sin_lat = sin(gnss_origin_lat);
    const double cos_lat = cos(gnss_origin_lat);
    const double sin_lon = sin(gnss_origin_lon);
    const double cos_lon = cos(gnss_origin_lon);
    const V3D d = ecef - gnss_origin_ecef;

    V3D enu;
    enu << -sin_lon * d(0) + cos_lon * d(1),
           -sin_lat * cos_lon * d(0) - sin_lat * sin_lon * d(1) + cos_lat * d(2),
            cos_lat * cos_lon * d(0) + cos_lat * sin_lon * d(1) + sin_lat * d(2);
    return enu;
}

inline double normalize_angle_rad(double angle)
{
    while (angle > M_PI) angle -= 2.0 * M_PI;
    while (angle < -M_PI) angle += 2.0 * M_PI;
    return angle;
}

double yaw_from_quaternion(const geometry_msgs::Quaternion &q)
{
    const double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
    const double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
    return atan2(siny_cosp, cosy_cosp);
}

double normalize_compass_yaw(const double raw_yaw)
{
    double yaw = compass_yaw_in_degrees ? raw_yaw * M_PI / 180.0 : raw_yaw;
    if (compass_heading_clockwise_north)
    {
        yaw = M_PI / 2.0 - yaw;
    }
    return normalize_angle_rad(yaw);
}

void push_compass_measurement(const double stamp, const double yaw)
{
    CompassMeasure meas;
    meas.time = stamp - compass_time_offset;
    if (meas.time <= 0.0) meas.time = ros::Time::now().toSec();
    meas.yaw = yaw;

    mtx_buffer.lock();
    compass_buffer.push_back(meas);
    while (compass_buffer.size() > 500) compass_buffer.pop_front();
    mtx_buffer.unlock();
}

void compass_cbk(const sensor_msgs::Imu::ConstPtr &msg)
{
    if (!compass_en) return;

    const geometry_msgs::Quaternion &q = msg->orientation;
    const double q_norm = sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (!isfinite(q_norm) || q_norm < 1e-6) return;

    const double stamp = msg->header.stamp.toSec();
    const double raw_yaw = yaw_from_quaternion(q);
    const double yaw = normalize_compass_yaw(raw_yaw);
    push_compass_measurement(stamp, yaw);

    RuntimeStatusLogRow row;
    row.record = "compass_raw";
    row.t = stamp;
    row.compass_time = stamp - compass_time_offset;
    row.raw_yaw_deg = raw_yaw * 180.0 / M_PI;
    row.yaw_deg = yaw * 180.0 / M_PI;
    write_runtime_status_row(row);
}

void compass_heading_cbk(const std_msgs::Float64::ConstPtr &msg)
{
    if (!compass_en) return;
    if (!isfinite(msg->data)) return;

    const double stamp = ros::Time::now().toSec();
    const double yaw = normalize_compass_yaw(msg->data);
    push_compass_measurement(stamp, yaw);

    RuntimeStatusLogRow row;
    row.record = "compass_raw";
    row.t = stamp;
    row.compass_time = stamp - compass_time_offset;
    row.raw_yaw_deg = compass_yaw_in_degrees ? msg->data : msg->data * 180.0 / M_PI;
    row.yaw_deg = yaw * 180.0 / M_PI;
    write_runtime_status_row(row);
}

bool pop_compass_measurement(const double t, CompassMeasure &meas)
{
    if (!compass_en || compass_buffer.empty()) return false;

    mtx_buffer.lock();
    bool found = false;
    while (!compass_buffer.empty() && compass_buffer.front().time <= t)
    {
        meas = compass_buffer.front();
        compass_buffer.pop_front();
        found = true;
    }
    mtx_buffer.unlock();

    return found && fabs(t - meas.time) <= compass_max_age;
}

bool gnss_measurement_after_start_delay(const double meas_time)
{
    if (gnss_start_delay <= 0.0) return true;
    if (first_lidar_time <= 0.0) return false;
    return meas_time >= first_lidar_time + gnss_start_delay;
}

void gnss_cbk(const sensor_msgs::NavSatFix::ConstPtr &msg)
{
    ROS_INFO("Received GNSS status: %d", (int)msg->status.status);
    if (!gnss_en || msg->status.status < gnss_min_status) return;
    if (!isfinite(msg->latitude) || !isfinite(msg->longitude) || !isfinite(msg->altitude)) return;

    double meas_time = msg->header.stamp.toSec() - gnss_time_offset;
    if (meas_time <= 0.0) meas_time = ros::Time::now().toSec();
    if (!gnss_measurement_after_start_delay(meas_time))
    {
        ROS_INFO_THROTTLE(2.0, "GNSS ignored by start delay: %.2fs/%.2fs",
                          first_lidar_time > 0.0 ? meas_time - first_lidar_time : 0.0,
                          gnss_start_delay);
        return;
    }

    const double lat = msg->latitude * M_PI / 180.0;
    const double lon = msg->longitude * M_PI / 180.0;
    const double alt = msg->altitude;
    const V3D ecef = llh_to_ecef(lat, lon, alt);

    mtx_buffer.lock();
    if (!gnss_origin_set)
    {
        gnss_origin_lat = lat;
        gnss_origin_lon = lon;
        gnss_origin_ecef = ecef;
        gnss_origin_set = true;
        ROS_INFO("GNSS origin initialized at lat %.9f lon %.9f alt %.3f (status %d)",
                 msg->latitude, msg->longitude, alt, (int)msg->status.status);
    }

    GnssMeasure meas;
    meas.time = meas_time;

    meas.pos = ecef_to_enu(ecef);
    append_raw_gnss_path(meas.time, meas.pos);
    meas.status = (int)msg->status.status;
    meas.cov_type = (int)msg->position_covariance_type;
    meas.lat = msg->latitude;
    meas.lon = msg->longitude;
    meas.alt = msg->altitude;
    meas.raw_cov = M3D::Zero();
    meas.raw_cov(0, 0) = msg->position_covariance[0];
    meas.raw_cov(1, 1) = msg->position_covariance[4];
    meas.raw_cov(2, 2) = msg->position_covariance[8];
    
    double std_dev = gnss_pos_noise;
    if (msg->status.status >= 2) std_dev = 0.05;
    else if (msg->status.status == 1) std_dev = 0.5;

    meas.cov = M3D::Identity() * std_dev * std_dev;
    if (msg->position_covariance_type != sensor_msgs::NavSatFix::COVARIANCE_TYPE_UNKNOWN)
    {
        const double cov_x = msg->position_covariance[0];
        const double cov_y = msg->position_covariance[4];
        const double cov_z = msg->position_covariance[8];
        if (isfinite(cov_x) && cov_x > 0.0) meas.cov(0, 0) = std::max(cov_x, gnss_min_cov);
        if (isfinite(cov_y) && cov_y > 0.0) meas.cov(1, 1) = std::max(cov_y, gnss_min_cov);
        if (isfinite(cov_z) && cov_z > 0.0) meas.cov(2, 2) = std::max(cov_z, gnss_min_cov);
    }

    RuntimeStatusLogRow row;
    row.record = "rtk_raw";
    row.t = meas.time;
    row.gnss_time = meas.time;
    row.status = meas.status;
    row.cov_type = meas.cov_type;
    row.lat = meas.lat;
    row.lon = meas.lon;
    row.alt = meas.alt;
    row.raw_e = meas.pos(0);
    row.raw_n = meas.pos(1);
    row.raw_u = meas.pos(2);
    row.raw_cov_x = meas.raw_cov(0, 0);
    row.raw_cov_y = meas.raw_cov(1, 1);
    row.raw_cov_z = meas.raw_cov(2, 2);
    row.used_cov_x = meas.cov(0, 0);
    row.used_cov_y = meas.cov(1, 1);
    row.used_cov_z = meas.cov(2, 2);
    write_runtime_status_row(row);

    gnss_buffer.push_back(meas);
    while (gnss_buffer.size() > 200) gnss_buffer.pop_front();
    mtx_buffer.unlock();
}

bool pop_gnss_measurement(const double t, GnssMeasure &meas)
{
    if (!gnss_en || gnss_buffer.empty()) return false;

    mtx_buffer.lock();
    bool found = false;
    while (!gnss_buffer.empty() && gnss_buffer.front().time <= t)
    {
        meas = gnss_buffer.front();
        gnss_buffer.pop_front();
        found = true;
    }
    mtx_buffer.unlock();

    return found && fabs(t - meas.time) <= gnss_max_age;
}

M3D yaw_rotation_matrix(const double yaw)
{
    M3D R_yaw;
    R_yaw << cos(yaw), -sin(yaw), 0.0,
             sin(yaw),  cos(yaw), 0.0,
             0.0,       0.0,      1.0;
    return R_yaw;
}

M3D pitch_rotation_matrix(const double pitch)
{
    M3D R_pitch;
    R_pitch <<  cos(pitch), 0.0, sin(pitch),
                0.0,        1.0, 0.0,
               -sin(pitch), 0.0, cos(pitch);
    return R_pitch;
}

M3D enu_to_map_rotation_matrix(const double yaw)
{
    const double pitch = gnss_pitch_deg * M_PI / 180.0;
    return yaw_rotation_matrix(yaw) * pitch_rotation_matrix(pitch);
}

geometry_msgs::Quaternion quaternion_from_rotation(const M3D &R)
{
    Eigen::Quaterniond q(R);
    q.normalize();
    geometry_msgs::Quaternion msg;
    msg.x = q.x();
    msg.y = q.y();
    msg.z = q.z();
    msg.w = q.w();
    return msg;
}

bool get_compass_alignment_yaw(const double t, const state_ikfom &state, double &enu_to_map_yaw)
{
    CompassMeasure meas;
    if (!pop_compass_measurement(t, meas)) return false;

    const double state_yaw = SO3ToEuler(state.rot)[2] * M_PI / 180.0;
    const double compass_body_yaw_enu = normalize_angle_rad(meas.yaw + compass_yaw_offset_deg * M_PI / 180.0);
    enu_to_map_yaw = normalize_angle_rad(state_yaw - compass_body_yaw_enu);

    ROS_INFO("COMPASS ALIGN: enu_to_map_yaw=%.3f state_yaw=%.3f compass_body_yaw=%.3f raw_yaw=%.3f offset=%.3f",
             enu_to_map_yaw * 180.0 / M_PI, state_yaw * 180.0 / M_PI,
             compass_body_yaw_enu * 180.0 / M_PI, meas.yaw * 180.0 / M_PI, compass_yaw_offset_deg);
    return true;
}

V3D rtk_body_from_antenna(const V3D &antenna_pos, const M3D &body_rot)
{
    return antenna_pos - body_rot * Gnss_T_wrt_IMU;
}

void publish_rtk_odometry(const double stamp, const V3D &body_pos, const M3D &body_rot, const M3D &cov_enu)
{
    if (!pubRtkOdom) return;

    rtkOdom.header.stamp = ros::Time().fromSec(stamp);
    rtkOdom.header.frame_id = "camera_init";
    rtkOdom.child_frame_id = "rtk_body";
    rtkOdom.pose.pose.position.x = body_pos(0);
    rtkOdom.pose.pose.position.y = body_pos(1);
    rtkOdom.pose.pose.position.z = body_pos(2);
    rtkOdom.pose.pose.orientation = quaternion_from_rotation(body_rot);

    for (int i = 0; i < 36; i++) rtkOdom.pose.covariance[i] = 0.0;
    const M3D cov_map = gnss_R_enu_to_map * cov_enu * gnss_R_enu_to_map.transpose();
    rtkOdom.pose.covariance[0] = cov_map(0, 0);
    rtkOdom.pose.covariance[1] = cov_map(0, 1);
    rtkOdom.pose.covariance[2] = cov_map(0, 2);
    rtkOdom.pose.covariance[6] = cov_map(1, 0);
    rtkOdom.pose.covariance[7] = cov_map(1, 1);
    rtkOdom.pose.covariance[8] = cov_map(1, 2);
    rtkOdom.pose.covariance[12] = cov_map(2, 0);
    rtkOdom.pose.covariance[13] = cov_map(2, 1);
    rtkOdom.pose.covariance[14] = cov_map(2, 2);

    pubRtkOdom.publish(rtkOdom);
}

void append_path_pose(nav_msgs::Path &path_msg, const double stamp, const V3D &pos, const M3D &body_rot)
{
    geometry_msgs::PoseStamped pose_stamped;
    pose_stamped.header.stamp = ros::Time().fromSec(stamp);
    pose_stamped.header.frame_id = "camera_init";
    pose_stamped.pose.position.x = pos(0);
    pose_stamped.pose.position.y = pos(1);
    pose_stamped.pose.position.z = pos(2);
    pose_stamped.pose.orientation = quaternion_from_rotation(body_rot);

    path_msg.header.stamp = pose_stamped.header.stamp;
    path_msg.header.frame_id = pose_stamped.header.frame_id;
    path_msg.poses.push_back(pose_stamped);
}

void append_aligned_rtk_path(const double stamp, const V3D &antenna_pos, const V3D &body_pos,
                             const M3D &body_rot, const M3D &cov_enu)
{
    append_path_pose(rtk_antenna_path_msg, stamp, antenna_pos, body_rot);
    append_path_pose(rtk_path_msg, stamp, body_pos, body_rot);
    publish_rtk_odometry(stamp, body_pos, body_rot, cov_enu);

    if (fout_rtk_path)
    {
        fout_rtk_path << fixed << setprecision(9)
                      << stamp << " "
                      << body_pos(0) << " "
                      << body_pos(1) << " "
                      << body_pos(2) << endl;
    }
}

M3D compute_gravity_alignment(const state_ikfom &state)
{
    V3D gravity_vec(state.grav[0], state.grav[1], state.grav[2]);
    V3D g_dir = -gravity_vec / gravity_vec.norm();
    V3D v1(0.0, 0.0, 1.0);
    V3D v = v1.cross(g_dir);
    double c = v1.dot(g_dir);
    if (fabs(c + 1.0) > 1e-4)
    {
        M3D vx;
        vx << 0.0, -v(2), v(1),
              v(2), 0.0, -v(0),
              -v(1), v(0), 0.0;
        return M3D::Identity() + vx + vx * vx * (1.0 - c) / (1.0 - c * c);
    }
    return -M3D::Identity();
}

bool estimate_initial_trajectory_yaw(const M3D &R_align, double &yaw, V3D &offset,
                                     const bool use_yaw_prior = false,
                                     const double yaw_prior = 0.0,
                                     const double yaw_refine_limit = 0.0)
{
    const int N = initial_alignment_buffer.size();
    if (N < gnss_align_init_samples) return false;

    const InitialAlignmentSample &first = initial_alignment_buffer.front();
    const InitialAlignmentSample &last = initial_alignment_buffer.back();
    const double elapsed = last.time - first.time;
    const V3D gps_first = R_align * first.gps_enu;
    const V3D gps_last = R_align * last.gps_enu;
    const double gps_disp = (gps_last - gps_first).head<2>().norm();
    const double lio_disp = (last.lio_map - first.lio_map).head<2>().norm();
    if (elapsed < gnss_align_init_time || gps_disp < gnss_align_min_distance || lio_disp < gnss_align_min_distance)
    {
        ROS_INFO_THROTTLE(1.0,
                          "GNSS trajectory align waiting: samples=%d/%d time=%.2f/%.2f gps_disp=%.2f/%.2f lio_disp=%.2f/%.2f",
                          N, gnss_align_init_samples, elapsed, gnss_align_init_time,
                          gps_disp, gnss_align_min_distance, lio_disp, gnss_align_min_distance);
        return false;
    }

    double sum_gps_x = 0.0, sum_gps_y = 0.0, sum_gps_z = 0.0;
    double sum_lio_x = 0.0, sum_lio_y = 0.0, sum_lio_z = 0.0;
    for (int i = 0; i < N; i++)
    {
        V3D gps_proj = R_align * initial_alignment_buffer[i].gps_enu;
        sum_gps_x += gps_proj(0);
        sum_gps_y += gps_proj(1);
        sum_gps_z += gps_proj(2);
        sum_lio_x += initial_alignment_buffer[i].lio_map(0);
        sum_lio_y += initial_alignment_buffer[i].lio_map(1);
        sum_lio_z += initial_alignment_buffer[i].lio_map(2);
    }

    const double mean_gps_x = sum_gps_x / N;
    const double mean_gps_y = sum_gps_y / N;
    const double mean_gps_z = sum_gps_z / N;
    const double mean_lio_x = sum_lio_x / N;
    const double mean_lio_y = sum_lio_y / N;
    const double mean_lio_z = sum_lio_z / N;

    double A = 0.0;
    double B = 0.0;
    for (int i = 0; i < N; i++)
    {
        V3D gps_proj = R_align * initial_alignment_buffer[i].gps_enu;
        const double dx = gps_proj(0) - mean_gps_x;
        const double dy = gps_proj(1) - mean_gps_y;
        const double qx = initial_alignment_buffer[i].lio_map(0) - mean_lio_x;
        const double qy = initial_alignment_buffer[i].lio_map(1) - mean_lio_y;

        A += dx * qx + dy * qy;
        B += dx * qy - dy * qx;
    }

    const double optimal_yaw = atan2(B, A);
    yaw = optimal_yaw;
    if (use_yaw_prior)
    {
        double diff = normalize_angle_rad(optimal_yaw - yaw_prior);
        diff = std::max(-yaw_refine_limit, std::min(yaw_refine_limit, diff));
        yaw = normalize_angle_rad(yaw_prior + diff);
    }

    M3D R_yaw;
    R_yaw << cos(yaw), -sin(yaw), 0.0,
             sin(yaw),  cos(yaw), 0.0,
             0.0,       0.0,      1.0;
    const M3D R = R_yaw * R_align;

    V3D mean_gps(mean_gps_x, mean_gps_y, mean_gps_z);
    V3D mean_lio(mean_lio_x, mean_lio_y, mean_lio_z);
    offset = mean_lio - R * mean_gps;
    if (!gnss_use_altitude)
    {
        offset(2) = mean_lio(2);
    }

    if (use_yaw_prior)
    {
        ROS_INFO("GNSS compass-init trajectory align ready: yaw=%.3f deg prior=%.3f optimal=%.3f refine=%.3f/%.3f deg samples=%d time=%.2f gps_disp=%.2f lio_disp=%.2f",
                 yaw * 180.0 / M_PI, yaw_prior * 180.0 / M_PI, optimal_yaw * 180.0 / M_PI,
                 normalize_angle_rad(yaw - yaw_prior) * 180.0 / M_PI,
                 yaw_refine_limit * 180.0 / M_PI, N, elapsed, gps_disp, lio_disp);
    }
    else
    {
        ROS_INFO("GNSS trajectory align ready: yaw=%.3f deg samples=%d time=%.2f gps_disp=%.2f lio_disp=%.2f",
                 yaw * 180.0 / M_PI, N, elapsed, gps_disp, lio_disp);
    }
    return true;
}

void publish_initial_aligned_rtk_path()
{
    for (int i = 0; i < (int)initial_alignment_buffer.size(); i++)
    {
        const InitialAlignmentSample &sample = initial_alignment_buffer[i];
        V3D antenna_pos = gnss_R_enu_to_map * sample.gps_enu + gnss_map_offset;
        V3D body_pos = rtk_body_from_antenna(antenna_pos, sample.lio_rot);
        append_aligned_rtk_path(sample.time, antenna_pos, body_pos, sample.lio_rot, Eye3d * gnss_pos_noise * gnss_pos_noise);
    }
}

void fill_gnss_runtime_fields(RuntimeStatusLogRow &row, const GnssMeasure &meas)
{
    row.gnss_time = meas.time;
    row.status = meas.status;
    row.cov_type = meas.cov_type;
    row.lat = meas.lat;
    row.lon = meas.lon;
    row.alt = meas.alt;
    row.raw_e = meas.pos(0);
    row.raw_n = meas.pos(1);
    row.raw_u = meas.pos(2);
    row.raw_cov_x = meas.raw_cov(0, 0);
    row.raw_cov_y = meas.raw_cov(1, 1);
    row.raw_cov_z = meas.raw_cov(2, 2);
    row.used_cov_x = meas.cov(0, 0);
    row.used_cov_y = meas.cov(1, 1);
    row.used_cov_z = meas.cov(2, 2);
}

void fill_state_runtime_fields(RuntimeStatusLogRow &row, const state_ikfom &state,
                               const esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &P)
{
    const V3D euler = SO3ToEuler(state.rot);
    row.state_x = state.pos(0);
    row.state_y = state.pos(1);
    row.state_z = state.pos(2);
    row.roll_deg = euler(0);
    row.pitch_deg = euler(1);
    row.yaw_state_deg = euler(2);
    row.vel_x = state.vel(0);
    row.vel_y = state.vel(1);
    row.vel_z = state.vel(2);
    row.p_pos_x = P(0, 0);
    row.p_pos_y = P(1, 1);
    row.p_pos_z = P(2, 2);
    row.p_rot_x = P(3, 3);
    row.p_rot_y = P(4, 4);
    row.p_rot_z = P(5, 5);
}

void apply_gnss_update(const double t)
{
    GnssMeasure meas;
    if (!pop_gnss_measurement(t, meas)) return;

    static double yaw_offset_filter = gnss_yaw_deg * M_PI / 180.0;
    static bool yaw_filter_inited = false;
    static M3D R_align = M3D::Identity();

    state_ikfom state = kf.get_x();
    esekfom::esekf<state_ikfom, 12, input_ikfom>::cov P = kf.get_P();

    const V3D pred = state.pos + state.rot * Gnss_T_wrt_IMU;
    double compass_enu_to_map_yaw = 0.0;
    const bool compass_align_mode = (gnss_align_mode == "compass" || gnss_align_mode == "compass_init");
    const bool need_compass_yaw = (compass_align_mode && !gnss_map_align_set);
    const bool compass_yaw_valid = need_compass_yaw && get_compass_alignment_yaw(t, state, compass_enu_to_map_yaw);
    
    // Extrapolate GNSS position to current LiDAR time using LIO velocity to compensate for time-sync lag
    V3D meas_enu = meas.pos;
    if (gnss_map_align_set)
    {
        V3D vel_enu = gnss_R_enu_to_map.transpose() * state.vel;
        meas_enu += vel_enu * (t - meas.time);
    }
    
    // Z coordinate handling depending on gnss_use_altitude
    if (!gnss_use_altitude)
    {
        meas_enu(2) = 0.0;
    }

    if (!gnss_map_align_set)
    {
        // For compass/param alignment the ENU frame is only rotated around Z by yaw.
        // Translation is initialized once to put the first RTK antenna point at the
        // LIO-predicted antenna position; later samples keep this rigid transform.
        R_align = (gnss_align_mode == "trajectory") ? compute_gravity_alignment(state) : Eye3d;

        if (gnss_align_mode == "trajectory")
        {
            InitialAlignmentSample sample;
            sample.time = meas.time;
            sample.gps_enu = meas_enu;
            sample.lio_map = pred;
            sample.lio_body_map = state.pos;
            sample.lio_rot = state.rot.toRotationMatrix();
            initial_alignment_buffer.push_back(sample);
            while (initial_alignment_buffer.size() > 200)
            {
                initial_alignment_buffer.pop_front();
            }

            V3D trajectory_offset = Zero3d;
            if (!estimate_initial_trajectory_yaw(R_align, yaw_offset_filter, trajectory_offset,
                                                 false, yaw_offset_filter, 0.0))
            {
                RuntimeStatusLogRow row;
                row.record = "gnss_init_wait_trajectory";
                row.t = t;
                row.lidar_time = t;
                row.gnss_age = t - meas.time;
                row.align_set = gnss_map_align_set ? 1 : 0;
                row.gps_update_count = gps_update_count;
                row.align_yaw_deg = yaw_offset_filter * 180.0 / M_PI;
                row.align_pitch_deg = gnss_pitch_deg;
                fill_gnss_runtime_fields(row, meas);
                fill_state_runtime_fields(row, state, P);
                write_runtime_status_row(row);
                return;
            }

            gnss_R_enu_to_map = enu_to_map_rotation_matrix(yaw_offset_filter) * R_align;
            gnss_map_offset = trajectory_offset;
            gnss_map_align_set = true;
            publish_initial_aligned_rtk_path();
        }
        else
        {
            if (compass_align_mode && !compass_yaw_valid)
            {
                ROS_WARN_THROTTLE(1.0, "GNSS compass align waiting for valid compass yaw");
                RuntimeStatusLogRow row;
                row.record = "gnss_init_wait_compass";
                row.t = t;
                row.lidar_time = t;
                row.gnss_age = t - meas.time;
                row.align_set = gnss_map_align_set ? 1 : 0;
                row.gps_update_count = gps_update_count;
                fill_gnss_runtime_fields(row, meas);
                fill_state_runtime_fields(row, state, P);
                write_runtime_status_row(row);
                return;
            }
        
            yaw_offset_filter = compass_align_mode ? compass_enu_to_map_yaw : gnss_yaw_deg * M_PI / 180.0;
            yaw_filter_inited = true;
                 
            gnss_R_enu_to_map = enu_to_map_rotation_matrix(yaw_offset_filter) * R_align;
            gnss_map_offset = pred - gnss_R_enu_to_map * meas_enu;
            gnss_map_align_set = true;
            const M3D body_rot = state.rot.toRotationMatrix();
            V3D rtk_antenna_pos = gnss_R_enu_to_map * meas_enu + gnss_map_offset;
            V3D rtk_body_pos = rtk_body_from_antenna(rtk_antenna_pos, body_rot);
            append_aligned_rtk_path(meas.time, rtk_antenna_pos, rtk_body_pos, body_rot, meas.cov);
        }
        
        ofstream fout_align;
        fout_align.open(DEBUG_FILE_DIR("gnss_align.txt"), ios::out);
        if (fout_align)
        {
            fout_align << gnss_R_enu_to_map(0,0) << " " << gnss_R_enu_to_map(0,1) << " " << gnss_R_enu_to_map(0,2) << " "
                       << gnss_R_enu_to_map(1,0) << " " << gnss_R_enu_to_map(1,1) << " " << gnss_R_enu_to_map(1,2) << " "
                       << gnss_R_enu_to_map(2,0) << " " << gnss_R_enu_to_map(2,1) << " " << gnss_R_enu_to_map(2,2) << endl;
            fout_align << gnss_map_offset(0) << " " << gnss_map_offset(1) << " " << gnss_map_offset(2) << endl;
            fout_align.close();
        }
        ROS_INFO("GNSS 3D alignment matrix computed:\n[%.4f, %.4f, %.4f\n %.4f, %.4f, %.4f\n %.4f, %.4f, %.4f]",
                 gnss_R_enu_to_map(0,0), gnss_R_enu_to_map(0,1), gnss_R_enu_to_map(0,2),
                 gnss_R_enu_to_map(1,0), gnss_R_enu_to_map(1,1), gnss_R_enu_to_map(1,2),
                 gnss_R_enu_to_map(2,0), gnss_R_enu_to_map(2,1), gnss_R_enu_to_map(2,2));
        ROS_INFO("GNSS map offset initialized to: %.4f, %.4f, %.4f",
                 gnss_map_offset(0), gnss_map_offset(1), gnss_map_offset(2));
        {
            RuntimeStatusLogRow row;
            row.record = "gnss_align";
            row.t = t;
            row.lidar_time = t;
            row.gnss_age = t - meas.time;
            row.align_set = gnss_map_align_set ? 1 : 0;
            row.gps_update_count = gps_update_count;
            row.align_yaw_deg = yaw_offset_filter * 180.0 / M_PI;
            row.align_pitch_deg = gnss_pitch_deg;
            V3D aligned_meas = gnss_R_enu_to_map * meas_enu + gnss_map_offset;
            V3D aligned_body = rtk_body_from_antenna(aligned_meas, state.rot.toRotationMatrix());
            V3D align_residual = aligned_meas - pred;
            row.meas_x = aligned_body(0);
            row.meas_y = aligned_body(1);
            row.meas_z = aligned_body(2);
            row.residual_x = align_residual(0);
            row.residual_y = align_residual(1);
            row.residual_z = align_residual(2);
            row.residual_h = align_residual.head<2>().norm();
            fill_gnss_runtime_fields(row, meas);
            fill_state_runtime_fields(row, state, P);
            write_runtime_status_row(row);
        }
        if (!gnss_fusion_update_en)
        {
            return;
        }
    }
    else
    {
        if (gnss_align_mode == "trajectory")
        {
            // Trajectory mode keeps the old windowed alignment refinement.
            AlignmentPair ap;
            ap.gps_enu = meas_enu;
            ap.lio_map = pred;
            alignment_buffer.push_back(ap);
            while (alignment_buffer.size() > 50)
            {
                alignment_buffer.pop_front();
            }
            
            // 3. Compute optimal alignment using Kabsch algorithm (Procrustes alignment)
            int N = alignment_buffer.size();
            if (N >= 5)
            {
                double sum_gps_x = 0, sum_gps_y = 0;
                double sum_lio_x = 0, sum_lio_y = 0;
                
                for (int i = 0; i < N; i++)
                {
                    V3D gps_proj = R_align * alignment_buffer[i].gps_enu;
                    sum_gps_x += gps_proj(0);
                    sum_gps_y += gps_proj(1);
                    
                    sum_lio_x += alignment_buffer[i].lio_map(0);
                    sum_lio_y += alignment_buffer[i].lio_map(1);
                }
                
                double mean_gps_x = sum_gps_x / N;
                double mean_gps_y = sum_gps_y / N;
                double mean_lio_x = sum_lio_x / N;
                double mean_lio_y = sum_lio_y / N;
                
                double A = 0.0;
                double B = 0.0;
                double gps_var_x = 0.0;
                double gps_var_y = 0.0;
                
                for (int i = 0; i < N; i++)
                {
                    V3D gps_proj = R_align * alignment_buffer[i].gps_enu;
                    double dx = gps_proj(0) - mean_gps_x;
                    double dy = gps_proj(1) - mean_gps_y;
                    
                    double qx = alignment_buffer[i].lio_map(0) - mean_lio_x;
                    double qy = alignment_buffer[i].lio_map(1) - mean_lio_y;
                    
                    A += (dx * qx + dy * qy);
                    B += (dx * qy - dy * qx);
                    
                    gps_var_x += dx * dx;
                    gps_var_y += dy * dy;
                }
                
                double gps_std = sqrt((gps_var_x + gps_var_y) / N);
                
                if (gps_std > 2.0)
                {
                    double optimal_yaw = atan2(B, A);
                    double alpha = 0.1; // trajectory yaw correction gain
                    double diff = normalize_angle_rad(optimal_yaw - yaw_offset_filter);
                    
                    yaw_offset_filter = normalize_angle_rad(yaw_offset_filter + alpha * diff);
                }
                         
                gnss_R_enu_to_map = enu_to_map_rotation_matrix(yaw_offset_filter) * R_align;
                
                // Update translation offset using centroids
                V3D mean_gps(mean_gps_x, mean_gps_y, 0.0);
                V3D mean_lio(mean_lio_x, mean_lio_y, 0.0);
                
                V3D target_offset = mean_lio - gnss_R_enu_to_map * mean_gps;
                
                if (!gnss_use_altitude)
                {
                    target_offset(2) = mean_lio(2); // keep Z residual mathematically zero
                }
                else
                {
                    double mean_gps_z = 0.0;
                    for (int i = 0; i < N; i++) mean_gps_z += alignment_buffer[i].gps_enu(2);
                    mean_gps_z /= N;
                    target_offset(2) = mean_lio(2) - mean_gps_z;
                }
                
                double beta = 0.1; // translation gain (smooth but fast enough to track drift)
                gnss_map_offset = (1.0 - beta) * gnss_map_offset + beta * target_offset;
            }
        }

        V3D meas_pos_temp = gnss_R_enu_to_map * meas_enu + gnss_map_offset;
        const M3D body_rot = state.rot.toRotationMatrix();
        V3D body_pos_temp = rtk_body_from_antenna(meas_pos_temp, body_rot);
        append_aligned_rtk_path(meas.time, meas_pos_temp, body_pos_temp, body_rot, meas.cov);
        V3D residual_temp = meas_pos_temp - pred;
        V3D residual_enu_temp = gnss_R_enu_to_map.transpose() * residual_temp;
        
        double horiz_err = residual_enu_temp.head<2>().norm();
        if (gnss_fusion_update_en && gps_update_count > 10 && horiz_err > gnss_reject_horiz_thresh)
        {
            ROS_WARN("GPS update rejected: horizontal residual %.3f exceeds threshold %.3fm",
                     horiz_err, gnss_reject_horiz_thresh);
            RuntimeStatusLogRow row;
            row.record = "gnss_update_reject_horiz";
            row.t = t;
            row.lidar_time = t;
            row.gnss_age = t - meas.time;
            row.accepted = 0;
            row.align_set = gnss_map_align_set ? 1 : 0;
            row.gps_update_count = gps_update_count;
            row.meas_x = body_pos_temp(0);
            row.meas_y = body_pos_temp(1);
            row.meas_z = body_pos_temp(2);
            row.residual_x = residual_temp(0);
            row.residual_y = residual_temp(1);
            row.residual_z = residual_temp(2);
            row.residual_h = horiz_err;
            fill_gnss_runtime_fields(row, meas);
            fill_state_runtime_fields(row, state, P);
            write_runtime_status_row(row);
            return;
        }
        
        if (gnss_fusion_update_en && gnss_use_altitude)
        {
            double vert_err = fabs(residual_enu_temp(2));
            if (gps_update_count > 10 && vert_err > gnss_reject_vert_thresh)
            {
                ROS_WARN("GPS update rejected: vertical residual %.3f exceeds threshold %.3fm",
                         vert_err, gnss_reject_vert_thresh);
                RuntimeStatusLogRow row;
                row.record = "gnss_update_reject_vert";
                row.t = t;
                row.lidar_time = t;
                row.gnss_age = t - meas.time;
                row.accepted = 0;
                row.align_set = gnss_map_align_set ? 1 : 0;
                row.gps_update_count = gps_update_count;
                row.meas_x = body_pos_temp(0);
                row.meas_y = body_pos_temp(1);
                row.meas_z = body_pos_temp(2);
                row.residual_x = residual_temp(0);
                row.residual_y = residual_temp(1);
                row.residual_z = residual_temp(2);
                row.residual_h = horiz_err;
                fill_gnss_runtime_fields(row, meas);
                fill_state_runtime_fields(row, state, P);
                write_runtime_status_row(row);
                return;
            }
        }
        if (!gnss_fusion_update_en)
        {
            RuntimeStatusLogRow row;
            row.record = "gnss_display_only";
            row.t = t;
            row.lidar_time = t;
            row.gnss_age = t - meas.time;
            row.accepted = 0;
            row.align_set = gnss_map_align_set ? 1 : 0;
            row.gps_update_count = gps_update_count;
            row.meas_x = body_pos_temp(0);
            row.meas_y = body_pos_temp(1);
            row.meas_z = body_pos_temp(2);
            row.residual_x = residual_temp(0);
            row.residual_y = residual_temp(1);
            row.residual_z = residual_temp(2);
            row.residual_h = horiz_err;
            fill_gnss_runtime_fields(row, meas);
            fill_state_runtime_fields(row, state, P);
            write_runtime_status_row(row);
            return;
        }
    }

    V3D meas_pos = gnss_R_enu_to_map * meas_enu + gnss_map_offset;

    M3D lever_skew;
    lever_skew << SKEW_SYM_MATRX(Gnss_T_wrt_IMU);

    // EKF Covariance Inflation: Add reasonable process noise to allow tracking LIO drift
    M3D P_pos = P.block<3, 3>(0, 0);
    M3D P_enu = gnss_R_enu_to_map.transpose() * P_pos * gnss_R_enu_to_map;
    P_enu(0, 0) += 0.002; // std dev ~ 4.5cm per frame (10Hz)
    P_enu(1, 1) += 0.002;
    P_enu(2, 2) += 0.001;
    P.block<3, 3>(0, 0) = gnss_R_enu_to_map * P_enu * gnss_R_enu_to_map.transpose();

    // Define 3D measurement matrix and residual in map frame
    Eigen::Matrix<double, 3, 23> H = Eigen::Matrix<double, 3, 23>::Zero();
    H.block<3, 3>(0, 0) = M3D::Identity();
    if (gnss_update_attitude_en)
    {
        H.block<3, 3>(0, 3) = -state.rot.toRotationMatrix() * lever_skew;
    }

    const M3D meas_body_rot = state.rot.toRotationMatrix();
    const V3D meas_body_pos = rtk_body_from_antenna(meas_pos, meas_body_rot);
    V3D residual = meas_pos - pred;

    // Define measurement covariance R (balance speed and smoothness with a 2.0m noise floor)
    M3D cov_enu = meas.cov;
    double rtk_noise = 2.0; // 2.0m noise floor for loosely-coupled GPS to smooth state corrections
    cov_enu(0, 0) = std::max(cov_enu(0, 0), rtk_noise * rtk_noise);
    cov_enu(1, 1) = std::max(cov_enu(1, 1), rtk_noise * rtk_noise);
    if (!gnss_use_altitude)
    {
        cov_enu(2, 2) = 100000.0; // ignore vertical GPS constraint completely
    }
    else
    {
        cov_enu(2, 2) = std::max(cov_enu(2, 2), rtk_noise * rtk_noise);
    }
    M3D R = gnss_R_enu_to_map * cov_enu * gnss_R_enu_to_map.transpose();

    // 3D EKF Update
    const M3D S = H * P * H.transpose() + R;
    const Eigen::Matrix<double, 23, 3> K = P * H.transpose() * S.inverse();
    Eigen::Matrix<double, 23, 1> dx = K * residual;
    const V3D rot_dx_raw(dx(3), dx(4), dx(5));
    if (!gnss_update_attitude_en)
    {
        dx(3) = 0.0;
        dx(4) = 0.0;
        dx(5) = 0.0;
    }

    // Clamp position correction to prevent unexpected spikes
    const double max_pos_step = 0.05; // limit correction to max 5cm per update to guarantee zero mapping distortion
    double pos_dx_norm = sqrt(dx(0)*dx(0) + dx(1)*dx(1) + dx(2)*dx(2));
    if (pos_dx_norm > max_pos_step)
    {
        double scale = max_pos_step / pos_dx_norm;
        dx(0) *= scale;
        dx(1) *= scale;
        dx(2) *= scale;
    }

    ROS_INFO("GPS RTK: resid = %.3f %.3f %.3f | pos_dx = %.4f %.4f %.4f (pos_raw=%.3f) | rot_dx_raw = %.5f %.5f %.5f att_update=%d",
             residual(0), residual(1), residual(2), dx(0), dx(1), dx(2), pos_dx_norm,
             rot_dx_raw(0), rot_dx_raw(1), rot_dx_raw(2), gnss_update_attitude_en);

    // Covariance update
    const Eigen::Matrix<double, 23, 23> I_KH = Eigen::Matrix<double, 23, 23>::Identity() - K * H;
    state.boxplus(dx);
    P = I_KH * P * I_KH.transpose() + K * R * K.transpose();

    kf.change_x(state);
    kf.change_P(P);
    state_point = state;
    pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;
    gps_update_count++;

    RuntimeStatusLogRow row;
    row.record = "gnss_update";
    row.t = t;
    row.lidar_time = t;
    row.gnss_age = t - meas.time;
    row.accepted = 1;
    row.align_set = gnss_map_align_set ? 1 : 0;
    row.gps_update_count = gps_update_count;
    row.meas_x = meas_body_pos(0);
    row.meas_y = meas_body_pos(1);
    row.meas_z = meas_body_pos(2);
    row.residual_x = residual(0);
    row.residual_y = residual(1);
    row.residual_z = residual(2);
    row.residual_h = residual.head<2>().norm();
    row.dx_x = dx(0);
    row.dx_y = dx(1);
    row.dx_z = dx(2);
    row.pos_dx_norm = pos_dx_norm;
    row.rot_dx_x = rot_dx_raw(0);
    row.rot_dx_y = rot_dx_raw(1);
    row.rot_dx_z = rot_dx_raw(2);
    fill_gnss_runtime_fields(row, meas);
    fill_state_runtime_fields(row, state, P);
    write_runtime_status_row(row);

}

double lidar_mean_scantime = 0.0;
int    scan_num = 0;
bool sync_packages(MeasureGroup &meas)
{
    if (lidar_buffer.empty() || imu_buffer.empty()) {
        return false;
    }

    /*** push a lidar scan ***/
    if(!lidar_pushed)
    {
        meas.lidar = lidar_buffer.front();
        meas.lidar_beg_time = time_buffer.front();


        if (meas.lidar->points.size() <= 1) // time too little
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
            ROS_WARN("Too few input point cloud!\n");
        }
        else if (meas.lidar->points.back().curvature / double(1000) < 0.5 * lidar_mean_scantime)
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
        }
        else
        {
            scan_num ++;
            lidar_end_time = meas.lidar_beg_time + meas.lidar->points.back().curvature / double(1000);
            lidar_mean_scantime += (meas.lidar->points.back().curvature / double(1000) - lidar_mean_scantime) / scan_num;
        }
        if(lidar_type == MARSIM)
            lidar_end_time = meas.lidar_beg_time;

        meas.lidar_end_time = lidar_end_time;

        lidar_pushed = true;
    }

    if (last_timestamp_imu < lidar_end_time)
    {
        return false;
    }

    /*** push imu data, and pop from imu buffer ***/
    double imu_time = imu_buffer.front()->header.stamp.toSec();
    meas.imu.clear();
    while ((!imu_buffer.empty()) && (imu_time < lidar_end_time))
    {
        imu_time = imu_buffer.front()->header.stamp.toSec();
        if(imu_time > lidar_end_time) break;
        meas.imu.push_back(imu_buffer.front());
        imu_buffer.pop_front();
    }

    lidar_buffer.pop_front();
    time_buffer.pop_front();
    lidar_pushed = false;
    return true;
}

int process_increments = 0;
void map_incremental()
{
    PointVector PointToAdd;
    PointVector PointNoNeedDownsample;
    PointToAdd.reserve(feats_down_size);
    PointNoNeedDownsample.reserve(feats_down_size);
    for (int i = 0; i < feats_down_size; i++)
    {
        /* transform to world frame */
        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
        /* decide if need add to map */
        if (!Nearest_Points[i].empty() && flg_EKF_inited)
        {
            const PointVector &points_near = Nearest_Points[i];
            bool need_add = true;
            BoxPointType Box_of_Point;
            PointType downsample_result, mid_point; 
            mid_point.x = floor(feats_down_world->points[i].x/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.y = floor(feats_down_world->points[i].y/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.z = floor(feats_down_world->points[i].z/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            float dist  = calc_dist(feats_down_world->points[i],mid_point);
            if (fabs(points_near[0].x - mid_point.x) > 0.5 * filter_size_map_min && fabs(points_near[0].y - mid_point.y) > 0.5 * filter_size_map_min && fabs(points_near[0].z - mid_point.z) > 0.5 * filter_size_map_min){
                PointNoNeedDownsample.push_back(feats_down_world->points[i]);
                continue;
            }
            for (int readd_i = 0; readd_i < NUM_MATCH_POINTS; readd_i ++)
            {
                if (points_near.size() < NUM_MATCH_POINTS) break;
                if (calc_dist(points_near[readd_i], mid_point) < dist)
                {
                    need_add = false;
                    break;
                }
            }
            if (need_add) PointToAdd.push_back(feats_down_world->points[i]);
        }
        else
        {
            PointToAdd.push_back(feats_down_world->points[i]);
        }
    }

    double st_time = omp_get_wtime();
    add_point_size = ikdtree.Add_Points(PointToAdd, true);
    ikdtree.Add_Points(PointNoNeedDownsample, false); 
    add_point_size = PointToAdd.size() + PointNoNeedDownsample.size();
    kdtree_incremental_time = omp_get_wtime() - st_time;
}

PointCloudXYZI::Ptr pcl_wait_pub(new PointCloudXYZI(500000, 1));
PointCloudXYZI::Ptr pcl_wait_save(new PointCloudXYZI());
void publish_frame_world(const ros::Publisher & pubLaserCloudFull)
{
    if(scan_pub_en)
    {
        PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
        int size = laserCloudFullRes->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&laserCloudFullRes->points[i], \
                                &laserCloudWorld->points[i]);
        }

        sensor_msgs::PointCloud2 laserCloudmsg;
        pcl::toROSMsg(*laserCloudWorld, laserCloudmsg);
        laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
        laserCloudmsg.header.frame_id = "camera_init";
        pubLaserCloudFull.publish(laserCloudmsg);
        publish_count -= PUBFRAME_PERIOD;
    }

    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. noted that pcd save will influence the real-time performences **/
    if (pcd_save_en)
    {
        int size = feats_undistort->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&feats_undistort->points[i], \
                                &laserCloudWorld->points[i]);
        }
        *pcl_wait_save += *laserCloudWorld;

        static int scan_wait_num = 0;
        scan_wait_num ++;
        if (pcl_wait_save->size() > 0 && pcd_save_interval > 0  && scan_wait_num >= pcd_save_interval)
        {
            pcd_index ++;
            string all_points_dir(string(string(ROOT_DIR) + "PCD/scans_") + to_string(pcd_index) + string(".pcd"));
            pcl::PCDWriter pcd_writer;
            cout << "current scan saved to /PCD/" << all_points_dir << endl;
            pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
            pcl_wait_save->clear();
            scan_wait_num = 0;
        }
    }
}

void publish_frame_body(const ros::Publisher & pubLaserCloudFull_body)
{
    int size = feats_undistort->points.size();
    PointCloudXYZI::Ptr laserCloudIMUBody(new PointCloudXYZI(size, 1));

    for (int i = 0; i < size; i++)
    {
        RGBpointBodyLidarToIMU(&feats_undistort->points[i], \
                            &laserCloudIMUBody->points[i]);
    }

    sensor_msgs::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*laserCloudIMUBody, laserCloudmsg);
    laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudmsg.header.frame_id = "body";
    pubLaserCloudFull_body.publish(laserCloudmsg);
    publish_count -= PUBFRAME_PERIOD;
}

void publish_effect_world(const ros::Publisher & pubLaserCloudEffect)
{
    PointCloudXYZI::Ptr laserCloudWorld( \
                    new PointCloudXYZI(effct_feat_num, 1));
    for (int i = 0; i < effct_feat_num; i++)
    {
        RGBpointBodyToWorld(&laserCloudOri->points[i], \
                            &laserCloudWorld->points[i]);
    }
    sensor_msgs::PointCloud2 laserCloudFullRes3;
    pcl::toROSMsg(*laserCloudWorld, laserCloudFullRes3);
    laserCloudFullRes3.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudFullRes3.header.frame_id = "camera_init";
    pubLaserCloudEffect.publish(laserCloudFullRes3);
}

void publish_map(const ros::Publisher & pubLaserCloudMap)
{
    sensor_msgs::PointCloud2 laserCloudMap;
    pcl::toROSMsg(*featsFromMap, laserCloudMap);
    laserCloudMap.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudMap.header.frame_id = "camera_init";
    pubLaserCloudMap.publish(laserCloudMap);
}

template<typename T>
void set_posestamp(T & out)
{
    out.pose.position.x = state_point.pos(0);
    out.pose.position.y = state_point.pos(1);
    out.pose.position.z = state_point.pos(2);
    out.pose.orientation.x = geoQuat.x;
    out.pose.orientation.y = geoQuat.y;
    out.pose.orientation.z = geoQuat.z;
    out.pose.orientation.w = geoQuat.w;
    
}

void publish_odometry(const ros::Publisher & pubOdomAftMapped)
{
    odomAftMapped.header.frame_id = "camera_init";
    odomAftMapped.child_frame_id = "body";
    odomAftMapped.header.stamp = ros::Time().fromSec(lidar_end_time);// ros::Time().fromSec(lidar_end_time);
    set_posestamp(odomAftMapped.pose);
    pubOdomAftMapped.publish(odomAftMapped);
    auto P = kf.get_P();
    for (int i = 0; i < 6; i ++)
    {
        int k = i < 3 ? i + 3 : i - 3;
        odomAftMapped.pose.covariance[i*6 + 0] = P(k, 3);
        odomAftMapped.pose.covariance[i*6 + 1] = P(k, 4);
        odomAftMapped.pose.covariance[i*6 + 2] = P(k, 5);
        odomAftMapped.pose.covariance[i*6 + 3] = P(k, 0);
        odomAftMapped.pose.covariance[i*6 + 4] = P(k, 1);
        odomAftMapped.pose.covariance[i*6 + 5] = P(k, 2);
    }

    static tf::TransformBroadcaster br;
    tf::Transform                   transform;
    tf::Quaternion                  q;
    transform.setOrigin(tf::Vector3(odomAftMapped.pose.pose.position.x, \
                                    odomAftMapped.pose.pose.position.y, \
                                    odomAftMapped.pose.pose.position.z));
    q.setW(odomAftMapped.pose.pose.orientation.w);
    q.setX(odomAftMapped.pose.pose.orientation.x);
    q.setY(odomAftMapped.pose.pose.orientation.y);
    q.setZ(odomAftMapped.pose.pose.orientation.z);
    transform.setRotation( q );
    br.sendTransform( tf::StampedTransform( transform, odomAftMapped.header.stamp, "camera_init", "body" ) );

    // Publish TF from world to camera_init using GNSS calibration
    if (gnss_map_align_set)
    {
        tf::Transform transform_world_to_map;
        transform_world_to_map.setOrigin(tf::Vector3(gnss_map_offset(0), gnss_map_offset(1), gnss_map_offset(2)));
        tf::Matrix3x3 tf_R(gnss_R_enu_to_map(0,0), gnss_R_enu_to_map(0,1), gnss_R_enu_to_map(0,2),
                           gnss_R_enu_to_map(1,0), gnss_R_enu_to_map(1,1), gnss_R_enu_to_map(1,2),
                           gnss_R_enu_to_map(2,0), gnss_R_enu_to_map(2,1), gnss_R_enu_to_map(2,2));
        tf::Quaternion tf_q;
        tf_R.getRotation(tf_q);
        transform_world_to_map.setRotation(tf_q);
        br.sendTransform(tf::StampedTransform(transform_world_to_map, odomAftMapped.header.stamp, "world", "camera_init"));
    }
    else
    {
        tf::Transform transform_world_to_map;
        transform_world_to_map.setIdentity();
        br.sendTransform(tf::StampedTransform(transform_world_to_map, odomAftMapped.header.stamp, "world", "camera_init"));
    }
}

void publish_path(const ros::Publisher pubPath)
{
    set_posestamp(msg_body_pose);
    msg_body_pose.header.stamp = ros::Time().fromSec(lidar_end_time);
    msg_body_pose.header.frame_id = "camera_init";

    /*** if path is too large, the rvis will crash ***/
    static int jjj = 0;
    jjj++;
    if (jjj % 10 == 0) 
    {
        path.header.stamp = ros::Time().fromSec(lidar_end_time);
        path.poses.push_back(msg_body_pose);
        pubPath.publish(path);
    }
}

void h_share_model(state_ikfom &s, esekfom::dyn_share_datastruct<double> &ekfom_data)
{
    double match_start = omp_get_wtime();
    laserCloudOri->clear(); 
    corr_normvect->clear(); 
    total_residual = 0.0; 

    /** closest surface search and residual computation **/
    #ifdef MP_EN
        omp_set_num_threads(MP_PROC_NUM);
        #pragma omp parallel for
    #endif
    for (int i = 0; i < feats_down_size; i++)
    {
        PointType &point_body  = feats_down_body->points[i]; 
        PointType &point_world = feats_down_world->points[i]; 

        /* transform to world frame */
        V3D p_body(point_body.x, point_body.y, point_body.z);
        V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);
        point_world.x = p_global(0);
        point_world.y = p_global(1);
        point_world.z = p_global(2);
        point_world.intensity = point_body.intensity;

        vector<float> pointSearchSqDis(NUM_MATCH_POINTS);

        auto &points_near = Nearest_Points[i];

        if (ekfom_data.converge)
        {
            /** Find the closest surfaces in the map **/
            ikdtree.Nearest_Search(point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis);
            point_selected_surf[i] = points_near.size() < NUM_MATCH_POINTS ? false : pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5 ? false : true;
        }

        if (!point_selected_surf[i]) continue;

        VF(4) pabcd;
        point_selected_surf[i] = false;
        if (esti_plane(pabcd, points_near, 0.1f))
        {
            float pd2 = pabcd(0) * point_world.x + pabcd(1) * point_world.y + pabcd(2) * point_world.z + pabcd(3);
            float s = 1 - 0.9 * fabs(pd2) / sqrt(p_body.norm());

            if (s > 0.9)
            {
                point_selected_surf[i] = true;
                normvec->points[i].x = pabcd(0);
                normvec->points[i].y = pabcd(1);
                normvec->points[i].z = pabcd(2);
                normvec->points[i].intensity = pd2;
                res_last[i] = abs(pd2);
            }
        }
    }
    
    effct_feat_num = 0;

    for (int i = 0; i < feats_down_size; i++)
    {
        if (point_selected_surf[i])
        {
            laserCloudOri->points[effct_feat_num] = feats_down_body->points[i];
            corr_normvect->points[effct_feat_num] = normvec->points[i];
            total_residual += res_last[i];
            effct_feat_num ++;
        }
    }

    if (effct_feat_num < 1)
    {
        ekfom_data.valid = false;
        ROS_WARN("No Effective Points! \n");
        return;
    }

    res_mean_last = total_residual / effct_feat_num;
    match_time  += omp_get_wtime() - match_start;
    double solve_start_  = omp_get_wtime();
    
    /*** Computation of Measuremnt Jacobian matrix H and measurents vector ***/
    ekfom_data.h_x = MatrixXd::Zero(effct_feat_num, 12); //23
    ekfom_data.h.resize(effct_feat_num);

    for (int i = 0; i < effct_feat_num; i++)
    {
        const PointType &laser_p  = laserCloudOri->points[i];
        V3D point_this_be(laser_p.x, laser_p.y, laser_p.z);
        M3D point_be_crossmat;
        point_be_crossmat << SKEW_SYM_MATRX(point_this_be);
        V3D point_this = s.offset_R_L_I * point_this_be + s.offset_T_L_I;
        M3D point_crossmat;
        point_crossmat<<SKEW_SYM_MATRX(point_this);

        /*** get the normal vector of closest surface/corner ***/
        const PointType &norm_p = corr_normvect->points[i];
        V3D norm_vec(norm_p.x, norm_p.y, norm_p.z);

        /*** calculate the Measuremnt Jacobian matrix H ***/
        V3D C(s.rot.conjugate() *norm_vec);
        V3D A(point_crossmat * C);
        if (extrinsic_est_en)
        {
            V3D B(point_be_crossmat * s.offset_R_L_I.conjugate() * C); //s.rot.conjugate()*norm_vec);
            ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), VEC_FROM_ARRAY(B), VEC_FROM_ARRAY(C);
        }
        else
        {
            ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
        }

        /*** Measuremnt: distance to the closest surface/corner ***/
        ekfom_data.h(i) = -norm_p.intensity;
    }
    solve_time += omp_get_wtime() - solve_start_;
}

int main(int argc, char** argv)
{
    ros::init(argc, argv, "laserMapping");
    ros::NodeHandle nh;

    nh.param<bool>("publish/path_en",path_en, true);
    nh.param<bool>("publish/scan_publish_en",scan_pub_en, true);
    nh.param<bool>("publish/dense_publish_en",dense_pub_en, true);
    nh.param<bool>("publish/scan_bodyframe_pub_en",scan_body_pub_en, true);
    nh.param<int>("max_iteration",NUM_MAX_ITERATIONS,4);
    nh.param<string>("map_file_path",map_file_path,"");
    nh.param<string>("common/lid_topic",lid_topic,"/livox/lidar");
    nh.param<string>("common/imu_topic", imu_topic,"/livox/imu");
    nh.param<bool>("common/gnss_en", gnss_en, false);
    nh.param<string>("common/gnss_topic", gnss_topic, "/fix");
    nh.param<int>("common/gnss_min_status", gnss_min_status, 2);
    nh.param<double>("common/gnss_pos_noise", gnss_pos_noise, 1.0);
    nh.param<double>("common/gnss_min_cov", gnss_min_cov, 0.01);
    nh.param<double>("common/gnss_max_age", gnss_max_age, 0.2);
    nh.param<double>("common/gnss_time_offset", gnss_time_offset, 0.0);
    nh.param<double>("common/gnss_yaw_deg", gnss_yaw_deg, 0.0);
    nh.param<double>("common/gnss_pitch_deg", gnss_pitch_deg, 0.0);
    nh.param<double>("common/gnss_start_delay", gnss_start_delay, 0.0);
    nh.param<bool>("common/gnss_use_altitude", gnss_use_altitude, true);
    nh.param<double>("common/gnss_reject_horiz_thresh", gnss_reject_horiz_thresh, 30.0);
    nh.param<double>("common/gnss_reject_vert_thresh", gnss_reject_vert_thresh, 30.0);
    nh.param<bool>("common/gnss_fusion_update_en", gnss_fusion_update_en, false);
    nh.param<bool>("common/gnss_update_attitude_en", gnss_update_attitude_en, false);
    nh.param<string>("common/gnss_align_mode", gnss_align_mode, "trajectory");
    nh.param<int>("common/gnss_align_init_samples", gnss_align_init_samples, 40);
    nh.param<double>("common/gnss_align_init_time", gnss_align_init_time, 50.0);
    nh.param<double>("common/gnss_align_min_distance", gnss_align_min_distance, 15.0);
    nh.param<double>("common/gnss_compass_init_yaw_refine_deg", gnss_compass_init_yaw_refine_deg, 10.0);
    nh.param<bool>("common/compass_en", compass_en, false);
    nh.param<string>("common/compass_topic", compass_topic, "/compass");
    nh.param<string>("common/compass_msg_type", compass_msg_type, "imu");
    nh.param<double>("common/compass_time_offset", compass_time_offset, 0.0);
    nh.param<double>("common/compass_max_age", compass_max_age, 0.2);
    nh.param<double>("common/compass_yaw_offset_deg", compass_yaw_offset_deg, gnss_yaw_deg);
    nh.param<double>("common/compass_max_step_deg", compass_max_step_deg, 5.0);
    nh.param<double>("common/compass_yaw_gain", compass_yaw_gain, 0.2);
    nh.param<bool>("common/compass_yaw_in_degrees", compass_yaw_in_degrees, false);
    nh.param<bool>("common/compass_heading_clockwise_north", compass_heading_clockwise_north, false);
    nh.param<bool>("common/time_sync_en", time_sync_en, false);
    nh.param<double>("common/time_offset_lidar_to_imu", time_diff_lidar_to_imu, 0.0);
    nh.param<double>("filter_size_corner",filter_size_corner_min,0.5);
    nh.param<double>("filter_size_surf",filter_size_surf_min,0.5);
    nh.param<double>("filter_size_map",filter_size_map_min,0.5);
    nh.param<double>("cube_side_length",cube_len,200);
    nh.param<float>("mapping/det_range",DET_RANGE,300.f);
    nh.param<double>("mapping/fov_degree",fov_deg,180);
    nh.param<double>("mapping/gyr_cov",gyr_cov,0.1);
    nh.param<double>("mapping/acc_cov",acc_cov,0.1);
    nh.param<double>("mapping/b_gyr_cov",b_gyr_cov,0.0001);
    nh.param<double>("mapping/b_acc_cov",b_acc_cov,0.0001);
    nh.param<double>("preprocess/blind", p_pre->blind, 0.01);
    nh.param<int>("preprocess/lidar_type", lidar_type, AVIA);
    nh.param<int>("preprocess/scan_line", p_pre->N_SCANS, 16);
    nh.param<int>("preprocess/timestamp_unit", p_pre->time_unit, US);
    nh.param<int>("preprocess/scan_rate", p_pre->SCAN_RATE, 10);
    nh.param<int>("point_filter_num", p_pre->point_filter_num, 2);
    nh.param<bool>("feature_extract_enable", p_pre->feature_enabled, false);
    nh.param<bool>("runtime_pos_log_enable", runtime_pos_log, 0);
    nh.param<bool>("mapping/extrinsic_est_en", extrinsic_est_en, true);
    nh.param<bool>("pcd_save/pcd_save_en", pcd_save_en, false);
    nh.param<int>("pcd_save/interval", pcd_save_interval, -1);
    nh.param<vector<double>>("mapping/extrinsic_T", extrinT, vector<double>());
    nh.param<vector<double>>("mapping/extrinsic_R", extrinR, vector<double>());
    nh.param<vector<double>>("mapping/gnss_extrinsic_T", gnss_extrinT, vector<double>());

    p_pre->lidar_type = lidar_type;
    cout<<"p_pre->lidar_type "<<p_pre->lidar_type<<endl;
    
    path.header.stamp    = ros::Time::now();
    path.header.frame_id ="camera_init";

    /*** variables definition ***/
    int effect_feat_num = 0, frame_num = 0;
    double deltaT, deltaR, aver_time_consu = 0, aver_time_icp = 0, aver_time_match = 0, aver_time_incre = 0, aver_time_solve = 0, aver_time_const_H_time = 0;
    bool flg_EKF_converged, EKF_stop_flg = 0;
    
    FOV_DEG = (fov_deg + 10.0) > 179.9 ? 179.9 : (fov_deg + 10.0);
    HALF_FOV_COS = cos((FOV_DEG) * 0.5 * PI_M / 180.0);

    _featsArray.reset(new PointCloudXYZI());

    memset(point_selected_surf, true, sizeof(point_selected_surf));
    memset(res_last, -1000.0f, sizeof(res_last));
    downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
    downSizeFilterMap.setLeafSize(filter_size_map_min, filter_size_map_min, filter_size_map_min);
    memset(point_selected_surf, true, sizeof(point_selected_surf));
    memset(res_last, -1000.0f, sizeof(res_last));

    Lidar_T_wrt_IMU<<VEC_FROM_ARRAY(extrinT);
    Lidar_R_wrt_IMU<<MAT_FROM_ARRAY(extrinR);
    Gnss_T_wrt_IMU<<VEC_FROM_ARRAY(gnss_extrinT);
    const double gnss_yaw = gnss_yaw_deg * M_PI / 180.0;
    gnss_R_enu_to_map = enu_to_map_rotation_matrix(gnss_yaw);
    p_imu->set_extrinsic(Lidar_T_wrt_IMU, Lidar_R_wrt_IMU);
    p_imu->set_gyr_cov(V3D(gyr_cov, gyr_cov, gyr_cov));
    p_imu->set_acc_cov(V3D(acc_cov, acc_cov, acc_cov));
    p_imu->set_gyr_bias_cov(V3D(b_gyr_cov, b_gyr_cov, b_gyr_cov));
    p_imu->set_acc_bias_cov(V3D(b_acc_cov, b_acc_cov, b_acc_cov));
    p_imu->lidar_type = lidar_type;
    double epsi[23] = {0.001};
    fill(epsi, epsi+23, 0.001);
    kf.init_dyn_share(get_f, df_dx, df_dw, h_share_model, NUM_MAX_ITERATIONS, epsi);

    /*** debug record ***/
    FILE *fp;
    string pos_log_dir = root_dir + "/Log/pos_log.txt";
    fp = fopen(pos_log_dir.c_str(),"w");

    ofstream fout_pre, fout_out, fout_dbg;
    fout_pre.open(DEBUG_FILE_DIR("mat_pre.txt"),ios::out);
    fout_out.open(DEBUG_FILE_DIR("mat_out.txt"),ios::out);
    fout_dbg.open(DEBUG_FILE_DIR("dbg.txt"),ios::out);
    fout_rtk_path.open(DEBUG_FILE_DIR("rtk_path.txt"), ios::out);
    fout_runtime_status.open(DEBUG_FILE_DIR("runtime_status.csv"), ios::out);
    write_runtime_status_header();
    if (fout_pre && fout_out)
        cout << "~~~~"<<ROOT_DIR<<" file opened" << endl;
    else
        cout << "~~~~"<<ROOT_DIR<<" doesn't exist" << endl;

    /*** ROS subscribe initialization ***/
    ros::Subscriber sub_pcl = p_pre->lidar_type == AVIA ? \
        nh.subscribe(lid_topic, 200000, livox_pcl_cbk) : \
        nh.subscribe(lid_topic, 200000, standard_pcl_cbk);
    ros::Subscriber sub_imu = nh.subscribe(imu_topic, 200000, imu_cbk);
    ros::Subscriber sub_gnss;
    if (gnss_en)
    {
        sub_gnss = nh.subscribe(gnss_topic, 2000, gnss_cbk);
        ROS_INFO("GNSS fusion enabled, topic: %s", gnss_topic.c_str());
    }
    ros::Subscriber sub_compass;
    if (compass_en)
    {
        if (compass_msg_type == "heading" || compass_msg_type == "float64" || compass_msg_type == "std_msgs/Float64")
        {
            sub_compass = nh.subscribe(compass_topic, 2000, compass_heading_cbk);
        }
        else
        {
            sub_compass = nh.subscribe(compass_topic, 2000, compass_cbk);
        }
        ROS_INFO("Compass yaw alignment enabled, mode: %s, topic: %s, msg_type: %s, yaw offset: %.3f deg, pitch: %.3f deg, gnss_start_delay: %.3f s, degrees: %d, clockwise_north: %d",
                 gnss_align_mode.c_str(), compass_topic.c_str(), compass_msg_type.c_str(),
                 compass_yaw_offset_deg, gnss_pitch_deg, gnss_start_delay,
                 compass_yaw_in_degrees, compass_heading_clockwise_north);
    }
    ros::Publisher pubLaserCloudFull = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_registered", 100000);
    ros::Publisher pubLaserCloudFull_body = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_registered_body", 100000);
    ros::Publisher pubLaserCloudEffect = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_effected", 100000);
    ros::Publisher pubLaserCloudMap = nh.advertise<sensor_msgs::PointCloud2>
            ("/Laser_map", 100000);
    ros::Publisher pubOdomAftMapped = nh.advertise<nav_msgs::Odometry> 
            ("/Odometry", 100000);
    ros::Publisher pubPath          = nh.advertise<nav_msgs::Path> 
            ("/path", 100000);
    ros::Publisher pubGnssPath      = nh.advertise<nav_msgs::Path> 
            ("/gps_path", 100000);
    ros::Publisher pubRtkPath       = nh.advertise<nav_msgs::Path>
            ("/rtk_path", 100000);
    ros::Publisher pubRtkAntennaPath = nh.advertise<nav_msgs::Path>
            ("/rtk_antenna_path", 100000);
    pubRtkOdom = nh.advertise<nav_msgs::Odometry>
            ("/rtk_odometry", 100000);
//------------------------------------------------------------------------------------------------------
    signal(SIGINT, SigHandle);
    ros::Rate rate(5000);
    bool status = ros::ok();
    while (status)
    {
        if (flg_exit) break;
        ros::spinOnce();
        if(sync_packages(Measures)) 
        {
            if (flg_first_scan)
            {
                first_lidar_time = Measures.lidar_beg_time;
                p_imu->first_lidar_time = first_lidar_time;
                flg_first_scan = false;
                continue;
            }

            double t0,t1,t2,t3,t4,t5,match_start, solve_start, svd_time;

            match_time = 0;
            kdtree_search_time = 0.0;
            solve_time = 0;
            solve_const_H_time = 0;
            svd_time   = 0;
            t0 = omp_get_wtime();

            p_imu->Process(Measures, kf, feats_undistort);
            state_point = kf.get_x();
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;

            if (feats_undistort->empty() || (feats_undistort == NULL))
            {
                ROS_WARN("No point, skip this scan!\n");
                continue;
            }

            flg_EKF_inited = (Measures.lidar_beg_time - first_lidar_time) < INIT_TIME ? \
                            false : true;
            /*** Segment the map in lidar FOV ***/
            lasermap_fov_segment();

            /*** downsample the feature points in a scan ***/
            downSizeFilterSurf.setInputCloud(feats_undistort);
            downSizeFilterSurf.filter(*feats_down_body);
            t1 = omp_get_wtime();
            feats_down_size = feats_down_body->points.size();
            /*** initialize the map kdtree ***/
            if(ikdtree.Root_Node == nullptr)
            {
                if(feats_down_size > 5)
                {
                    ikdtree.set_downsample_param(filter_size_map_min);
                    feats_down_world->resize(feats_down_size);
                    for(int i = 0; i < feats_down_size; i++)
                    {
                        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
                    }
                    ikdtree.Build(feats_down_world->points);
                }
                continue;
            }
            int featsFromMapNum = ikdtree.validnum();
            kdtree_size_st = ikdtree.size();
            
            // cout<<"[ mapping ]: In num: "<<feats_undistort->points.size()<<" downsamp "<<feats_down_size<<" Map num: "<<featsFromMapNum<<"effect num:"<<effct_feat_num<<endl;

            /*** ICP and iterated Kalman filter update ***/
            if (feats_down_size < 5)
            {
                ROS_WARN("No point, skip this scan!\n");
                continue;
            }
            
            normvec->resize(feats_down_size);
            feats_down_world->resize(feats_down_size);

            V3D ext_euler = SO3ToEuler(state_point.offset_R_L_I);
            fout_pre<<setw(20)<<Measures.lidar_beg_time - first_lidar_time<<" "<<euler_cur.transpose()<<" "<< state_point.pos.transpose()<<" "<<ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<< " " << state_point.vel.transpose() \
            <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<< endl;

            if(0) // If you need to see map point, change to "if(1)"
            {
                PointVector ().swap(ikdtree.PCL_Storage);
                ikdtree.flatten(ikdtree.Root_Node, ikdtree.PCL_Storage, NOT_RECORD);
                featsFromMap->clear();
                featsFromMap->points = ikdtree.PCL_Storage;
            }

            pointSearchInd_surf.resize(feats_down_size);
            Nearest_Points.resize(feats_down_size);
            int  rematch_num = 0;
            bool nearest_search_en = true; //

            t2 = omp_get_wtime();
            
            /*** iterated state estimation ***/
            double t_update_start = omp_get_wtime();
            double solve_H_time = 0;
            kf.update_iterated_dyn_share_modified(LASER_POINT_COV, solve_H_time);
            apply_gnss_update(lidar_end_time);
            state_point = kf.get_x();
            euler_cur = SO3ToEuler(state_point.rot);
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;
            geoQuat.x = state_point.rot.coeffs()[0];
            geoQuat.y = state_point.rot.coeffs()[1];
            geoQuat.z = state_point.rot.coeffs()[2];
            geoQuat.w = state_point.rot.coeffs()[3];

            V3D ext_euler_out = SO3ToEuler(state_point.offset_R_L_I);
            esekfom::esekf<state_ikfom, 12, input_ikfom>::cov P_diag = kf.get_P();
            fout_out << setw(20) << Measures.lidar_beg_time - first_lidar_time << " " << euler_cur.transpose() << " " << state_point.pos.transpose() << " " << ext_euler_out.transpose() << " " << state_point.offset_T_L_I.transpose() << " " << state_point.vel.transpose() \
                     << " " << state_point.bg.transpose() << " " << state_point.ba.transpose() << " " << state_point.grav << " " << feats_undistort->points.size() << " " << effct_feat_num
                     << " " << P_diag(0,0) << " " << P_diag(1,1) << " " << P_diag(2,2)
                     << " " << P_diag(3,3) << " " << P_diag(4,4) << " " << P_diag(5,5)
                     << " " << P_diag(12,12) << " " << P_diag(13,13) << " " << P_diag(14,14)
                     << " " << P_diag(15,15) << " " << P_diag(16,16) << " " << P_diag(17,17)
                     << " " << P_diag(18,18) << " " << P_diag(19,19) << " " << P_diag(20,20) << endl;

            double t_update_end = omp_get_wtime();

            /******* Publish odometry *******/
            publish_odometry(pubOdomAftMapped);

            /*** add the feature points to map kdtree ***/
            t3 = omp_get_wtime();
            map_incremental();
            t5 = omp_get_wtime();

            RuntimeStatusLogRow frame_row;
            frame_row.record = "frame";
            frame_row.t = lidar_end_time;
            frame_row.lidar_time = Measures.lidar_beg_time;
            frame_row.align_set = gnss_map_align_set ? 1 : 0;
            frame_row.gps_update_count = gps_update_count;
            frame_row.feats_undistort_size = feats_undistort->points.size();
            frame_row.feats_down_size = feats_down_size;
            frame_row.map_points = ikdtree.size();
            frame_row.process_time = t5 - t0;
            frame_row.icp_time = t_update_end - t_update_start;
            mtx_buffer.lock();
            frame_row.lidar_buffer_size = lidar_buffer.size();
            frame_row.imu_buffer_size = imu_buffer.size();
            frame_row.gnss_buffer_size = gnss_buffer.size();
            frame_row.compass_buffer_size = compass_buffer.size();
            mtx_buffer.unlock();
            fill_state_runtime_fields(frame_row, state_point, kf.get_P());
            write_runtime_status_row(frame_row);
	            
            /******* Publish points *******/
            if (path_en)                         
            {
                publish_path(pubPath);
                gnss_path_msg.header.stamp = ros::Time().fromSec(lidar_end_time);
                gnss_path_msg.header.frame_id = "camera_init";
                pubGnssPath.publish(gnss_path_msg);
                rtk_path_msg.header.stamp = ros::Time().fromSec(lidar_end_time);
                rtk_path_msg.header.frame_id = "camera_init";
                pubRtkPath.publish(rtk_path_msg);
                rtk_antenna_path_msg.header.stamp = ros::Time().fromSec(lidar_end_time);
                rtk_antenna_path_msg.header.frame_id = "camera_init";
                pubRtkAntennaPath.publish(rtk_antenna_path_msg);
            }
            if (scan_pub_en || pcd_save_en)      publish_frame_world(pubLaserCloudFull);
            if (scan_pub_en && scan_body_pub_en) publish_frame_body(pubLaserCloudFull_body);
            // publish_effect_world(pubLaserCloudEffect);
            // publish_map(pubLaserCloudMap);

            /*** Debug variables ***/
            if (runtime_pos_log)
            {
                frame_num ++;
                kdtree_size_end = ikdtree.size();
                aver_time_consu = aver_time_consu * (frame_num - 1) / frame_num + (t5 - t0) / frame_num;
                aver_time_icp = aver_time_icp * (frame_num - 1)/frame_num + (t_update_end - t_update_start) / frame_num;
                aver_time_match = aver_time_match * (frame_num - 1)/frame_num + (match_time)/frame_num;
                aver_time_incre = aver_time_incre * (frame_num - 1)/frame_num + (kdtree_incremental_time)/frame_num;
                aver_time_solve = aver_time_solve * (frame_num - 1)/frame_num + (solve_time + solve_H_time)/frame_num;
                aver_time_const_H_time = aver_time_const_H_time * (frame_num - 1)/frame_num + solve_time / frame_num;
                T1[time_log_counter] = Measures.lidar_beg_time;
                s_plot[time_log_counter] = t5 - t0;
                s_plot2[time_log_counter] = feats_undistort->points.size();
                s_plot3[time_log_counter] = kdtree_incremental_time;
                s_plot4[time_log_counter] = kdtree_search_time;
                s_plot5[time_log_counter] = kdtree_delete_counter;
                s_plot6[time_log_counter] = kdtree_delete_time;
                s_plot7[time_log_counter] = kdtree_size_st;
                s_plot8[time_log_counter] = kdtree_size_end;
                s_plot9[time_log_counter] = aver_time_consu;
                s_plot10[time_log_counter] = add_point_size;
                time_log_counter ++;
                printf("[ mapping ]: time: IMU + Map + Input Downsample: %0.6f ave match: %0.6f ave solve: %0.6f  ave ICP: %0.6f  map incre: %0.6f ave total: %0.6f icp: %0.6f construct H: %0.6f \n",t1-t0,aver_time_match,aver_time_solve,t3-t1,t5-t3,aver_time_consu,aver_time_icp, aver_time_const_H_time);
                ext_euler = SO3ToEuler(state_point.offset_R_L_I);
                esekfom::esekf<state_ikfom, 12, input_ikfom>::cov P_diag = kf.get_P();
                fout_out << setw(20) << Measures.lidar_beg_time - first_lidar_time << " " << euler_cur.transpose() << " " << state_point.pos.transpose()<< " " << ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<<" "<< state_point.vel.transpose() \
                <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<<" "<<feats_undistort->points.size() << " " << effct_feat_num
                << " " << P_diag(0,0) << " " << P_diag(1,1) << " " << P_diag(2,2)
                << " " << P_diag(3,3) << " " << P_diag(4,4) << " " << P_diag(5,5)
                << " " << P_diag(12,12) << " " << P_diag(13,13) << " " << P_diag(14,14)
                << " " << P_diag(15,15) << " " << P_diag(16,16) << " " << P_diag(17,17)
                << " " << P_diag(18,18) << " " << P_diag(19,19) << " " << P_diag(20,20) << endl;
                dump_lio_state_to_log(fp);
            }
        }

        status = ros::ok();
        rate.sleep();
    }

    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. pcd save will largely influence the real-time performences **/
    if (pcl_wait_save->size() > 0 && pcd_save_en)
    {
        string file_name = string("scans.pcd");
        string all_points_dir(string(string(ROOT_DIR) + "PCD/") + file_name);
        pcl::PCDWriter pcd_writer;
        cout << "current scan saved to /PCD/" << file_name<<endl;
        pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
    }

    fout_out.close();
    fout_pre.close();

    if (runtime_pos_log)
    {
        vector<double> t, s_vec, s_vec2, s_vec3, s_vec4, s_vec5, s_vec6, s_vec7;    
        FILE *fp2;
        string log_dir = root_dir + "/Log/fast_lio_time_log.csv";
        fp2 = fopen(log_dir.c_str(),"w");
        fprintf(fp2,"time_stamp, total time, scan point size, incremental time, search time, delete size, delete time, tree size st, tree size end, add point size, preprocess time\n");
        for (int i = 0;i<time_log_counter; i++){
            fprintf(fp2,"%0.8f,%0.8f,%d,%0.8f,%0.8f,%d,%0.8f,%d,%d,%d,%0.8f\n",T1[i],s_plot[i],int(s_plot2[i]),s_plot3[i],s_plot4[i],int(s_plot5[i]),s_plot6[i],int(s_plot7[i]),int(s_plot8[i]), int(s_plot10[i]), s_plot11[i]);
            t.push_back(T1[i]);
            s_vec.push_back(s_plot9[i]);
            s_vec2.push_back(s_plot3[i] + s_plot6[i]);
            s_vec3.push_back(s_plot4[i]);
            s_vec5.push_back(s_plot[i]);
        }
        fclose(fp2);
    }

    return 0;
}
