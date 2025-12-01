/**
 * @file voxelMapping.cpp
 * @brief VoxelMap主算法文件
 * 
 * VoxelMap是一种基于自适应体素的概率LiDAR建图算法，
 * 本文件实现了完整的LiDAR-惯性里程计系统，主要功能包括:
 * 
 * 1. 传感器数据同步与预处理
 * 2. IMU前向传播与点云去畸变
 * 3. 迭代扩展卡尔曼滤波(IEKF)状态估计
 * 4. 自适应体素地图构建与更新
 * 
 * 算法核心思想:
 * - 使用自适应分辨率的体素表示环境中的平面
 * - 显式估计平面参数的不确定性(6×6协方差矩阵)
 * - 考虑点测量不确定性进行概率匹配
 * 
 * IEKF状态估计:
 * - 状态向量(18维): [rotation, position, velocity, bias_g, bias_a, gravity]
 * - 观测模型: 点到平面距离
 * - 考虑平面协方差和点协方差的观测噪声模型
 * 
 * 观测噪声模型:
 *   σ² = J_nq × Σ_plane × J_nq^T + n^T × Σ_point × n
 * 其中:
 *   - J_nq: 点到平面距离对平面参数的雅可比
 *   - Σ_plane: 平面协方差(6×6)
 *   - Σ_point: 点测量协方差(3×3)
 *   - n: 平面法向量
 */

#include "IMU_Processing.hpp"
#include "preprocess.h"
#include "voxel_map_util.hpp"
#include <Eigen/Core>
#include <common_lib.h>
#include <csignal>
#include <cv_bridge/cv_bridge.h>
#include <fstream>
#include <geometry_msgs/Vector3.h>
#include <image_transport/image_transport.h>
#include <livox_ros_driver/CustomMsg.h>
#include <math.h>
#include <mutex>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <opencv2/opencv.hpp>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <so3_math.h>
#include <tf/transform_broadcaster.h>
#include <tf/transform_datatypes.h>
#include <tf2_msgs/TFMessage.h>
#include <thread>
#include <unistd.h>
#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>
#include <voxel_map/States.h>

/// ==================== 算法参数定义 ====================

#define INIT_TIME (0.0)            ///< 系统初始化时间(秒)
#define CALIB_ANGLE_COV (0.01)     ///< 标定模式下的角度协方差

/// 标定与日志参数
bool calib_laser = false;          ///< 是否启用激光标定(kitti数据集用)
bool write_kitti_log = false;      ///< 是否写入kitti格式日志
std::string result_path = "";      ///< 结果保存路径

/// IMU参数
bool imu_en = true;                ///< IMU使能标志
std::vector<double> extrinT;       ///< LiDAR-IMU外参平移
std::vector<double> extrinR;       ///< LiDAR-IMU外参旋转

/// 发布参数
bool publish_voxel_map = false;    ///< 是否发布体素地图可视化
int publish_max_voxel_layer = 0;   ///< 发布的最大体素层级
bool publish_point_cloud = false;  ///< 是否发布点云
int pub_point_cloud_skip = 1;      ///< 点云发布降采样因子

double intensity_min_thr = 0.0, intensity_max_thr = 1.0;  ///< 强度阈值

/// ==================== 体素建图算法参数 ====================

/**
 * @brief 平面性判断阈值
 * 
 * 当平面拟合的最小特征值大于此阈值时，认为该体素内的点不构成有效平面
 * 较小的值表示更严格的平面判断
 */
double min_eigen_value = 0.003;

/**
 * @brief 八叉树最大层数
 * 
 * 控制体素的最小分辨率: min_size = max_voxel_size / 2^max_layer
 */
int max_layer = 0;

/**
 * @brief 体素内最大点数
 * 
 * max_cov_points_size: 用于协方差估计的最大点数
 * max_points_size: 体素内存储的最大点数
 */
int max_cov_points_size = 50;
int max_points_size = 50;

double sigma_num = 2.0;           ///< 匹配判断的sigma倍数(已废弃，使用3σ)
double max_voxel_size = 1.0;      ///< 最大体素尺寸(米)
std::vector<int> layer_size;      ///< 各层触发细分的点数阈值
// Eigen::Vector3d layer_size(20, 10, 10);
// avia
// velodyne
// Eigen::Vector3d layer_size(10, 6, 6);

/// ==================== 统计量记录 ====================

/// 点云使用统计
double mean_effect_points = 0;    ///< 平均有效匹配点数
double mean_ds_points = 0;        ///< 平均降采样后点数
double mean_raw_points = 0;       ///< 平均原始点数

/// 时间统计(毫秒)
double undistort_time_mean = 0;   ///< 平均去畸变时间
double down_sample_time_mean = 0; ///< 平均降采样时间
double calc_cov_time_mean = 0;    ///< 平均协方差计算时间
double scan_match_time_mean = 0;  ///< 平均扫描匹配时间
double ekf_solve_time_mean = 0;   ///< 平均EKF求解时间
double map_update_time_mean = 0;  ///< 平均地图更新时间

/// 线程同步
mutex mtx_buffer;                  ///< 数据缓冲区互斥锁
condition_variable sig_buffer;    ///< 数据同步条件变量

/// 轨迹统计
Eigen::Vector3d last_odom(0, 0, 0);             ///< 上一帧位置
Eigen::Matrix3d last_rot = Eigen::Matrix3d::Zero(); ///< 上一帧旋转
double trajectory_len = 0;                       ///< 累计轨迹长度

string map_file_path, lid_topic, imu_topic;
int scanIdx = 0;                    ///< 扫描帧索引

/// ==================== 算法运行时变量 ====================

int iterCount;                     ///< IEKF当前迭代次数
int feats_down_size;               ///< 降采样后点云大小
int NUM_MAX_ITERATIONS;            ///< IEKF最大迭代次数
int laserCloudValidNum;            ///< 有效点云数量
int effct_feat_num;                ///< 有效特征点数(成功匹配的点)
int time_log_counter;              ///< 时间日志计数器
int publish_count = 0;             ///< 发布计数

double first_lidar_time = 0;       ///< 第一帧LiDAR时间
double lidar_end_time = 0;         ///< 当前帧LiDAR结束时间
double res_mean_last = 0.05;       ///< 上一次平均残差
double total_distance = 0;         ///< 累计行驶距离
double gyr_cov_scale, acc_cov_scale; ///< IMU噪声缩放因子
double last_timestamp_lidar, last_timestamp_imu = -1.0; ///< 上一帧时间戳
double filter_size_corner_min, filter_size_surf_min, fov_deg; ///< 滤波器参数
double map_incremental_time, kdtree_search_time, total_time, scan_match_time,
    solve_time;                    ///< 各阶段耗时
bool lidar_pushed, flg_reset, flg_exit = false; ///< 状态标志
bool dense_map_en = true;          ///< 是否使用稠密点云进行发布

/// ==================== 数据缓冲区 ====================

deque<PointCloudXYZI::Ptr> lidar_buffer;         ///< LiDAR点云缓冲队列
deque<double> time_buffer;                        ///< 时间戳缓冲队列
deque<sensor_msgs::Imu::ConstPtr> imu_buffer;    ///< IMU数据缓冲队列

/// ==================== 点云变量 ====================

PointCloudXYZI::Ptr featsFromMap(new PointCloudXYZI());     ///< 地图中的特征点
PointCloudXYZI::Ptr cube_points_add(new PointCloudXYZI());  ///< 待添加到地图的点
PointCloudXYZI::Ptr feats_undistort(new PointCloudXYZI());  ///< 去畸变后的点云
PointCloudXYZI::Ptr feats_down_body(new PointCloudXYZI());  ///< 降采样后的体坐标系点云
PointCloudXYZI::Ptr feats_down_world(new PointCloudXYZI()); ///< 降采样后的世界坐标系点云
PointCloudXYZI::Ptr map_down_body(new PointCloudXYZI());    ///< 地图降采样体坐标系
PointCloudXYZI::Ptr normvec(new PointCloudXYZI(100000, 1)); ///< 法向量存储
PointCloudXYZI::Ptr laserCloudOri(new PointCloudXYZI(100000, 1)); ///< 原始激光点
PointCloudXYZI::Ptr laserCloudNoeffect(new PointCloudXYZI(100000, 1)); ///< 无效点
pcl::VoxelGrid<PointType> downSizeFilterSurf;    ///< 面特征降采样滤波器
pcl::VoxelGrid<PointType> downSizeFilterMap;     ///< 地图降采样滤波器

/// ==================== 状态变量 ====================

V3D euler_cur;                     ///< 当前欧拉角
V3D position_last(Zero3d);         ///< 上一时刻位置

/// 估计器输入输出
MeasureGroup Measures;             ///< 同步后的测量数据组
StatesGroup state;                 ///< 系统状态(18维)

/// ROS消息
nav_msgs::Path path;               ///< 轨迹路径
nav_msgs::Odometry odomAftMapped;  ///< 建图后的里程计
geometry_msgs::Quaternion geoQuat; ///< 四元数姿态
geometry_msgs::PoseStamped msg_body_pose; ///< 位姿消息

/// 预处理器
shared_ptr<Preprocess> p_pre(new Preprocess());

/**
 * @brief 信号处理函数
 * 捕获Ctrl+C信号，优雅退出程序
 */
void SigHandle(int sig) {
  flg_exit = true;
  ROS_WARN("catch sig %d", sig);
  sig_buffer.notify_all();
}

/**
 * @brief 按强度降序排列点
 */
const bool intensity_contrast(PointType &x, PointType &y) {
  return (x.intensity > y.intensity);
};

/**
 * @brief 按协方差大小升序排列点
 * 优先处理不确定性小的点
 */
const bool var_contrast(pointWithCov &x, pointWithCov &y) {
  return (x.cov.diagonal().norm() < y.cov.diagonal().norm());
};

/**
 * @brief 将LIO状态写入日志文件
 * 记录时间、姿态、位置、速度、偏置等信息
 */
inline void dump_lio_state_to_log(FILE *fp) {
  V3D rot_ang(Log(state.rot_end));
  fprintf(fp, "%lf ", Measures.lidar_beg_time - first_lidar_time);
  fprintf(fp, "%lf %lf %lf ", rot_ang(0), rot_ang(1), rot_ang(2)); // Angle
  fprintf(fp, "%lf %lf %lf ", state.pos_end(0), state.pos_end(1),
          state.pos_end(2)); // Pos
  fprintf(fp, "%lf %lf %lf ", state.vel_end(0), state.vel_end(1),
          state.vel_end(2)); // Vel
  fprintf(fp, "%lf %lf %lf ", state.bias_g(0), state.bias_g(1),
          state.bias_g(2)); // omega
  fprintf(fp, "%lf %lf %lf %lf ", scan_match_time, solve_time,
          map_incremental_time,
          total_time); // scan match, ekf, map incre, total
  fprintf(fp, "%d %d %d", feats_undistort->points.size(),
          feats_down_body->points.size(),
          effct_feat_num); // raw point number, effect number
  fprintf(fp, "\r\n");
  fflush(fp);
}

/**
 * @brief 输出KITTI格式的位姿日志
 * 
 * KITTI位姿格式: 12个数字表示3×4变换矩阵的前3行
 * 需要从LiDAR坐标系转换到相机坐标系
 */
inline void kitti_log(FILE *fp) {
  // LiDAR到相机的变换矩阵(KITTI数据集标定)
  Eigen::Matrix4d T_lidar_to_cam;
  T_lidar_to_cam << 0.00042768, -0.999967, -0.0080845, -0.01198, -0.00721062,
      0.0080811998, -0.99994131, -0.0540398, 0.999973864, 0.00048594,
      -0.0072069, -0.292196, 0, 0, 0, 1.0;
  V3D rot_ang(Log(state.rot_end));
  
  // 构建4×4变换矩阵
  MD(4, 4) T;
  T.block<3, 3>(0, 0) = state.rot_end;
  T.block<3, 1>(0, 3) = state.pos_end;
  T(3, 0) = 0;
  T(3, 1) = 0;
  T(3, 2) = 0;
  T(3, 3) = 1;
  
  // 转换到相机坐标系: T_cam = T_L2C × T_world_L × T_L2C^(-1)
  T = T_lidar_to_cam * T * T_lidar_to_cam.inverse();
  
  // 输出3×4矩阵(KITTI格式)
  for (int i = 0; i < 3; i++) {
    if (i == 2)
      fprintf(fp, "%lf %lf %lf %lf", T(i, 0), T(i, 1), T(i, 2), T(i, 3));
    else
      fprintf(fp, "%lf %lf %lf %lf ", T(i, 0), T(i, 1), T(i, 2), T(i, 3));
  }
  fprintf(fp, "\n");
  // Eigen::Quaterniond q(state.rot_end);
  // fprintf(fp, "%lf %lf %lf %lf %lf %lf %lf \r\n", state.pos_end[0],
  //         state.pos_end[1], state.pos_end[2], q.w(), q.x(), q.y(), q.z());
  fflush(fp);
}

/**
 * @brief 将点从体坐标系变换到世界坐标系
 * 
 * 变换公式:
 *   p_world = R × (p_body + t_LI) + t
 * 其中:
 *   - R: 当前姿态旋转矩阵 (state.rot_end)
 *   - t: 当前位置 (state.pos_end)
 *   - t_LI: LiDAR到IMU的平移外参
 * 
 * @param pi 输入点(体坐标系)
 * @param po 输出点(世界坐标系)
 */
// project the lidar scan to world frame
void pointBodyToWorld(PointType const *const pi, PointType *const po) {
  V3D p_body(pi->x, pi->y, pi->z);
  p_body = p_body + Lidar_offset_to_IMU;  // 补偿LiDAR-IMU外参
  V3D p_global(state.rot_end * (p_body) + state.pos_end);
  po->x = p_global(0);
  po->y = p_global(1);
  po->z = p_global(2);
  po->intensity = pi->intensity;
}

/**
 * @brief 将点从体坐标系变换到世界坐标系(模板版本)
 */
template <typename T>
void pointBodyToWorld(const Matrix<T, 3, 1> &pi, Matrix<T, 3, 1> &po) {
  V3D p_body(pi[0], pi[1], pi[2]);
  p_body = p_body + Lidar_offset_to_IMU;
  V3D p_global(state.rot_end * (p_body) + state.pos_end);
  po[0] = p_global(0);
  po[1] = p_global(1);
  po[2] = p_global(2);
}

/**
 * @brief 将带颜色信息的点从体坐标系变换到世界坐标系
 * 保留intensity、curvature和normal信息
 */
void RGBpointBodyToWorld(PointType const *const pi, PointType *const po) {
  V3D p_body(pi->x, pi->y, pi->z);
  V3D p_global(state.rot_end * (p_body) + state.pos_end);
  po->x = p_global(0);
  po->y = p_global(1);
  po->z = p_global(2);
  po->intensity = pi->intensity;
  po->curvature = pi->curvature;
  po->normal_x = pi->normal_x;
  po->normal_y = pi->normal_y;
  po->normal_z = pi->normal_z;
  float intensity = pi->intensity;
  intensity = intensity - floor(intensity);

  int reflection_map = intensity * 10000;
}

/**
 * @brief 标准ROS点云回调函数
 * 
 * 处理sensor_msgs::PointCloud2格式的点云消息
 * 支持Velodyne、Ouster等标准格式LiDAR
 */
void standard_pcl_cbk(const sensor_msgs::PointCloud2::ConstPtr &msg) {
  mtx_buffer.lock();
  // cout<<"got feature"<<endl;
  
  // 检测时间回退(通常是rosbag循环播放)
  if (msg->header.stamp.toSec() < last_timestamp_lidar) {
    ROS_ERROR("lidar loop back, clear buffer");
    lidar_buffer.clear();
  }
  // ROS_INFO("get point cloud at time: %.6f", msg->header.stamp.toSec());
  
  // 预处理点云并加入缓冲区
  PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
  p_pre->process(msg, ptr);
  lidar_buffer.push_back(ptr);
  time_buffer.push_back(msg->header.stamp.toSec());
  last_timestamp_lidar = msg->header.stamp.toSec();

  mtx_buffer.unlock();
  sig_buffer.notify_all();
}

/**
 * @brief Livox点云回调函数
 * 
 * 处理livox_ros_driver::CustomMsg格式的点云消息
 * 支持Livox AVIA等固态激光雷达
 */
void livox_pcl_cbk(const livox_ros_driver::CustomMsg::ConstPtr &msg) {
  mtx_buffer.lock();
  // cout << "got feature" << endl;
  
  // 检测时间回退
  if (msg->header.stamp.toSec() < last_timestamp_lidar) {
    ROS_ERROR("lidar loop back, clear buffer");
    lidar_buffer.clear();
  }
  // ROS_INFO("get point cloud at time: %.6f", msg->header.stamp.toSec());
  
  // 预处理点云并加入缓冲区
  PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
  p_pre->process(msg, ptr);
  lidar_buffer.push_back(ptr);
  time_buffer.push_back(msg->header.stamp.toSec());
  last_timestamp_lidar = msg->header.stamp.toSec();

  mtx_buffer.unlock();
  sig_buffer.notify_all();
}

/**
 * @brief IMU数据回调函数
 * 
 * 接收IMU数据并加入缓冲区
 * 包含时间回退检测
 */
void imu_cbk(const sensor_msgs::Imu::ConstPtr &msg_in) {
  publish_count++;
  sensor_msgs::Imu::Ptr msg(new sensor_msgs::Imu(*msg_in));

  double timestamp = msg->header.stamp.toSec();

  mtx_buffer.lock();

  // 检测时间回退
  if (timestamp < last_timestamp_imu) {
    ROS_ERROR("imu loop back, clear buffer");
    imu_buffer.clear();
    flg_reset = true;
  }

  last_timestamp_imu = timestamp;

  imu_buffer.push_back(msg);
  // cout << "got imu: " << timestamp << " imu size " << imu_buffer.size() <<
  // endl;
  mtx_buffer.unlock();
  sig_buffer.notify_all();
}

/**
 * @brief 数据同步函数
 * 
 * 将LiDAR和IMU数据进行时间同步，打包成MeasureGroup
 * 
 * 同步策略:
 * 1. 取一帧LiDAR数据
 * 2. 收集该帧时间范围内的所有IMU数据
 * 3. 确保IMU数据覆盖整个LiDAR帧时间
 * 
 * @param meas 输出的同步数据组
 * @return 同步是否成功
 */
bool sync_packages(MeasureGroup &meas) {
  // 无IMU模式: 直接返回LiDAR数据
  if (!imu_en) {
    if (!lidar_buffer.empty()) {
      // cout<<"meas.lidar->points.size(): "<<meas.lidar->points.size()<<endl;
      meas.lidar = lidar_buffer.front();
      meas.lidar_beg_time = time_buffer.front();
      time_buffer.pop_front();
      lidar_buffer.pop_front();
      return true;
    }

    return false;
  }

  // 检查缓冲区是否有数据
  if (lidar_buffer.empty() || imu_buffer.empty()) {
    return false;
  }

  /*** 获取一帧LiDAR数据 ***/
  if (!lidar_pushed) {
    meas.lidar = lidar_buffer.front();
    // 跳过空帧
    if (meas.lidar->points.size() <= 1) {
      lidar_buffer.pop_front();
      return false;
    }
    meas.lidar_beg_time = time_buffer.front();
    // 计算帧结束时间: 起始时间 + 最后一个点的时间偏移
    lidar_end_time = meas.lidar_beg_time +
                     meas.lidar->points.back().curvature / double(1000);
    lidar_pushed = true;
  }

  // 等待IMU数据覆盖整个LiDAR帧
  if (last_timestamp_imu < lidar_end_time) {
    return false;
  }

  /*** 收集该帧时间范围内的IMU数据 ***/
  double imu_time = imu_buffer.front()->header.stamp.toSec();
  meas.imu.clear();
  while ((!imu_buffer.empty()) && (imu_time < lidar_end_time)) {
    imu_time = imu_buffer.front()->header.stamp.toSec();
    // 预留20ms的IMU数据余量
    if (imu_time > lidar_end_time + 0.02)
      break;
    meas.imu.push_back(imu_buffer.front());
    imu_buffer.pop_front();
  }

  // 清理缓冲区
  lidar_buffer.pop_front();
  time_buffer.pop_front();
  lidar_pushed = false;
  return true;
}

/**
 * @brief 发布世界坐标系下的点云
 * 
 * @param pubLaserCloudFullRes ROS发布器
 * @param point_skip 降采样因子(每point_skip个点发布一个)
 */
void publish_frame_world(const ros::Publisher &pubLaserCloudFullRes,
                         const int point_skip) {
  // 选择稠密点云或降采样点云
  PointCloudXYZI::Ptr laserCloudFullRes(dense_map_en ? feats_undistort
                                                     : feats_down_body);
  int size = laserCloudFullRes->points.size();
  
  // 转换到世界坐标系
  PointCloudXYZI::Ptr laserCloudWorld(new PointCloudXYZI(size, 1));
  for (int i = 0; i < size; i++) {
    RGBpointBodyToWorld(&laserCloudFullRes->points[i],
                        &laserCloudWorld->points[i]);
  }
  
  // 降采样发布
  PointCloudXYZI::Ptr laserCloudWorldPub(new PointCloudXYZI);
  for (int i = 0; i < size; i += point_skip) {
    laserCloudWorldPub->points.push_back(laserCloudWorld->points[i]);
  }
  
  // 发布ROS消息
  sensor_msgs::PointCloud2 laserCloudmsg;
  pcl::toROSMsg(*laserCloudWorldPub, laserCloudmsg);
  laserCloudmsg.header.stamp =
      ros::Time::now(); //.fromSec(last_timestamp_lidar);
  laserCloudmsg.header.frame_id = "camera_init";
  pubLaserCloudFullRes.publish(laserCloudmsg);
}

/**
 * @brief 发布有效特征点和点到平面匹配的可视化
 * 
 * 显示每个匹配点到其对应平面中心的连线
 */
void publish_effect_world(const ros::Publisher &pubLaserCloudEffect,
                          const ros::Publisher &pubPointWithCov,
                          const std::vector<ptpl> &ptpl_list) {
  pcl::PointCloud<pcl::PointXYZRGB>::Ptr effect_cloud_world(
      new pcl::PointCloud<pcl::PointXYZRGB>);
  PointCloudXYZI::Ptr laserCloudWorld(new PointCloudXYZI(effct_feat_num, 1));
  visualization_msgs::MarkerArray ma_line;
  visualization_msgs::Marker m_line;
  m_line.type = visualization_msgs::Marker::LINE_LIST;
  m_line.action = visualization_msgs::Marker::ADD;
  m_line.ns = "lines";
  m_line.color.a = 0.5; // Don't forget to set the alpha!
  m_line.color.r = 1.0;
  m_line.color.g = 1.0;
  m_line.color.b = 1.0;
  m_line.scale.x = 0.01;
  m_line.pose.orientation.w = 1.0;
  m_line.header.frame_id = "camera_init";
  for (int i = 0; i < ptpl_list.size(); i++) {
    Eigen::Vector3d p_c = ptpl_list[i].point;
    Eigen::Vector3d p_w = state.rot_end * (p_c) + state.pos_end;
    pcl::PointXYZRGB pi;
    pi.x = p_w[0];
    pi.y = p_w[1];
    pi.z = p_w[2];
    // float v = laserCloudWorld->points[i].intensity / 200;
    // v = 1.0 - v;
    // uint8_t r, g, b;
    // mapJet(v, 0, 1, r, g, b);
    // pi.r = r;
    // pi.g = g;
    // pi.b = b;
    effect_cloud_world->points.push_back(pi);
    m_line.points.clear();
    geometry_msgs::Point p;
    p.x = p_w[0];
    p.y = p_w[1];
    p.z = p_w[2];
    m_line.points.push_back(p);
    p.x = ptpl_list[i].center(0);
    p.y = ptpl_list[i].center(1);
    p.z = ptpl_list[i].center(2);
    m_line.points.push_back(p);
    ma_line.markers.push_back(m_line);
    m_line.id++;
  }
  int max_num = 20000;
  for (int i = ptpl_list.size(); i < max_num; i++) {
    m_line.color.a = 0;
    ma_line.markers.push_back(m_line);
    m_line.id++;
  }
  pubPointWithCov.publish(ma_line);

  sensor_msgs::PointCloud2 laserCloudFullRes3;
  pcl::toROSMsg(*effect_cloud_world, laserCloudFullRes3);
  laserCloudFullRes3.header.stamp =
      ros::Time::now(); //.fromSec(last_timestamp_lidar);
  laserCloudFullRes3.header.frame_id = "camera_init";
  pubLaserCloudEffect.publish(laserCloudFullRes3);
}

void publish_no_effect(const ros::Publisher &pubLaserCloudNoEffect) {
  sensor_msgs::PointCloud2 laserCloudFullRes3;
  pcl::toROSMsg(*laserCloudNoeffect, laserCloudFullRes3);
  laserCloudFullRes3.header.stamp =
      ros::Time::now(); //.fromSec(last_timestamp_lidar);
  laserCloudFullRes3.header.frame_id = "camera_init";
  pubLaserCloudNoEffect.publish(laserCloudFullRes3);
}

void publish_effect(const ros::Publisher &pubLaserCloudEffect) {
  pcl::PointCloud<pcl::PointXYZRGB>::Ptr effect_cloud_world(
      new pcl::PointCloud<pcl::PointXYZRGB>);
  PointCloudXYZI::Ptr laserCloudWorld(new PointCloudXYZI(effct_feat_num, 1));
  for (int i = 0; i < effct_feat_num; i++) {
    RGBpointBodyToWorld(&laserCloudOri->points[i], &laserCloudWorld->points[i]);
    pcl::PointXYZRGB pi;
    pi.x = laserCloudWorld->points[i].x;
    pi.y = laserCloudWorld->points[i].y;
    pi.z = laserCloudWorld->points[i].z;
    float v = laserCloudWorld->points[i].intensity / 100;
    v = 1.0 - v;
    uint8_t r, g, b;
    mapJet(v, 0, 1, r, g, b);
    pi.r = r;
    pi.g = g;
    pi.b = b;
    effect_cloud_world->points.push_back(pi);
  }

  sensor_msgs::PointCloud2 laserCloudFullRes3;
  pcl::toROSMsg(*laserCloudWorld, laserCloudFullRes3);
  laserCloudFullRes3.header.stamp =
      ros::Time::now(); //.fromSec(last_timestamp_lidar);
  laserCloudFullRes3.header.frame_id = "camera_init";
  pubLaserCloudEffect.publish(laserCloudFullRes3);
}

template <typename T> void set_posestamp(T &out) {
  out.position.x = state.pos_end(0);
  out.position.y = state.pos_end(1);
  out.position.z = state.pos_end(2);
  out.orientation.x = geoQuat.x;
  out.orientation.y = geoQuat.y;
  out.orientation.z = geoQuat.z;
  out.orientation.w = geoQuat.w;
}

/** @brief 发布里程计 */
void publish_odometry(const ros::Publisher &pubOdomAftMapped) {
  odomAftMapped.header.frame_id = "camera_init";
  odomAftMapped.child_frame_id = "aft_mapped";
  odomAftMapped.header.stamp =
      ros::Time::now(); // ros::Time().fromSec(last_timestamp_lidar);
  set_posestamp(odomAftMapped.pose.pose);
  
  // 发布TF变换
  static tf::TransformBroadcaster br;
  tf::Transform transform;
  tf::Quaternion q;
  transform.setOrigin(
      tf::Vector3(state.pos_end(0), state.pos_end(1), state.pos_end(2)));
  q.setW(geoQuat.w);
  q.setX(geoQuat.x);
  q.setY(geoQuat.y);
  q.setZ(geoQuat.z);
  transform.setRotation(q);
  br.sendTransform(tf::StampedTransform(transform, odomAftMapped.header.stamp,
                                        "camera_init", "aft_mapped"));
  pubOdomAftMapped.publish(odomAftMapped);
}

/** @brief 发布MAVRos格式位姿(用于无人机控制) */
void publish_mavros(const ros::Publisher &mavros_pose_publisher) {
  msg_body_pose.header.stamp = ros::Time::now();
  msg_body_pose.header.frame_id = "camera_odom_frame";
  set_posestamp(msg_body_pose.pose);
  mavros_pose_publisher.publish(msg_body_pose);
}

/** @brief 发布轨迹路径 */
void publish_path(const ros::Publisher pubPath) {
  set_posestamp(msg_body_pose.pose);
  msg_body_pose.header.stamp = ros::Time::now();
  msg_body_pose.header.frame_id = "camera_init";
  path.poses.push_back(msg_body_pose);
  pubPath.publish(path);
}

/**
 * @brief VoxelMap主函数
 * 
 * 主循环流程:
 * 1. 数据同步: 将LiDAR和IMU数据打包
 * 2. 前向传播: IMU预积分 + 点云去畸变
 * 3. 体素地图初始化(首帧)
 * 4. 点云降采样
 * 5. IEKF状态估计:
 *    a. 计算点测量协方差
 *    b. 体素地图匹配(3σ准则)
 *    c. 计算观测雅可比和残差
 *    d. 卡尔曼滤波更新
 *    e. 收敛判断
 * 6. 体素地图增量更新
 * 7. 结果发布
 */
int main(int argc, char **argv) {
  ros::init(argc, argv, "voxelMapping");
  ros::NodeHandle nh;

  /// ==================== 参数加载 ====================
  
  double ranging_cov = 0.0;   ///< LiDAR测距噪声方差
  double angle_cov = 0.0;     ///< LiDAR角度噪声方差
  std::vector<double> layer_point_size;

  // 通用参数
  nh.param<string>("common/lid_topic", lid_topic, "/livox/lidar");
  nh.param<string>("common/imu_topic", imu_topic, "/livox/imu");

  // 噪声模型参数
  nh.param<double>("noise_model/ranging_cov", ranging_cov, 0.02);
  nh.param<double>("noise_model/angle_cov", angle_cov, 0.05);
  nh.param<double>("noise_model/gyr_cov_scale", gyr_cov_scale, 0.1);
  nh.param<double>("noise_model/acc_cov_scale", acc_cov_scale, 0.1);

  // IMU参数
  nh.param<bool>("imu/imu_en", imu_en, false);
  nh.param<vector<double>>("imu/extrinsic_T", extrinT, vector<double>());
  nh.param<vector<double>>("imu/extrinsic_R", extrinR, vector<double>());

  // 建图算法参数
  nh.param<int>("mapping/max_iteration", NUM_MAX_ITERATIONS, 4);
  nh.param<int>("mapping/max_points_size", max_points_size, 100);
  nh.param<int>("mapping/max_cov_points_size", max_cov_points_size, 100);
  nh.param<vector<double>>("mapping/layer_point_size", layer_point_size,
                           vector<double>());
  nh.param<int>("mapping/max_layer", max_layer, 2);
  nh.param<double>("mapping/voxel_size", max_voxel_size, 1.0);
  nh.param<double>("mapping/down_sample_size", filter_size_surf_min, 0.5);
  // std::cout << "filter_size_surf_min:" << filter_size_surf_min << std::endl;
  nh.param<double>("mapping/plannar_threshold", min_eigen_value, 0.01);

  // 预处理参数
  nh.param<double>("preprocess/blind", p_pre->blind, 0.01);
  nh.param<bool>("preprocess/calib_laser", calib_laser, false);
  nh.param<int>("preprocess/lidar_type", p_pre->lidar_type, AVIA);
  nh.param<int>("preprocess/scan_line", p_pre->N_SCANS, 16);
  nh.param<int>("preprocess/point_filter_num", p_pre->point_filter_num, 2);

  // 可视化参数
  nh.param<bool>("visualization/pub_voxel_map", publish_voxel_map, false);
  nh.param<int>("visualization/publish_max_voxel_layer",
                publish_max_voxel_layer, 0);
  nh.param<bool>("visualization/pub_point_cloud", publish_point_cloud, true);
  nh.param<int>("visualization/pub_point_cloud_skip", pub_point_cloud_skip, 1);
  nh.param<bool>("visualization/dense_map_enable", dense_map_en, false);

  // 结果输出参数
  nh.param<bool>("Result/write_kitti_log", write_kitti_log, 'false');
  nh.param<string>("Result/result_path", result_path, "");
  cout << "p_pre->lidar_type " << p_pre->lidar_type << endl;
  for (int i = 0; i < layer_point_size.size(); i++) {
    layer_size.push_back(layer_point_size[i]);
  }

  /// ==================== ROS订阅/发布器设置 ====================
  
  ros::Subscriber sub_pcl =
      p_pre->lidar_type == AVIA
          ? nh.subscribe(lid_topic, 200000, livox_pcl_cbk)
          : nh.subscribe(lid_topic, 200000, standard_pcl_cbk);
  ros::Subscriber sub_imu;
  if (imu_en) {
    sub_imu = nh.subscribe(imu_topic, 200000, imu_cbk);
  }

  ros::Publisher pubLaserCloudFullRes =
      nh.advertise<sensor_msgs::PointCloud2>("/cloud_registered", 100);
  ros::Publisher pubLaserCloudEffect =
      nh.advertise<sensor_msgs::PointCloud2>("/cloud_effected", 100);
  ros::Publisher pubOdomAftMapped =
      nh.advertise<nav_msgs::Odometry>("/aft_mapped_to_init", 10);
  ros::Publisher pubPath = nh.advertise<nav_msgs::Path>("/path", 10);
  ros::Publisher voxel_map_pub =
      nh.advertise<visualization_msgs::MarkerArray>("/planes", 10000);

  path.header.stamp = ros::Time::now();
  path.header.frame_id = "camera_init";

  /// ==================== 变量初始化 ====================
  
  VD(DIM_STATE) solution;              ///< IEKF求解结果
  MD(DIM_STATE, DIM_STATE) G, H_T_H, I_STATE;  ///< 卡尔曼滤波矩阵
  V3D rot_add, t_add;                  ///< 状态增量
  StatesGroup state_propagat;          ///< 传播后的状态
  PointType pointOri, pointSel, coeff;
  PointCloudXYZI::Ptr corr_normvect(new PointCloudXYZI(100000, 1)); ///< 匹配法向量
  int frame_num = 0;
  double deltaT, deltaR, aver_time_consu = 0;
  bool flg_EKF_inited, flg_EKF_converged, EKF_stop_flg = 0,
                                          is_first_frame = true;
  
  // 设置体素降采样滤波器
  downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min,
                                 filter_size_surf_min);

  /// ==================== IMU处理器初始化 ====================
  
  shared_ptr<ImuProcess> p_imu(new ImuProcess());
  p_imu->imu_en = imu_en;
  
  // 设置LiDAR-IMU外参
  Eigen::Vector3d extT;
  Eigen::Matrix3d extR;
  extT << extrinT[0], extrinT[1], extrinT[2];
  extR << extrinR[0], extrinR[1], extrinR[2], extrinR[3], extrinR[4],
      extrinR[5], extrinR[6], extrinR[7], extrinR[8];
  p_imu->set_extrinsic(extT, extR);

  // Current version do not support imu.
  if (imu_en) {
    std::cout << "use imu" << std::endl;
  } else {
    std::cout << "no imu" << std::endl;
  }

  // 设置IMU噪声参数
  p_imu->set_gyr_cov_scale(V3D(gyr_cov_scale, gyr_cov_scale, gyr_cov_scale));
  p_imu->set_acc_cov_scale(V3D(acc_cov_scale, acc_cov_scale, acc_cov_scale));
  p_imu->set_gyr_bias_cov(V3D(0.00001, 0.00001, 0.00001));
  p_imu->set_acc_bias_cov(V3D(0.00001, 0.00001, 0.00001));

  // 初始化卡尔曼滤波矩阵
  G.setZero();
  H_T_H.setZero();
  I_STATE.setIdentity();

  /*** debug record ***/
  FILE *fp_kitti;

  if (write_kitti_log) {
    fp_kitti = fopen(result_path.c_str(), "w");
  }

  signal(SIGINT, SigHandle);
  ros::Rate rate(5000);
  bool status = ros::ok();

  /// ==================== 体素地图初始化 ====================
  
  bool init_map = false;
  std::unordered_map<VOXEL_LOC, OctoTree *> voxel_map;  ///< 体素哈希地图
  last_rot << 1, 0, 0, 0, 1, 0, 0, 0, 1;

  /// ==================== 主循环 ====================

  /// ==================== 主循环 ====================

  while (status) {
    if (flg_exit)
      break;
    ros::spinOnce();
    
    // 等待数据同步成功
    if (sync_packages(Measures)) {
      // std::cout << "sync once" << std::endl;
      
      // 处理重置信号
      if (flg_reset) {
        ROS_WARN("reset when rosbag play back");
        p_imu->Reset();
        flg_reset = false;
        continue;
      }
      std::cout << "scanIdx:" << scanIdx << std::endl;
      double t0, t1, t2, t3, t4, t5, match_start, match_time, solve_start,
          svd_time;
      match_time = 0;
      solve_time = 0;
      svd_time = 0;

      // std::cout << " init rot cov:" << std::endl
      //           << state.cov.block<3, 3>(0, 0) << std::endl;
      
      /// ========== 步骤1: IMU前向传播 + 点云去畸变 ==========
      auto undistort_start = std::chrono::high_resolution_clock::now();
      p_imu->Process(Measures, state, feats_undistort);
      auto undistort_end = std::chrono::high_resolution_clock::now();
      auto undistort_time =
          std::chrono::duration_cast<std::chrono::duration<double>>(
              undistort_end - undistort_start)
              .count() *
          1000;
      
      // KITTI数据集的激光标定(调整垂直角度)
      if (calib_laser) {
        // calib the vertical angle for kitti dataset
        for (size_t i = 0; i < feats_undistort->size(); i++) {
          PointType pi = feats_undistort->points[i];
          double range = sqrt(pi.x * pi.x + pi.y * pi.y + pi.z * pi.z);
          double calib_vertical_angle = deg2rad(0.15);
          double vertical_angle = asin(pi.z / range) + calib_vertical_angle;
          double horizon_angle = atan2(pi.y, pi.x);
          pi.z = range * sin(vertical_angle);
          double project_len = range * cos(vertical_angle);
          pi.x = project_len * cos(horizon_angle);
          pi.y = project_len * sin(horizon_angle);
          feats_undistort->points[i] = pi;
        }
      }
      state_propagat = state;

      // 记录第一帧时间
      if (is_first_frame) {
        first_lidar_time = Measures.lidar_beg_time;
        is_first_frame = false;
      }

      // 检查点云有效性
      if (feats_undistort->empty() || (feats_undistort == NULL)) {
        p_imu->first_lidar_time = first_lidar_time;
        cout << "FAST-LIO not ready" << endl;
        continue;
      }

      // EKF初始化判断(等待INIT_TIME秒)
      flg_EKF_inited = (Measures.lidar_beg_time - first_lidar_time) < INIT_TIME
                           ? false
                           : true;
      
      /// ========== 步骤2: 体素地图初始化(首帧) ==========
      if (flg_EKF_inited && !init_map) {
        pcl::PointCloud<pcl::PointXYZI>::Ptr world_lidar(
            new pcl::PointCloud<pcl::PointXYZI>);
        Eigen::Quaterniond q(state.rot_end);
        
        // 将点云转换到世界坐标系
        transformLidar(state, p_imu, feats_undistort, world_lidar);
        
        // 计算每个点的协方差并构建体素地图
        std::vector<pointWithCov> pv_list;
        for (size_t i = 0; i < world_lidar->size(); i++) {
          pointWithCov pv;
          pv.point << world_lidar->points[i].x, world_lidar->points[i].y,
              world_lidar->points[i].z;
          V3D point_this(feats_undistort->points[i].x,
                         feats_undistort->points[i].y,
                         feats_undistort->points[i].z);
          // if z=0, error will occur in calcBodyCov. To be solved
          if (point_this[2] == 0) {
            point_this[2] = 0.001;
          }
          
          // 计算点在体坐标系的测量协方差
          M3D cov;
          calcBodyCov(point_this, ranging_cov, angle_cov, cov);

          // 点协方差传播到世界坐标系
          // Σ_world = R × Σ_body × R^T + R × [-p]× × Σ_rot × [-p]×^T × R^T + Σ_pos
          point_this += Lidar_offset_to_IMU;
          M3D point_crossmat;
          point_crossmat << SKEW_SYM_MATRX(point_this);
          cov = state.rot_end * cov * state.rot_end.transpose() +
                state.rot_end * (-point_crossmat) * state.cov.block<3, 3>(0, 0) *
                    (-point_crossmat).transpose() * state.rot_end.transpose() +
                state.cov.block<3, 3>(3, 3);
          pv.cov = cov;
          pv_list.push_back(pv);
          Eigen::Vector3d sigma_pv = pv.cov.diagonal();
          sigma_pv[0] = sqrt(sigma_pv[0]);
          sigma_pv[1] = sqrt(sigma_pv[1]);
          sigma_pv[2] = sqrt(sigma_pv[2]);
        }

        // 构建初始体素地图
        buildVoxelMap(pv_list, max_voxel_size, max_layer, layer_size,
                      max_points_size, max_points_size, min_eigen_value,
                      voxel_map);
        std::cout << "build voxel map" << std::endl;
        if (write_kitti_log) {
          kitti_log(fp_kitti);
        }

        scanIdx++;
        if (publish_voxel_map) {
          pubVoxelMap(voxel_map, publish_max_voxel_layer, voxel_map_pub);
        }
        init_map = true;
        continue;
      }

      /// ========== 步骤3: 点云降采样 ==========
      auto t_downsample_start = std::chrono::high_resolution_clock::now();
      downSizeFilterSurf.setInputCloud(feats_undistort);
      downSizeFilterSurf.filter(*feats_down_body);
      auto t_downsample_end = std::chrono::high_resolution_clock::now();
      std::cout << " feats size:" << feats_undistort->size()
                << ", down size:" << feats_down_body->size() << std::endl;
      auto t_downsample =
          std::chrono::duration_cast<std::chrono::duration<double>>(
              t_downsample_end - t_downsample_start)
              .count() *
          1000;

      // 按时间排序点云
      sort(feats_down_body->points.begin(), feats_down_body->points.end(),
           time_list);

      int rematch_num = 0;
      bool nearest_search_en = true;
      double total_residual;

      scan_match_time = 0.0;

      std::vector<M3D> body_var;       ///< 体坐标系下的点协方差
      std::vector<M3D> crossmat_list;  ///< 点位置的反对称矩阵(用于协方差传播)

      /// ========== 步骤4: 计算点测量协方差 ==========
      auto calc_point_cov_start = std::chrono::high_resolution_clock::now();
      for (size_t i = 0; i < feats_down_body->size(); i++) {
        V3D point_this(feats_down_body->points[i].x,
                       feats_down_body->points[i].y,
                       feats_down_body->points[i].z);
        if (point_this[2] == 0) {
          point_this[2] = 0.001;
        }
        
        // 根据LiDAR噪声模型计算点协方差
        M3D cov;
        calcBodyCov(point_this, ranging_cov, angle_cov, cov);
        
        // 预计算反对称矩阵用于后续协方差传播
        M3D point_crossmat;
        point_crossmat << SKEW_SYM_MATRX(point_this);
        crossmat_list.push_back(point_crossmat);
        M3D rot_var = state.cov.block<3, 3>(0, 0);
        M3D t_var = state.cov.block<3, 3>(3, 3);
        body_var.push_back(cov);
      }
      auto calc_point_cov_end = std::chrono::high_resolution_clock::now();
      double calc_point_cov_time =
          std::chrono::duration_cast<std::chrono::duration<double>>(
              calc_point_cov_end - calc_point_cov_start)
              .count() *
          1000;

      /// ========== 步骤5: 迭代扩展卡尔曼滤波(IEKF) ==========
      for (iterCount = 0; iterCount < NUM_MAX_ITERATIONS; iterCount++) {
        laserCloudOri->clear();
        laserCloudNoeffect->clear();
        corr_normvect->clear();
        total_residual = 0.0;

        std::vector<double> r_list;
        std::vector<ptpl> ptpl_list;  ///< 点到平面匹配列表
        
        /** 体素地图匹配(基于3σ准则) **/
        vector<pointWithCov> pv_list;
        std::vector<M3D> var_list;
        
        // 将当前帧点云转换到世界坐标系
        pcl::PointCloud<pcl::PointXYZI>::Ptr world_lidar(
            new pcl::PointCloud<pcl::PointXYZI>);
        transformLidar(state, p_imu, feats_down_body, world_lidar);
        
        // 计算世界坐标系下的点协方差
        for (size_t i = 0; i < feats_down_body->size(); i++) {
          pointWithCov pv;
          pv.point << feats_down_body->points[i].x,
              feats_down_body->points[i].y, feats_down_body->points[i].z;
          pv.point_world << world_lidar->points[i].x, world_lidar->points[i].y,
              world_lidar->points[i].z;
          
          // 协方差传播: Σ_world = R×Σ_body×R^T + [-p]×Σ_rot×[-p]×^T + Σ_pos
          M3D cov = body_var[i];
          M3D point_crossmat = crossmat_list[i];
          M3D rot_var = state.cov.block<3, 3>(0, 0);
          M3D t_var = state.cov.block<3, 3>(3, 3);
          cov = state.rot_end * cov * state.rot_end.transpose() +
                (-point_crossmat) * rot_var * (-point_crossmat.transpose()) +
                t_var;
          pv.cov = cov;
          pv_list.push_back(pv);
          var_list.push_back(cov);
        }
        
        // 体素地图匹配(并行版本)
        auto scan_match_time_start = std::chrono::high_resolution_clock::now();
        std::vector<V3D> non_match_list;
        BuildResidualListOMP(voxel_map, max_voxel_size, 3.0, max_layer, pv_list,
                             ptpl_list, non_match_list);

        auto scan_match_time_end = std::chrono::high_resolution_clock::now();

        // 统计有效匹配点
        effct_feat_num = 0;
        for (int i = 0; i < ptpl_list.size(); i++) {
          PointType pi_body;
          PointType pi_world;
          PointType pl;
          pi_body.x = ptpl_list[i].point(0);
          pi_body.y = ptpl_list[i].point(1);
          pi_body.z = ptpl_list[i].point(2);
          pointBodyToWorld(&pi_body, &pi_world);
          pl.x = ptpl_list[i].normal(0);
          pl.y = ptpl_list[i].normal(1);
          pl.z = ptpl_list[i].normal(2);
          effct_feat_num++;
          
          // 计算点到平面距离: d = n^T × p + d
          float dis = (pi_world.x * pl.x + pi_world.y * pl.y +
                       pi_world.z * pl.z + ptpl_list[i].d);
          pl.intensity = dis;
          laserCloudOri->push_back(pi_body);
          corr_normvect->push_back(pl);
          total_residual += fabs(dis);
        }
        res_mean_last = total_residual / effct_feat_num;
        scan_match_time +=
            std::chrono::duration_cast<std::chrono::duration<double>>(
                scan_match_time_end - scan_match_time_start)
                .count() *
            1000;

        // cout << "[ Matching ]: Time:"
        //      << std::chrono::duration_cast<std::chrono::duration<double>>(
        //             scan_match_time_end - scan_match_time_start)
        //                 .count() *
        //             1000
        //      << " ms  Effective feature num: " << effct_feat_num
        //      << " All num:" << feats_down_body->size() << "  res_mean_last "
        //      << res_mean_last << endl;

        auto t_solve_start = std::chrono::high_resolution_clock::now();

        /**
         * ==================== 5.1 计算测量雅可比矩阵H和测量向量 ====================
         * 
         * 点到平面测量模型:
         *   h(x) = n^T × (R × p_body + t) + d = 0
         * 
         * 其中:
         *   - n: 平面法向量
         *   - p_body: 体坐标系下的点
         *   - R, t: 旋转矩阵和平移向量
         *   - d: 平面偏移
         * 
         * 测量雅可比矩阵H (对状态的偏导数):
         *   H = [∂h/∂θ, ∂h/∂t, 0, ..., 0]
         *     = [n^T × R × [-p]×, n^T, 0, ..., 0]
         * 
         * 测量噪声方差(考虑平面不确定性和点不确定性):
         *   σ² = J_nq × Σ_plane × J_nq^T + n^T × Σ_point × n
         * 
         * 其中J_nq是平面测量的雅可比矩阵,包含平面参数对点的偏导数
         */
        MatrixXd Hsub(effct_feat_num, 6);            ///< 测量雅可比矩阵 (m×6)
        MatrixXd Hsub_T_R_inv(6, effct_feat_num);    ///< H^T × R^{-1} 预计算
        VectorXd R_inv(effct_feat_num);              ///< 测量噪声方差的逆
        VectorXd meas_vec(effct_feat_num);           ///< 测量残差向量

        for (int i = 0; i < effct_feat_num; i++) {
          const PointType &laser_p = laserCloudOri->points[i];
          V3D point_this(laser_p.x, laser_p.y, laser_p.z);
          
          // 计算点协方差(可能使用校准角度)
          M3D cov;
          if (calib_laser) {
            calcBodyCov(point_this, ranging_cov, CALIB_ANGLE_COV, cov);
          } else {
            calcBodyCov(point_this, ranging_cov, angle_cov, cov);
          }

          // 将点协方差传播到世界坐标系
          cov = state.rot_end * cov * state.rot_end.transpose();
          
          // 计算点的反对称矩阵 [-p]×
          M3D point_crossmat;
          point_crossmat << SKEW_SYM_MATRX(point_this);
          
          // 获取平面法向量
          const PointType &norm_p = corr_normvect->points[i];
          V3D norm_vec(norm_p.x, norm_p.y, norm_p.z);
          V3D point_world = state.rot_end * point_this + state.pos_end;
          
          /**
           * 计算测量噪声方差
           * J_nq = [p_world - center, -normal] 为平面测量的雅可比矩阵
           * σ² = J_nq × Σ_plane × J_nq^T + n^T × Σ_point × n
           */
          Eigen::Matrix<double, 1, 6> J_nq;
          J_nq.block<1, 3>(0, 0) = point_world - ptpl_list[i].center;
          J_nq.block<1, 3>(0, 3) = -ptpl_list[i].normal;
          double sigma_l = J_nq * ptpl_list[i].plane_cov * J_nq.transpose();
          R_inv(i) = 1.0 / (sigma_l + norm_vec.transpose() * cov * norm_vec);
          
          // 存储调试信息
          double ranging_dis = point_this.norm();
          laserCloudOri->points[i].intensity = sqrt(R_inv(i));
          laserCloudOri->points[i].normal_x =
              corr_normvect->points[i].intensity;
          laserCloudOri->points[i].normal_y = sqrt(sigma_l);
          laserCloudOri->points[i].normal_z =
              sqrt(norm_vec.transpose() * cov * norm_vec);
          laserCloudOri->points[i].curvature =
              sqrt(sigma_l + norm_vec.transpose() * cov * norm_vec);

          /**
           * 计算测量雅可比矩阵H的第i行
           * A = [-p]× × R^T × n  (旋转部分的雅可比)
           * H_i = [A, n^T]  (6维: 3旋转 + 3平移)
           */
          V3D A(point_crossmat * state.rot_end.transpose() * norm_vec);
          Hsub.row(i) << VEC_FROM_ARRAY(A), norm_p.x, norm_p.y, norm_p.z;
          
          // 预计算 H^T × R^{-1} 用于后续卡尔曼增益计算
          Hsub_T_R_inv.col(i) << A[0] * R_inv(i), A[1] * R_inv(i),
              A[2] * R_inv(i), norm_p.x * R_inv(i), norm_p.y * R_inv(i),
              norm_p.z * R_inv(i);
              
          // 测量残差 = -点到平面距离
          meas_vec(i) = -norm_p.intensity;
        }
        MatrixXd K(DIM_STATE, effct_feat_num);  ///< 卡尔曼增益矩阵

        EKF_stop_flg = false;
        flg_EKF_converged = false;

        /**
         * ==================== 5.2 迭代卡尔曼滤波状态更新 ====================
         * 
         * IEKF更新公式:
         *   K = (H^T × R^{-1} × H + P^{-1})^{-1} × H^T × R^{-1}
         *   δx = K × z + (x_prop - x) - K × H × (x_prop - x)[0:6]
         *   x ← x ⊕ δx
         * 
         * 其中:
         *   - P: 状态协方差矩阵
         *   - R: 测量噪声协方差
         *   - z: 测量残差向量
         *   - x_prop: 预测状态
         *   - ⊕: 流形加法操作
         */
        if (!flg_EKF_inited) {
          // EKF初始化阶段 - 重置姿态
          cout << "||||||||||Initiallizing LiDar||||||||||" << endl;
          MatrixXd H_init(MD(9, DIM_STATE)::Zero());
          MatrixXd z_init(VD(9)::Zero());
          H_init.block<3, 3>(0, 0) = M3D::Identity();
          H_init.block<3, 3>(3, 3) = M3D::Identity();
          H_init.block<3, 3>(6, 15) = M3D::Identity();
          z_init.block<3, 1>(0, 0) = -Log(state.rot_end);
          z_init.block<3, 1>(0, 0) = -state.pos_end;

          auto H_init_T = H_init.transpose();
          auto &&K_init =
              state.cov * H_init_T *
              (H_init * state.cov * H_init_T + 0.0001 * MD(9, 9)::Identity())
                  .inverse();
          solution = K_init * z_init;

          state.resetpose();
          EKF_stop_flg = true;
        } else {
          // 正常IEKF更新
          auto &&Hsub_T = Hsub.transpose();
          
          // 计算 H^T × R^{-1} × H
          H_T_H.block<6, 6>(0, 0) = Hsub_T_R_inv * Hsub;
          
          // 卡尔曼增益: K = (H^T×R^{-1}×H + P^{-1})^{-1} × H^T×R^{-1}
          MD(DIM_STATE, DIM_STATE) &&K_1 =
              (H_T_H + (state.cov).inverse()).inverse();
          K = K_1.block<DIM_STATE, 6>(0, 0) * Hsub_T_R_inv;
          
          // 状态更新: δx = K×z + (x_prop - x) - K×H×(x_prop - x)[0:6]
          auto vec = state_propagat - state;
          solution = K * meas_vec + vec - K * Hsub * vec.block<6, 1>(0, 0);

          // 退化检测(基于特征值)
          int minRow, minCol;
          if (0) // if(V.minCoeff(&minRow, &minCol) < 1.0f)
          {
            VD(6) V = H_T_H.block<6, 6>(0, 0).eigenvalues().real();
            cout << "!!!!!! Degeneration Happend, eigen values: "
                 << V.transpose() << endl;
            EKF_stop_flg = true;
            solution.block<6, 1>(9, 0).setZero();
          }

          // 应用状态更新: x ← x ⊕ δx
          state += solution;

          rot_add = solution.block<3, 1>(0, 0);  ///< 旋转增量
          t_add = solution.block<3, 1>(3, 0);    ///< 平移增量

          // 收敛判断: 旋转增量 < 0.01° 且 平移增量 < 0.015cm
          if ((rot_add.norm() * 57.3 < 0.01) && (t_add.norm() * 100 < 0.015)) {
            flg_EKF_converged = true;
          }

          deltaR = rot_add.norm() * 57.3;
          deltaT = t_add.norm() * 100;
        }
        euler_cur = RotMtoEuler(state.rot_end);
        
        /*** 重匹配判断 ***/
        nearest_search_en = false;
        if (flg_EKF_converged ||
            ((rematch_num == 0) && (iterCount == (NUM_MAX_ITERATIONS - 2)))) {
          nearest_search_en = true;
          rematch_num++;
        }

        /**
         * ==================== 5.3 协方差更新 ====================
         * 
         * 协方差更新公式:
         *   P = (I - K×H) × P
         * 
         * 当IEKF收敛或达到最大迭代次数时更新协方差
         */
        if (!EKF_stop_flg &&
            (rematch_num >= 2 || (iterCount == NUM_MAX_ITERATIONS - 1))) {
          if (flg_EKF_inited) {
            // 协方差更新
            G.setZero();
            G.block<DIM_STATE, 6>(0, 0) = K * Hsub;
            state.cov = (I_STATE - G) * state.cov;  ///< P = (I - K×H) × P
            
            // 累计里程计
            total_distance += (state.pos_end - position_last).norm();
            position_last = state.pos_end;

            // 更新四元数用于发布
            geoQuat = tf::createQuaternionMsgFromRollPitchYaw(
                euler_cur(0), euler_cur(1), euler_cur(2));

            // 调试信息
            VD(DIM_STATE) K_sum = K.rowwise().sum();
            VD(DIM_STATE) P_diag = state.cov.diagonal();
          }
          EKF_stop_flg = true;
        }
        auto t_solve_end = std::chrono::high_resolution_clock::now();
        solve_time += std::chrono::duration_cast<std::chrono::duration<double>>(
                          t_solve_end - t_solve_start)
                          .count() *
                      1000;

        // 迭代终止条件满足则跳出循环
        if (EKF_stop_flg)
          break;
      }  // IEKF迭代结束

      /**
       * ==================== 步骤6: 体素地图增量更新 ====================
       * 
       * 将当前帧的点云添加到体素地图中:
       * 1. 将点云转换到世界坐标系
       * 2. 计算每个点的世界坐标系协方差
       * 3. 按协方差大小排序(小协方差优先)
       * 4. 调用updateVoxelMap进行增量更新
       */
      auto map_incremental_start = std::chrono::high_resolution_clock::now();
      pcl::PointCloud<pcl::PointXYZI>::Ptr world_lidar(
          new pcl::PointCloud<pcl::PointXYZI>);
      transformLidar(state, p_imu, feats_down_body, world_lidar);
      
      std::vector<pointWithCov> pv_list;
      for (size_t i = 0; i < world_lidar->size(); i++) {
        pointWithCov pv;
        pv.point << world_lidar->points[i].x, world_lidar->points[i].y,
            world_lidar->points[i].z;
        M3D point_crossmat = crossmat_list[i];
        M3D cov = body_var[i];
        
        // 协方差传播到世界坐标系
        // Σ_world = R×Σ_body×R^T + [-p]××Σ_rot×[-p]×^T + Σ_pos
        cov = state.rot_end * cov * state.rot_end.transpose() +
              (-point_crossmat) * state.cov.block<3, 3>(0, 0) *
                  (-point_crossmat).transpose() +
              state.cov.block<3, 3>(3, 3);
        pv.cov = cov;
        pv_list.push_back(pv);
      }
      
      // 按协方差排序(小协方差点优先插入)
      std::sort(pv_list.begin(), pv_list.end(), var_contrast);
      
      // 体素地图增量更新
      updateVoxelMap(pv_list, max_voxel_size, max_layer, layer_size,
                     max_points_size, max_points_size, min_eigen_value,
                     voxel_map);
      auto map_incremental_end = std::chrono::high_resolution_clock::now();
      map_incremental_time =
          std::chrono::duration_cast<std::chrono::duration<double>>(
              map_incremental_end - map_incremental_start)
              .count() *
          1000;

      // 计算总处理时间
      total_time = t_downsample + scan_match_time + solve_time +
                   map_incremental_time + undistort_time + calc_point_cov_time;
                   
      /// ========== 步骤7: ROS消息发布 ==========
      publish_odometry(pubOdomAftMapped);
      publish_path(pubPath);
      
      // 发布TF变换
      tf::Transform transform;
      tf::Quaternion q;
      transform.setOrigin(
          tf::Vector3(state.pos_end(0), state.pos_end(1), state.pos_end(2)));
      q.setW(geoQuat.w);
      q.setX(geoQuat.x);
      q.setY(geoQuat.y);
      q.setZ(geoQuat.z);
      transform.setRotation(q);
      
      // 发布点云
      transformLidar(state, p_imu, feats_down_body, world_lidar);
      sensor_msgs::PointCloud2 pub_cloud;
      pcl::toROSMsg(*world_lidar, pub_cloud);
      pub_cloud.header.stamp =
          ros::Time::now(); //.fromSec(last_timestamp_lidar);
      pub_cloud.header.frame_id = "camera_init";
      if (publish_point_cloud) {
        publish_frame_world(pubLaserCloudFullRes, pub_point_cloud_skip);
      }

      // 发布体素地图可视化
      if (publish_voxel_map) {
        pubVoxelMap(voxel_map, publish_max_voxel_layer, voxel_map_pub);
      }

      // 发布有效特征点
      publish_effect(pubLaserCloudEffect);

      /// ========== 步骤8: 统计信息更新 ==========
      frame_num++;
      // 增量平均计算: mean_new = mean_old × (n-1)/n + new_value/n
      mean_raw_points = mean_raw_points * (frame_num - 1) / frame_num +
                        (double)(feats_undistort->size()) / frame_num;
      mean_ds_points = mean_ds_points * (frame_num - 1) / frame_num +
                       (double)(feats_down_body->size()) / frame_num;
      mean_effect_points = mean_effect_points * (frame_num - 1) / frame_num +
                           (double)effct_feat_num / frame_num;

      // 各模块平均耗时统计
      undistort_time_mean = undistort_time_mean * (frame_num - 1) / frame_num +
                            (undistort_time) / frame_num;
      down_sample_time_mean =
          down_sample_time_mean * (frame_num - 1) / frame_num +
          (t_downsample) / frame_num;
      calc_cov_time_mean = calc_cov_time_mean * (frame_num - 1) / frame_num +
                           (calc_point_cov_time) / frame_num;
      scan_match_time_mean =
          scan_match_time_mean * (frame_num - 1) / frame_num +
          (scan_match_time) / frame_num;
      ekf_solve_time_mean = ekf_solve_time_mean * (frame_num - 1) / frame_num +
                            (solve_time) / frame_num;
      map_update_time_mean =
          map_update_time_mean * (frame_num - 1) / frame_num +
          (map_incremental_time) / frame_num;

      aver_time_consu = aver_time_consu * (frame_num - 1) / frame_num +
                        (total_time) / frame_num;

      // 打印时间统计
      time_log_counter++;
      cout << "[ Time ]: "
           << "average undistort: " << undistort_time_mean << std::endl;
      cout << "[ Time ]: "
           << "average down sample: " << down_sample_time_mean << std::endl;
      cout << "[ Time ]: "
           << "average calc cov: " << calc_cov_time_mean << std::endl;
      cout << "[ Time ]: "
           << "average scan match: " << scan_match_time_mean << std::endl;
      cout << "[ Time ]: "
           << "average solve: " << ekf_solve_time_mean << std::endl;
      cout << "[ Time ]: "
           << "average map incremental: " << map_update_time_mean << std::endl;
      cout << "[ Time ]: "
           << " average total " << aver_time_consu << endl;

      // 保存KITTI格式轨迹
      if (write_kitti_log) {
        kitti_log(fp_kitti);
      }

      scanIdx++;
    }  // 数据帧处理结束
    status = ros::ok();
    rate.sleep();
  }  // 主循环结束
  return 0;
}
