/**
 * @file preprocess.cpp
 * @brief LiDAR点云预处理模块实现
 * 
 * 实现了多种LiDAR传感器的点云预处理功能
 */

#include "preprocess.h"

/// Livox点云返回模式标志
#define RETURN0 0x00      ///< 单回波模式
#define RETURN0AND1 0x10  ///< 双回波模式

/**
 * @brief 构造函数 - 初始化预处理参数
 * 
 * 默认参数:
 * - 特征提取: 禁用
 * - LiDAR类型: AVIA
 * - 盲区距离: 0.01m
 * - 降采样因子: 1 (不降采样)
 * - 扫描线数: 6 (AVIA默认)
 */
Preprocess::Preprocess()
    : feature_enabled(0), lidar_type(AVIA), blind(0.01), point_filter_num(1) {
  N_SCANS = 6;
  given_offset_time = false;
}

Preprocess::~Preprocess() {}

/**
 * @brief 设置预处理参数
 */
void Preprocess::set(bool feat_en, int lid_type, double bld, int pfilt_num) {
  feature_enabled = feat_en;
  lidar_type = lid_type;
  blind = bld;
  point_filter_num = pfilt_num;
}

/**
 * @brief 处理Livox CustomMsg格式点云
 */
void Preprocess::process(const livox_ros_driver::CustomMsg::ConstPtr &msg,
                         PointCloudXYZI::Ptr &pcl_out) {
  avia_handler(msg);
  *pcl_out = pl_surf;
}

/**
 * @brief 处理标准ROS PointCloud2格式点云
 * 
 * 根据lidar_type选择相应的处理函数
 */
void Preprocess::process(const sensor_msgs::PointCloud2::ConstPtr &msg,
                         PointCloudXYZI::Ptr &pcl_out) {
  switch (lidar_type) {
  case L515:
    l515_handler(msg);
    break;

  case VELO16:
    velodyne_handler(msg);
    break;

  default:
    printf("Error LiDAR Type");
    break;
  }
  *pcl_out = pl_surf;
}

/**
 * @brief Livox AVIA点云处理函数
 * 
 * 处理流程:
 * 1. 检查点的有效性(line编号和tag标志)
 * 2. 根据point_filter_num进行降采样
 * 3. 将时间偏移从纳秒转换为毫秒，存储在curvature字段
 * 4. 过滤重复点和盲区内的点
 * 
 * Livox AVIA特点:
 * - 非重复扫描模式，点云密度不均匀
 * - tag字段标识点的有效性:
 *   - tag & 0x30 == 0x10: 单回波有效点
 *   - tag & 0x30 == 0x00: 双回波有效点
 * - offset_time: 相对帧起始的时间偏移(纳秒)
 * 
 * @param msg Livox CustomMsg格式消息
 */
void Preprocess::avia_handler(
    const livox_ros_driver::CustomMsg::ConstPtr &msg) {
  pl_surf.clear();
  pl_corn.clear();
  pl_full.clear();
  int plsize = msg->point_num;
  std::vector<bool> is_valid_pt(plsize, false);

  pl_corn.reserve(plsize);
  pl_surf.reserve(plsize);
  pl_full.resize(plsize);

  // 预分配各扫描线的缓冲区
  for (int i = 0; i < N_SCANS; i++) {
    pl_buff[i].clear();
    pl_buff[i].reserve(plsize);
  }
  uint valid_num = 0;

  // 遍历所有点进行处理
  for (uint i = 1; i < plsize; i++) {
    // 检查点有效性:
    // 1. line编号在有效范围内
    // 2. tag标志表示有效回波(单回波0x10或双回波0x00)
    if ((msg->points[i].line < N_SCANS) &&
        ((msg->points[i].tag & 0x30) == 0x10 ||
         (msg->points[i].tag & 0x30) == 0x00)) {
      valid_num++;
      // 降采样: 每point_filter_num个点保留1个
      if (i % point_filter_num == 0) {
        pl_full[i].x = msg->points[i].x;
        pl_full[i].y = msg->points[i].y;
        pl_full[i].z = msg->points[i].z;
        pl_full[i].intensity = msg->points[i].reflectivity;
        // 时间偏移: 从纳秒转换为毫秒，存储在curvature字段
        pl_full[i].curvature =
            msg->points[i].offset_time /
            float(1000000); // use curvature as time of each laser points

        // 过滤重复点和盲区点
        // 条件: 与前一个点位置不同 且 距离大于盲区阈值
        if ((abs(pl_full[i].x - pl_full[i - 1].x) > 1e-7) ||
            (abs(pl_full[i].y - pl_full[i - 1].y) > 1e-7) ||
            (abs(pl_full[i].z - pl_full[i - 1].z) > 1e-7) &&
                (pl_full[i].x * pl_full[i].x + pl_full[i].y * pl_full[i].y +
                     pl_full[i].z + pl_full[i].z >
                 blind * blind)) {
          is_valid_pt[i] = true;
        }
      }
    }
  }

  // 收集有效点到输出点云
  for (uint i = 1; i < plsize; i++) {
    if (is_valid_pt[i]) {
      pl_surf.points.push_back(pl_full[i]);
    }
  }
}

/**
 * @brief Ouster OS1-64点云处理函数
 * 
 * 处理流程:
 * 1. 将Ouster原始格式转换为统一格式
 * 2. 进行盲区过滤和降采样
 * 3. 将时间偏移从纳秒转换为毫秒
 * 
 * Ouster特点:
 * - 64线机械激光雷达
 * - 时间偏移t以纳秒为单位
 * - 提供丰富的附加信息(reflectivity, ambient, range)
 * 
 * @param msg ROS PointCloud2格式消息
 */
void Preprocess::oust64_handler(const sensor_msgs::PointCloud2::ConstPtr &msg) {
  pl_surf.clear();
  pl_corn.clear();
  pl_full.clear();
  pcl::PointCloud<ouster_ros::Point> pl_orig;
  pcl::fromROSMsg(*msg, pl_orig);
  int plsize = pl_orig.size();
  pl_corn.reserve(plsize);
  pl_surf.reserve(plsize);

  double time_stamp = msg->header.stamp.toSec();
  // cout << "===================================" << endl;
  // printf("Pt size = %d, N_SCANS = %d\r\n", plsize, N_SCANS);
  for (int i = 0; i < pl_orig.points.size(); i++) {
    // 降采样
    if (i % point_filter_num != 0)
      continue;

    // 计算距离平方，用于盲区过滤
    double range = pl_orig.points[i].x * pl_orig.points[i].x +
                   pl_orig.points[i].y * pl_orig.points[i].y +
                   pl_orig.points[i].z * pl_orig.points[i].z;

    // 盲区过滤
    if (range < blind)
      continue;

    // 转换为统一格式
    Eigen::Vector3d pt_vec;
    PointType added_pt;
    added_pt.x = pl_orig.points[i].x;
    added_pt.y = pl_orig.points[i].y;
    added_pt.z = pl_orig.points[i].z;
    added_pt.intensity = pl_orig.points[i].intensity;
    added_pt.normal_x = 0;
    added_pt.normal_y = 0;
    added_pt.normal_z = 0;
    
    // 计算水平角(用于调试)
    double yaw_angle = atan2(added_pt.y, added_pt.x) * 57.3;
    if (yaw_angle >= 180.0)
      yaw_angle -= 360.0;
    if (yaw_angle <= -180.0)
      yaw_angle += 360.0;

    // 时间偏移: 从纳秒转换为毫秒
    added_pt.curvature = pl_orig.points[i].t / 1e6;

    pl_surf.points.push_back(added_pt);
  }
}

/**
 * @brief Intel RealSense L515点云处理函数
 * 
 * L515是深度相机，点云为结构光生成的稠密点云
 * 处理相对简单，主要进行降采样
 * 
 * @param msg ROS PointCloud2格式消息
 */
void Preprocess::l515_handler(const sensor_msgs::PointCloud2::ConstPtr &msg) {
  pl_surf.clear();
  pcl::PointCloud<velodyne_ros::Point> pl_orig;
  pcl::fromROSMsg(*msg, pl_orig);
  int plsize = pl_orig.points.size();
  // pl_surf.reserve(plsize);
  for (int i = 0; i < pl_orig.size(); i++) {
    PointType added_pt;
    added_pt.x = pl_orig.points[i].x;
    added_pt.y = pl_orig.points[i].y;
    added_pt.z = pl_orig.points[i].z;
    added_pt.intensity = pl_orig.points[i].intensity;
    // 降采样
    if (i % point_filter_num == 0) {
      pl_surf.push_back(added_pt);
    }
  }
}

/// Velodyne最大支持线数
#define MAX_LINE_NUM 64

/**
 * @brief Velodyne VLP-16点云处理函数
 * 
 * 处理流程:
 * 1. 将Velodyne原始格式转换为统一格式
 * 2. 根据垂直角度计算线束编号(scanID)
 * 3. 过滤超出有效范围的点
 * 
 * Velodyne VLP-16特点:
 * - 16线机械激光雷达
 * - 垂直视场角: -15°到+15°
 * - 线束间隔不均匀(上半部2°，下半部1°)
 * 
 * 线束编号计算:
 *   对于angle >= -8.83°: scanID = (2 - angle) * 3.0 + 0.5
 *   对于angle < -8.83°: scanID = N_SCANS/2 + (-8.83 - angle) * 2.0 + 0.5
 * 
 * @param msg ROS PointCloud2格式消息
 */
void Preprocess::velodyne_handler(
    const sensor_msgs::PointCloud2::ConstPtr &msg) {
  pl_surf.clear();
  pl_corn.clear();
  pl_full.clear();

  pcl::PointCloud<velodyne_ros::Point> pl_orig;
  pcl::fromROSMsg(*msg, pl_orig);
  int plsize = pl_orig.points.size();
  // pl_surf.reserve(plsize);
  for (int i = 0; i < pl_orig.size(); i++) {
    PointType added_pt;
    added_pt.x = pl_orig.points[i].x;
    added_pt.y = pl_orig.points[i].y;
    added_pt.z = pl_orig.points[i].z;
    added_pt.intensity = pl_orig.points[i].intensity;
    
    // 计算垂直角度(仰角)
    // angle = atan(z / sqrt(x² + y²))
    float angle = atan(added_pt.z / sqrt(added_pt.x * added_pt.x +
                                         added_pt.y * added_pt.y)) *
                  180 / M_PI;
    
    // 根据垂直角度计算线束编号
    int scanID = 0;
    if (angle >= -8.83)
      scanID = int((2 - angle) * 3.0 + 0.5);
    else
      scanID = N_SCANS / 2 + int((-8.83 - angle) * 2.0 + 0.5);

    // 过滤超出有效范围的点
    // 有效范围: -24.33° < angle < 2°, 0 < scanID < 50
    if (angle > 2 || angle < -24.33 || scanID > 50 || scanID < 0) {
      continue;
    }
    pl_surf.push_back(added_pt);
  }
}
