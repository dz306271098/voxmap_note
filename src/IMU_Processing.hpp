/**
 * @file IMU_Processing.hpp
 * @brief IMU数据处理与点云去畸变模块
 * 
 * 本文件实现了VoxelMap系统中的IMU处理功能，包括:
 * 1. IMU初始化: 估计初始重力方向和陀螺仪偏置
 * 2. IMU前向传播: 使用IMU数据预测系统状态
 * 3. 点云去畸变: 补偿LiDAR扫描过程中的运动畸变
 * 4. 协方差传播: 维护状态估计的不确定性
 * 
 * 运动学模型:
 * - 姿态更新: R_{k+1} = R_k * Exp((ω - b_g) * dt)
 * - 速度更新: v_{k+1} = v_k + (R_k * (a - b_a) + g) * dt
 * - 位置更新: p_{k+1} = p_k + v_k * dt + 0.5 * a * dt²
 * 
 * 点云去畸变原理:
 *   P_compensated = R_end^T * (R_i * P_i + T_ei)
 * 其中:
 *   - P_i: 原始点在采集时刻i的坐标
 *   - R_i: 时刻i的IMU姿态
 *   - R_end: 帧结束时刻的IMU姿态
 *   - T_ei: 时刻i到帧结束时刻的平移
 */

#include <Eigen/Eigen>
#include <cmath>
#include <common_lib.h>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <eigen_conversions/eigen_msg.h>
#include <fstream>
#include <geometry_msgs/Vector3.h>
#include <math.h>
#include <mutex>
#include <nav_msgs/Odometry.h>
#include <pcl/common/io.h>
#include <pcl/common/transforms.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <ros/ros.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/PointCloud2.h>
#include <so3_math.h>
#include <tf/transform_broadcaster.h>
#include <thread>
#include <voxel_map/States.h>

/// *************预配置参数

/**
 * @brief IMU初始化最大迭代次数
 * 
 * 在前MAX_INI_COUNT帧数据中，系统会累积IMU测量值来估计:
 * - 初始重力方向
 * - 陀螺仪偏置(静止假设下)
 * - IMU噪声协方差
 */
#define MAX_INI_COUNT (200)

/**
 * @brief 点云时间排序比较函数
 * 
 * 根据点的curvature字段(存储时间偏移量)进行排序
 * 用于将点云按采集时间顺序排列
 */
const bool time_list(PointType &x, PointType &y) {
  return (x.curvature < y.curvature);
};

/**
 * @class ImuProcess
 * @brief IMU数据处理类
 * 
 * 负责处理IMU数据并执行点云去畸变，核心功能包括:
 * 
 * 1. IMU初始化 (IMU_init):
 *    - 静态初始化假设：系统启动时静止
 *    - 估计初始重力方向: g = -mean_acc / ||mean_acc|| * G
 *    - 估计陀螺仪偏置: b_g = mean_gyr (静止时角速度应为0)
 *    - 估计IMU噪声协方差
 * 
 * 2. 前向传播 (UndistortPcl):
 *    - 使用IMU数据进行状态预测
 *    - 记录每个IMU时刻的位姿
 * 
 * 3. 点云去畸变 (backward propagation):
 *    - 将点云中的每个点变换到帧结束时刻的坐标系
 *    - 补偿传感器运动造成的畸变
 * 
 * 状态协方差传播方程:
 *   P_{k+1} = F_x * P_k * F_x^T + Q_w
 * 其中:
 *   F_x: 状态转移雅可比矩阵
 *   Q_w: 过程噪声协方差矩阵
 */
/// *************IMU Process and undistortion
class ImuProcess {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  ImuProcess();
  ~ImuProcess();

  void Reset();
  void Reset(double start_timestamp, const sensor_msgs::ImuConstPtr &lastimu);
  
  /** @brief 设置LiDAR到IMU的外参(4x4变换矩阵形式) */
  void set_extrinsic(const MD(4, 4) & T);
  /** @brief 设置LiDAR到IMU的外参(仅平移) */
  void set_extrinsic(const V3D &transl);
  /** @brief 设置LiDAR到IMU的外参(平移+旋转) */
  void set_extrinsic(const V3D &transl, const M3D &rot);
  
  /** @brief 设置陀螺仪噪声协方差缩放因子 */
  void set_gyr_cov_scale(const V3D &scaler);
  /** @brief 设置加速度计噪声协方差缩放因子 */
  void set_acc_cov_scale(const V3D &scaler);
  /** @brief 设置陀螺仪偏置噪声协方差 */
  void set_gyr_bias_cov(const V3D &b_g);
  /** @brief 设置加速度计偏置噪声协方差 */
  void set_acc_bias_cov(const V3D &b_a);
  
  /**
   * @brief 主处理函数
   * @param meas 同步后的IMU和LiDAR测量数据
   * @param state 系统状态(输入/输出)
   * @param pcl_un_ 去畸变后的点云
   */
  void Process(const MeasureGroup &meas, StatesGroup &state,
               PointCloudXYZI::Ptr &pcl_un_);

  ros::NodeHandle nh;
  ofstream fout_imu;                ///< IMU数据输出文件流
  V3D cov_acc;                      ///< 加速度计噪声协方差
  V3D cov_gyr;                      ///< 陀螺仪噪声协方差
  V3D cov_acc_scale;                ///< 加速度计协方差缩放因子
  V3D cov_gyr_scale;                ///< 陀螺仪协方差缩放因子
  V3D cov_bias_gyr;                 ///< 陀螺仪偏置随机游走噪声
  V3D cov_bias_acc;                 ///< 加速度计偏置随机游走噪声
  M3D Lid_rot_to_IMU;               ///< LiDAR到IMU的旋转矩阵
  V3D Lid_offset_to_IMU;            ///< LiDAR到IMU的平移向量
  double first_lidar_time;          ///< 第一帧LiDAR的时间戳
  bool imu_en;                      ///< IMU是否启用

private:
  /**
   * @brief IMU初始化
   * 
   * 通过累积静态IMU数据估计:
   * 1. 初始重力方向: g = -mean_acc / ||mean_acc|| * 9.81
   * 2. 陀螺仪偏置: b_g = mean_gyr
   * 3. IMU噪声协方差
   * 
   * @param meas 测量数据
   * @param state 状态变量
   * @param N 累积的IMU帧数
   */
  void IMU_init(const MeasureGroup &meas, StatesGroup &state, int &N);
  
  /**
   * @brief 点云去畸变
   * 
   * 步骤:
   * 1. 前向传播: 根据IMU数据预测每个时刻的位姿
   * 2. 反向传播: 将每个点变换到帧结束时刻的坐标系
   * 
   * @param meas 测量数据
   * @param state_inout 状态(输入预测初值，输出更新后状态)
   * @param pcl_in_out 点云(输入原始，输出去畸变后)
   */
  void UndistortPcl(const MeasureGroup &meas, StatesGroup &state_inout,
                    PointCloudXYZI &pcl_in_out);
  
  /**
   * @brief 仅进行状态传播(无IMU模式)
   * 
   * 使用恒速运动模型进行状态预测:
   * - 假设角速度等于陀螺仪偏置(实际上假设无旋转)
   * - 假设速度恒定
   * 
   * @param meas 测量数据
   * @param state_inout 状态
   * @param pcl_out 输出点云
   */
  void only_propag(const MeasureGroup &meas, StatesGroup &state_inout,
                   PointCloudXYZI::Ptr &pcl_out);

  PointCloudXYZI::Ptr cur_pcl_un_;  ///< 当前去畸变点云
  sensor_msgs::ImuConstPtr last_imu_; ///< 上一帧最后一个IMU数据
  deque<sensor_msgs::ImuConstPtr> v_imu_; ///< IMU数据队列
  vector<Pose6D> IMUpose;           ///< 前向传播过程中记录的IMU位姿序列
  vector<M3D> v_rot_pcl_;           ///< 点云旋转矩阵序列

  V3D mean_acc;                     ///< 加速度计测量均值(用于初始化)
  V3D mean_gyr;                     ///< 陀螺仪测量均值(用于初始化)
  V3D angvel_last;                  ///< 上一时刻角速度
  V3D acc_s_last;                   ///< 上一时刻比力(全局坐标系)
  double start_timestamp_;          ///< 起始时间戳
  double time_last_scan_;           ///< 上一次扫描时间
  int init_iter_num = 1;            ///< 初始化迭代计数
  bool b_first_frame_ = true;       ///< 是否为第一帧
  bool imu_need_init_ = true;       ///< IMU是否需要初始化
};

/**
 * @brief 构造函数 - 初始化IMU处理器参数
 * 
 * 默认参数设置:
 * - 加速度计/陀螺仪噪声协方差: 0.1
 * - 偏置噪声协方差: 0.1
 * - 初始加速度均值: [0, 0, -1] (假设z轴向上，重力向下)
 * - LiDAR-IMU外参: 单位变换(无偏移)
 */
ImuProcess::ImuProcess()
    : b_first_frame_(true), imu_need_init_(true), start_timestamp_(-1) {
  imu_en = true;
  init_iter_num = 1;
  cov_acc = V3D(0.1, 0.1, 0.1);
  cov_gyr = V3D(0.1, 0.1, 0.1);
  // old
  cov_acc_scale = V3D(1, 1, 1);
  cov_gyr_scale = V3D(1, 1, 1);

  cov_bias_gyr = V3D(0.1, 0.1, 0.1);
  cov_bias_acc = V3D(0.1, 0.1, 0.1);
  mean_acc = V3D(0, 0, -1.0);
  mean_gyr = V3D(0, 0, 0);
  angvel_last = Zero3d;
  Lid_offset_to_IMU = Zero3d;
  Lid_rot_to_IMU = Eye3d;
  last_imu_.reset(new sensor_msgs::Imu());
}

ImuProcess::~ImuProcess() {}

/**
 * @brief 重置IMU处理器状态
 * 
 * 清空所有累积数据，恢复到初始化前状态
 * 用于系统重启或异常恢复
 */
void ImuProcess::Reset() {
  ROS_WARN("Reset ImuProcess");
  mean_acc = V3D(0, 0, -1.0);      // 重置加速度均值(假设z轴向上)
  mean_gyr = V3D(0, 0, 0);         // 重置陀螺仪均值
  angvel_last = Zero3d;            // 重置上一角速度
  imu_need_init_ = true;           // 标记需要重新初始化
  start_timestamp_ = -1;
  init_iter_num = 1;
  v_imu_.clear();                  // 清空IMU数据队列
  IMUpose.clear();                 // 清空位姿序列
  last_imu_.reset(new sensor_msgs::Imu());
  cur_pcl_un_.reset(new PointCloudXYZI());
}

/**
 * @brief 设置LiDAR到IMU的外参(4x4变换矩阵)
 * 
 * 外参表示从LiDAR坐标系到IMU坐标系的变换
 * T_IL: p_I = R_IL * p_L + t_IL
 */
void ImuProcess::set_extrinsic(const MD(4, 4) & T) {
  Lid_offset_to_IMU = T.block<3, 1>(0, 3);  // 提取平移向量
  Lid_rot_to_IMU = T.block<3, 3>(0, 0);     // 提取旋转矩阵
}

void ImuProcess::set_extrinsic(const V3D &transl) {
  Lid_offset_to_IMU = transl;
  Lid_rot_to_IMU.setIdentity();
}

void ImuProcess::set_extrinsic(const V3D &transl, const M3D &rot) {
  Lid_offset_to_IMU = transl;
  Lid_rot_to_IMU = rot;
}

void ImuProcess::set_gyr_cov_scale(const V3D &scaler) {
  cov_gyr_scale = scaler;
}

void ImuProcess::set_acc_cov_scale(const V3D &scaler) {
  cov_acc_scale = scaler;
}

void ImuProcess::set_gyr_bias_cov(const V3D &b_g) { cov_bias_gyr = b_g; }

void ImuProcess::set_acc_bias_cov(const V3D &b_a) { cov_bias_acc = b_a; }

/**
 * @brief IMU静态初始化
 * 
 * 假设系统在初始化阶段保持静止，通过累积IMU数据估计:
 * 
 * 1. 重力方向估计:
 *    静止时，加速度计测量值 = -g (在IMU坐标系)
 *    g_world = -mean_acc / ||mean_acc|| × G
 *    其中 G = 9.81 m/s²
 * 
 * 2. 陀螺仪偏置估计:
 *    静止时角速度应为0，因此:
 *    b_g = mean_gyr
 * 
 * 3. IMU噪声协方差估计:
 *    使用在线方差计算公式(Welford算法):
 *    σ²_n = σ²_{n-1} × (n-1)/n + (x_n - μ_n)(x_n - μ_{n-1})/n
 * 
 * @param meas 测量数据组
 * @param state_inout 状态(输出初始化结果)
 * @param N 累积帧数计数器
 */
void ImuProcess::IMU_init(const MeasureGroup &meas, StatesGroup &state_inout,
                          int &N) {
  /** 1. initializing the gravity, gyro bias, acc and gyro covariance
   ** 2. normalize the acceleration measurenments to unit gravity **/
  ROS_INFO("IMU Initializing: %.1f %%", double(N) / MAX_INI_COUNT * 100);
  V3D cur_acc, cur_gyr;

  // 第一帧: 初始化均值为第一个IMU测量值
  if (b_first_frame_) {
    Reset();
    N = 1;
    b_first_frame_ = false;
    const auto &imu_acc = meas.imu.front()->linear_acceleration;
    const auto &gyr_acc = meas.imu.front()->angular_velocity;
    mean_acc << imu_acc.x, imu_acc.y, imu_acc.z;
    mean_gyr << gyr_acc.x, gyr_acc.y, gyr_acc.z;
    first_lidar_time = meas.lidar_beg_time;
    // cout<<"init acc norm: "<<mean_acc.norm()<<endl;
  }

  // 累积IMU数据，使用增量式均值和方差计算
  for (const auto &imu : meas.imu) {
    const auto &imu_acc = imu->linear_acceleration;
    const auto &gyr_acc = imu->angular_velocity;
    cur_acc << imu_acc.x, imu_acc.y, imu_acc.z;
    cur_gyr << gyr_acc.x, gyr_acc.y, gyr_acc.z;

    // 增量式均值更新: μ_n = μ_{n-1} + (x_n - μ_{n-1})/n
    mean_acc += (cur_acc - mean_acc) / N;
    mean_gyr += (cur_gyr - mean_gyr) / N;

    // 增量式方差更新(Welford算法)
    // σ²_n = σ²_{n-1} × (n-1)/n + (x_n - μ_n)² × (n-1)/n²
    cov_acc = cov_acc * (N - 1.0) / N +
              (cur_acc - mean_acc).cwiseProduct(cur_acc - mean_acc) *
                  (N - 1.0) / (N * N);
    cov_gyr = cov_gyr * (N - 1.0) / N +
              (cur_gyr - mean_gyr).cwiseProduct(cur_gyr - mean_gyr) *
                  (N - 1.0) / (N * N);

    // cout<<"acc norm: "<<cur_acc.norm()<<" "<<mean_acc.norm()<<endl;

    N++;
  }

  // 从加速度均值估计重力方向
  // 静止时: a_meas = -g/||g||, 故 g = -a_meas × G
  state_inout.gravity = -mean_acc / mean_acc.norm() * G_m_s2;

  // 初始姿态设为单位矩阵(假设初始时刻机体坐标系与世界坐标系对齐)
  state_inout.rot_end =
      Eye3d; // Exp(mean_acc.cross(V3D(0, 0, -1 / scale_gravity)));
  
  // 陀螺仪偏置设为均值(静止时角速度应为0)
  state_inout.bias_g = mean_gyr;

  last_imu_ = meas.imu.back();
}

/**
 * @brief 点云去畸变处理
 * 
 * 由于LiDAR是旋转扫描的，一帧点云中不同点的采集时刻不同，
 * 在传感器运动过程中会产生运动畸变。本函数通过IMU数据进行去畸变。
 * 
 * 处理流程:
 * 
 * 1. 前向传播(Forward Propagation):
 *    对每个IMU时刻进行状态预测:
 *    - 姿态: R_{k+1} = R_k × Exp((ω - b_g) × dt)
 *    - 速度: v_{k+1} = v_k + (R_k × (a - b_a) + g) × dt
 *    - 位置: p_{k+1} = p_k + v_k × dt + 0.5 × a × dt²
 * 
 * 2. 协方差传播:
 *    P_{k+1} = F_x × P_k × F_x^T + Q_w
 *    
 *    F_x的非对角块(状态转移雅可比):
 *    - F(0,0) = Exp(-ω×dt): 姿态对姿态
 *    - F(0,9) = -I×dt: 姿态对陀螺仪偏置
 *    - F(3,6) = I×dt: 位置对速度
 *    - F(6,0) = -R×[a]×dt: 速度对姿态
 *    - F(6,12) = -R×dt: 速度对加速度计偏置
 *    - F(6,15) = I×dt: 速度对重力
 * 
 * 3. 反向传播(Backward Propagation):
 *    将每个点从采集时刻变换到帧结束时刻:
 *    P_compensate = R_end^T × (R_i × P_i + T_ei)
 *    其中:
 *    - R_i: 点采集时刻i的姿态
 *    - R_end: 帧结束时刻的姿态
 *    - T_ei: 时刻i到帧结束的平移(全局坐标系)
 * 
 * @param meas 测量数据(IMU序列 + LiDAR点云)
 * @param state_inout 状态(输入:预测初值，输出:传播后状态)
 * @param pcl_out 输出去畸变后的点云
 */
void ImuProcess::UndistortPcl(const MeasureGroup &meas,
                              StatesGroup &state_inout,
                              PointCloudXYZI &pcl_out) {
  /*** 将上一帧末尾的IMU数据添加到当前帧开头，确保时间连续 ***/
  auto v_imu = meas.imu;
  v_imu.push_front(last_imu_);
  const double &imu_beg_time = v_imu.front()->header.stamp.toSec();
  const double &imu_end_time = v_imu.back()->header.stamp.toSec();
  const double &pcl_beg_time = meas.lidar_beg_time;

  /*** 按时间偏移排序点云 ***/
  pcl_out = *(meas.lidar);
  sort(pcl_out.points.begin(), pcl_out.points.end(), time_list);
  const double &pcl_end_time =
      pcl_beg_time + pcl_out.points.back().curvature / double(1000);
  // cout<<"[ IMU Process ]: Process lidar from "<<pcl_beg_time<<" to "<<pcl_end_time<<", " \
  //          <<meas.imu.size()<<" imu msgs from "<<imu_beg_time<<" to "<<imu_end_time<<endl;

  /*** 初始化IMU位姿序列，用于记录前向传播过程 ***/
  IMUpose.clear();
  // IMUpose.push_back(set_pose6d(0.0, Zero3d, Zero3d, state.vel_end,
  // state.pos_end, state.rot_end));
  IMUpose.push_back(set_pose6d(0.0, acc_s_last, angvel_last,
                               state_inout.vel_end, state_inout.pos_end,
                               state_inout.rot_end));

  /*** 前向传播：逐IMU数据预测状态 ***/
  V3D acc_imu, angvel_avr, acc_avr, vel_imu(state_inout.vel_end),
      pos_imu(state_inout.pos_end);
  M3D R_imu(state_inout.rot_end);
  MD(DIM_STATE, DIM_STATE) F_x, cov_w;  // 状态转移矩阵和过程噪声

  double dt = 0;
  for (auto it_imu = v_imu.begin(); it_imu < (v_imu.end() - 1); it_imu++) {
    auto &&head = *(it_imu);
    auto &&tail = *(it_imu + 1);

    // 跳过点云开始时间之前的IMU数据
    if (tail->header.stamp.toSec() < pcl_beg_time)
      continue;

    // 计算相邻IMU时刻的角速度和加速度均值(中值积分)
    angvel_avr << 0.5 * (head->angular_velocity.x + tail->angular_velocity.x),
        0.5 * (head->angular_velocity.y + tail->angular_velocity.y),
        0.5 * (head->angular_velocity.z + tail->angular_velocity.z);
    acc_avr << 0.5 *
                   (head->linear_acceleration.x + tail->linear_acceleration.x),
        0.5 * (head->linear_acceleration.y + tail->linear_acceleration.y),
        0.5 * (head->linear_acceleration.z + tail->linear_acceleration.z);

    // #ifdef DEBUG_PRINT
    fout_imu << setw(10) << head->header.stamp.toSec() - first_lidar_time << " "
             << angvel_avr.transpose() << " " << acc_avr.transpose() << endl;
    // #endif

    // 去除偏置: ω_true = ω_meas - b_g
    angvel_avr -= state_inout.bias_g;
    // 加速度归一化并去偏置: a_true = a_meas × G/||mean_acc|| - b_a
    acc_avr = acc_avr * G_m_s2 / mean_acc.norm() - state_inout.bias_a;

    // 计算时间间隔dt
    if (head->header.stamp.toSec() < pcl_beg_time) {
      dt = tail->header.stamp.toSec() - pcl_beg_time;
    } else {
      dt = tail->header.stamp.toSec() - head->header.stamp.toSec();
    }

    /* ============ 协方差传播 ============
     * 
     * 离散时间状态转移方程:
     *   x_{k+1} = f(x_k, u_k) + w_k
     * 
     * 协方差传播:
     *   P_{k+1} = F_x × P_k × F_x^T + cov_w
     * 
     * 状态转移雅可比 F_x 的结构(18×18矩阵):
     *   状态顺序: [rotation(3), position(3), velocity(3), bias_g(3), bias_a(3), gravity(3)]
     *   
     *   F(0,0) = Exp(-ω×dt): 姿态更新对姿态的雅可比
     *   F(0,9) = -I×dt: 姿态对陀螺仪偏置
     *   F(3,6) = I×dt: 位置对速度
     *   F(6,0) = -R×[a]×dt: 速度对姿态(加速度叉乘项)
     *   F(6,12) = -R×dt: 速度对加速度计偏置
     *   F(6,15) = I×dt: 速度对重力
     */
    M3D acc_avr_skew;
    M3D Exp_f = Exp(angvel_avr, dt);
    acc_avr_skew << SKEW_SYM_MATRX(acc_avr);

    F_x.setIdentity();
    cov_w.setZero();

    // 状态转移雅可比矩阵F_x的非对角元素
    F_x.block<3, 3>(0, 0) = Exp(angvel_avr, -dt);   // ∂R/∂R
    F_x.block<3, 3>(0, 9) = -Eye3d * dt;            // ∂R/∂b_g
    // F_x.block<3,3>(3,0)  = R_imu * off_vel_skew * dt;
    F_x.block<3, 3>(3, 6) = Eye3d * dt;             // ∂p/∂v
    F_x.block<3, 3>(6, 0) = -R_imu * acc_avr_skew * dt;  // ∂v/∂R
    F_x.block<3, 3>(6, 12) = -R_imu * dt;           // ∂v/∂b_a
    F_x.block<3, 3>(6, 15) = Eye3d * dt;            // ∂v/∂g

    // 过程噪声协方差矩阵cov_w
    cov_w.block<3, 3>(0, 0).diagonal() = cov_gyr * dt * dt;  // 陀螺仪噪声
    cov_w.block<3, 3>(6, 6) =
        R_imu * cov_acc.asDiagonal() * R_imu.transpose() * dt * dt;  // 加速度计噪声(转换到世界系)
    cov_w.block<3, 3>(9, 9).diagonal() =
        cov_bias_gyr * dt * dt; // 陀螺仪偏置随机游走噪声
    cov_w.block<3, 3>(12, 12).diagonal() =
        cov_bias_acc * dt * dt; // 加速度计偏置随机游走噪声

    // 协方差传播: P' = F×P×F^T + Q
    state_inout.cov = F_x * state_inout.cov * F_x.transpose() + cov_w;

    /* ============ IMU姿态传播 ============
     * R_{k+1} = R_k × Exp(ω × dt)
     */
    R_imu = R_imu * Exp_f;

    /* ============ 比力(全局坐标系) ============
     * a_global = R × a_local + g
     * 比力 = 旋转到全局坐标系的加速度 + 重力
     */
    acc_imu = R_imu * acc_avr + state_inout.gravity;

    /* ============ IMU位置传播 ============
     * p_{k+1} = p_k + v_k × dt + 0.5 × a × dt²
     */
    pos_imu = pos_imu + vel_imu * dt + 0.5 * acc_imu * dt * dt;

    /* ============ IMU速度传播 ============
     * v_{k+1} = v_k + a × dt
     */
    vel_imu = vel_imu + acc_imu * dt;

    /* 保存每个IMU时刻的位姿，用于点云去畸变 */
    angvel_last = angvel_avr;
    acc_s_last = acc_imu;
    double &&offs_t = tail->header.stamp.toSec() - pcl_beg_time;
    IMUpose.push_back(
        set_pose6d(offs_t, acc_imu, angvel_avr, vel_imu, pos_imu, R_imu));
  }

  /*** 计算帧结束时刻的位姿预测 ***/
  // 如果点云结束时间晚于IMU结束时间，需要外推；否则需要内插
  double note = pcl_end_time > imu_end_time ? 1.0 : -1.0;
  dt = note * (pcl_end_time - imu_end_time);
  state_inout.vel_end = vel_imu + note * acc_imu * dt;
  state_inout.rot_end = R_imu * Exp(V3D(note * angvel_avr), dt);
  state_inout.pos_end =
      pos_imu + note * vel_imu * dt + note * 0.5 * acc_imu * dt * dt;

  // 计算帧结束时刻LiDAR的位置(考虑外参)
  auto pos_liD_e =
      state_inout.pos_end + state_inout.rot_end * Lid_offset_to_IMU;

  /*** 反向传播：对每个点进行去畸变 ***/
  // 从最后一个点开始，逆序遍历点云
  auto it_pcl = pcl_out.points.end() - 1;
  for (auto it_kp = IMUpose.end() - 1; it_kp != IMUpose.begin(); it_kp--) {
    auto head = it_kp - 1;
    auto tail = it_kp;
    
    // 提取该时刻的IMU状态
    R_imu << MAT_FROM_ARRAY(head->rot);
    acc_imu << VEC_FROM_ARRAY(head->acc);
    // cout<<"head imu acc: "<<acc_imu.transpose()<<endl;
    vel_imu << VEC_FROM_ARRAY(head->vel);
    pos_imu << VEC_FROM_ARRAY(head->pos);
    angvel_avr << VEC_FROM_ARRAY(head->gyr);

    // 处理该IMU时间段内的所有点
    for (; it_pcl->curvature / double(1000) > head->offset_time; it_pcl--) {
      // 计算点采集时刻相对于该IMU时刻的时间偏移
      dt = it_pcl->curvature / double(1000) - head->offset_time;

      /* ============ 点云去畸变变换 ============
       * 
       * 目标: 将点从采集时刻i的坐标系变换到帧结束时刻e的坐标系
       * 
       * 变换公式:
       *   P_compensate = R_e^T × (R_i × P_i + T_ei)
       * 
       * 其中:
       *   - P_i: 点在采集时刻i的LiDAR坐标系下的坐标
       *   - R_i: 时刻i的IMU姿态(世界系到IMU系)
       *   - R_e: 帧结束时刻e的IMU姿态
       *   - T_ei: 时刻i到时刻e的平移(世界坐标系)
       *        T_ei = pos_i + vel_i×dt + 0.5×acc_i×dt² + R_i×t_LI - pos_LiDAR_e
       * 
       * 注意: 补偿方向与传感器运动方向相反
       */
      M3D R_i(R_imu * Exp(angvel_avr, dt));  // 时刻i的姿态
      V3D T_ei(pos_imu + vel_imu * dt + 0.5 * acc_imu * dt * dt +
               R_i * Lid_offset_to_IMU - pos_liD_e);  // 位置差

      V3D P_i(it_pcl->x, it_pcl->y, it_pcl->z);  // 原始点坐标
      V3D P_compensate = state_inout.rot_end.transpose() * (R_i * P_i + T_ei);

      /// 保存去畸变后的点坐标
      it_pcl->x = P_compensate(0);
      it_pcl->y = P_compensate(1);
      it_pcl->z = P_compensate(2);

      if (it_pcl == pcl_out.points.begin())
        break;
    }
  }
}

/**
 * @brief 恒速运动模型传播(无IMU模式)
 * 
 * 当IMU不可用时，使用简化的恒速运动模型进行状态预测:
 * - 姿态: R_{k+1} = R_k × Exp(b_g × dt) (假设角速度等于陀螺仪偏置，即实际不旋转)
 * - 位置: p_{k+1} = p_k + v_k × dt (恒速假设)
 * 
 * 简化的协方差传播:
 *   F_x(0,0) = Exp(-b_g × dt)
 *   F_x(0,9) = I × dt
 *   F_x(3,6) = I × dt
 *   
 *   cov_w(9,9) = σ²_gyr × dt² (角速度噪声作为恒速模型的过程噪声)
 *   cov_w(6,6) = σ²_acc × dt² (速度噪声)
 * 
 * @param meas 测量数据
 * @param state_inout 状态
 * @param pcl_out 输出点云(未进行去畸变)
 */
// constant velocity model
void ImuProcess::only_propag(const MeasureGroup &meas, StatesGroup &state_inout,
                             PointCloudXYZI::Ptr &pcl_out) {
  const double &pcl_beg_time = meas.lidar_beg_time;

  /*** 按时间偏移排序点云 ***/
  pcl_out = meas.lidar;
  const double &pcl_end_time =
      pcl_beg_time + pcl_out->points.back().curvature / double(1000);

  MD(DIM_STATE, DIM_STATE) F_x, cov_w;
  double dt = 0;

  // 计算时间间隔
  if (b_first_frame_) {
    dt = 0.1;  // 第一帧使用默认时间间隔
    b_first_frame_ = false;
    time_last_scan_ = pcl_beg_time;
  } else {
    dt = pcl_beg_time - time_last_scan_;
    time_last_scan_ = pcl_beg_time;
  }

  /* 协方差传播(简化版) */
  // M3D acc_avr_skew;
  M3D Exp_f = Exp(state_inout.bias_g, dt);  // 使用偏置作为角速度(假设静止)

  F_x.setIdentity();
  cov_w.setZero();

  // 恒速模型的状态转移雅可比
  F_x.block<3, 3>(0, 0) = Exp(state_inout.bias_g, -dt);  // 姿态对姿态
  F_x.block<3, 3>(0, 9) = Eye3d * dt;                    // 姿态对陀螺仪偏置
  F_x.block<3, 3>(3, 6) = Eye3d * dt;                    // 位置对速度
  
  // 恒速模型的过程噪声
  cov_w.block<3, 3>(9, 9).diagonal() =
      cov_gyr * dt * dt; // 角速度噪声(用于建模恒速假设的不确定性)
  cov_w.block<3, 3>(6, 6).diagonal() =
      cov_acc * dt * dt; // 速度噪声(用于建模恒速假设的不确定性)

  // 协方差和状态传播
  state_inout.cov = F_x * state_inout.cov * F_x.transpose() + cov_w;
  state_inout.rot_end = state_inout.rot_end * Exp_f;                  // 姿态更新
  state_inout.pos_end = state_inout.pos_end + state_inout.vel_end * dt; // 位置更新(恒速)
}

/**
 * @brief IMU处理主函数
 * 
 * 处理流程:
 * 1. 检查IMU数据有效性
 * 2. 若IMU需要初始化，执行静态初始化
 * 3. 初始化完成后，执行点云去畸变处理
 * 
 * 初始化阶段(前MAX_INI_COUNT帧):
 * - 累积IMU数据估计重力方向和陀螺仪偏置
 * - 估计IMU噪声协方差
 * - 完成后缩放协方差以匹配标准重力值
 * 
 * 正常运行阶段:
 * - 若IMU启用: 使用IMU数据进行前向传播和点云去畸变
 * - 若IMU禁用: 使用恒速运动模型进行状态预测
 * 
 * @param meas 同步后的测量数据(IMU + LiDAR)
 * @param stat 系统状态
 * @param cur_pcl_un_ 去畸变后的点云
 */
void ImuProcess::Process(const MeasureGroup &meas, StatesGroup &stat,
                         PointCloudXYZI::Ptr &cur_pcl_un_) {
  double t1, t2, t3;

  // 检查IMU数据有效性
  if (meas.imu.empty() && imu_en) {
    return;
  }
  ROS_ASSERT(meas.lidar != nullptr);

  // IMU初始化阶段
  if (imu_need_init_ && imu_en) {
    /// 执行IMU初始化
    IMU_init(meas, stat, init_iter_num);

    imu_need_init_ = true;

    last_imu_ = meas.imu.back();

    // 检查是否完成初始化(累积足够多的IMU数据)
    if (init_iter_num > MAX_INI_COUNT) {
      // 缩放加速度计协方差以匹配标准重力值
      cov_acc *= pow(G_m_s2 / mean_acc.norm(), 2);
      imu_need_init_ = false;
      ROS_INFO("IMU Initials: Gravity: %.4f %.4f %.4f %.4f; state.bias_g: %.4f "
               "%.4f %.4f; acc covarience: %.8f %.8f %.8f; gry covarience: "
               "%.8f %.8f %.8f",
               stat.gravity[0], stat.gravity[1], stat.gravity[2],
               mean_acc.norm(), cov_acc_scale[0], cov_acc_scale[1],
               cov_acc_scale[2], cov_acc[0], cov_acc[1], cov_acc[2], cov_gyr[0],
               cov_gyr[1], cov_gyr[2]);
      // 使用用户配置的协方差缩放因子
      cov_acc = Eye3d * cov_acc_scale;
      cov_gyr = Eye3d * cov_gyr_scale;
      // cout<<"mean acc: "<<mean_acc<<" acc measures in word
      // frame:"<<state.rot_end.transpose()*mean_acc<<endl;
      ROS_INFO("IMU Initials: Gravity: %.4f %.4f %.4f %.4f; state.bias_g: %.4f "
               "%.4f %.4f; acc covarience: %.8f %.8f %.8f; gry covarience: "
               "%.8f %.8f %.8f",
               stat.gravity[0], stat.gravity[1], stat.gravity[2],
               mean_acc.norm(), cov_bias_gyr[0], cov_bias_gyr[1],
               cov_bias_gyr[2], cov_acc[0], cov_acc[1], cov_acc[2], cov_gyr[0],
               cov_gyr[1], cov_gyr[2]);
    }

    return;
  }

  /// 去畸变处理
  /// 假设第一个点为基准帧，使用IMU旋转补偿点云畸变
  if (imu_en) {
    // IMU模式: 执行完整的前向传播和去畸变
    cout << "Use IMU" << endl;
    UndistortPcl(meas, stat, *cur_pcl_un_);
    last_imu_ = meas.imu.back();
  } else {
    // 无IMU模式: 使用恒速运动模型
    cout << "No IMU, use constant velocity model" << endl;
    cov_acc = Eye3d * cov_acc_scale;
    cov_gyr = Eye3d * cov_gyr_scale;
    only_propag(meas, stat, cur_pcl_un_);
  }
}