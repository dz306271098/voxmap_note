/**
 * @file common_lib.h
 * @brief VoxelMap 通用库头文件
 *
 * 本文件定义了 VoxelMap 算法的核心数据结构和辅助函数:
 *
 * 1. **StatesGroup**: EKF状态向量组,包含位姿、速度、偏置、重力等
 * 2. **MeasureGroup**: 测量数据组,包含LiDAR点云和IMU数据
 * 3. **常用宏定义**: 向量/矩阵操作宏、坐标系常量等
 * 4. **平面估计函数**: 基于最小二乘的平面拟合
 *
 * 状态维度定义:
 * - DIM_STATE = 18: 总状态维度
 *   - 旋转 (SO(3)): 3维
 *   - 位置: 3维
 *   - 速度: 3维
 *   - 陀螺仪偏置: 3维
 *   - 加速度计偏置: 3维
 *   - 重力: 3维
 */

#ifndef COMMON_LIB_H
#define COMMON_LIB_H

#include <Eigen/Eigen>
#include <eigen_conversions/eigen_msg.h>
#include <nav_msgs/Odometry.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <sensor_msgs/Imu.h>
#include <so3_math.h>
#include <tf/transform_broadcaster.h>
#include <voxel_map/Pose6D.h>
#include <voxel_map/States.h>

using namespace std;
using namespace Eigen;

// ==================== 物理常量 ====================
#define PI_M (3.14159265358)
#define G_m_s2 (9.81)   ///< 重力加速度常数 (广东/中国)

// ==================== 系统维度 ====================
#define DIM_STATE (18)  ///< 状态维度 (令 dim(SO(3))=3)
#define DIM_PROC_N (12) ///< 过程噪声维度

// ==================== 算法参数 ====================
#define CUBE_LEN (6.0)
#define LIDAR_SP_LEN (2)
#define INIT_COV (0.0000001)     ///< 初始协方差
#define NUM_MATCH_POINTS (5)     ///< 平面拟合点数
#define MAX_MEAS_DIM (10000)     ///< 最大测量维度

// ==================== 辅助宏 ====================
/** @brief 从C数组提取3个元素 */
#define VEC_FROM_ARRAY(v) v[0], v[1], v[2]
/** @brief 从C数组提取9个元素 (3x3矩阵) */
#define MAT_FROM_ARRAY(v) v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]
/** @brief 数值约束到[min, max]范围 */
#define CONSTRAIN(v, min, max) ((v > min) ? ((v < max) ? v : max) : min)
/** @brief Eigen矩阵转为C指针 */
#define ARRAY_FROM_EIGEN(mat) mat.data(), mat.data() + mat.rows() * mat.cols()
/** @brief Eigen矩阵转为std::vector */
#define STD_VEC_FROM_EIGEN(mat)                                                \
  vector<decltype(mat)::Scalar>(mat.data(),                                    \
                                mat.data() + mat.rows() * mat.cols())
/** @brief 调试文件目录 */
#define DEBUG_FILE_DIR(name) (string(string(ROOT_DIR) + "Log/" + name))

// ==================== 类型定义 ====================
typedef voxel_map::Pose6D Pose6D;
typedef pcl::PointXYZINormal PointType;      ///< 点类型 (带法向量)
typedef pcl::PointCloud<PointType> PointCloudXYZI;
typedef vector<PointType, Eigen::aligned_allocator<PointType>> PointVector;
typedef Vector3d V3D;
typedef Matrix3d M3D;
typedef Vector3f V3F;
typedef Matrix3f M3F;

/** @brief 定义动态大小矩阵 */
#define MD(a, b) Matrix<double, (a), (b)>
/** @brief 定义动态大小向量 */
#define VD(a) Matrix<double, (a), 1>
#define MF(a, b) Matrix<float, (a), (b)>
#define VF(a) Matrix<float, (a), 1>

// ==================== 全局常量 ====================
M3D Eye3d(M3D::Identity());  ///< 3x3单位矩阵
M3F Eye3f(M3F::Identity());
V3D Zero3d(0, 0, 0);         ///< 3维零向量
V3F Zero3f(0, 0, 0);
Vector3d Lidar_offset_to_IMU(0, 0, 0);  ///< LiDAR到IMU的平移外参

/**
 * @struct MeasureGroup
 * @brief 测量数据组,包含当前处理周期的LiDAR和IMU数据
 *
 * 用于同步LiDAR扫描和对应时间段内的IMU数据
 */
struct MeasureGroup // Lidar data and imu dates for the curent process
{
  MeasureGroup() { this->lidar.reset(new PointCloudXYZI()); };
  double lidar_beg_time;             ///< LiDAR扫描起始时间戳
  PointCloudXYZI::Ptr lidar;         ///< LiDAR点云数据
  deque<sensor_msgs::Imu::ConstPtr> imu;  ///< IMU测量数据队列
};

/**
 * @struct StatesGroup
 * @brief EKF状态向量组
 *
 * 包含系统的完整状态估计及其协方差矩阵。
 *
 * **状态向量定义 (18维):**
 * $$ \mathbf{x} = [\boldsymbol{\theta}^T, \mathbf{p}^T, \mathbf{v}^T,
 *                 \mathbf{b}_g^T, \mathbf{b}_a^T, \mathbf{g}^T]^T \in \mathbb{R}^{18} $$
 *
 * 其中:
 * - $\boldsymbol{\theta} \in \mathbb{R}^3$: 旋转的李代数表示 (对应 SO(3))
 * - $\mathbf{p} \in \mathbb{R}^3$: 世界坐标系下的位置
 * - $\mathbf{v} \in \mathbb{R}^3$: 世界坐标系下的速度
 * - $\mathbf{b}_g \in \mathbb{R}^3$: 陀螺仪偏置
 * - $\mathbf{b}_a \in \mathbb{R}^3$: 加速度计偏置
 * - $\mathbf{g} \in \mathbb{R}^3$: 重力向量
 *
 * **状态更新采用流形操作:**
 * - 旋转更新: $\mathbf{R}_{new} = \mathbf{R}_{old} \cdot \text{Exp}(\delta\boldsymbol{\theta})$
 * - 其他状态: $\mathbf{s}_{new} = \mathbf{s}_{old} + \delta\mathbf{s}$
 */
struct StatesGroup {
  /**
   * @brief 默认构造函数,初始化为单位旋转和零向量
   */
  StatesGroup() {
    this->rot_end = M3D::Identity();
    this->pos_end = Zero3d;
    this->vel_end = Zero3d;
    this->bias_g = Zero3d;
    this->bias_a = Zero3d;
    this->gravity = Zero3d;
    this->cov = Matrix<double, DIM_STATE, DIM_STATE>::Identity() * INIT_COV;
  };

  /**
   * @brief 拷贝构造函数
   */
  StatesGroup(const StatesGroup &b) {
    this->rot_end = b.rot_end;
    this->pos_end = b.pos_end;
    this->vel_end = b.vel_end;
    this->bias_g = b.bias_g;
    this->bias_a = b.bias_a;
    this->gravity = b.gravity;
    this->cov = b.cov;
  };

  /**
   * @brief 赋值运算符
   */
  StatesGroup &operator=(const StatesGroup &b) {
    this->rot_end = b.rot_end;
    this->pos_end = b.pos_end;
    this->vel_end = b.vel_end;
    this->bias_g = b.bias_g;
    this->bias_a = b.bias_a;
    this->gravity = b.gravity;
    this->cov = b.cov;
    return *this;
  };

  /**
   * @brief 状态加法 (流形上的右乘)
   *
   * 对于旋转部分使用指数映射:
   * $$ \mathbf{R}_{new} = \mathbf{R}_{old} \cdot \text{Exp}(\delta\boldsymbol{\theta}) $$
   *
   * 对于其他部分使用普通加法:
   * $$ \mathbf{s}_{new} = \mathbf{s}_{old} + \delta\mathbf{s} $$
   *
   * @param state_add 18维状态增量
   * @return 更新后的状态
   */
  StatesGroup operator+(const Matrix<double, DIM_STATE, 1> &state_add) {
    StatesGroup a;
    // 旋转: R_new = R * Exp(δθ)
    a.rot_end =
        this->rot_end * Exp(state_add(0, 0), state_add(1, 0), state_add(2, 0));
    a.pos_end = this->pos_end + state_add.block<3, 1>(3, 0);
    a.vel_end = this->vel_end + state_add.block<3, 1>(6, 0);
    a.bias_g = this->bias_g + state_add.block<3, 1>(9, 0);
    a.bias_a = this->bias_a + state_add.block<3, 1>(12, 0);
    a.gravity = this->gravity + state_add.block<3, 1>(15, 0);
    a.cov = this->cov;
    return a;
  };

  /**
   * @brief 状态复合赋值加法
   */
  StatesGroup &operator+=(const Matrix<double, DIM_STATE, 1> &state_add) {
    this->rot_end =
        this->rot_end * Exp(state_add(0, 0), state_add(1, 0), state_add(2, 0));
    this->pos_end += state_add.block<3, 1>(3, 0);
    this->vel_end += state_add.block<3, 1>(6, 0);
    this->bias_g += state_add.block<3, 1>(9, 0);
    this->bias_a += state_add.block<3, 1>(12, 0);
    this->gravity += state_add.block<3, 1>(15, 0);
    return *this;
  };

  /**
   * @brief 状态减法 (流形上的误差)
   *
   * 对于旋转部分使用对数映射:
   * $$ \delta\boldsymbol{\theta} = \text{Log}(\mathbf{R}_b^T \cdot \mathbf{R}_a) $$
   *
   * @param b 另一个状态
   * @return 18维状态差
   */
  Matrix<double, DIM_STATE, 1> operator-(const StatesGroup &b) {
    Matrix<double, DIM_STATE, 1> a;
    // 旋转误差: δθ = Log(R_b^T * R_a)
    M3D rotd(b.rot_end.transpose() * this->rot_end);
    a.block<3, 1>(0, 0) = Log(rotd);
    a.block<3, 1>(3, 0) = this->pos_end - b.pos_end;
    a.block<3, 1>(6, 0) = this->vel_end - b.vel_end;
    a.block<3, 1>(9, 0) = this->bias_g - b.bias_g;
    a.block<3, 1>(12, 0) = this->bias_a - b.bias_a;
    a.block<3, 1>(15, 0) = this->gravity - b.gravity;
    return a;
  };

  /**
   * @brief 重置位姿 (用于初始化)
   */
  void resetpose() {
    this->rot_end = M3D::Identity();
    this->pos_end = Zero3d;
    this->vel_end = Zero3d;
  }

  // ==================== 状态变量 ====================
  M3D rot_end;   ///< LiDAR扫描末尾时刻的旋转矩阵 (世界->机体)
  V3D pos_end;   ///< LiDAR扫描末尾时刻的位置 (世界坐标系)
  V3D vel_end;   ///< LiDAR扫描末尾时刻的速度 (世界坐标系)
  V3D bias_g;    ///< 陀螺仪偏置
  V3D bias_a;    ///< 加速度计偏置
  V3D gravity;   ///< 重力向量估计 (世界坐标系)
  Matrix<double, DIM_STATE, DIM_STATE> cov;  ///< 状态协方差矩阵
};

/**
 * @brief 弧度转角度
 * @tparam T 数值类型
 * @param radians 弧度值
 * @return 角度值
 */
template <typename T> T rad2deg(T radians) { return radians * 180.0 / PI_M; }

/**
 * @brief 角度转弧度
 * @tparam T 数值类型
 * @param degrees 角度值
 * @return 弧度值
 */
template <typename T> T deg2rad(T degrees) { return degrees * PI_M / 180.0; }

/**
 * @brief 设置Pose6D消息
 *
 * 将IMU状态打包为Pose6D消息格式,用于运动去畸变
 *
 * @param t 时间偏移
 * @param a 加速度
 * @param g 角速度
 * @param v 速度
 * @param p 位置
 * @param R 旋转矩阵
 * @return Pose6D消息
 */
template <typename T>
auto set_pose6d(const double t, const Matrix<T, 3, 1> &a,
                const Matrix<T, 3, 1> &g, const Matrix<T, 3, 1> &v,
                const Matrix<T, 3, 1> &p, const Matrix<T, 3, 3> &R) {
  Pose6D rot_kp;
  rot_kp.offset_time = t;
  for (int i = 0; i < 3; i++) {
    rot_kp.acc[i] = a(i);
    rot_kp.gyr[i] = g(i);
    rot_kp.vel[i] = v(i);
    rot_kp.pos[i] = p(i);
    for (int j = 0; j < 3; j++)
      rot_kp.rot[i * 3 + j] = R(i, j);
  }
  return move(rot_kp);
}

/**
 * @brief 估计平面法向量 (通用点数版本)
 *
 * 使用最小二乘法拟合平面:
 *
 * **平面方程:** $Ax + By + Cz + D = 0$
 *
 * **转换形式:** $\frac{A}{D}x + \frac{B}{D}y + \frac{C}{D}z = -1$
 *
 * **线性系统:** $\mathbf{A}_0 \mathbf{x}_0 = \mathbf{b}_0$
 *
 * 其中:
 * - $(\mathbf{A}_0)_i = [x_i, y_i, z_i]$
 * - $\mathbf{x}_0 = [A/D, B/D, C/D]^T$
 * - $\mathbf{b}_0 = [-1, \ldots, -1]^T$
 *
 * @tparam T 数值类型
 * @param normvec 输出法向量 (归一化后)
 * @param point 输入点集
 * @param threshold 残差阈值
 * @param point_num 点数
 * @return 拟合是否成功
 */
/* comment
plane equation: Ax + By + Cz + D = 0
convert to: A/D*x + B/D*y + C/D*z = -1
solve: A0*x0 = b0
where A0_i = [x_i, y_i, z_i], x0 = [A/D, B/D, C/D]^T, b0 = [-1, ..., -1]^T
normvec:  normalized x0
*/
template <typename T>
bool esti_normvector(Matrix<T, 3, 1> &normvec, const PointVector &point,
                     const T &threshold, const int &point_num) {
  MatrixXf A(point_num, 3);
  MatrixXf b(point_num, 1);
  b.setOnes();
  b *= -1.0f;

  // 构建线性系统
  for (int j = 0; j < point_num; j++) {
    A(j, 0) = point[j].x;
    A(j, 1) = point[j].y;
    A(j, 2) = point[j].z;
  }
  // QR分解求解
  normvec = A.colPivHouseholderQr().solve(b);

  // 验证拟合质量: 检查所有点到平面的距离
  for (int j = 0; j < point_num; j++) {
    if (fabs(normvec(0) * point[j].x + normvec(1) * point[j].y +
             normvec(2) * point[j].z + 1.0f) > threshold) {
      return false;
    }
  }

  // 归一化法向量
  normvec.normalize();
  return true;
}

/**
 * @brief 估计平面参数 (固定5点版本)
 *
 * 返回4维向量 [n_x, n_y, n_z, d]^T,满足:
 * $$ n_x \cdot x + n_y \cdot y + n_z \cdot z + d = 0 $$
 *
 * 其中 $\|\mathbf{n}\| = 1$
 *
 * @tparam T 数值类型
 * @param pca_result 输出平面参数 [n_x, n_y, n_z, d]
 * @param point 输入点集 (5个点)
 * @param threshold 残差阈值
 * @return 拟合是否成功
 */
template <typename T>
bool esti_plane(Matrix<T, 4, 1> &pca_result, const PointVector &point,
                const T &threshold) {
  Matrix<T, NUM_MATCH_POINTS, 3> A;
  Matrix<T, NUM_MATCH_POINTS, 1> b;
  b.setOnes();
  b *= -1.0f;

  for (int j = 0; j < NUM_MATCH_POINTS; j++) {
    A(j, 0) = point[j].x;
    A(j, 1) = point[j].y;
    A(j, 2) = point[j].z;
  }

  Matrix<T, 3, 1> normvec = A.colPivHouseholderQr().solve(b);

  // 验证拟合质量
  for (int j = 0; j < NUM_MATCH_POINTS; j++) {
    if (fabs(normvec(0) * point[j].x + normvec(1) * point[j].y +
             normvec(2) * point[j].z + 1.0f) > threshold) {
      return false;
    }
  }

  // 归一化并计算d
  T n = normvec.norm();
  pca_result(0) = normvec(0) / n;
  pca_result(1) = normvec(1) / n;
  pca_result(2) = normvec(2) / n;
  pca_result(3) = 1.0 / n;  // d = 1/||normvec||
  return true;
}

#endif