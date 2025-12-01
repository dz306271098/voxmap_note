/**
 * @file voxel_map_util.hpp
 * @brief VoxelMap 体素地图核心工具库
 *
 * 本文件实现了 VoxelMap 论文中的自适应体素地图数据结构与算法,
 * 主要包括以下关键组件:
 *
 * 1. **VOXEL_LOC**: 体素位置索引类,使用哈希表快速查找体素
 * 2. **OctoTree**: 八叉树结构,实现体素的自适应细分
 * 3. **Plane**: 平面结构,存储平面参数及其不确定性(协方差)
 * 4. **pointWithCov**: 带协方差的3D点结构
 * 5. **ptpl**: 点到平面匹配结果结构
 *
 * 核心算法特点:
 * - **自适应体素细分**: 当体素内点不满足平面条件时,自动细分为8个子体素
 * - **平面协方差传播**: 考虑LiDAR测量噪声,计算平面参数的不确定性
 * - **概率性点到平面匹配**: 基于3σ准则进行点到平面的概率匹配
 *
 * 参考论文:
 *   Yuan et al., "Efficient and Probabilistic Adaptive Voxel Mapping
 *   for Accurate Online LiDAR Odometry", IEEE RA-L, 2022
 */

#ifndef VOXEL_MAP_UTIL_HPP
#define VOXEL_MAP_UTIL_HPP
#include "common_lib.h"
#include "omp.h"
#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/StdVector>
#include <execution>
#include <openssl/md5.h>
#include <pcl/common/io.h>
#include <rosbag/bag.h>
#include <stdio.h>
#include <string>
#include <unordered_map>
#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>

/**
 * @brief 哈希函数的质数参数,用于体素位置哈希计算
 * @note 选择质数可以减少哈希冲突
 */
#define HASH_P 116101

/**
 * @brief 哈希函数的最大取模值,防止整数溢出
 */
#define MAX_N 10000000000

/**
 * @brief 全局平面ID计数器,用于为每个平面分配唯一标识
 */
static int plane_id = 0;

/**
 * @struct ptpl
 * @brief 点到平面匹配结果结构 (Point-to-Plane)
 *
 * 存储单个点与平面匹配的完整信息,用于构建观测残差
 *
 * 点到平面距离公式:
 * $$ d = \mathbf{n}^T (\mathbf{p} - \mathbf{c}) = \mathbf{n}^T \mathbf{p} + d_0 $$
 *
 * 其中:
 * - $\mathbf{n}$: 平面法向量 (单位向量)
 * - $\mathbf{p}$: 查询点坐标
 * - $\mathbf{c}$: 平面中心点
 * - $d_0 = -\mathbf{n}^T \mathbf{c}$: 平面参数d
 */
typedef struct ptpl {
  Eigen::Vector3d point;                   ///< 匹配点在机体坐标系下的坐标
  Eigen::Vector3d normal;                  ///< 平面法向量 (单位向量)
  Eigen::Vector3d center;                  ///< 平面中心点坐标
  Eigen::Matrix<double, 6, 6> plane_cov;   ///< 平面参数协方差矩阵 (6x6)
  double d;                                ///< 平面方程参数 d (ax+by+cz+d=0)
  int layer;                               ///< 匹配平面所在的八叉树层级
} ptpl;

/**
 * @struct pointWithCov
 * @brief 带协方差的3D点结构
 *
 * 存储点的坐标及其测量不确定性,用于概率性地图构建
 *
 * LiDAR测量噪声模型:
 * 点在机体坐标系下的协方差由测距误差和角度误差组成:
 *
 * $$ \mathbf{\Sigma}_b = \sigma_r^2 \mathbf{d}\mathbf{d}^T + r^2 \mathbf{A}\mathbf{\Sigma}_\theta\mathbf{A}^T $$
 *
 * 其中:
 * - $\sigma_r$: 测距标准差 (ranging_cov参数)
 * - $\mathbf{d}$: 点的单位方向向量
 * - $r$: 测量距离
 * - $\mathbf{\Sigma}_\theta$: 角度噪声协方差 (2x2对角阵)
 * - $\mathbf{A}$: 角度噪声到3D空间的雅可比矩阵 (3x2)
 *
 * 转换到世界坐标系后:
 * $$ \mathbf{\Sigma}_w = \mathbf{R}\mathbf{\Sigma}_b\mathbf{R}^T +
 *    \mathbf{R}[\mathbf{p}]_\times \mathbf{\Sigma}_R [\mathbf{p}]_\times^T \mathbf{R}^T +
 *    \mathbf{\Sigma}_t $$
 *
 * 其中 $[\cdot]_\times$ 表示反对称矩阵
 */
typedef struct pointWithCov {
  Eigen::Vector3d point;         ///< 点在机体(LiDAR)坐标系下的坐标
  Eigen::Vector3d point_world;   ///< 点在世界坐标系下的坐标
  Eigen::Matrix3d cov;           ///< 点坐标的协方差矩阵 (3x3)
} pointWithCov;

/**
 * @struct Plane
 * @brief 平面参数结构,包含平面几何参数及其不确定性
 *
 * 平面方程: $ax + by + cz + d = 0$, 其中 $(a,b,c)$ 为单位法向量
 *
 * 平面拟合基于PCA (主成分分析):
 * 1. 计算点集的协方差矩阵: $\mathbf{C} = \frac{1}{n}\sum_i (\mathbf{p}_i - \bar{\mathbf{p}})(\mathbf{p}_i - \bar{\mathbf{p}})^T$
 * 2. 特征分解: $\mathbf{C} = \mathbf{V}\mathbf{\Lambda}\mathbf{V}^T$
 * 3. 最小特征值对应的特征向量即为平面法向量
 *
 * 平面判定条件: $\lambda_{min} < \text{planer\_threshold}$
 *
 * 平面参数协方差 (6x6矩阵):
 * $$ \mathbf{\Sigma}_\pi = \begin{bmatrix} \mathbf{\Sigma}_n & \mathbf{0} \\
 *                                          \mathbf{0} & \mathbf{\Sigma}_q \end{bmatrix} $$
 *
 * 其中:
 * - $\mathbf{\Sigma}_n$ (3x3): 法向量协方差
 * - $\mathbf{\Sigma}_q$ (3x3): 中心点协方差
 */
typedef struct Plane {
  Eigen::Vector3d center;                  ///< 平面中心点 (点集质心)
  Eigen::Vector3d normal;                  ///< 平面法向量 (最小特征值对应的特征向量)
  Eigen::Vector3d y_normal;                ///< 平面局部坐标系Y轴 (中间特征值对应)
  Eigen::Vector3d x_normal;                ///< 平面局部坐标系X轴 (最大特征值对应)
  Eigen::Matrix3d covariance;              ///< 点集协方差矩阵 (用于PCA)
  Eigen::Matrix<double, 6, 6> plane_cov;   ///< 平面参数协方差 (法向量+中心点)
  float radius = 0;                        ///< 平面半径 (sqrt(最大特征值))
  float min_eigen_value = 1;               ///< 最小特征值 λ_min (平面厚度的平方)
  float mid_eigen_value = 1;               ///< 中间特征值 λ_mid
  float max_eigen_value = 1;               ///< 最大特征值 λ_max (平面最大展开方向)
  float d = 0;                             ///< 平面方程参数 d = -n^T * center
  int points_size = 0;                     ///< 构成平面的点数

  bool is_plane = false;                   ///< 是否满足平面条件
  bool is_init = false;                    ///< 是否已初始化
  int id;                                  ///< 平面唯一标识ID
  bool is_update = false;                  ///< 是否需要更新可视化
  int last_update_points_size = 0;         ///< 上次更新时的点数
  bool update_enable = true;               ///< 是否允许继续更新
} Plane;

/**
 * @class VOXEL_LOC
 * @brief 体素位置索引类
 *
 * 用于在哈希表中唯一标识一个体素的3D整数坐标。
 * 体素坐标通过将世界坐标除以体素大小并取整得到:
 *
 * $$ (x_{voxel}, y_{voxel}, z_{voxel}) = \lfloor \frac{(x, y, z)}{voxel\_size} \rfloor $$
 *
 * @note 对于负坐标需要特殊处理 (减1),确保正确的向下取整
 */
class VOXEL_LOC {
public:
  int64_t x, y, z;  ///< 体素在三个轴上的整数索引

  /**
   * @brief 构造函数
   * @param vx 体素x索引
   * @param vy 体素y索引
   * @param vz 体素z索引
   */
  VOXEL_LOC(int64_t vx = 0, int64_t vy = 0, int64_t vz = 0)
      : x(vx), y(vy), z(vz) {}

  /**
   * @brief 相等比较运算符
   * @param other 另一个体素位置
   * @return 如果三个坐标都相等则返回true
   */
  bool operator==(const VOXEL_LOC &other) const {
    return (x == other.x && y == other.y && z == other.z);
  }
};

/**
 * @brief VOXEL_LOC的哈希函数特化
 *
 * 使用多项式哈希函数将3D整数坐标映射到一维哈希值:
 * $$ hash = (((z \cdot HASH\_P) \mod MAX\_N + y) \cdot HASH\_P) \mod MAX\_N + x $$
 *
 * 这种哈希函数能够较好地分散相邻体素的哈希值,减少冲突
 */
namespace std {
template <> struct hash<VOXEL_LOC> {
  int64_t operator()(const VOXEL_LOC &s) const {
    using std::hash;
    using std::size_t;
    return ((((s.z) * HASH_P) % MAX_N + (s.y)) * HASH_P) % MAX_N + (s.x);
  }
};
} // namespace std

/**
 * @class OctoTree
 * @brief 自适应八叉树体素结构
 *
 * VoxelMap的核心数据结构,实现体素的自适应细分机制:
 *
 * **自适应细分策略:**
 * 1. 当体素内点集满足平面条件 (λ_min < threshold) 时,保持当前体素不细分
 * 2. 当点集不满足平面条件时,将体素等分为8个子体素
 * 3. 细分深度受 max_layer_ 限制
 *
 * **八叉树子节点编号规则:**
 * ```
 *      4----5
 *     /|   /|      子节点编号: leafnum = 4*xyz[0] + 2*xyz[1] + xyz[2]
 *    6----7 |      xyz[i] = (point[i] > center[i]) ? 1 : 0
 *    | 0--|-1
 *    |/   |/       编号0-3: z<center, 编号4-7: z>=center
 *    2----3        偶数: y<center, 奇数: y>=center
 * ```
 *
 * **平面协方差计算:**
 * 法向量协方差通过误差传播计算:
 *
 * $$ \mathbf{\Sigma}_n = \sum_i \mathbf{J}_i \mathbf{\Sigma}_{p_i} \mathbf{J}_i^T $$
 *
 * 其中雅可比矩阵 $\mathbf{J}$ 表示法向量对点坐标的敏感度:
 *
 * $$ \mathbf{J} = \begin{bmatrix} \mathbf{V}^T \mathbf{F} \\
 *                                  \frac{1}{n}\mathbf{I}_3 \end{bmatrix}_{6\times3} $$
 *
 * 其中 $\mathbf{F}$ 矩阵的第m行为:
 * $$ \mathbf{F}_m = \frac{(\mathbf{p}_i - \mathbf{q})^T}{n(\lambda_{min} - \lambda_m)}
 *    (\mathbf{v}_m \mathbf{v}_{min}^T + \mathbf{v}_{min} \mathbf{v}_m^T) $$
 */
class OctoTree {
public:
  std::vector<pointWithCov> temp_points_;  ///< 体素内所有点 (含协方差)
  std::vector<pointWithCov> new_points_;   ///< 新增点 (不需更新协方差时使用)
  Plane *plane_ptr_;                       ///< 体素对应的平面指针
  int max_layer_;                          ///< 八叉树最大深度
  bool indoor_mode_;                       ///< 室内模式标志 (未使用)
  int layer_;                              ///< 当前节点所在层级 (0为根节点)
  int octo_state_;                         ///< 节点状态: 0=叶节点, 1=需要细分
  OctoTree *leaves_[8];                    ///< 8个子节点指针
  double voxel_center_[3];                 ///< 体素中心坐标 (x, y, z)
  std::vector<int> layer_point_size_;      ///< 各层级的最小点数阈值
  float quater_length_;                    ///< 体素边长的1/4 (用于子节点中心计算)
  float planer_threshold_;                 ///< 平面判定阈值 (最小特征值)
  int max_plane_update_threshold_;         ///< 触发平面更新的最小点数
  int update_size_threshold_;              ///< 触发增量更新的新点数阈值
  int all_points_num_;                     ///< 体素内总点数
  int new_points_num_;                     ///< 新增点计数
  int max_points_size_;                    ///< 最大点数限制
  int max_cov_points_size_;                ///< 协方差更新的最大点数限制
  bool init_octo_;                         ///< 是否已初始化
  bool update_cov_enable_;                 ///< 是否允许更新协方差
  bool update_enable_;                     ///< 是否允许继续添加点

  /**
   * @brief 构造函数
   * @param max_layer 最大细分层数
   * @param layer 当前层级
   * @param layer_point_size 各层级最小点数阈值
   * @param max_point_size 最大点数限制
   * @param max_cov_points_size 协方差更新的最大点数
   * @param planer_threshold 平面判定阈值
   */
  OctoTree(int max_layer, int layer, std::vector<int> layer_point_size,
           int max_point_size, int max_cov_points_size, float planer_threshold)
      : max_layer_(max_layer), layer_(layer),
        layer_point_size_(layer_point_size), max_points_size_(max_point_size),
        max_cov_points_size_(max_cov_points_size),
        planer_threshold_(planer_threshold) {
    temp_points_.clear();
    octo_state_ = 0;
    new_points_num_ = 0;
    all_points_num_ = 0;
    // 当新点数 > 5 时触发更新
    update_size_threshold_ = 5;
    init_octo_ = false;
    update_enable_ = true;
    update_cov_enable_ = true;
    max_plane_update_threshold_ = layer_point_size_[layer_];
    for (int i = 0; i < 8; i++) {
      leaves_[i] = nullptr;
    }
    plane_ptr_ = new Plane;
  }

  /**
   * @brief 初始化平面参数并计算平面协方差
   *
   * 算法流程:
   * 1. 计算点集的协方差矩阵 (PCA)
   * 2. 特征分解获取特征值和特征向量
   * 3. 判断是否满足平面条件 (λ_min < threshold)
   * 4. 若满足,计算平面参数协方差
   *
   * **协方差矩阵计算:**
   * $$ \mathbf{C} = \frac{1}{n}\sum_i \mathbf{p}_i\mathbf{p}_i^T - \bar{\mathbf{p}}\bar{\mathbf{p}}^T $$
   *
   * **平面判定条件:**
   * $$ \lambda_{min} < \text{planer\_threshold} $$
   *
   * 最小特征值反映了点集在法向量方向上的"厚度",
   * 越小说明点越集中在一个平面上
   *
   * **平面协方差传播 (关键公式):**
   * 参数向量 $\boldsymbol{\pi} = [\mathbf{n}^T, \mathbf{q}^T]^T$ 的协方差:
   *
   * $$ \mathbf{\Sigma}_\pi = \sum_{i=1}^n \mathbf{J}_i \mathbf{\Sigma}_{p_i} \mathbf{J}_i^T $$
   *
   * 其中雅可比矩阵:
   * $$ \mathbf{J}_i = \begin{bmatrix} \mathbf{V}^T \mathbf{F}_i \\
   *                                    \frac{1}{n}\mathbf{I}_3 \end{bmatrix}_{6\times3} $$
   *
   * $\mathbf{F}_i$ 的第m行 ($m \neq min$):
   * $$ (\mathbf{F}_i)_m = \frac{(\mathbf{p}_i - \mathbf{q})^T}{n(\lambda_{min} - \lambda_m)}
   *    (\mathbf{v}_m \mathbf{v}_{min}^T + \mathbf{v}_{min} \mathbf{v}_m^T) $$
   *
   * 该公式基于矩阵微扰理论,描述了点坐标扰动如何影响特征向量
   *
   * @param points 带协方差的点集
   * @param plane 输出平面参数指针
   */
  // check is plane , calc plane parameters including plane covariance
  void init_plane(const std::vector<pointWithCov> &points, Plane *plane) {
    // 初始化平面参数
    plane->plane_cov = Eigen::Matrix<double, 6, 6>::Zero();
    plane->covariance = Eigen::Matrix3d::Zero();
    plane->center = Eigen::Vector3d::Zero();
    plane->normal = Eigen::Vector3d::Zero();
    plane->points_size = points.size();
    plane->radius = 0;

    // 计算点集质心和协方差矩阵
    // 使用累加公式: Σ(p*p^T)/n - mean*mean^T
    for (auto pv : points) {
      plane->covariance += pv.point * pv.point.transpose();
      plane->center += pv.point;
    }
    plane->center = plane->center / plane->points_size;
    plane->covariance = plane->covariance / plane->points_size -
                        plane->center * plane->center.transpose();

    // 特征分解: C = V * Λ * V^T
    Eigen::EigenSolver<Eigen::Matrix3d> es(plane->covariance);
    Eigen::Matrix3cd evecs = es.eigenvectors();
    Eigen::Vector3cd evals = es.eigenvalues();
    Eigen::Vector3d evalsReal;
    evalsReal = evals.real();
    // 找到最小、中间、最大特征值的索引
    // evalsMin: 法向量方向 (平面厚度)
    // evalsMax: 平面最大展开方向
    Eigen::Matrix3f::Index evalsMin, evalsMax;
    evalsReal.rowwise().sum().minCoeff(&evalsMin);
    evalsReal.rowwise().sum().maxCoeff(&evalsMax);
    int evalsMid = 3 - evalsMin - evalsMax;

    // 提取对应的特征向量
    Eigen::Vector3d evecMin = evecs.real().col(evalsMin);  // 法向量
    Eigen::Vector3d evecMid = evecs.real().col(evalsMid);  // y轴
    Eigen::Vector3d evecMax = evecs.real().col(evalsMax);  // x轴

    // 中心点协方差的雅可比矩阵: J_Q = (1/n) * I_3
    // 因为 q = (1/n) * Σp_i, 所以 ∂q/∂p_i = (1/n) * I
    Eigen::Matrix3d J_Q;
    J_Q << 1.0 / plane->points_size, 0, 0, 0, 1.0 / plane->points_size, 0, 0, 0,
        1.0 / plane->points_size;

    // 判断是否满足平面条件: λ_min < threshold
    if (evalsReal(evalsMin) < planer_threshold_) {
      // 满足平面条件,计算平面参数协方差
      std::vector<int> index(points.size());
      std::vector<Eigen::Matrix<double, 6, 6>> temp_matrix(points.size());

      // 遍历每个点,计算其对平面参数协方差的贡献
      for (int i = 0; i < points.size(); i++) {
        Eigen::Matrix<double, 6, 3> J;  // 雅可比矩阵 6x3
        Eigen::Matrix3d F;               // F矩阵 3x3

        // 计算F矩阵的每一行 (对应三个特征值方向)
        for (int m = 0; m < 3; m++) {
          if (m != (int)evalsMin) {
            // 非最小特征值方向的雅可比
            // F_m = (p_i - q)^T / (n*(λ_min - λ_m)) * (v_m*v_min^T + v_min*v_m^T)
            // 这是基于矩阵微扰理论的特征向量敏感度公式
            Eigen::Matrix<double, 1, 3> F_m =
                (points[i].point - plane->center).transpose() /
                ((plane->points_size) * (evalsReal[evalsMin] - evalsReal[m])) *
                (evecs.real().col(m) * evecs.real().col(evalsMin).transpose() +
                 evecs.real().col(evalsMin) * evecs.real().col(m).transpose());
            F.row(m) = F_m;
          } else {
            // 最小特征值方向: 该项为0 (特征向量在自身方向上的变化为0)
            Eigen::Matrix<double, 1, 3> F_m;
            F_m << 0, 0, 0;
            F.row(m) = F_m;
          }
        }
        // 组装完整的雅可比矩阵
        // J = [V^T * F; J_Q] (6x3)
        J.block<3, 3>(0, 0) = evecs.real() * F;  // 法向量部分
        J.block<3, 3>(3, 0) = J_Q;               // 中心点部分

        // 累加协方差贡献: Σ_π += J * Σ_p * J^T
        plane->plane_cov += J * points[i].cov * J.transpose();
      }

      // 设置平面参数
      plane->normal << evecs.real()(0, evalsMin), evecs.real()(1, evalsMin),
          evecs.real()(2, evalsMin);
      plane->y_normal << evecs.real()(0, evalsMid), evecs.real()(1, evalsMid),
          evecs.real()(2, evalsMid);
      plane->x_normal << evecs.real()(0, evalsMax), evecs.real()(1, evalsMax),
          evecs.real()(2, evalsMax);
      plane->min_eigen_value = evalsReal(evalsMin);
      plane->mid_eigen_value = evalsReal(evalsMid);
      plane->max_eigen_value = evalsReal(evalsMax);
      plane->radius = sqrt(evalsReal(evalsMax));  // 平面半径

      // 平面方程: n^T * p + d = 0, 其中 d = -n^T * center
      plane->d = -(plane->normal(0) * plane->center(0) +
                   plane->normal(1) * plane->center(1) +
                   plane->normal(2) * plane->center(2));
      plane->is_plane = true;

      // 更新标志管理
      if (plane->last_update_points_size == 0) {
        plane->last_update_points_size = plane->points_size;
        plane->is_update = true;
      } else if (plane->points_size - plane->last_update_points_size > 100) {
        plane->last_update_points_size = plane->points_size;
        plane->is_update = true;
      }

      // 分配平面ID
      if (!plane->is_init) {
        plane->id = plane_id;
        plane_id++;
        plane->is_init = true;
      }

    } else {
      // 不满足平面条件,但仍保存特征值信息供后续使用
      if (!plane->is_init) {
        plane->id = plane_id;
        plane_id++;
        plane->is_init = true;
      }
      if (plane->last_update_points_size == 0) {
        plane->last_update_points_size = plane->points_size;
        plane->is_update = true;
      } else if (plane->points_size - plane->last_update_points_size > 100) {
        plane->last_update_points_size = plane->points_size;
        plane->is_update = true;
      }
      plane->is_plane = false;
      plane->normal << evecs.real()(0, evalsMin), evecs.real()(1, evalsMin),
          evecs.real()(2, evalsMin);
      plane->y_normal << evecs.real()(0, evalsMid), evecs.real()(1, evalsMid),
          evecs.real()(2, evalsMid);
      plane->x_normal << evecs.real()(0, evalsMax), evecs.real()(1, evalsMax),
          evecs.real()(2, evalsMax);
      plane->min_eigen_value = evalsReal(evalsMin);
      plane->mid_eigen_value = evalsReal(evalsMid);
      plane->max_eigen_value = evalsReal(evalsMax);
      plane->radius = sqrt(evalsReal(evalsMax));
      plane->d = -(plane->normal(0) * plane->center(0) +
                   plane->normal(1) * plane->center(1) +
                   plane->normal(2) * plane->center(2));
    }
  }

  /**
   * @brief 增量更新平面参数 (不更新协方差)
   *
   * 当点数超过 max_cov_points_size 后,不再更新协方差,
   * 仅更新平面的几何参数 (中心点、法向量等)
   *
   * **增量更新公式:**
   *
   * 新质心:
   * $$ \bar{\mathbf{p}}_{new} = \frac{n_{old}\bar{\mathbf{p}}_{old} + \sum_i \mathbf{p}_i}{n_{old} + n_{new}} $$
   *
   * 新协方差矩阵 (使用累加公式):
   * $$ \mathbf{C}_{new} = \frac{\sum_{all} \mathbf{p}\mathbf{p}^T}{n_{total}} - \bar{\mathbf{p}}_{new}\bar{\mathbf{p}}_{new}^T $$
   *
   * @param points 新增的点集
   * @param plane 待更新的平面指针
   */
  // only updaye plane normal, center and radius with new points
  void update_plane(const std::vector<pointWithCov> &points, Plane *plane) {
    // 保存旧的协方差和中心点
    Eigen::Matrix3d old_covariance = plane->covariance;
    Eigen::Vector3d old_center = plane->center;

    // 从旧参数恢复累加量: Σ(p*p^T) = (C + q*q^T) * n
    Eigen::Matrix3d sum_ppt =
        (plane->covariance + plane->center * plane->center.transpose()) *
        plane->points_size;
    Eigen::Vector3d sum_p = plane->center * plane->points_size;

    // 累加新点
    for (size_t i = 0; i < points.size(); i++) {
      Eigen::Vector3d pv = points[i].point;
      sum_ppt += pv * pv.transpose();
      sum_p += pv;
    }

    // 更新点数、质心和协方差
    plane->points_size = plane->points_size + points.size();
    plane->center = sum_p / plane->points_size;
    plane->covariance = sum_ppt / plane->points_size -
                        plane->center * plane->center.transpose();

    // 重新特征分解
    Eigen::EigenSolver<Eigen::Matrix3d> es(plane->covariance);
    Eigen::Matrix3cd evecs = es.eigenvectors();
    Eigen::Vector3cd evals = es.eigenvalues();
    Eigen::Vector3d evalsReal;
    evalsReal = evals.real();
    Eigen::Matrix3d::Index evalsMin, evalsMax;
    evalsReal.rowwise().sum().minCoeff(&evalsMin);
    evalsReal.rowwise().sum().maxCoeff(&evalsMax);
    int evalsMid = 3 - evalsMin - evalsMax;
    Eigen::Vector3d evecMin = evecs.real().col(evalsMin);
    Eigen::Vector3d evecMid = evecs.real().col(evalsMid);
    Eigen::Vector3d evecMax = evecs.real().col(evalsMax);

    // 更新平面参数
    if (evalsReal(evalsMin) < planer_threshold_) {
      plane->normal << evecs.real()(0, evalsMin), evecs.real()(1, evalsMin),
          evecs.real()(2, evalsMin);
      plane->y_normal << evecs.real()(0, evalsMid), evecs.real()(1, evalsMid),
          evecs.real()(2, evalsMid);
      plane->x_normal << evecs.real()(0, evalsMax), evecs.real()(1, evalsMax),
          evecs.real()(2, evalsMax);
      plane->min_eigen_value = evalsReal(evalsMin);
      plane->mid_eigen_value = evalsReal(evalsMid);
      plane->max_eigen_value = evalsReal(evalsMax);
      plane->radius = sqrt(evalsReal(evalsMax));
      plane->d = -(plane->normal(0) * plane->center(0) +
                   plane->normal(1) * plane->center(1) +
                   plane->normal(2) * plane->center(2));

      plane->is_plane = true;
      plane->is_update = true;
    } else {
      plane->normal << evecs.real()(0, evalsMin), evecs.real()(1, evalsMin),
          evecs.real()(2, evalsMin);
      plane->y_normal << evecs.real()(0, evalsMid), evecs.real()(1, evalsMid),
          evecs.real()(2, evalsMid);
      plane->x_normal << evecs.real()(0, evalsMax), evecs.real()(1, evalsMax),
          evecs.real()(2, evalsMax);
      plane->min_eigen_value = evalsReal(evalsMin);
      plane->mid_eigen_value = evalsReal(evalsMid);
      plane->max_eigen_value = evalsReal(evalsMax);
      plane->radius = sqrt(evalsReal(evalsMax));
      plane->d = -(plane->normal(0) * plane->center(0) +
                   plane->normal(1) * plane->center(1) +
                   plane->normal(2) * plane->center(2));
      plane->is_plane = false;
      plane->is_update = true;
    }
  }

  /**
   * @brief 初始化八叉树节点
   *
   * 当积累的点数超过阈值时,尝试拟合平面:
   * - 如果满足平面条件: 保持为叶节点 (octo_state_=0)
   * - 如果不满足: 进行八叉树细分 (octo_state_=1, 调用cut_octo_tree)
   */
  void init_octo_tree() {
    if (temp_points_.size() > max_plane_update_threshold_) {
      // 尝试拟合平面
      init_plane(temp_points_, plane_ptr_);
      if (plane_ptr_->is_plane == true) {
        // 满足平面条件,保持为叶节点
        octo_state_ = 0;
        // 点数过多时停止更新协方差
        if (temp_points_.size() > max_cov_points_size_) {
          update_cov_enable_ = false;
        }
        // 点数过多时停止接收新点
        if (temp_points_.size() > max_points_size_) {
          update_enable_ = false;
        }
      } else {
        // 不满足平面条件,进行细分
        octo_state_ = 1;
        cut_octo_tree();
      }
      init_octo_ = true;
      new_points_num_ = 0;
    }
  }

  /**
   * @brief 将当前体素细分为8个子体素
   *
   * 细分规则:
   * - 将点按照相对于体素中心的位置分配到8个子节点
   * - 子节点编号: leafnum = 4*xyz[0] + 2*xyz[1] + xyz[2]
   * - xyz[i] = 1 表示点在该维度大于中心坐标
   *
   * 子节点中心坐标计算:
   * $$ center_{child} = center_{parent} + (2*xyz - 1) * quater\_length $$
   */
  void cut_octo_tree() {
    // 达到最大层数,不再细分
    if (layer_ >= max_layer_) {
      octo_state_ = 0;
      return;
    }

    // 将点分配到8个子节点
    for (size_t i = 0; i < temp_points_.size(); i++) {
      int xyz[3] = {0, 0, 0};
      // 判断点相对于体素中心的位置
      if (temp_points_[i].point[0] > voxel_center_[0]) {
        xyz[0] = 1;
      }
      if (temp_points_[i].point[1] > voxel_center_[1]) {
        xyz[1] = 1;
      }
      if (temp_points_[i].point[2] > voxel_center_[2]) {
        xyz[2] = 1;
      }
      // 计算子节点编号 (0-7)
      int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];

      // 创建子节点 (如果不存在)
      if (leaves_[leafnum] == nullptr) {
        leaves_[leafnum] = new OctoTree(
            max_layer_, layer_ + 1, layer_point_size_, max_points_size_,
            max_cov_points_size_, planer_threshold_);
        // 计算子节点中心: parent_center + (2*xyz-1)*quater_length
        leaves_[leafnum]->voxel_center_[0] =
            voxel_center_[0] + (2 * xyz[0] - 1) * quater_length_;
        leaves_[leafnum]->voxel_center_[1] =
            voxel_center_[1] + (2 * xyz[1] - 1) * quater_length_;
        leaves_[leafnum]->voxel_center_[2] =
            voxel_center_[2] + (2 * xyz[2] - 1) * quater_length_;
        // 子节点的quater_length减半
        leaves_[leafnum]->quater_length_ = quater_length_ / 2;
      }
      // 将点添加到子节点
      leaves_[leafnum]->temp_points_.push_back(temp_points_[i]);
      leaves_[leafnum]->new_points_num_++;
    }

    // 递归初始化子节点
    for (uint i = 0; i < 8; i++) {
      if (leaves_[i] != nullptr) {
        if (leaves_[i]->temp_points_.size() >
            leaves_[i]->max_plane_update_threshold_) {
          init_plane(leaves_[i]->temp_points_, leaves_[i]->plane_ptr_);
          if (leaves_[i]->plane_ptr_->is_plane) {
            leaves_[i]->octo_state_ = 0;  // 叶节点
          } else {
            leaves_[i]->octo_state_ = 1;  // 需要继续细分
            leaves_[i]->cut_octo_tree();  // 递归细分
          }
          leaves_[i]->init_octo_ = true;
          leaves_[i]->new_points_num_ = 0;
        }
      }
    }
  }

  /**
   * @brief 向八叉树中添加新点
   *
   * 更新策略:
   * 1. 如果节点未初始化: 累积点直到触发init_octo_tree
   * 2. 如果节点是平面: 根据条件更新协方差或仅更新几何参数
   * 3. 如果节点不是平面: 将点传递给子节点或创建新子节点
   *
   * @param pv 待添加的带协方差点
   */
  void UpdateOctoTree(const pointWithCov &pv) {
    if (!init_octo_) {
      // 节点未初始化,继续累积点
      new_points_num_++;
      all_points_num_++;
      temp_points_.push_back(pv);
      if (temp_points_.size() > max_plane_update_threshold_) {
        init_octo_tree();
      }
    } else {
      if (plane_ptr_->is_plane) {
        // 当前节点是平面
        if (update_enable_) {
          new_points_num_++;
          all_points_num_++;
          if (update_cov_enable_) {
            // 还在更新协方差阶段
            temp_points_.push_back(pv);
          } else {
            // 只更新几何参数,不更新协方差
            new_points_.push_back(pv);
          }
          // 达到更新阈值时触发更新
          if (new_points_num_ > update_size_threshold_) {
            if (update_cov_enable_) {
              init_plane(temp_points_, plane_ptr_);  // 完整更新含协方差
            }
            new_points_num_ = 0;
          }
          // 超过协方差更新点数限制
          if (all_points_num_ >= max_cov_points_size_) {
            update_cov_enable_ = false;
            std::vector<pointWithCov>().swap(temp_points_);  // 释放内存
          }
          // 超过最大点数限制
          if (all_points_num_ >= max_points_size_) {
            update_enable_ = false;
            plane_ptr_->update_enable = false;
            std::vector<pointWithCov>().swap(new_points_);
          }
        } else {
          return;  // 不再接受新点
        }
      } else {
        // 当前节点不是平面,需要传递到子节点
        if (layer_ < max_layer_) {
          // 释放父节点的点缓存
          if (temp_points_.size() != 0) {
            std::vector<pointWithCov>().swap(temp_points_);
          }
          if (new_points_.size() != 0) {
            std::vector<pointWithCov>().swap(new_points_);
          }
          // 确定子节点编号
          int xyz[3] = {0, 0, 0};
          if (pv.point[0] > voxel_center_[0]) {
            xyz[0] = 1;
          }
          if (pv.point[1] > voxel_center_[1]) {
            xyz[1] = 1;
          }
          if (pv.point[2] > voxel_center_[2]) {
            xyz[2] = 1;
          }
          int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
          if (leaves_[leafnum] != nullptr) {
            // 子节点存在,递归更新
            leaves_[leafnum]->UpdateOctoTree(pv);
          } else {
            // 创建新子节点
            leaves_[leafnum] = new OctoTree(
                max_layer_, layer_ + 1, layer_point_size_, max_points_size_,
                max_cov_points_size_, planer_threshold_);
            leaves_[leafnum]->layer_point_size_ = layer_point_size_;
            leaves_[leafnum]->voxel_center_[0] =
                voxel_center_[0] + (2 * xyz[0] - 1) * quater_length_;
            leaves_[leafnum]->voxel_center_[1] =
                voxel_center_[1] + (2 * xyz[1] - 1) * quater_length_;
            leaves_[leafnum]->voxel_center_[2] =
                voxel_center_[2] + (2 * xyz[2] - 1) * quater_length_;
            leaves_[leafnum]->quater_length_ = quater_length_ / 2;
            leaves_[leafnum]->UpdateOctoTree(pv);
          }
        } else {
          // 达到最大深度,即使不是平面也要处理
          if (update_enable_) {
            new_points_num_++;
            all_points_num_++;
            if (update_cov_enable_) {
              temp_points_.push_back(pv);
            } else {
              new_points_.push_back(pv);
            }
            if (new_points_num_ > update_size_threshold_) {
              if (update_cov_enable_) {
                init_plane(temp_points_, plane_ptr_);
              } else {
                update_plane(new_points_, plane_ptr_);
                new_points_.clear();
              }
              new_points_num_ = 0;
            }
            if (all_points_num_ >= max_cov_points_size_) {
              update_cov_enable_ = false;
              std::vector<pointWithCov>().swap(temp_points_);
            }
            if (all_points_num_ >= max_points_size_) {
              update_enable_ = false;
              plane_ptr_->update_enable = false;
              std::vector<pointWithCov>().swap(new_points_);
            }
          }
        }
      }
    }
  }
};

/**
 * @brief Jet颜色映射函数
 *
 * 将归一化值 [vmin, vmax] 映射到 Jet 颜色空间 (蓝-青-绿-黄-红)
 * 用于可视化平面协方差等标量场
 *
 * @param v 输入值
 * @param vmin 最小值
 * @param vmax 最大值
 * @param r,g,b 输出RGB颜色分量 (0-255)
 */
void mapJet(double v, double vmin, double vmax, uint8_t &r, uint8_t &g,
            uint8_t &b) {
  r = 255;
  g = 255;
  b = 255;

  if (v < vmin) {
    v = vmin;
  }

  if (v > vmax) {
    v = vmax;
  }

  double dr, dg, db;

  if (v < 0.1242) {
    db = 0.504 + ((1. - 0.504) / 0.1242) * v;
    dg = dr = 0.;
  } else if (v < 0.3747) {
    db = 1.;
    dr = 0.;
    dg = (v - 0.1242) * (1. / (0.3747 - 0.1242));
  } else if (v < 0.6253) {
    db = (0.6253 - v) * (1. / (0.6253 - 0.3747));
    dg = 1.;
    dr = (v - 0.3747) * (1. / (0.6253 - 0.3747));
  } else if (v < 0.8758) {
    db = 0.;
    dr = 1.;
    dg = (0.8758 - v) * (1. / (0.8758 - 0.6253));
  } else {
    db = 0.;
    dg = 0.;
    dr = 1. - (v - 0.8758) * ((1. - 0.504) / (1. - 0.8758));
  }

  r = (uint8_t)(255 * dr);
  g = (uint8_t)(255 * dg);
  b = (uint8_t)(255 * db);
}

/**
 * @brief 构建初始体素地图
 *
 * 将输入点云按体素大小分组,构建哈希表索引的体素地图。
 * 每个体素对应一个八叉树结构。
 *
 * **体素索引计算:**
 * $$ (i, j, k) = \lfloor \frac{(x, y, z)}{voxel\_size} \rfloor $$
 *
 * @param input_points 输入带协方差的点集
 * @param voxel_size 体素边长
 * @param max_layer 八叉树最大深度
 * @param layer_point_size 各层最小点数阈值
 * @param max_points_size 最大点数限制
 * @param max_cov_points_size 协方差更新点数限制
 * @param planer_threshold 平面判定阈值
 * @param feat_map 输出的体素地图 (哈希表)
 */
void buildVoxelMap(const std::vector<pointWithCov> &input_points,
                   const float voxel_size, const int max_layer,
                   const std::vector<int> &layer_point_size,
                   const int max_points_size, const int max_cov_points_size,
                   const float planer_threshold,
                   std::unordered_map<VOXEL_LOC, OctoTree *> &feat_map) {
  uint plsize = input_points.size();
  for (uint i = 0; i < plsize; i++) {
    const pointWithCov p_v = input_points[i];
    float loc_xyz[3];
    for (int j = 0; j < 3; j++) {
      loc_xyz[j] = p_v.point[j] / voxel_size;
      // 负数需要减1确保正确的向下取整
      if (loc_xyz[j] < 0) {
        loc_xyz[j] -= 1.0;
      }
    }
    // 计算体素索引
    VOXEL_LOC position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1],
                       (int64_t)loc_xyz[2]);
    auto iter = feat_map.find(position);
    if (iter != feat_map.end()) {
      // 体素已存在,添加点
      feat_map[position]->temp_points_.push_back(p_v);
      feat_map[position]->new_points_num_++;
    } else {
      // 创建新体素 (八叉树根节点)
      OctoTree *octo_tree =
          new OctoTree(max_layer, 0, layer_point_size, max_points_size,
                       max_cov_points_size, planer_threshold);
      feat_map[position] = octo_tree;
      // 设置体素参数
      feat_map[position]->quater_length_ = voxel_size / 4;
      // 体素中心 = (索引 + 0.5) * 体素大小
      feat_map[position]->voxel_center_[0] = (0.5 + position.x) * voxel_size;
      feat_map[position]->voxel_center_[1] = (0.5 + position.y) * voxel_size;
      feat_map[position]->voxel_center_[2] = (0.5 + position.z) * voxel_size;
      feat_map[position]->temp_points_.push_back(p_v);
      feat_map[position]->new_points_num_++;
      feat_map[position]->layer_point_size_ = layer_point_size;
    }
  }
  // 初始化所有体素的八叉树结构
  for (auto iter = feat_map.begin(); iter != feat_map.end(); ++iter) {
    iter->second->init_octo_tree();
  }
}

/**
 * @brief 增量更新体素地图
 *
 * 将新扫描的点添加到已有的体素地图中。
 * 对于新体素会创建新的八叉树,对于已有体素会更新其八叉树。
 *
 * @param input_points 新的输入点集
 * @param voxel_size 体素边长
 * @param max_layer 八叉树最大深度
 * @param layer_point_size 各层最小点数阈值
 * @param max_points_size 最大点数限制
 * @param max_cov_points_size 协方差更新点数限制
 * @param planer_threshold 平面判定阈值
 * @param feat_map 待更新的体素地图
 */
void updateVoxelMap(const std::vector<pointWithCov> &input_points,
                    const float voxel_size, const int max_layer,
                    const std::vector<int> &layer_point_size,
                    const int max_points_size, const int max_cov_points_size,
                    const float planer_threshold,
                    std::unordered_map<VOXEL_LOC, OctoTree *> &feat_map) {
  uint plsize = input_points.size();
  for (uint i = 0; i < plsize; i++) {
    const pointWithCov p_v = input_points[i];
    float loc_xyz[3];
    for (int j = 0; j < 3; j++) {
      loc_xyz[j] = p_v.point[j] / voxel_size;
      if (loc_xyz[j] < 0) {
        loc_xyz[j] -= 1.0;
      }
    }
    VOXEL_LOC position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1],
                       (int64_t)loc_xyz[2]);
    auto iter = feat_map.find(position);
    if (iter != feat_map.end()) {
      // 体素已存在,增量更新
      feat_map[position]->UpdateOctoTree(p_v);
    } else {
      // 创建新体素
      OctoTree *octo_tree =
          new OctoTree(max_layer, 0, layer_point_size, max_points_size,
                       max_cov_points_size, planer_threshold);
      feat_map[position] = octo_tree;
      feat_map[position]->quater_length_ = voxel_size / 4;
      feat_map[position]->voxel_center_[0] = (0.5 + position.x) * voxel_size;
      feat_map[position]->voxel_center_[1] = (0.5 + position.y) * voxel_size;
      feat_map[position]->voxel_center_[2] = (0.5 + position.z) * voxel_size;
      feat_map[position]->UpdateOctoTree(p_v);
    }
  }
}

/**
 * @brief 将LiDAR点云转换到世界坐标系
 *
 * @param state 当前状态 (包含位姿)
 * @param p_imu IMU处理器指针 (含外参)
 * @param input_cloud 输入点云 (机体坐标系)
 * @param trans_cloud 输出点云 (世界坐标系)
 */
void transformLidar(const StatesGroup &state,
                    const shared_ptr<ImuProcess> &p_imu,
                    const PointCloudXYZI::Ptr &input_cloud,
                    pcl::PointCloud<pcl::PointXYZI>::Ptr &trans_cloud) {
  trans_cloud->clear();
  for (size_t i = 0; i < input_cloud->size(); i++) {
    pcl::PointXYZINormal p_c = input_cloud->points[i];
    Eigen::Vector3d p(p_c.x, p_c.y, p_c.z);
    // 世界坐标 = R * p_body + t
    p = state.rot_end * p + state.pos_end;
    pcl::PointXYZI pi;
    pi.x = p(0);
    pi.y = p(1);
    pi.z = p(2);
    pi.intensity = p_c.intensity;
    trans_cloud->points.push_back(pi);
  }
}

/**
 * @brief 构建单点的点到平面残差
 *
 * 基于3σ准则进行概率性点到平面匹配。
 *
 * **残差计算:**
 * $$ r = \mathbf{n}^T (\mathbf{p}_w - \mathbf{q}) = \mathbf{n}^T \mathbf{p}_w + d $$
 *
 * **残差方差 (考虑平面不确定性):**
 * $$ \sigma_l^2 = \mathbf{J}_{n,q} \mathbf{\Sigma}_\pi \mathbf{J}_{n,q}^T + \mathbf{n}^T \mathbf{\Sigma}_p \mathbf{n} $$
 *
 * 其中雅可比:
 * $$ \mathbf{J}_{n,q} = [(\mathbf{p}_w - \mathbf{q})^T, -\mathbf{n}^T]_{1\times6} $$
 *
 * **3σ匹配准则:**
 * $$ |r| < 3\sigma_l $$
 *
 * **概率评估:**
 * $$ P = \frac{1}{\sqrt{\sigma_l^2}} \exp\left(-\frac{r^2}{2\sigma_l^2}\right) $$
 *
 * @param pv 查询点 (带协方差)
 * @param current_octo 当前八叉树节点
 * @param current_layer 当前层级
 * @param max_layer 最大层级
 * @param sigma_num σ倍数 (通常为3)
 * @param is_sucess 是否匹配成功
 * @param prob 最大匹配概率
 * @param single_ptpl 输出匹配结果
 */
void build_single_residual(const pointWithCov &pv, const OctoTree *current_octo,
                           const int current_layer, const int max_layer,
                           const double sigma_num, bool &is_sucess,
                           double &prob, ptpl &single_ptpl) {
  double radius_k = 3;  // 平面有效范围倍数
  Eigen::Vector3d p_w = pv.point_world;

  if (current_octo->plane_ptr_->is_plane) {
    // 当前节点是有效平面
    Plane &plane = *current_octo->plane_ptr_;

    // 计算点到平面中心的投影
    Eigen::Vector3d p_world_to_center = p_w - plane.center;
    double proj_x = p_world_to_center.dot(plane.x_normal);
    double proj_y = p_world_to_center.dot(plane.y_normal);

    // 计算点到平面的距离
    float dis_to_plane =
        fabs(plane.normal(0) * p_w(0) + plane.normal(1) * p_w(1) +
             plane.normal(2) * p_w(2) + plane.d);

    // 计算点到平面中心的距离
    float dis_to_center =
        (plane.center(0) - p_w(0)) * (plane.center(0) - p_w(0)) +
        (plane.center(1) - p_w(1)) * (plane.center(1) - p_w(1)) +
        (plane.center(2) - p_w(2)) * (plane.center(2) - p_w(2));

    // 点在平面上的投影距离
    float range_dis = sqrt(dis_to_center - dis_to_plane * dis_to_plane);

    // 检查点是否在平面有效范围内 (3倍半径)
    if (range_dis <= radius_k * plane.radius) {
      // 计算残差方差的雅可比: J_nq = [(p-q)^T, -n^T]
      Eigen::Matrix<double, 1, 6> J_nq;
      J_nq.block<1, 3>(0, 0) = p_w - plane.center;
      J_nq.block<1, 3>(0, 3) = -plane.normal;

      // 残差方差 = J * Σ_plane * J^T + n^T * Σ_point * n
      double sigma_l = J_nq * plane.plane_cov * J_nq.transpose();
      sigma_l += plane.normal.transpose() * pv.cov * plane.normal;

      // 3σ准则检验
      if (dis_to_plane < sigma_num * sqrt(sigma_l)) {
        is_sucess = true;
        // 计算高斯似然概率
        double this_prob = 1.0 / (sqrt(sigma_l)) *
                           exp(-0.5 * dis_to_plane * dis_to_plane / sigma_l);
        // 保留最大概率的匹配
        if (this_prob > prob) {
          prob = this_prob;
          single_ptpl.point = pv.point;
          single_ptpl.plane_cov = plane.plane_cov;
          single_ptpl.normal = plane.normal;
          single_ptpl.center = plane.center;
          single_ptpl.d = plane.d;
          single_ptpl.layer = current_layer;
        }
        return;
      } else {
        return;  // 不满足3σ准则
      }
    } else {
      return;  // 点不在平面有效范围内
    }
  } else {
    // 当前节点不是平面,递归检查子节点
    if (current_layer < max_layer) {
      for (size_t leafnum = 0; leafnum < 8; leafnum++) {
        if (current_octo->leaves_[leafnum] != nullptr) {
          OctoTree *leaf_octo = current_octo->leaves_[leafnum];
          build_single_residual(pv, leaf_octo, current_layer + 1, max_layer,
                                sigma_num, is_sucess, prob, single_ptpl);
        }
      }
      return;
    } else {
      return;  // 达到最大深度
    }
  }
}

/**
 * @brief 获取需要更新可视化的平面列表
 *
 * 递归遍历八叉树,收集所有标记为 is_update 的平面
 *
 * @param current_octo 当前八叉树节点
 * @param pub_max_voxel_layer 发布的最大层级
 * @param plane_list 输出平面列表
 */
void GetUpdatePlane(const OctoTree *current_octo, const int pub_max_voxel_layer,
                    std::vector<Plane> &plane_list) {
  if (current_octo->layer_ > pub_max_voxel_layer) {
    return;
  }
  if (current_octo->plane_ptr_->is_update) {
    plane_list.push_back(*current_octo->plane_ptr_);
  }
  if (current_octo->layer_ < current_octo->max_layer_) {
    if (!current_octo->plane_ptr_->is_plane) {
      for (size_t i = 0; i < 8; i++) {
        if (current_octo->leaves_[i] != nullptr) {
          GetUpdatePlane(current_octo->leaves_[i], pub_max_voxel_layer,
                         plane_list);
        }
      }
    }
  }
  return;
}

// void BuildResidualListTBB(const unordered_map<VOXEL_LOC, OctoTree *>
// &voxel_map,
//                           const double voxel_size, const double sigma_num,
//                           const int max_layer,
//                           const std::vector<pointWithCov> &pv_list,
//                           std::vector<ptpl> &ptpl_list,
//                           std::vector<Eigen::Vector3d> &non_match) {
//   std::mutex mylock;
//   ptpl_list.clear();
//   std::vector<ptpl> all_ptpl_list(pv_list.size());
//   std::vector<bool> useful_ptpl(pv_list.size());
//   std::vector<size_t> index(pv_list.size());
//   for (size_t i = 0; i < index.size(); ++i) {
//     index[i] = i;
//     useful_ptpl[i] = false;
//   }
//   std::for_each(
//       std::execution::par_unseq, index.begin(), index.end(),
//       [&](const size_t &i) {
//         pointWithCov pv = pv_list[i];
//         float loc_xyz[3];
//         for (int j = 0; j < 3; j++) {
//           loc_xyz[j] = pv.point_world[j] / voxel_size;
//           if (loc_xyz[j] < 0) {
//             loc_xyz[j] -= 1.0;
//           }
//         }
//         VOXEL_LOC position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1],
//                            (int64_t)loc_xyz[2]);
//         auto iter = voxel_map.find(position);
//         if (iter != voxel_map.end()) {
//           OctoTree *current_octo = iter->second;
//           ptpl single_ptpl;
//           bool is_sucess = false;
//           double prob = 0;
//           build_single_residual(pv, current_octo, 0, max_layer, sigma_num,
//                                 is_sucess, prob, single_ptpl);
//           if (!is_sucess) {
//             VOXEL_LOC near_position = position;
//             if (loc_xyz[0] > (current_octo->voxel_center_[0] +
//                               current_octo->quater_length_)) {
//               near_position.x = near_position.x + 1;
//             } else if (loc_xyz[0] < (current_octo->voxel_center_[0] -
//                                      current_octo->quater_length_)) {
//               near_position.x = near_position.x - 1;
//             }
//             if (loc_xyz[1] > (current_octo->voxel_center_[1] +
//                               current_octo->quater_length_)) {
//               near_position.y = near_position.y + 1;
//             } else if (loc_xyz[1] < (current_octo->voxel_center_[1] -
//                                      current_octo->quater_length_)) {
//               near_position.y = near_position.y - 1;
//             }
//             if (loc_xyz[2] > (current_octo->voxel_center_[2] +
//                               current_octo->quater_length_)) {
//               near_position.z = near_position.z + 1;
//             } else if (loc_xyz[2] < (current_octo->voxel_center_[2] -
//                                      current_octo->quater_length_)) {
//               near_position.z = near_position.z - 1;
//             }
//             auto iter_near = voxel_map.find(near_position);
//             if (iter_near != voxel_map.end()) {
//               build_single_residual(pv, iter_near->second, 0, max_layer,
//                                     sigma_num, is_sucess, prob, single_ptpl);
//             }
//           }
//           if (is_sucess) {

//             mylock.lock();
//             useful_ptpl[i] = true;
//             all_ptpl_list[i] = single_ptpl;
//             mylock.unlock();
//           } else {
//             mylock.lock();
//             useful_ptpl[i] = false;
//             mylock.unlock();
//           }
//         }
//       });
//   for (size_t i = 0; i < useful_ptpl.size(); i++) {
//     if (useful_ptpl[i]) {
//       ptpl_list.push_back(all_ptpl_list[i]);
//     }
//   }
// }

/**
 * @brief 使用OpenMP并行构建点到平面残差列表
 *
 * 对所有输入点并行查找匹配平面,返回成功匹配的点到平面对。
 * 如果在当前体素中未找到匹配,会尝试在邻近体素中搜索。
 *
 * @param voxel_map 体素地图
 * @param voxel_size 体素大小
 * @param sigma_num σ倍数
 * @param max_layer 最大搜索层级
 * @param pv_list 输入点列表
 * @param ptpl_list 输出匹配结果列表
 * @param non_match 未匹配点列表
 */
void BuildResidualListOMP(const unordered_map<VOXEL_LOC, OctoTree *> &voxel_map,
                          const double voxel_size, const double sigma_num,
                          const int max_layer,
                          const std::vector<pointWithCov> &pv_list,
                          std::vector<ptpl> &ptpl_list,
                          std::vector<Eigen::Vector3d> &non_match) {
  std::mutex mylock;
  ptpl_list.clear();
  std::vector<ptpl> all_ptpl_list(pv_list.size());
  std::vector<bool> useful_ptpl(pv_list.size());
  std::vector<size_t> index(pv_list.size());
  for (size_t i = 0; i < index.size(); ++i) {
    index[i] = i;
    useful_ptpl[i] = false;
  }

  // OpenMP并行处理
#ifdef MP_EN
  omp_set_num_threads(MP_PROC_NUM);
#pragma omp parallel for
#endif
  for (int i = 0; i < index.size(); i++) {
    pointWithCov pv = pv_list[i];
    float loc_xyz[3];
    // 计算点所在的体素索引
    for (int j = 0; j < 3; j++) {
      loc_xyz[j] = pv.point_world[j] / voxel_size;
      if (loc_xyz[j] < 0) {
        loc_xyz[j] -= 1.0;
      }
    }
    VOXEL_LOC position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1],
                       (int64_t)loc_xyz[2]);
    auto iter = voxel_map.find(position);
    if (iter != voxel_map.end()) {
      OctoTree *current_octo = iter->second;
      ptpl single_ptpl;
      bool is_sucess = false;
      double prob = 0;
      // 在当前体素中搜索匹配平面
      build_single_residual(pv, current_octo, 0, max_layer, sigma_num,
                            is_sucess, prob, single_ptpl);

      // 如果当前体素未找到匹配,尝试邻近体素
      if (!is_sucess) {
        VOXEL_LOC near_position = position;
        // 判断点靠近体素的哪个边界
        if (loc_xyz[0] >
            (current_octo->voxel_center_[0] + current_octo->quater_length_)) {
          near_position.x = near_position.x + 1;
        } else if (loc_xyz[0] < (current_octo->voxel_center_[0] -
                                 current_octo->quater_length_)) {
          near_position.x = near_position.x - 1;
        }
        if (loc_xyz[1] >
            (current_octo->voxel_center_[1] + current_octo->quater_length_)) {
          near_position.y = near_position.y + 1;
        } else if (loc_xyz[1] < (current_octo->voxel_center_[1] -
                                 current_octo->quater_length_)) {
          near_position.y = near_position.y - 1;
        }
        if (loc_xyz[2] >
            (current_octo->voxel_center_[2] + current_octo->quater_length_)) {
          near_position.z = near_position.z + 1;
        } else if (loc_xyz[2] < (current_octo->voxel_center_[2] -
                                 current_octo->quater_length_)) {
          near_position.z = near_position.z - 1;
        }
        // 在邻近体素中搜索
        auto iter_near = voxel_map.find(near_position);
        if (iter_near != voxel_map.end()) {
          build_single_residual(pv, iter_near->second, 0, max_layer, sigma_num,
                                is_sucess, prob, single_ptpl);
        }
      }
      if (is_sucess) {
        // 线程安全地存储结果
        mylock.lock();
        useful_ptpl[i] = true;
        all_ptpl_list[i] = single_ptpl;
        mylock.unlock();
      } else {
        mylock.lock();
        useful_ptpl[i] = false;
        mylock.unlock();
      }
    }
  }
  // 收集有效的匹配结果
  for (size_t i = 0; i < useful_ptpl.size(); i++) {
    if (useful_ptpl[i]) {
      ptpl_list.push_back(all_ptpl_list[i]);
    }
  }
}

/**
 * @brief 串行版本的点到平面残差列表构建
 *
 * 功能与BuildResidualListOMP相同,但不使用并行加速
 *
 * @param voxel_map 体素地图
 * @param voxel_size 体素大小
 * @param sigma_num σ倍数
 * @param max_layer 最大搜索层级
 * @param pv_list 输入点列表
 * @param ptpl_list 输出匹配结果列表
 * @param non_match 未匹配点列表
 */
void BuildResidualListNormal(
    const unordered_map<VOXEL_LOC, OctoTree *> &voxel_map,
    const double voxel_size, const double sigma_num, const int max_layer,
    const std::vector<pointWithCov> &pv_list, std::vector<ptpl> &ptpl_list,
    std::vector<Eigen::Vector3d> &non_match) {
  ptpl_list.clear();
  std::vector<size_t> index(pv_list.size());
  for (size_t i = 0; i < pv_list.size(); ++i) {
    pointWithCov pv = pv_list[i];
    float loc_xyz[3];
    for (int j = 0; j < 3; j++) {
      loc_xyz[j] = pv.point_world[j] / voxel_size;
      if (loc_xyz[j] < 0) {
        loc_xyz[j] -= 1.0;
      }
    }
    VOXEL_LOC position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1],
                       (int64_t)loc_xyz[2]);
    auto iter = voxel_map.find(position);
    if (iter != voxel_map.end()) {
      OctoTree *current_octo = iter->second;
      ptpl single_ptpl;
      bool is_sucess = false;
      double prob = 0;
      build_single_residual(pv, current_octo, 0, max_layer, sigma_num,
                            is_sucess, prob, single_ptpl);

      if (!is_sucess) {
        // 邻近体素搜索
        VOXEL_LOC near_position = position;
        if (loc_xyz[0] >
            (current_octo->voxel_center_[0] + current_octo->quater_length_)) {
          near_position.x = near_position.x + 1;
        } else if (loc_xyz[0] < (current_octo->voxel_center_[0] -
                                 current_octo->quater_length_)) {
          near_position.x = near_position.x - 1;
        }
        if (loc_xyz[1] >
            (current_octo->voxel_center_[1] + current_octo->quater_length_)) {
          near_position.y = near_position.y + 1;
        } else if (loc_xyz[1] < (current_octo->voxel_center_[1] -
                                 current_octo->quater_length_)) {
          near_position.y = near_position.y - 1;
        }
        if (loc_xyz[2] >
            (current_octo->voxel_center_[2] + current_octo->quater_length_)) {
          near_position.z = near_position.z + 1;
        } else if (loc_xyz[2] < (current_octo->voxel_center_[2] -
                                 current_octo->quater_length_)) {
          near_position.z = near_position.z - 1;
        }
        auto iter_near = voxel_map.find(near_position);
        if (iter_near != voxel_map.end()) {
          build_single_residual(pv, iter_near->second, 0, max_layer, sigma_num,
                                is_sucess, prob, single_ptpl);
        }
      }
      if (is_sucess) {
        ptpl_list.push_back(single_ptpl);
      } else {
        non_match.push_back(pv.point_world);
      }
    }
  }
}

/**
 * @brief 从三个正交向量计算四元数
 *
 * @param x_vec x轴方向向量
 * @param y_vec y轴方向向量
 * @param z_vec z轴方向向量 (法向量)
 * @param q 输出四元数
 */
void CalcVectQuation(const Eigen::Vector3d &x_vec, const Eigen::Vector3d &y_vec,
                     const Eigen::Vector3d &z_vec,
                     geometry_msgs::Quaternion &q) {

  Eigen::Matrix3d rot;
  rot << x_vec(0), x_vec(1), x_vec(2), y_vec(0), y_vec(1), y_vec(2), z_vec(0),
      z_vec(1), z_vec(2);
  Eigen::Matrix3d rotation = rot.transpose();
  Eigen::Quaterniond eq(rotation);
  q.w = eq.w();
  q.x = eq.x();
  q.y = eq.y();
  q.z = eq.z();
}

/**
 * @brief 从向量计算四元数 (指定哪个轴)
 *
 * @param vec 输入向量
 * @param axis 轴编号
 * @param q 输出四元数
 */
void CalcQuation(const Eigen::Vector3d &vec, const int axis,
                 geometry_msgs::Quaternion &q) {
  Eigen::Vector3d x_body = vec;
  Eigen::Vector3d y_body(1, 1, 0);
  if (x_body(2) != 0) {
    y_body(2) = -(y_body(0) * x_body(0) + y_body(1) * x_body(1)) / x_body(2);
  } else {
    if (x_body(1) != 0) {
      y_body(1) = -(y_body(0) * x_body(0)) / x_body(1);
    } else {
      y_body(0) = 0;
    }
  }
  y_body.normalize();
  Eigen::Vector3d z_body = x_body.cross(y_body);
  Eigen::Matrix3d rot;

  rot << x_body(0), x_body(1), x_body(2), y_body(0), y_body(1), y_body(2),
      z_body(0), z_body(1), z_body(2);
  Eigen::Matrix3d rotation = rot.transpose();
  if (axis == 2) {
    Eigen::Matrix3d rot_inc;
    rot_inc << 0, 0, 1, 0, 1, 0, -1, 0, 0;
    rotation = rotation * rot_inc;
  }
  Eigen::Quaterniond eq(rotation);
  q.w = eq.w();
  q.x = eq.x();
  q.y = eq.y();
  q.z = eq.z();
}

/**
 * @brief 发布单个平面的可视化标记
 *
 * 使用圆柱体 (CYLINDER) 可视化平面,尺寸由特征值决定
 *
 * @param plane_pub 标记数组
 * @param plane_ns 命名空间
 * @param single_plane 平面对象
 * @param alpha 透明度
 * @param rgb 颜色
 */
void pubSinglePlane(visualization_msgs::MarkerArray &plane_pub,
                    const std::string plane_ns, const Plane &single_plane,
                    const float alpha, const Eigen::Vector3d rgb) {
  visualization_msgs::Marker plane;
  plane.header.frame_id = "camera_init";
  plane.header.stamp = ros::Time();
  plane.ns = plane_ns;
  plane.id = single_plane.id;
  plane.type = visualization_msgs::Marker::CYLINDER;
  plane.action = visualization_msgs::Marker::ADD;
  plane.pose.position.x = single_plane.center[0];
  plane.pose.position.y = single_plane.center[1];
  plane.pose.position.z = single_plane.center[2];
  geometry_msgs::Quaternion q;
  CalcVectQuation(single_plane.x_normal, single_plane.y_normal,
                  single_plane.normal, q);
  plane.pose.orientation = q;
  plane.scale.x = 3 * sqrt(single_plane.max_eigen_value);
  plane.scale.y = 3 * sqrt(single_plane.mid_eigen_value);
  plane.scale.z = 2 * sqrt(single_plane.min_eigen_value);
  plane.color.a = alpha;
  plane.color.r = rgb(0);
  plane.color.g = rgb(1);
  plane.color.b = rgb(2);
  plane.lifetime = ros::Duration();
  plane_pub.markers.push_back(plane);
}

void pubNoPlaneMap(const std::unordered_map<VOXEL_LOC, OctoTree *> &feat_map,
                   const ros::Publisher &plane_map_pub) {
  int id = 0;
  ros::Rate loop(500);
  float use_alpha = 0.8;
  visualization_msgs::MarkerArray voxel_plane;
  voxel_plane.markers.reserve(1000000);
  for (auto iter = feat_map.begin(); iter != feat_map.end(); iter++) {
    if (!iter->second->plane_ptr_->is_plane) {
      for (uint i = 0; i < 8; i++) {
        if (iter->second->leaves_[i] != nullptr) {
          OctoTree *temp_octo_tree = iter->second->leaves_[i];
          if (!temp_octo_tree->plane_ptr_->is_plane) {
            for (uint j = 0; j < 8; j++) {
              if (temp_octo_tree->leaves_[j] != nullptr) {
                if (!temp_octo_tree->leaves_[j]->plane_ptr_->is_plane) {
                  Eigen::Vector3d plane_rgb(1, 1, 1);
                  pubSinglePlane(voxel_plane, "no_plane",
                                 *(temp_octo_tree->leaves_[j]->plane_ptr_),
                                 use_alpha, plane_rgb);
                }
              }
            }
          }
        }
      }
    }
  }
  plane_map_pub.publish(voxel_plane);
  loop.sleep();
}

void pubVoxelMap(const std::unordered_map<VOXEL_LOC, OctoTree *> &voxel_map,
                 const int pub_max_voxel_layer,
                 const ros::Publisher &plane_map_pub) {
  double max_trace = 0.25;
  double pow_num = 0.2;
  ros::Rate loop(500);
  float use_alpha = 0.8;
  visualization_msgs::MarkerArray voxel_plane;
  voxel_plane.markers.reserve(1000000);
  std::vector<Plane> pub_plane_list;
  for (auto iter = voxel_map.begin(); iter != voxel_map.end(); iter++) {
    GetUpdatePlane(iter->second, pub_max_voxel_layer, pub_plane_list);
  }
  for (size_t i = 0; i < pub_plane_list.size(); i++) {
    V3D plane_cov = pub_plane_list[i].plane_cov.block<3, 3>(0, 0).diagonal();
    double trace = plane_cov.sum();
    if (trace >= max_trace) {
      trace = max_trace;
    }
    trace = trace * (1.0 / max_trace);
    trace = pow(trace, pow_num);
    uint8_t r, g, b;
    mapJet(trace, 0, 1, r, g, b);
    Eigen::Vector3d plane_rgb(r / 256.0, g / 256.0, b / 256.0);
    double alpha;
    if (pub_plane_list[i].is_plane) {
      alpha = use_alpha;
    } else {
      alpha = 0;
    }
    pubSinglePlane(voxel_plane, "plane", pub_plane_list[i], alpha, plane_rgb);
  }
  plane_map_pub.publish(voxel_plane);
  loop.sleep();
}

void pubPlaneMap(const std::unordered_map<VOXEL_LOC, OctoTree *> &feat_map,
                 const ros::Publisher &plane_map_pub) {
  OctoTree *current_octo = nullptr;

  double max_trace = 0.25;
  double pow_num = 0.2;
  ros::Rate loop(500);
  float use_alpha = 1.0;
  visualization_msgs::MarkerArray voxel_plane;
  voxel_plane.markers.reserve(1000000);

  for (auto iter = feat_map.begin(); iter != feat_map.end(); iter++) {
    if (iter->second->plane_ptr_->is_update) {
      Eigen::Vector3d normal_rgb(0.0, 1.0, 0.0);

      V3D plane_cov =
          iter->second->plane_ptr_->plane_cov.block<3, 3>(0, 0).diagonal();
      double trace = plane_cov.sum();
      if (trace >= max_trace) {
        trace = max_trace;
      }
      trace = trace * (1.0 / max_trace);
      trace = pow(trace, pow_num);
      uint8_t r, g, b;
      mapJet(trace, 0, 1, r, g, b);
      Eigen::Vector3d plane_rgb(r / 256.0, g / 256.0, b / 256.0);
      // Eigen::Vector3d plane_rgb(1, 0, 0);
      float alpha = 0.0;
      if (iter->second->plane_ptr_->is_plane) {
        alpha = use_alpha;
      } else {
        // std::cout << "delete plane" << std::endl;
      }
      // if (iter->second->update_enable_) {
      //   plane_rgb << 1, 0, 0;
      // } else {
      //   plane_rgb << 0, 0, 1;
      // }
      pubSinglePlane(voxel_plane, "plane", *(iter->second->plane_ptr_), alpha,
                     plane_rgb);

      iter->second->plane_ptr_->is_update = false;
    } else {
      for (uint i = 0; i < 8; i++) {
        if (iter->second->leaves_[i] != nullptr) {
          if (iter->second->leaves_[i]->plane_ptr_->is_update) {
            Eigen::Vector3d normal_rgb(0.0, 1.0, 0.0);

            V3D plane_cov = iter->second->leaves_[i]
                                ->plane_ptr_->plane_cov.block<3, 3>(0, 0)
                                .diagonal();
            double trace = plane_cov.sum();
            if (trace >= max_trace) {
              trace = max_trace;
            }
            trace = trace * (1.0 / max_trace);
            // trace = (max_trace - trace) / max_trace;
            trace = pow(trace, pow_num);
            uint8_t r, g, b;
            mapJet(trace, 0, 1, r, g, b);
            Eigen::Vector3d plane_rgb(r / 256.0, g / 256.0, b / 256.0);
            plane_rgb << 0, 1, 0;
            // fabs(iter->second->leaves_[i]->plane_ptr_->normal[0]),
            //     fabs(iter->second->leaves_[i]->plane_ptr_->normal[1]),
            //     fabs(iter->second->leaves_[i]->plane_ptr_->normal[2]);
            float alpha = 0.0;
            if (iter->second->leaves_[i]->plane_ptr_->is_plane) {
              alpha = use_alpha;
            } else {
              // std::cout << "delete plane" << std::endl;
            }
            pubSinglePlane(voxel_plane, "plane",
                           *(iter->second->leaves_[i]->plane_ptr_), alpha,
                           plane_rgb);
            // loop.sleep();
            iter->second->leaves_[i]->plane_ptr_->is_update = false;
            // loop.sleep();
          } else {
            OctoTree *temp_octo_tree = iter->second->leaves_[i];
            for (uint j = 0; j < 8; j++) {
              if (temp_octo_tree->leaves_[j] != nullptr) {
                if (temp_octo_tree->leaves_[j]->octo_state_ == 0 &&
                    temp_octo_tree->leaves_[j]->plane_ptr_->is_update) {
                  if (temp_octo_tree->leaves_[j]->plane_ptr_->is_plane) {
                    // std::cout << "subsubplane" << std::endl;
                    Eigen::Vector3d normal_rgb(0.0, 1.0, 0.0);
                    V3D plane_cov =
                        temp_octo_tree->leaves_[j]
                            ->plane_ptr_->plane_cov.block<3, 3>(0, 0)
                            .diagonal();
                    double trace = plane_cov.sum();
                    if (trace >= max_trace) {
                      trace = max_trace;
                    }
                    trace = trace * (1.0 / max_trace);
                    // trace = (max_trace - trace) / max_trace;
                    trace = pow(trace, pow_num);
                    uint8_t r, g, b;
                    mapJet(trace, 0, 1, r, g, b);
                    Eigen::Vector3d plane_rgb(r / 256.0, g / 256.0, b / 256.0);
                    plane_rgb << 0, 0, 1;
                    float alpha = 0.0;
                    if (temp_octo_tree->leaves_[j]->plane_ptr_->is_plane) {
                      alpha = use_alpha;
                    }

                    pubSinglePlane(voxel_plane, "plane",
                                   *(temp_octo_tree->leaves_[j]->plane_ptr_),
                                   alpha, plane_rgb);
                    // loop.sleep();
                    temp_octo_tree->leaves_[j]->plane_ptr_->is_update = false;
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  plane_map_pub.publish(voxel_plane);
  // plane_map_pub.publish(voxel_norm);
  loop.sleep();
  // cout << "[Map Info] Plane counts:" << plane_count
  //      << " Sub Plane counts:" << sub_plane_count
  //      << " Sub Sub Plane counts:" << sub_sub_plane_count << endl;
  // cout << "[Map Info] Update plane counts:" << update_count
  //      << "total size: " << feat_map.size() << endl;
}

/**
 * @brief 计算LiDAR点在机体坐标系下的测量协方差
 *
 * **LiDAR噪声模型:**
 *
 * LiDAR测量的不确定性主要来自两个方面:
 * 1. **测距噪声** ($\sigma_r$): 沿激光方向的距离误差
 * 2. **角度噪声** ($\sigma_\theta$): 激光发射方向的角度误差
 *
 * **协方差计算公式:**
 *
 * $$ \mathbf{\Sigma} = \sigma_r^2 \mathbf{d}\mathbf{d}^T +
 *    r^2 \mathbf{A}\mathbf{\Sigma}_\theta\mathbf{A}^T $$
 *
 * 其中:
 * - $\mathbf{d}$: 点的单位方向向量, $\mathbf{d} = \mathbf{p}/\|\mathbf{p}\|$
 * - $r$: 测量距离, $r = \|\mathbf{p}\|$
 * - $\mathbf{\Sigma}_\theta = \text{diag}(\sigma_\theta^2, \sigma_\theta^2)$: 角度噪声协方差
 * - $\mathbf{A} = r[\mathbf{d}]_\times \mathbf{N}$: 角度到位置的雅可比 (3x2)
 * - $\mathbf{N} = [\mathbf{b}_1, \mathbf{b}_2]$: 两个与方向向量正交的基向量
 * - $[\mathbf{d}]_\times$: 方向向量的反对称矩阵
 *
 * 第一项表示沿激光方向的测距不确定性 (椭球的长轴方向),
 * 第二项表示垂直于激光方向的角度不确定性 (椭球的短轴方向)。
 *
 * @param pb 点在机体坐标系下的坐标
 * @param range_inc 测距噪声标准差 (m)
 * @param degree_inc 角度噪声标准差 (度)
 * @param cov 输出协方差矩阵 (3x3)
 */
void calcBodyCov(Eigen::Vector3d &pb, const float range_inc,
                 const float degree_inc, Eigen::Matrix3d &cov) {
  // 计算测量距离
  float range = sqrt(pb[0] * pb[0] + pb[1] * pb[1] + pb[2] * pb[2]);
  // 测距方差
  float range_var = range_inc * range_inc;

  // 角度噪声协方差矩阵 (2x2对角阵)
  Eigen::Matrix2d direction_var;
  direction_var << pow(sin(DEG2RAD(degree_inc)), 2), 0, 0,
      pow(sin(DEG2RAD(degree_inc)), 2);

  // 点的单位方向向量
  Eigen::Vector3d direction(pb);
  direction.normalize();

  // 方向向量的反对称矩阵
  Eigen::Matrix3d direction_hat;
  direction_hat << 0, -direction(2), direction(1), direction(2), 0,
      -direction(0), -direction(1), direction(0), 0;

  // 构造与方向向量正交的两个基向量
  // base_vector1 满足 base_vector1 · direction = 0
  Eigen::Vector3d base_vector1(1, 1,
                               -(direction(0) + direction(1)) / direction(2));
  base_vector1.normalize();
  // base_vector2 = base_vector1 × direction
  Eigen::Vector3d base_vector2 = base_vector1.cross(direction);
  base_vector2.normalize();

  // 正交基矩阵 N (3x2): [b1, b2]
  Eigen::Matrix<double, 3, 2> N;
  N << base_vector1(0), base_vector2(0), base_vector1(1), base_vector2(1),
      base_vector1(2), base_vector2(2);

  // 角度噪声到位置噪声的雅可比: A = r * [d]_× * N
  Eigen::Matrix<double, 3, 2> A = range * direction_hat * N;

  // 最终协方差 = 测距项 + 角度项
  // Σ = σ_r² * d*d^T + A * Σ_θ * A^T
  cov = direction * range_var * direction.transpose() +
        A * direction_var * A.transpose();
};

#endif