/**
 * @file preprocess.h
 * @brief LiDAR点云预处理模块
 * 
 * 本文件定义了VoxelMap系统中的LiDAR点云预处理类和相关数据结构，
 * 支持多种LiDAR传感器:
 * - Livox AVIA (固态激光雷达)
 * - Velodyne VLP-16 (16线机械激光雷达)
 * - Intel RealSense L515 (深度相机)
 * - Ouster OS1-64 (64线机械激光雷达)
 * 
 * 预处理功能:
 * 1. 点云格式转换: 将不同传感器的原始数据转换为统一格式
 * 2. 盲区过滤: 去除距离传感器太近的点(blind参数)
 * 3. 降采样: 通过point_filter_num参数进行稀疏采样
 * 4. 时间戳处理: 提取每个点的采集时间偏移(存储在curvature字段)
 */

#include <livox_ros_driver/CustomMsg.h>
#include <pcl_conversions/pcl_conversions.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>

using namespace std;

/**
 * @brief 检测数值是否异常(绝对值大于1e8)
 * 用于过滤无效点
 */
#define IS_VALID(a) ((abs(a) > 1e8) ? true : false)

/**
 * @brief 统一点类型定义
 * 
 * 使用pcl::PointXYZINormal作为统一点类型:
 * - x, y, z: 3D坐标
 * - intensity: 反射强度
 * - normal_x, normal_y, normal_z: 法向量(可选)
 * - curvature: 用于存储时间偏移量(ms)
 */
typedef pcl::PointXYZINormal PointType;
typedef pcl::PointCloud<PointType> PointCloudXYZI;

/**
 * @brief LiDAR传感器类型枚举
 * 
 * AVIA: Livox AVIA 固态激光雷达 (非重复扫描模式)
 * VELO16: Velodyne VLP-16 16线机械激光雷达
 * L515: Intel RealSense L515 深度相机
 * OUSTER64: Ouster OS1-64 64线机械激光雷达
 */
enum LID_TYPE { AVIA = 1, VELO16, L515, OUSTER64 }; //{1, 2, 3}

/**
 * @brief Velodyne点云数据结构
 * 
 * 定义Velodyne原始点云的数据格式:
 * - x, y, z: 3D坐标
 * - intensity: 反射强度
 * - time: 相对帧起始的时间偏移
 * - ring: 激光线束编号
 */
namespace velodyne_ros {
struct EIGEN_ALIGN16 Point {
  PCL_ADD_POINT4D;                   ///< x, y, z + padding
  float intensity;                   ///< 反射强度
  float time;                        ///< 时间偏移(秒)
  uint16_t ring;                     ///< 线束编号
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};
} // namespace velodyne_ros

/// 注册Velodyne点类型到PCL
POINT_CLOUD_REGISTER_POINT_STRUCT(velodyne_ros::Point,
                                  (float, x, x)(float, y, y)(float, z, z)(
                                      float, intensity,
                                      intensity)(float, time, time)(uint16_t,
                                                                    ring, ring))

/**
 * @brief Ouster点云数据结构
 * 
 * 定义Ouster原始点云的数据格式:
 * - x, y, z: 3D坐标
 * - intensity: 反射强度
 * - t: 时间偏移(纳秒)
 * - reflectivity: 反射率
 * - ring: 激光线束编号
 * - ambient: 环境光强度
 * - range: 测量距离(mm)
 */
namespace ouster_ros {
struct EIGEN_ALIGN16 Point {
  PCL_ADD_POINT4D;                   ///< x, y, z + padding
  float intensity;                   ///< 反射强度
  uint32_t t;                        ///< 时间偏移(纳秒)
  uint16_t reflectivity;             ///< 反射率
  uint8_t ring;                      ///< 线束编号
  uint16_t ambient;                  ///< 环境光强度
  uint32_t range;                    ///< 测量距离(mm)
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};
} // namespace ouster_ros

/// 注册Ouster点类型到PCL
// clang-format off
POINT_CLOUD_REGISTER_POINT_STRUCT(ouster_ros::Point,
    (float, x, x)
    (float, y, y)
    (float, z, z)
    (float, intensity, intensity)
    // use std::uint32_t to avoid conflicting with pcl::uint32_t
    (std::uint32_t, t, t)
    (std::uint16_t, reflectivity, reflectivity)
    (std::uint8_t, ring, ring)
    (std::uint16_t, ambient, ambient)
    (std::uint32_t, range, range)
)

/**
 * @class Preprocess
 * @brief LiDAR点云预处理类
 * 
 * 负责将不同LiDAR传感器的原始数据转换为统一格式，
 * 并进行基本的预处理操作(盲区过滤、降采样等)
 * 
 * 主要功能:
 * 1. 多传感器支持: AVIA/Velodyne/L515/Ouster
 * 2. 点云过滤: 盲区过滤和降采样
 * 3. 时间戳转换: 将各传感器的时间格式统一存储到curvature字段
 * 
 * 使用方式:
 * @code
 * Preprocess preprocess;
 * preprocess.set(false, AVIA, 0.5, 1);  // 设置参数
 * PointCloudXYZI::Ptr pcl_out(new PointCloudXYZI);
 * preprocess.process(msg, pcl_out);     // 处理点云
 * @endcode
 */
class Preprocess
{
  public:
//   EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Preprocess();
  ~Preprocess();
  
  /**
   * @brief 处理Livox AVIA点云消息
   * @param msg Livox自定义消息格式
   * @param pcl_out 输出的统一格式点云
   */
  void process(const livox_ros_driver::CustomMsg::ConstPtr &msg, PointCloudXYZI::Ptr &pcl_out);
  
  /**
   * @brief 处理标准ROS点云消息
   * @param msg sensor_msgs::PointCloud2格式消息
   * @param pcl_out 输出的统一格式点云
   */
  void process(const sensor_msgs::PointCloud2::ConstPtr &msg, PointCloudXYZI::Ptr &pcl_out);
  
  /**
   * @brief 设置预处理参数
   * @param feat_en 是否启用特征提取(当前未使用)
   * @param lid_type LiDAR类型枚举
   * @param bld 盲区距离(米)，过滤距离小于该值的点
   * @param pfilt_num 降采样因子，每pfilt_num个点保留1个
   */
  void set(bool feat_en, int lid_type, double bld, int pfilt_num);

  // sensor_msgs::PointCloud2::ConstPtr pointcloud;
  PointCloudXYZI pl_full, pl_corn, pl_surf;  ///< 完整点云、角点云、面点云
  PointCloudXYZI pl_buff[128];               ///< 按线束分组的点云缓冲(最大128线)
  int lidar_type;                            ///< LiDAR类型
  int point_filter_num;                      ///< 降采样因子
  int N_SCANS;                               ///< 扫描线数
  double blind;                              ///< 盲区距离(米)
  bool feature_enabled;                      ///< 特征提取使能标志
  bool given_offset_time;                    ///< 是否提供时间偏移
  ros::Publisher pub_full, pub_surf, pub_corn;  ///< ROS发布器
    

  private:
  /**
   * @brief Livox AVIA处理函数
   * 处理Livox固态激光雷达的CustomMsg格式数据
   */
  void avia_handler(const livox_ros_driver::CustomMsg::ConstPtr &msg);
  
  /**
   * @brief Ouster处理函数
   * 处理Ouster 64线激光雷达数据
   */
  void oust64_handler(const sensor_msgs::PointCloud2::ConstPtr &msg);
  
  /**
   * @brief Intel L515处理函数
   * 处理Intel RealSense L515深度相机点云
   */
  void l515_handler(const sensor_msgs::PointCloud2::ConstPtr &msg);
  
  /**
   * @brief Velodyne处理函数
   * 处理Velodyne机械激光雷达数据
   */
  void velodyne_handler(const sensor_msgs::PointCloud2::ConstPtr &msg);
  
};
