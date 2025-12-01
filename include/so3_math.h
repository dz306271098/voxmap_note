/**
 * @file so3_math.h
 * @brief SO(3)李群数学运算工具库
 * 
 * 本文件提供SO(3)特殊正交群(3D旋转群)的基本数学运算，包括:
 * - 指数映射(Exp): 从李代数so(3)到李群SO(3)的映射
 * - 对数映射(Log): 从李群SO(3)到李代数so(3)的映射  
 * - 旋转矩阵与欧拉角转换
 * 
 * 数学背景:
 * - SO(3)是3×3正交矩阵构成的李群，满足 R^T * R = I, det(R) = 1
 * - so(3)是3×3反对称矩阵构成的李代数，可用3维向量表示
 * - 指数/对数映射建立了李群和李代数之间的双射关系
 * 
 * 核心公式 - 罗德里格斯公式(Rodrigues Formula):
 *   R = exp([ω]×) = I + sin(θ)*K + (1-cos(θ))*K²
 * 其中:
 *   - θ = ||ω|| 为旋转角度(弧度)
 *   - k = ω/θ 为单位旋转轴
 *   - K = [k]× 为k的反对称矩阵(skew-symmetric matrix)
 *   - [k]× = | 0   -k_z  k_y |
 *           | k_z  0   -k_x |
 *           |-k_y  k_x  0   |
 */

#ifndef SO3_MATH_H
#define SO3_MATH_H

#include <math.h>
#include <Eigen/Core>

// #include <common_lib.h>

/**
 * @brief 反对称矩阵宏定义
 * 
 * 将3维向量v展开为反对称矩阵的9个元素(按行优先顺序)
 * 对于向量 v = [v_x, v_y, v_z]^T，其反对称矩阵为:
 *   [v]× = |  0   -v_z   v_y |
 *          | v_z   0    -v_x |
 *          |-v_y  v_x    0   |
 * 
 * 性质: 对于任意向量a, [v]× * a = v × a (叉乘)
 */
#define SKEW_SYM_MATRX(v) 0.0,-v[2],v[1],v[2],0.0,-v[0],-v[1],v[0],0.0

/**
 * @brief SO(3)指数映射 - 从旋转向量到旋转矩阵
 * 
 * 将李代数so(3)中的旋转向量映射到李群SO(3)的旋转矩阵
 * 
 * 数学原理 - 罗德里格斯公式(Rodrigues Formula):
 *   R = exp([ω]×) = I + sin(θ)·K + (1 - cos(θ))·K²
 * 
 * 其中:
 *   - ω ∈ R³ 为旋转向量(轴角表示)
 *   - θ = ||ω|| 为旋转角度(弧度)
 *   - k = ω/θ 为单位旋转轴
 *   - K = [k]× 为旋转轴的反对称矩阵
 * 
 * 当θ很小时(θ < 1e-7)，使用泰勒展开近似:
 *   sin(θ) ≈ θ, 1-cos(θ) ≈ θ²/2
 * 此时 R ≈ I + θ·K + (θ²/2)·K² ≈ I
 * 
 * @tparam T 数值类型(float/double)
 * @param ang 旋转向量 ω ∈ R³，右值引用版本
 * @return 3×3旋转矩阵 R ∈ SO(3)
 * 
 * @note 旋转向量的方向为旋转轴，模长为旋转角度(弧度)
 */
template<typename T>
Eigen::Matrix<T, 3, 3> Exp(const Eigen::Matrix<T, 3, 1> &&ang)
{
    // 计算旋转向量的模长(旋转角度)
    T ang_norm = ang.norm();
    Eigen::Matrix<T, 3, 3> Eye3 = Eigen::Matrix<T, 3, 3>::Identity();
    
    // 当旋转角度足够大时，使用罗德里格斯公式
    if (ang_norm > 0.0000001)
    {
        // 计算单位旋转轴 k = ω/||ω||
        Eigen::Matrix<T, 3, 1> r_axis = ang / ang_norm;
        
        // 构建旋转轴的反对称矩阵 K = [k]×
        Eigen::Matrix<T, 3, 3> K;
        K << SKEW_SYM_MATRX(r_axis);
        
        /// 罗德里格斯变换: R = I + sin(θ)*K + (1-cos(θ))*K²
        return Eye3 + std::sin(ang_norm) * K + (1.0 - std::cos(ang_norm)) * K * K;
    }
    else
    {
        // 当旋转角度很小时，近似为单位矩阵
        return Eye3;
    }
}

/**
 * @brief SO(3)指数映射 - 角速度积分版本
 * 
 * 根据角速度和时间间隔计算旋转矩阵，用于IMU积分
 * 
 * 数学原理:
 *   旋转向量 ω_total = ω_vel × dt
 *   旋转矩阵 R = exp([ω_total]×)
 * 
 * 应用场景:
 *   在IMU预积分中，已知角速度ω和时间间隔dt，
 *   计算这段时间内的相对旋转
 * 
 * @tparam T 数值类型(float/double)
 * @tparam Ts 时间类型
 * @param ang_vel 角速度向量 ω ∈ R³ (rad/s)
 * @param dt 时间间隔 (s)
 * @return 3×3旋转矩阵 R ∈ SO(3)
 */
template<typename T, typename Ts>
Eigen::Matrix<T, 3, 3> Exp(const Eigen::Matrix<T, 3, 1> &ang_vel, const Ts &dt)
{
    // 计算角速度的模长
    T ang_vel_norm = ang_vel.norm();
    Eigen::Matrix<T, 3, 3> Eye3 = Eigen::Matrix<T, 3, 3>::Identity();

    if (ang_vel_norm > 0.0000001)
    {
        // 计算单位旋转轴 k = ω/||ω||
        Eigen::Matrix<T, 3, 1> r_axis = ang_vel / ang_vel_norm;
        
        // 构建反对称矩阵 K = [k]×
        Eigen::Matrix<T, 3, 3> K;
        K << SKEW_SYM_MATRX(r_axis);

        // 计算实际旋转角度 θ = ||ω|| × dt
        T r_ang = ang_vel_norm * dt;

        /// 罗德里格斯变换: R = I + sin(θ)*K + (1-cos(θ))*K²
        return Eye3 + std::sin(r_ang) * K + (1.0 - std::cos(r_ang)) * K * K;
    }
    else
    {
        // 角速度很小时近似为单位矩阵
        return Eye3;
    }
}

/**
 * @brief SO(3)指数映射 - 标量输入版本
 * 
 * 直接输入旋转向量的三个分量，避免构造Eigen向量
 * 
 * @tparam T 数值类型(float/double)
 * @param v1 旋转向量x分量
 * @param v2 旋转向量y分量
 * @param v3 旋转向量z分量
 * @return 3×3旋转矩阵 R ∈ SO(3)
 */
template<typename T>
Eigen::Matrix<T, 3, 3> Exp(const T &v1, const T &v2, const T &v3)
{
    // 计算旋转向量模长 θ = ||[v1,v2,v3]||
    T &&norm = sqrt(v1 * v1 + v2 * v2 + v3 * v3);
    Eigen::Matrix<T, 3, 3> Eye3 = Eigen::Matrix<T, 3, 3>::Identity();
    
    if (norm > 0.00001)
    {
        // 计算单位旋转轴 k = [v1,v2,v3]/norm
        T r_ang[3] = {v1 / norm, v2 / norm, v3 / norm};
        
        // 构建反对称矩阵 K = [k]×
        Eigen::Matrix<T, 3, 3> K;
        K << SKEW_SYM_MATRX(r_ang);

        /// 罗德里格斯变换: R = I + sin(θ)*K + (1-cos(θ))*K²
        return Eye3 + std::sin(norm) * K + (1.0 - std::cos(norm)) * K * K;
    }
    else
    {
        return Eye3;
    }
}

/**
 * @brief SO(3)对数映射 - 从旋转矩阵到旋转向量
 * 
 * 将李群SO(3)的旋转矩阵映射到李代数so(3)的旋转向量，是Exp的逆运算
 * 
 * 数学原理:
 *   给定旋转矩阵R，求旋转向量 ω = θ·k
 *   
 *   步骤1: 从迹计算旋转角度
 *     tr(R) = 1 + 2cos(θ)
 *     θ = arccos((tr(R) - 1) / 2)
 *   
 *   步骤2: 从反对称部分提取旋转轴
 *     R - R^T = 2sin(θ)·[k]×
 *     因此: k × 2sin(θ) = [R₃₂-R₂₃, R₁₃-R₃₁, R₂₁-R₁₂]^T
 *   
 *   最终公式:
 *     ω = (θ / (2sin(θ))) · [R₃₂-R₂₃, R₁₃-R₃₁, R₂₁-R₁₂]^T
 *   
 *   当θ很小时(θ < 0.001)，sin(θ) ≈ θ，故:
 *     ω ≈ 0.5 · [R₃₂-R₂₃, R₁₃-R₃₁, R₂₁-R₁₂]^T
 * 
 * @tparam T 数值类型(float/double)
 * @param R 3×3旋转矩阵 R ∈ SO(3)
 * @return 旋转向量 ω ∈ R³ (李代数so(3)的向量形式)
 * 
 * @note 返回值的方向为旋转轴，模长为旋转角度(弧度)
 */
/* Logrithm of a Rotation Matrix */
template<typename T>
Eigen::Matrix<T,3,1> Log(const Eigen::Matrix<T, 3, 3> &R)
{
    // 计算旋转角度: θ = arccos((tr(R)-1)/2)
    // 当tr(R) ≈ 3时(接近单位矩阵)，θ ≈ 0
    T theta = (R.trace() > 3.0 - 1e-6) ? 0.0 : std::acos(0.5 * (R.trace() - 1));
    
    // 从R-R^T提取旋转轴方向(未归一化): [R₃₂-R₂₃, R₁₃-R₃₁, R₂₁-R₁₂]
    Eigen::Matrix<T,3,1> K(R(2,1) - R(1,2), R(0,2) - R(2,0), R(1,0) - R(0,1));
    
    // 当θ很小时用近似公式，否则用精确公式
    // 精确公式: ω = (θ/(2sin(θ))) × K
    // 近似公式: ω ≈ 0.5 × K (当θ→0时, θ/sin(θ)→1)
    return (std::abs(theta) < 0.001) ? (0.5 * K) : (0.5 * theta / std::sin(theta) * K);
}

/**
 * @brief 旋转矩阵转欧拉角 (ZYX顺序)
 * 
 * 将旋转矩阵分解为绕固定坐标轴的欧拉角(外旋，按X-Y-Z顺序)
 * 等价于绕本体坐标轴按Z-Y-X顺序旋转
 * 
 * 旋转矩阵分解(ZYX内旋 = XYZ外旋):
 *   R = Rz(yaw) × Ry(pitch) × Rx(roll)
 * 
 *   R = | cos(y)cos(z)   sin(x)sin(y)cos(z)-cos(x)sin(z)   cos(x)sin(y)cos(z)+sin(x)sin(z) |
 *       | cos(y)sin(z)   sin(x)sin(y)sin(z)+cos(x)cos(z)   cos(x)sin(y)sin(z)-sin(x)cos(z) |
 *       | -sin(y)        sin(x)cos(y)                       cos(x)cos(y)                    |
 * 
 * 欧拉角提取公式(非奇异情况):
 *   roll  (x) = atan2(R₃₂, R₃₃) = atan2(sin(x)cos(y), cos(x)cos(y))
 *   pitch (y) = atan2(-R₃₁, √(R₁₁² + R₂₁²)) = atan2(-(-sin(y)), cos(y))
 *   yaw   (z) = atan2(R₂₁, R₁₁) = atan2(cos(y)sin(z), cos(y)cos(z))
 * 
 * 万向锁奇异性:
 *   当 cos(y) ≈ 0 (即 pitch ≈ ±90°) 时，roll和yaw耦合
 *   此时设yaw=0，仅求解roll
 * 
 * @tparam T 数值类型(float/double)
 * @param rot 3×3旋转矩阵
 * @return 欧拉角向量 [roll, pitch, yaw]^T (弧度)
 */
template<typename T>
Eigen::Matrix<T, 3, 1> RotMtoEuler(const Eigen::Matrix<T, 3, 3> &rot)
{
    // 计算cos(pitch)，用于检测万向锁
    T sy = sqrt(rot(0,0)*rot(0,0) + rot(1,0)*rot(1,0));
    
    // 当sy很小时(pitch ≈ ±90°)，进入万向锁奇异情况
    bool singular = sy < 1e-6;
    T x, y, z;  // roll, pitch, yaw
    
    if(!singular)
    {
        // 非奇异情况，正常提取欧拉角
        x = atan2(rot(2, 1), rot(2, 2));   // roll
        y = atan2(-rot(2, 0), sy);          // pitch  
        z = atan2(rot(1, 0), rot(0, 0));    // yaw
    }
    else
    {   
        // 万向锁情况: pitch ≈ ±90°，roll和yaw耦合
        // 约定yaw=0，仅求解roll
        x = atan2(-rot(1, 2), rot(1, 1));   // roll    
        y = atan2(-rot(2, 0), sy);          // pitch (±90°)  
        z = 0;                               // yaw = 0 (约定)
    }
    Eigen::Matrix<T, 3, 1> ang(x, y, z);
    return ang;
}

#endif
