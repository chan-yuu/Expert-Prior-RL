#!/usr/bin/env python3
import rospy
import numpy as np
import math
import csv
import os
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan, JointState
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Twist, PoseStamped
from std_msgs.msg import Float64
from squaternion import Quaternion

class RuleBasedExpert:
    """基于规则的叉车驾驶专家系统"""
    
    def __init__(self, trajectory_file=None):
        # 任务参数
        self.APPROACH_DIST = 1.25    # 开始接近目标的距离
        self.LOOKAHEAD_DISTANCE = 0.66  # 纯跟踪前瞻距离
        self.WHEELBASE = 0.3  # 车辆轮距，根据实际车辆调整
        # 速度参数
        self.max_linear_vel = 1.0
        self.max_angular_vel = 1.0
        
        # 状态变量
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_z = 0.0
        self.odom_yaw = 0.0
        self.cotton_x = 0.0
        self.cotton_y = 0.0
        self.cotton_z = 0.0
        self.cotton_yaw = 0.0
        self.arm_width = 0.0
        self.arm_height = 0.0
        self.arm_force_left = 0.0   # 左侧夹爪力
        self.arm_force_right = 0.0  # 右侧夹爪力
        self.grip_force = 0.0
        self.width = 0.0
        self.count = 0
        self.velodyne_data = np.ones(20) * 20
        
        # 轨迹相关
        self.trajectory_points = []
        self.current_target_index = 0
        
        # 任务状态机
        self.state = "NAVIGATE"  # NAVIGATE, APPROACH, PICKUP, LIFT, DONE
        
        # PID控制器参数
        self.angular_kp = 2.0
        self.angular_kd = 0.5
        self.linear_kp = 0.8
        self.prev_angular_error = 0.0
        
        # ROS发布器设置
        self.setup_publishers()
        
        # 加载轨迹文件
        if trajectory_file and os.path.exists(trajectory_file):
            self.load_trajectory(trajectory_file)
        
        # ROS订阅器设置
        self.setup_subscribers()
    
    def setup_publishers(self):
        """设置ROS发布器"""
        self.path_pub = rospy.Publisher('/path', Path, queue_size=1, latch=True)
    
    def setup_subscribers(self):
        """设置ROS订阅器"""
        # 始终订阅关节状态（用于获取夹爪力信息）
        self.joint_states_sub = rospy.Subscriber("/r1/joint_states", JointState, self.joint_states_callback, queue_size=1)
        
        # 只有在不使用外部状态时才订阅里程计
        self.odom_sub = rospy.Subscriber("/r1/odom", Odometry, self.odom_callback, queue_size=1)
    
        self.model_states = rospy.Subscriber("/gazebo/model_states", ModelStates, self.model_states_callback, queue_size=1)

    def model_states_callback(self, data):
        """Model states callback to get cotton position"""
        self.last_model_states = data
        for i, name in enumerate(data.name):
            if name == "cotton":
                self.cotton_x = data.pose[i].position.x
                self.cotton_y = data.pose[i].position.y
                self.cotton_z = data.pose[i].position.z
                quaternion = Quaternion(
                    data.pose[i].orientation.w,
                    data.pose[i].orientation.x,
                    data.pose[i].orientation.y,
                    data.pose[i].orientation.z
                )
                euler = quaternion.to_euler(degrees=False)
                self.cotton_yaw = round(euler[2], 4)
                break
    
    def load_trajectory(self, trajectory_file):
        """从CSV文件加载轨迹点"""
        try:
            with open(trajectory_file, 'r') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    point = {
                        'x': float(row['x']),
                        'y': float(row['y']),
                        'yaw': float(row.get('yaw', 0.0))  # 可选的航向角
                    }
                    self.trajectory_points.append(point)
            print(f"成功加载轨迹，共 {len(self.trajectory_points)} 个点")
            
            # 发布轨迹到/path话题
            self.publish_trajectory()
            
        except Exception as e:
            print(f"加载轨迹文件失败: {e}")
            self.trajectory_points = []
    
    def publish_trajectory(self):
        """将轨迹发布到/path话题"""
        if not self.trajectory_points:
            print("没有轨迹点可发布")
            return
        
        # 创建Path消息
        path_msg = Path()
        path_msg.header.stamp = rospy.Time.now()
        path_msg.header.frame_id = "odom"  # 或者使用"odom"根据你的坐标系
        
        # 添加轨迹点
        for point in self.trajectory_points:
            pose_stamped = PoseStamped()
            pose_stamped.header.stamp = rospy.Time.now()
            pose_stamped.header.frame_id = "odom"
            
            # 设置位置
            pose_stamped.pose.position.x = point['x']
            pose_stamped.pose.position.y = point['y']
            pose_stamped.pose.position.z = 0.0
            
            # 将yaw角度转换为四元数
            yaw_rad = math.radians(point['yaw'])  # 将角度转换为弧度
            q = Quaternion.from_euler(0, 0, yaw_rad)
            pose_stamped.pose.orientation.x = q.x
            pose_stamped.pose.orientation.y = q.y
            pose_stamped.pose.orientation.z = q.z
            pose_stamped.pose.orientation.w = q.w
            
            path_msg.poses.append(pose_stamped)
        
        # 发布路径
        self.path_pub.publish(path_msg)
        print(f"已发布轨迹到/path话题，包含 {len(path_msg.poses)} 个点")
    
    def odom_callback(self, data):
        """里程计回调函数"""
        self.odom_x = data.pose.pose.position.x
        self.odom_y = data.pose.pose.position.y
        self.odom_z = data.pose.pose.position.z
        
        # 转换四元数到欧拉角
        orientation = data.pose.pose.orientation
        q = Quaternion(orientation.w, orientation.x, orientation.y, orientation.z)
        self.odom_yaw = q.to_euler()[2]

    def joint_states_callback(self, data):
        """关节状态回调函数 - 计算夹爪力"""
        
        joint_dict = dict(zip(data.name, data.position))  # 使用effort而不是position
        
        try:
            # 获取夹爪的力信息
            left_ = joint_dict.get("base_link_to_fork_left_horizontal", 0.0)
            right_ = joint_dict.get("base_link_to_fork_right_horizontal", 0.0)
            
            if left_ > 0.0 or right_ > 0.0:
                self.width = (left_ - right_) / 2.0

        except KeyError as e:
            print(f"关节名称错误: {e}")
        
        
        joint_dict = dict(zip(data.name, data.effort))  # 使用effort而不是position
        
        try:
            # 获取夹爪的力信息
            left_force = joint_dict.get("base_link_to_fork_left_horizontal", 0.0)
            right_force = joint_dict.get("base_link_to_fork_right_horizontal", 0.0)
            
            # 计算夹抱力：左右夹爪effort绝对值相加除以2
            self.arm_force_left = left_force
            self.arm_force_right = right_force
            if abs(self.arm_force_left) > 0.0 or abs(self.arm_force_right) > 0.0:
                self.grip_force = (abs(left_force) + abs(right_force)) / 2.0

        except KeyError as e:
            print(f"关节名称错误: {e}")
    
    def find_target_point(self):
        """改进的目标点查找算法"""
        if not self.trajectory_points:
            return None
            
        # 从当前索引开始寻找合适的前瞻点
        for i in range(self.current_target_index, len(self.trajectory_points)):
            point = self.trajectory_points[i]
            distance = math.sqrt((point['x'] - self.odom_x)**2 + (point['y'] - self.odom_y)**2)
            
            # 找到第一个距离大于等于前瞻距离的点
            if distance >= self.LOOKAHEAD_DISTANCE:
                self.current_target_index = i
                return point
        
        # 如果没找到，返回最后一个点
        if self.trajectory_points:
            self.current_target_index = len(self.trajectory_points) - 1
            return self.trajectory_points[-1]
        
        return None
    
    def calculate_distance_to_target(self):
        """计算到目标的距离"""
        dx = self.cotton_x - self.odom_x
        dy = self.cotton_y - self.odom_y
        return math.sqrt(dx*dx + dy*dy)
    
    def pure_pursuit_control(self, target_point=None):
        """真正的纯跟踪控制算法"""
        if target_point is None:
            target_point = self.find_target_point()

        if target_point is None:
            return 0.0, 0.0
        
        # 计算到目标点的距离
        dx = target_point['x'] - self.odom_x
        dy = target_point['y'] - self.odom_y
        target_distance = math.sqrt(dx*dx + dy*dy)
        
        # 如果距离太小，返回零速度
        if target_distance < 0.01:
            return 0.0, 0.0
        
        # 将目标点转换到车辆坐标系
        cos_yaw = math.cos(self.odom_yaw)
        sin_yaw = math.sin(self.odom_yaw)
        
        # 车辆坐标系下的目标点
        local_x = dx * cos_yaw + dy * sin_yaw
        local_y = -dx * sin_yaw + dy * cos_yaw
        
        # 纯跟踪算法：计算曲率
        # 曲率 = 2 * local_y / L^2，其中L是前瞻距离
        lookahead_distance = max(target_distance, self.LOOKAHEAD_DISTANCE)
        curvature = 2.0 * local_y / (lookahead_distance * lookahead_distance)
        
        # 计算线速度（基于距离，但限制在[0, 1]范围）
        linear_vel = min(self.max_linear_vel, target_distance)
        linear_vel = max(0.0, linear_vel)  # 确保非负
        
        # 计算角速度（基于曲率和线速度）
        angular_vel = curvature * linear_vel
        
        # 限制角速度范围 反向再试一下
        angular_vel = - np.clip(angular_vel, -self.max_angular_vel, self.max_angular_vel)
        
        # 如果需要大幅转向，降低线速度
        if abs(angular_vel) > 0.3:
            linear_vel *= 0.3
        
        return linear_vel, angular_vel
    
    def control_vehicle(self, state=None):
        """主控制函数 - 基于状态机的规则控制"""
        
        # 计算到目标的距离
        target_distance = self.calculate_distance_to_target()
        
        # 状态机逻辑
        if self.state == "NAVIGATE":
            return self._navigate_state(target_distance)
        elif self.state == "PICKUP":
            return self._pickup_state(target_distance)
        elif self.state == "LIFT":
            return self._lift_state()
        elif self.state == "DONE":
            return self._done_state()
        else:
            return [0.0, 0.0, 0.0, 0.0]
    
    def _navigate_state(self, target_distance):
        """导航状态：向目标移动"""
        # 检查是否进入接近状态
        # print("target_distance: ", target_distance)
        if target_distance < self.APPROACH_DIST:
            self.state = "PICKUP"
            print("状态切换: NAVIGATE -> PICKUP")
        
        # 使用轨迹进行纯跟踪控制
        if self.trajectory_points:
            linear_vel, angular_vel = self.pure_pursuit_control()
        else:
            # 如果没有轨迹，直接朝目标移动
            target_point = {'x': self.cotton_x, 'y': self.cotton_y}
            linear_vel, angular_vel = self.pure_pursuit_control(target_point)
        
        return [linear_vel, angular_vel, -1.0, 1.0]  # 货叉降低，夹爪张开
    
    def _pickup_state(self, target_distance):
        """拾取状态：夹紧货物"""
        # 检查夹抱力是否足够（基于力反馈）
        force_threshold = 50.0
        # print("夹抱力: ", self.grip_force, "count: ", self.count)
        if self.grip_force >= force_threshold:
            self.count += 1
            if self.count > 10:
                self.state = "LIFT"
                print("状态切换: PICKUP -> LIFT")
                self.count = 0
        else:
            self.count = 0
        
        return [0.0, 0.0, -1.0, -1.0]  # 停止移动，夹紧夹爪
    
    def _lift_state(self):
        """举升状态：将货物举升"""
        
        return [0.0, 0.0, 1.0, -1.0]  # 停止移动，举升货叉，保持夹紧
    
    def _done_state(self):
        """完成状态：任务完成"""
        return [0.0, 0.0, 0.0, 0.0]  # 保持当前状态
    
    def reset(self):
        """重置专家系统状态"""
        self.state = "NAVIGATE"
        self.current_target_index = 0
        self.prev_angular_error = 0.0
        
    def get_state_info(self):
        """获取当前状态信息"""
        return {
            'current_state': self.state,
            'distance_to_target': self.calculate_distance_to_target(),
            'cotton_height': self.cotton_z,
            'arm_force_left': self.arm_force_left,
            'arm_force_right': self.arm_force_right,
            'trajectory_progress': f"{self.current_target_index}/{len(self.trajectory_points)}"
        }
    
    def set_trajectory_file(self, trajectory_file):
        """设置新的轨迹文件"""
        self.load_trajectory(trajectory_file)
        self.current_target_index = 0

# 使用示例
if __name__ == "__main__":
    rospy.init_node('rule_based_expert')
    
    # 创建专家系统（可选择是否使用轨迹文件）
    trajectory_file = "path/to/trajectory.csv"  # CSV文件路径
    expert = RuleBasedExpert(trajectory_file=trajectory_file)
    
    # 模拟控制循环
    rate = rospy.Rate(10)  # 10Hz
    while not rospy.is_shutdown():
        action = expert.control_vehicle()
        print(f"当前状态: {expert.state}, 动作: {action}")
        print(f"状态信息: {expert.get_state_info()}")
        
        # 在实际使用中，这里会发布动作到ROS话题
        rate.sleep()