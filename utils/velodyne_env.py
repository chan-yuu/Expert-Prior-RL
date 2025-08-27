import math
import os
import random
import time
import csv
import datetime

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from nav_msgs.msg import Odometry
import rospy
from sensor_msgs.msg import LaserScan, JointState
from gazebo_msgs.msg import ModelStates, ModelState
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64
from std_srvs.srv import Empty
from visualization_msgs.msg import Marker, MarkerArray
from squaternion import Quaternion

from . import utils_ros

# state:
# lidar_state, delta_x, delta_y, delta_yaw, width, height_deviation, distance_to_cotton, cotton_height_change, action 31 - 11

# Constants
GOAL_REACHED_Z = 0.35 # 0.3  # Target z-height for cotton object 0.35 0.25
COLLISION_DIST = 1.35
TIME_DELTA = 0.1

class VelodyneEnv(gym.Env):
    """Enhanced Velodyne environment with 4D action space and updated state space for RLlib training"""
    
    def __init__(self, config=None, joy_control=False, max_episode_steps=500, port=11311):
        super(VelodyneEnv, self).__init__()
        
        # Default configuration
        self.config = config or {}
        self.environment_dim = self.config.get('environment_dim', 20)
        self.launchfile = self.config.get('launchfile', 'velodyne_world.launch')
        self.max_episode_steps = max_episode_steps
        self.joy_control = joy_control
        
        # 添加目标高度常量
        self.TARGET_HEIGHT = GOAL_REACHED_Z  # 0.35
        
        # Initialize CSV file for action logging
        # self.action_csv_file = f'action_log_{self}.csv'
        # with open(self.action_csv_file, 'w', newline='') as csvfile:
        #     writer = csv.writer(csvfile)
        #     writer.writerow(['timestamp', 'linear_x', 'angular_z', 'updown_cmd', 'clamp_cmd'])
        
        # Set environment-specific ports
        self.port = port
        os.environ['ROS_MASTER_URI'] = f'http://localhost:{self.port}'
        os.environ['GAZEBO_MASTER_URI'] = f'http://localhost:{self.port + 10}'
        
        # State variables
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_z = 0.0
        self.odom_yaw = 0.0
        self.cotton_x = 0.0
        self.cotton_y = 0.0
        self.cotton_z = 0.0
        self.cotton_yaw = 0.0
        # 添加cotton初始位置记录
        self.cotton_initial_x = 0.0
        self.cotton_initial_y = 0.0
        self.cotton_initial_z = 0.0  # 添加初始高度记录
        self.arm_width = 0.0
        self.arm_height = 0.0
        self.grip_force = 0.0
        self.lift_force = 0.0
        self.velodyne_data = np.ones(self.environment_dim) * 20
        self.last_odom = None
        self.last_model_states = None
        self.last_joint_states = None
        self.last_action = np.array([0.0, 0.0, 0.0, 0.0])  # 初始化last_action
        self.last_collision = False

        self.cotton_fixed_pose = {'x': 13.5,'y': 7.0,'z': 0.0,'roll': 0.0,'pitch': 0.0,'yaw': 90.0}
        
        # Robot state setup
        self.set_self_state = ModelState()
        self.set_self_state.model_name = "r1"
        self.set_self_state.pose.position.x = 0.0
        self.set_self_state.pose.position.y = 0.0
        self.set_self_state.pose.position.z = 0.0
        self.set_self_state.pose.orientation.x = 0.0
        self.set_self_state.pose.orientation.y = 0.0
        self.set_self_state.pose.orientation.z = 0.0
        self.set_self_state.pose.orientation.w = 1.0
        
        # Laser scan angle segments
        self.gaps = [[-np.pi / 2 - 0.03, -np.pi / 2 + np.pi / self.environment_dim]]
        for m in range(self.environment_dim - 1):
            self.gaps.append([self.gaps[m][1], self.gaps[m][1] + np.pi / self.environment_dim])
        self.gaps[-1][-1] += 0.03
        
        # 4D Action space: [linear_vel, angular_vel, updown_cmd, clamp_cmd]
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0, -1.0]),
            high=np.array([1.0, 1.0, 1.0, 1.0]),
            dtype=np.float32
        )
        
        # 修改观测空间: lidar_data + 相对位置(Δx,Δy,Δyaw) + arm_state(width,height_deviation) + cotton_info(距离,高度变化) + action(4维)
        # lidar(20) + relative_pos(3) + arm_state(2) + cotton_info(2) + action(4) = 31维
        obs_dim = self.environment_dim + 3 + 2 + 2 + 4  # 20 + 3 + 2 + 2 + 4 = 31
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32
        )
        
        # Training statistics
        self.episode_steps = 0
        self.episode_reward = 0
        self.total_episodes = 0
        self.successful_episodes = 0
        self.collision_episodes = 0
        
        # Start simulation
        self._launch_simulation()

    def _launch_simulation(self):
        """Launch Gazebo simulation environment"""
        try:
            self._setup_ros_communication()
            # 添加超时和键盘中断处理
            max_wait_time = 15  # 最大等待时间（秒）
            interval_time = 10
            wait_start_time = time.time()
            spend_time = 0  # 初始化spend_time变量
            try:
                while self.last_odom is None or self.last_model_states is None or self.last_joint_states is None:
                    # 检查超时
                    elapsed_time = time.time() - wait_start_time
                    spend_time += 1
                    if spend_time % interval_time == 0:
                        print(f"Waiting for environment {self.port} messages (odom, model_states, joint_states)... ({elapsed_time:.1f}s)")
                    if elapsed_time > max_wait_time:
                        raise TimeoutError(f"Environment {self.port} initialization timeout after {max_wait_time} seconds")
                    rospy.wait_for_service("/gazebo/pause_physics")
                    
            except KeyboardInterrupt:
                print(f"\nEnvironment {self.port} initialization interrupted by user")
                raise KeyboardInterrupt("Environment initialization cancelled by user")
            print(f"Environment {self.port} Gazebo simulation started successfully!")
        except Exception as e:
            print(f"Failed to start simulation for environment {self.port}: {e}")
            raise
    
    def _setup_ros_communication(self):
        """Setup ROS communication"""
        try:
            if not rospy.get_node_uri():
                rospy.init_node(f'gazebo_env_{self.port}', anonymous=True)
        except Exception:
            try:
                rospy.init_node(f'gazebo_env_{self.port}', anonymous=True)
            except Exception as e:
                print(f"Environment {self.port} ROS node initialization failed: {e}")
                raise
        
        # ROS publishers and subscribers
        self.vel_pub = rospy.Publisher("/r1/cmd_vel", Twist, queue_size=1)
        self.updown_cmd_pub = rospy.Publisher("/updown_cmd", Float64, queue_size=10)
        self.clamp_cmd_pub = rospy.Publisher("/clamp_cmd", Float64, queue_size=10)
        self.set_state = rospy.Publisher("gazebo/set_model_state", ModelState, queue_size=10)
        self.unpause = rospy.ServiceProxy("/gazebo/unpause_physics", Empty)
        self.pause = rospy.ServiceProxy("/gazebo/pause_physics", Empty)
        self.reset_proxy = rospy.ServiceProxy("/gazebo/reset_world", Empty)
        self.publisher = rospy.Publisher("goal_point", MarkerArray, queue_size=3)
        self.publisher2 = rospy.Publisher("linear_velocity", MarkerArray, queue_size=1)
        self.publisher3 = rospy.Publisher("angular_velocity", MarkerArray, queue_size=1)
        self.laser_sub = rospy.Subscriber("/r1/front_laser/scan", LaserScan, self.laser_callback, queue_size=1)
        self.odom = rospy.Subscriber("/r1/odom", Odometry, self.odom_callback, queue_size=1)
        self.model_states = rospy.Subscriber("/gazebo/model_states", ModelStates, self.model_states_callback, queue_size=1)
        self.joint_states = rospy.Subscriber("/r1/joint_states", JointState, self.joint_states_callback, queue_size=1)
    
    #     # timer:
    #     self.timer = rospy.Timer(rospy.Duration(0.02), self.timer_callback)

    # def timer_callback(self, event):
    #     """Timer callback to publish actions"""
    #     if self.last_action is not None:
    #         self.vel_pub.publish(self.last_action)

    def laser_callback(self, scan):
        """Laser scan callback"""
        self.velodyne_data = np.ones(self.environment_dim) * 20
        ranges = np.array(scan.ranges)
        angle_min = scan.angle_min
        angle_increment = scan.angle_increment
        
        for i, dist in enumerate(ranges):
            if not np.isnan(dist) and not np.isinf(dist):
                beta = angle_min + i * angle_increment
                for j in range(len(self.gaps)):
                    if self.gaps[j][0] <= beta < self.gaps[j][1]:
                        self.velodyne_data[j] = min(self.velodyne_data[j], dist)
                        break
    
    def odom_callback(self, od_data):
        """Odometry callback"""
        self.last_odom = od_data
        self.odom_x = od_data.pose.pose.position.x
        self.odom_y = od_data.pose.pose.position.y
        self.odom_z = od_data.pose.pose.position.z
        quaternion = Quaternion(
            od_data.pose.pose.orientation.w,
            od_data.pose.pose.orientation.x,
            od_data.pose.pose.orientation.y,
            od_data.pose.pose.orientation.z
        )
        euler = quaternion.to_euler(degrees=False)
        self.odom_yaw = round(euler[2], 4)
    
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
    
    def joint_states_callback(self, data):
        """Joint states callback to get arm width and height with data persistence"""
        self.last_joint_states = data
        joint_dict = dict(zip(data.name, data.position))
        
        # 定义需要获取的关节名称（确保与实际名称一致）
        required_joints = [
            "base_link_to_fork_left_horizontal",
            "base_link_to_fork_right_horizontal",
            "fork_left_horizontal_to_fork_left_vertical",
            "fork_right_horizontal_to_fork_right_vertical"
        ]
        
        # 检查是否有缺失的关节数据
        missing_joints = [joint for joint in required_joints if joint not in joint_dict]
        if missing_joints:
            # 记录警告日志，便于排查问题
            import logging
            logging.warning(f"Missing joint states: {missing_joints} - using last valid values")
            # 如果是首次运行且无缓存值，使用0初始化（仅首次）
            if not hasattr(self, '_last_valid_joints'):
                self._last_valid_joints = {joint: 0.0 for joint in required_joints}
            joints = self._last_valid_joints
        else:
            # 缓存当前有效值
            self._last_valid_joints = {joint: joint_dict[joint] for joint in required_joints}
            joints = self._last_valid_joints
        
        # 计算最终结果
        self.arm_width = (joints["base_link_to_fork_left_horizontal"] - 
                        joints["base_link_to_fork_right_horizontal"]) / 2.0
        self.arm_height = (joints["fork_left_horizontal_to_fork_left_vertical"] + 
                        joints["fork_right_horizontal_to_fork_right_vertical"]) / 2.0
        
        # 处理力数据（新增严格检查逻辑）
        effort_dict = dict(zip(data.name, data.effort))
        required_force_joints = [
            "base_link_to_fork_left_horizontal",
            "base_link_to_fork_right_horizontal",
            "fork_left_horizontal_to_fork_left_vertical",
            "fork_right_horizontal_to_fork_right_vertical"
        ]

        missing_force_joints = [j for j in required_force_joints if j not in effort_dict]
        if missing_force_joints:
            import logging
            logging.warning(f"Missing force joints: {missing_force_joints} - using last valid forces")
            # 初始化缓存（若首次运行且缺失，可根据实际场景设为合理初始值，如0）
            if not hasattr(self, '_last_valid_forces'):
                self._last_valid_forces = {j: 0.0 for j in required_force_joints}
            # 沿用上次有效值
            left_force = self._last_valid_forces["base_link_to_fork_left_horizontal"]
            right_force = self._last_valid_forces["base_link_to_fork_right_horizontal"]
            lift_left_force = self._last_valid_forces["fork_left_horizontal_to_fork_left_vertical"]
            lift_right_force = self._last_valid_forces["fork_right_horizontal_to_fork_right_vertical"]
        else:
            # 缓存当前有效值
            self._last_valid_forces = {
                "base_link_to_fork_left_horizontal": effort_dict["base_link_to_fork_left_horizontal"],
                "base_link_to_fork_right_horizontal": effort_dict["base_link_to_fork_right_horizontal"],
                "fork_left_horizontal_to_fork_left_vertical": effort_dict["fork_left_horizontal_to_fork_left_vertical"],
                "fork_right_horizontal_to_fork_right_vertical": effort_dict["fork_right_horizontal_to_fork_right_vertical"]
            }
            left_force = self._last_valid_forces["base_link_to_fork_left_horizontal"]
            right_force = self._last_valid_forces["base_link_to_fork_right_horizontal"]
            lift_left_force = self._last_valid_forces["fork_left_horizontal_to_fork_left_vertical"]
            lift_right_force = self._last_valid_forces["fork_right_horizontal_to_fork_right_vertical"]
        # 计算夹抱力
        self.grip_force = (abs(left_force) + abs(right_force)) / 2.0
        # 计算升降力
        self.lift_force = (abs(lift_left_force) + abs(lift_right_force)) / 2.0

    
    def reset(self, seed=None, options=None):
        """Reset environment"""
        super().reset(seed=seed)
        
        # ===== 完整的缓存清理机制 =====
        # 1. 清理所有状态变量缓存
        self.velodyne_data = np.ones(self.environment_dim) * 20
        self.arm_width = 0.0
        self.arm_height = 0.0
        self.grip_force = 0.0
        self.lift_force = 0.0
        
        # 2. 重置last_action为零向量
        self.last_action = np.array([0.0, 0.0, 0.0, 0.0])
        
        # 3. 清理ROS话题缓存
        if hasattr(self, '_last_valid_joints'):
            del self._last_valid_joints
        if hasattr(self, '_last_valid_forces'):
            del self._last_valid_forces
            
        # 4. 重置碰撞状态和其他episode相关变量
        self.last_collision = False
        
        # 5. 重置episode统计
        self.episode_steps = 0
        self.episode_reward = 0
        
        rospy.wait_for_service("/gazebo/reset_world")
        try:
            self.reset_proxy()
        except rospy.ServiceException as e:
            print("/gazebo/reset_simulation service call failed")
        # Reset robot state
        object_state = self.set_self_state
        x = 5.0
        y = -0.5
        z = 0.0
        yaw = 0.0
        position_ok = False
        while not position_ok:
            position_ok = True  # Assuming utils.check_pos(x, y) if needed
        object_state.pose.position.x = x
        object_state.pose.position.y = y
        object_state.pose.position.z = z
        quaternion = Quaternion.from_euler(0.0, 0.0, np.radians(yaw))
        object_state.pose.orientation.x = quaternion.x
        object_state.pose.orientation.y = quaternion.y
        object_state.pose.orientation.z = quaternion.z
        object_state.pose.orientation.w = quaternion.w
        
        # 重置 cotton 位置
        set_self_state = ModelState()
        set_self_state.model_name = "cotton"
        set_self_state.pose.position.x = self.cotton_fixed_pose['x']
        set_self_state.pose.position.y = self.cotton_fixed_pose['y']
        set_self_state.pose.position.z = self.cotton_fixed_pose['z']
        quaternion = Quaternion.from_euler(0.0, 0.0, np.radians(90))
        set_self_state.pose.orientation.x = quaternion.x
        set_self_state.pose.orientation.y = quaternion.y
        set_self_state.pose.orientation.z = quaternion.z
        set_self_state.pose.orientation.w = quaternion.w

        self.odom_x = x
        self.odom_y = y
        self.odom_z = z
        self.odom_yaw = yaw
        
        # 记录cotton的初始位置
        self.cotton_initial_x = self.cotton_fixed_pose['x']
        self.cotton_initial_y = self.cotton_fixed_pose['y']
        self.cotton_initial_z = self.cotton_fixed_pose['z']  # 记录初始高度
        
        self.change_goal()

        rospy.wait_for_service("/gazebo/unpause_physics")
        try:
            self.unpause()
        except (rospy.ServiceException) as e:
            print("/gazebo/unpause_physics service call failed")

        vel_cmd = Twist()
        vel_cmd.linear.x = 0.0
        vel_cmd.angular.z = 0.0
        updown_cmd = Float64()
        updown_cmd.data = 0.0
        clamp_cmd = Float64()
        clamp_cmd.data = 0.0

        # self._clear_ros_topic_cache()
        self._clear_ros_topic_cache_optimized()

        # 发布重置命令并等待物理仿真稳定
        for i in range(20):
            self.clamp_cmd_pub.publish(clamp_cmd)
            self.updown_cmd_pub.publish(updown_cmd)
            self.vel_pub.publish(vel_cmd)
            self.publish_markers([0.0, 0.0, 0.0, 0.0])
            self.set_state.publish(set_self_state)
            self.set_state.publish(object_state)
            rospy.sleep(0.02)

        rospy.wait_for_service("/gazebo/pause_physics")
        try:
            self.pause()
        except (rospy.ServiceException) as e:
            print("/gazebo/pause_physics service call failed")
        print("Environment reset completed with cache cleanup")

        state = self._get_state()
        return self._process_state(state), {}
    
    def _clear_ros_topic_cache_optimized(self):
        try:
            # 直接使用已有的发布器发送零速度命令
            if hasattr(self, 'vel_pub') and self.vel_pub:
                zero_twist = Twist()
                self.vel_pub.publish(zero_twist)
                rospy.sleep(0.1)  # 短暂等待确保消息发送
            
            # 可选：如果确实需要重载控制器，使用rospy.ServiceProxy
            # 但通常直接发布零速度命令就足够了
            
        except Exception as e:
            rospy.logwarn(f"优化的ROS话题缓存清理失败: {e}")
    
    def _clear_ros_topic_cache(self):
        """清理ROS话题缓存和重置differential_drive_controller"""
        try:
            import subprocess
            # 清理cmd_vel话题的缓存
            subprocess.run(['rostopic', 'pub', '-1', '/cmd_vel', 'geometry_msgs/Twist', 
                          '{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}'], 
                         capture_output=True, timeout=5)
            # 重置differential_drive_controller
            subprocess.run(['rosservice', 'call', '/r1/controller_manager/reload_controller_libraries', '{}'], 
                         capture_output=True, timeout=5)
            
            rospy.loginfo("ROS话题缓存已清理")
        except Exception as e:
            rospy.logwarn(f"清理ROS话题缓存失败: {e}")
    
    def _get_state(self):
        """Get current state with relative positioning, cotton information and last action"""
        laser_state = self.velodyne_data.copy()
        
        # 计算相对位置关系 (棉包相对于车辆的位置)
        delta_x = self.cotton_x - self.odom_x
        delta_y = self.cotton_y - self.odom_y
        delta_yaw = self.cotton_yaw - self.odom_yaw
        
        # 归一化角度差到 [-π, π]
        while delta_yaw > np.pi:
            delta_yaw -= 2 * np.pi
        while delta_yaw < -np.pi:
            delta_yaw += 2 * np.pi
            
        relative_state = [delta_x, delta_y, delta_yaw]
        
        # 机械臂状态: width 和 height_deviation
        height_deviation = self.arm_height - self.cotton_z
        arm_state = [self.arm_width, height_deviation]
        
        # 棉包信息
        # 1. 棉包与车辆之间的距离
        cotton_distance = np.sqrt((self.cotton_x - self.odom_x)**2 + (self.cotton_y - self.odom_y)**2)
        
        # 2. 棉包高度变化 (当前高度相对于初始高度的变化)
        cotton_height_change = self.cotton_z - self.cotton_initial_z
        
        cotton_info = [cotton_distance, cotton_height_change]
        
        # 添加上一步的动作
        action_state = self.last_action.copy()
        
        return np.concatenate([laser_state, relative_state, arm_state, cotton_info, action_state])
    
    def step(self, action):
        """Execute action"""
        self.episode_steps += 1
        target = False
        self.last_collision = False
        cotton_moved_too_far = False
        
        action = np.clip(action, self.action_space.low, self.action_space.high)
        
        # Publish actions - 需要将-1到1的范围映射到实际控制范围
        vel_cmd = Twist()
        # linear_x: -1到1映射到0到1 (只允许前进)
        vel_cmd.linear.x = action[0]  # [-1, 1]
        vel_cmd.angular.z = action[1]  # 保持-1到1的范围
        self.vel_pub.publish(vel_cmd)
        
        updown_cmd = Float64()
        updown_cmd.data = action[2]  # 保持-1到1的范围
        self.updown_cmd_pub.publish(updown_cmd)
        
        clamp_cmd = Float64()
        clamp_cmd.data = action[3]  # 保持-1到1的范围
        self.clamp_cmd_pub.publish(clamp_cmd)
        # # 记录action和时间戳:
        # timestamp = rospy.Time.now().to_sec()
        # with open(self.action_csv_file, 'a', newline='') as csvfile:
        #     writer = csv.writer(csvfile)
        #     writer.writerow([timestamp, action[0], action[1], action[2], action[3]])
        self.publish_markers(action)
        
        # 仿真时间-真实时间等等...
        rospy.wait_for_service("/gazebo/unpause_physics")
        try:
            self.unpause()
        except (rospy.ServiceException) as e:
            print("/gazebo/unpause_physics service call failed")
        # propagate state for TIME_DELTA seconds
        rospy.sleep(TIME_DELTA)
        rospy.wait_for_service("/gazebo/pause_physics")
        try:
            pass
            self.pause()
        except (rospy.ServiceException) as e:
            print("/gazebo/pause_physics service call failed")
        
        done, collision, min_laser = self.observe_collision(self.velodyne_data)
        self.last_collision = collision
        
        state = self._get_state()

        # 保存当前动作作为下一步状态的一部分
        self.last_action = action.copy()

        # 检查cotton位置变化是否超过1m
        cotton_x_change = abs(self.cotton_x - self.cotton_initial_x)
        cotton_y_change = abs(self.cotton_y - self.cotton_initial_y)
        if cotton_x_change > 1.0 or cotton_y_change > 1.0:
            cotton_moved_too_far = True
            done = True
        
        # Check if goal is reached (cotton z-height)
        if abs(self.cotton_z - GOAL_REACHED_Z) < 0.05:
            target = True
            done = True
        
        if self.episode_steps >= self.max_episode_steps:
            done = True
        
        reward = self.get_reward(target, collision, cotton_moved_too_far, action, min_laser, self.cotton_z)
        self.episode_reward += reward
        
        if done:
            self.total_episodes += 1
            if target:
                self.successful_episodes += 1
            elif collision:
                self.collision_episodes += 1
        
        info = {
            'target_reached': target,
            'episode_steps': self.episode_steps,
            'episode_reward': self.episode_reward,
            'success_rate': self.successful_episodes / max(1, self.total_episodes),
            'collision_rate': self.collision_episodes / max(1, self.total_episodes),
            'cotton_z': self.cotton_z,
            'cotton_moved_too_far': cotton_moved_too_far,
            'min_laser_distance': min(self.velodyne_data),
            'worker_index': self.port,
            'instance_index': self.port
        }
        
        return self._process_state(state), reward, done, False, info
    
    def _process_state(self, state):
        """Process state data"""
        state = np.array(state, dtype=np.float32)
        laser_data = state[:self.environment_dim]
        laser_data = np.clip(laser_data / 20.0, 0.0, 1.0)
        other_state = state[self.environment_dim:]
        processed_state = np.concatenate([laser_data, other_state])
        return processed_state
    
    def change_goal(self):
        """Set target z-height for cotton object"""
        self.target_z = GOAL_REACHED_Z
    
    def publish_markers(self, action):
        """Publish visualization markers"""
        markerArray = MarkerArray()
        marker = Marker()
        marker.header.frame_id = "odom"
        marker.type = marker.CYLINDER
        marker.action = marker.ADD
        marker.scale.x = 0.1
        marker.scale.y = 0.1
        marker.scale.z = 0.01
        marker.color.a = 1.0
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.pose.orientation.w = 1.0
        marker.pose.position.x = self.cotton_x
        marker.pose.position.y = self.cotton_y
        marker.pose.position.z = self.target_z
        markerArray.markers.append(marker)
        self.publisher.publish(markerArray)
    
    @staticmethod
    def observe_collision(laser_data):
        """Detect collision from laser data"""
        min_laser = min(laser_data)
        if min_laser < COLLISION_DIST:
            return True, True, min_laser
        return False, False, min_laser
    
    def get_reward(self, target, collision, cotton_moved_too_far, action, min_laser, cotton_z):
        """Calculate reward"""
        if target:
            return 100.0
        elif collision:
            return -100.0
        elif cotton_moved_too_far:
            return -100.0
        else:
            time_penalty = -0.1
            laser_penalty = -max(0, (1.5 - min_laser) * 0.5)
            # 动作平滑性惩罚（减少剧烈转向）
            action_penalty = -abs(action[1]) * 0.1
            total_reward = time_penalty + laser_penalty + action_penalty
            return total_reward
    
    
    def close(self):
        """彻底关闭环境并清理所有资源"""
        print(f"正在彻底关闭环境 {self.port}...")
        
        try:
            # 1. 停止机器人运动 - 发送完全停止命令
            vel_cmd = Twist()
            vel_cmd.linear.x = 0.0
            vel_cmd.linear.y = 0.0
            vel_cmd.linear.z = 0.0
            vel_cmd.angular.x = 0.0
            vel_cmd.angular.y = 0.0
            vel_cmd.angular.z = 0.0
            
            updown_cmd = Float64()
            updown_cmd.data = 0.0
            clamp_cmd = Float64()
            clamp_cmd.data = 0.0
            
            # 发送停止命令多次确保生效
            for _ in range(10):
                if hasattr(self, 'vel_pub') and self.vel_pub:
                    self.vel_pub.publish(vel_cmd)
                if hasattr(self, 'updown_cmd_pub') and self.updown_cmd_pub:
                    self.updown_cmd_pub.publish(updown_cmd)
                if hasattr(self, 'clamp_cmd_pub') and self.clamp_cmd_pub:
                    self.clamp_cmd_pub.publish(clamp_cmd)
                rospy.sleep(0.05)
            
            print(f"环境 {self.port} 机器人运动已完全停止")
            
        except Exception as e:
            print(f"停止机器人运动时出错: {e}")
        
        try:
            # 2. 清理话题缓存
            self._clear_topic_cache()
            
        except Exception as e:
            print(f"清理话题缓存时出错: {e}")
        
        try:
            # 3. 注销所有发布器
            publishers = ['vel_pub', 'updown_cmd_pub', 'clamp_cmd_pub', 'set_state', 
                         'publisher', 'publisher2', 'publisher3']
            for pub_name in publishers:
                if hasattr(self, pub_name):
                    pub = getattr(self, pub_name)
                    if pub:
                        pub.unregister()
                        print(f"已注销发布器: {pub_name}")
                        # 清空引用
                        setattr(self, pub_name, None)
            
        except Exception as e:
            print(f"注销发布器时出错: {e}")
        
        try:
            # 4. 注销所有订阅器
            subscribers = ['laser_sub', 'odom', 'model_states', 'joint_states']
            for sub_name in subscribers:
                if hasattr(self, sub_name):
                    sub = getattr(self, sub_name)
                    if sub:
                        sub.unregister()
                        print(f"已注销订阅器: {sub_name}")
                        # 清空引用
                        setattr(self, sub_name, None)
            
        except Exception as e:
            print(f"注销订阅器时出错: {e}")
        
        try:
            # 5. 关闭服务代理
            services = ['unpause', 'pause', 'reset_proxy']
            for srv_name in services:
                if hasattr(self, srv_name):
                    delattr(self, srv_name)
            
        except Exception as e:
            print(f"关闭服务代理时出错: {e}")
        
        try:
            # 6. 重置环境状态变量
            self._reset_environment_state()
            
        except Exception as e:
            print(f"重置环境状态时出错: {e}")
        
        # 7. 等待清理完成
        rospy.sleep(0.5)
        print(f"环境 {self.port} 已彻底关闭")
    
    def _clear_topic_cache(self):
        """清理话题缓存"""
        try:
            # 清空数据缓存
            self.velodyne_data = [3.5] * self.environment_dim
            self.last_odom = None
            self.last_action = np.zeros(4)
            
            # 强制发布一次清零命令
            if hasattr(self, 'vel_pub') and self.vel_pub:
                zero_twist = Twist()
                self.vel_pub.publish(zero_twist)
            
            print(f"环境 {self.port} 话题缓存已清理")
            
        except Exception as e:
            print(f"清理话题缓存失败: {e}")
    
    def _reset_environment_state(self):
        """重置环境状态变量"""
        try:
            # 重置统计变量
            self.episode_steps = 0
            self.episode_reward = 0.0
            self.last_collision = False
            
            # 重置位置变量
            self.cotton_x = 0.0
            self.cotton_y = 0.0
            self.cotton_z = 0.0
            self.cotton_initial_x = 0.0
            self.cotton_initial_y = 0.0
            
            # 重置动作
            self.last_action = np.zeros(4)
            
            print(f"环境 {self.port} 状态变量已重置")
            
        except Exception as e:
            print(f"重置环境状态失败: {e}")