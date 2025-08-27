#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS节点：基于规则专家系统的驾驶数据收集器

该节点使用规则专家系统控制车辆，收集成功的驾驶轨迹数据用于训练强化学习模型。
"""

import sys
import os
import numpy as np
import time
import rospy
from collections import deque
import h5py
import argparse
from datetime import datetime
import json
import signal
import subprocess
from std_srvs.srv import Empty
from geometry_msgs.msg import Twist

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.velodyne_env import VelodyneEnv
from utils.rule_expert import RuleBasedExpert

class RuleBasedDriver:
    """基于规则专家系统的驾驶控制器
    
    该类作为ROS节点的核心组件，负责：
    1. 管理Gazebo仿真环境
    2. 控制规则专家系统
    3. 收集和保存驾驶轨迹数据
    4. 处理ROS消息和服务调用
    """
    
    def __init__(self, trajectory_file=None, max_episodes=10, max_steps_per_episode=500):
        """
        初始化规则驾驶器
        
        Args:
            trajectory_file: 轨迹文件路径（可选）
            max_episodes: 最大回合数
            max_steps_per_episode: 每回合最大步数
        """
        # 检查ROS节点是否已初始化
        if not rospy.get_node_uri():
            rospy.logerr("ROS节点未初始化！请在main函数中调用rospy.init_node()")
            raise RuntimeError("ROS节点未初始化")
        
        # 创建环境
        print("正在初始化环境...")
        env_config = {
            'environment_dim': 20,
            'launchfile': 'velodyne_world.launch'
        }
        self.env = VelodyneEnv(config=env_config, joy_control=False, max_episode_steps=max_steps_per_episode)
        
        # 创建规则专家系统
        print("正在初始化规则专家系统...")
        self.expert = RuleBasedExpert(trajectory_file=trajectory_file)
        
        # 参数设置
        self.max_episodes = max_episodes
        self.max_steps_per_episode = max_steps_per_episode
        
        # 统计信息
        self.episode_rewards = []
        self.episode_steps = []
        self.success_count = 0
        self.collision_count = 0
        
        # 数据收集相关
        self.all_states = []
        self.all_actions = []
        self.first_init_state = None
        self.successful_episode_steps = []  # 只记录成功轨迹的步数
        
        # 清理标志
        self.cleanup_called = False
        
        # ROS节点状态
        self.node_running = True
        
        rospy.loginfo("规则驾驶器初始化完成！")
    
    def run_episode(self, episode_num):
        """
        运行单个回合
        
        Args:
            episode_num: 回合编号
            
        Returns:
            dict: 回合统计信息
        """
        print(f"\n=== 开始第 {episode_num + 1} 回合 ===")
        
        # 重置环境和专家系统
        state, _ = self.env.reset()
        self.expert.reset()
        
        # 保存初始状态（仅第一次）
        if self.first_init_state is None:
            self.first_init_state = state.copy()
        
        # 回合变量
        step_count = 0
        episode_reward = 0.0
        done = False
        target_reached = False
        collision_occurred = False
        
        # 存储当前回合的轨迹数据
        episode_states = []
        episode_actions = []
        
        # 主控制循环
        while not done and step_count < self.max_steps_per_episode:
            # 使用规则专家系统预测动作
            action = self.expert.control_vehicle(state)
            
            # 存储状态和动作
            episode_states.append(state.copy())
            episode_actions.append(action.copy())
            
            # 执行动作
            # loop_start = time.time()
            # start = rospy.Time.now()
            # start_ = rospy.get_time()
            next_state, reward, done, truncated, info = self.env.step(action)
            # rospy.sleep(0.1)
            # loop_end = time.time()
            # end = rospy.Time.now()
            # end_ = rospy.get_time()
            # real_interval = loop_end - loop_start
            # sim_interval = (end - start).to_sec()
            # sim2_interval = (end_ - start_)
            # 0.1 sleep
            # print(f"Step interval = {real_interval:.4f}s") #0.02
            # print(f"Simulation interval = {sim_interval:.4f}s") #0.1
            # print(f"Simulation2 interval = {sim2_interval:.4f}s") #0.1
            # 更新统计信息
            episode_reward += reward
            step_count += 1
            
            # 检查任务完成情况
            if info.get('target_reached', False):
                target_reached = True
                # 添加最后一个状态
                episode_states.append(next_state.copy())
                episode_actions.append(action.copy())
                print(f"✅ 任务成功完成！棉花已举升到目标高度")
                break
            
            if info.get('collision', False) or self.env.last_collision:
                collision_occurred = True
                print(f"❌ 发生碰撞！")
            
            if info.get('cotton_moved_too_far', False):
                print(f"⚠️  棉花移动距离过远！")
            
            # 更新状态
            state = next_state
                
        # 只有成功的轨迹才添加到数据集中
        if target_reached and episode_states:
            self.all_states.extend(episode_states)
            self.all_actions.extend(episode_actions)
            self.successful_episode_steps.append(len(episode_states))  # 记录成功轨迹的步数
            print(f"✅ 成功轨迹已收集: {len(episode_states)} 步")
            
        
        # 回合结束统计
        episode_info = {
            'episode': episode_num + 1,
            'steps': step_count,
            'reward': episode_reward,
            'target_reached': target_reached,
            'collision': collision_occurred,
            'final_expert_state': self.expert.get_state_info(),
            'trajectory_length': len(episode_states) if target_reached else 0
        }
        
        # 更新全局统计
        self.episode_rewards.append(episode_reward)
        self.episode_steps.append(step_count)
        if target_reached:
            self.success_count += 1
        if collision_occurred:
            self.collision_count += 1
        
        # 打印回合总结
        print(f"\n--- 第 {episode_num + 1} 回合结束 ---")
        print(f"步数: {step_count}, 总奖励: {episode_reward:.3f}")
        print(f"任务完成: {'是' if target_reached else '否'}")
        print(f"发生碰撞: {'是' if collision_occurred else '否'}")
        print(f"最终专家状态: {self.expert.state}")
        
        return episode_info
    
    def run_multiple_episodes(self):
        """
        运行多个回合
        
        Returns:
            list: 所有回合的统计信息
        """
        rospy.loginfo(f"开始运行 {self.max_episodes} 个回合的规则驾驶数据收集")
        rospy.loginfo(f"每回合最大步数: {self.max_steps_per_episode}")
        rospy.loginfo("只收集成功完成任务的轨迹数据")
        
        all_episodes_info = []
        
        try:
            for episode in range(self.max_episodes):
                # 检查ROS节点状态
                if rospy.is_shutdown() or not self.node_running:
                    rospy.logwarn("ROS节点已关闭，停止数据收集")
                    break
                    
                episode_info = self.run_episode(episode)
                all_episodes_info.append(episode_info)
                
                # 回合间短暂休息
                rospy.sleep(1.0)
                
        except KeyboardInterrupt:
            rospy.loginfo("用户中断，正在停止...")
        except Exception as e:
            rospy.logerr(f"运行过程中发生错误: {e}")
            import traceback
            rospy.logerr(traceback.format_exc())
        
        # 打印最终统计
        self.print_final_statistics()
        
        return all_episodes_info
    
    def print_final_statistics(self):
        """打印最终统计信息"""
        if not self.episode_rewards:
            print("没有完成的回合数据")
            return
        
        total_episodes = len(self.episode_rewards)
        avg_reward = np.mean(self.episode_rewards)
        avg_steps = np.mean(self.episode_steps)
        success_rate = self.success_count / total_episodes * 100
        collision_rate = self.collision_count / total_episodes * 100
        
        print(f"\n === 最终统计结果 ===")
        print(f"总回合数: {total_episodes}")
        print(f"平均奖励: {avg_reward:.3f} (±{np.std(self.episode_rewards):.3f})")
        print(f"平均步数: {avg_steps:.1f} (±{np.std(self.episode_steps):.1f})")
        print(f"成功率: {success_rate:.1f}% ({self.success_count}/{total_episodes})")
        print(f"碰撞率: {collision_rate:.1f}% ({self.collision_count}/{total_episodes})")
        print(f"最高奖励: {max(self.episode_rewards):.3f}")
        print(f"最低奖励: {min(self.episode_rewards):.3f}")
        print(f"\n === 数据收集统计 ===")
        print(f"收集的总步数: {len(self.all_states)}")
        print(f"成功轨迹数: {self.success_count}")
    
    def save_dataset_h5(self, output_path_h5):
        """保存数据集为 HDF5 格式，与手柄采集脚本保持一致"""
        if not self.all_states:
            print("❌ 没有收集到任何成功的轨迹数据")
            return False

        try:
            # 构造 trajectory_id：为每条成功轨迹的每一步打上轨迹编号
            trajectory_ids = []
            traj_id = 1
            for ep, steps in enumerate(self.episode_steps):
                if self.episode_rewards[ep] > 0:          # 只保留成功轨迹
                    trajectory_ids.extend([traj_id] * steps)
                    traj_id += 1

            # 写入 HDF5
            with h5py.File(output_path_h5, 'w') as f:
                f.create_dataset('observation.state',
                                data=np.array(self.all_states, dtype=np.float32),
                                dtype='float32')
                f.create_dataset('action',
                                data=np.array(self.all_actions, dtype=np.float32),
                                dtype='float32')
                f.create_dataset('trajectory_id',
                                data=np.array(trajectory_ids, dtype=np.int32),
                                dtype='int32')
                f.create_dataset('obj_init',
                                data=self.first_init_state,
                                dtype='float32')

            print(f"\n💾 HDF5 数据集已保存到: {output_path_h5}")
            print(f"观测状态形状: {np.array(self.all_states).shape}")
            print(f"动作形状: {np.array(self.all_actions).shape}")
            print(f"轨迹ID形状: {np.array(trajectory_ids).shape}")
            print(f"初始状态形状: {self.first_init_state.shape}")
            return True

        except Exception as e:
            print(f"❌ 保存 HDF5 时出错: {e}")
            return False

    def save_dataset_json(self, output_path_json):
        if not self.all_states:
            print("❌ 没有收集到任何成功的轨迹数据")
            return False

        trajectories = []
        start_idx = 0
        # 使用成功轨迹的步数列表来正确分割数据
        for traj_idx, steps in enumerate(self.successful_episode_steps):
            end_idx = start_idx + steps
            trajectories.append({
                "states":  np.array(self.all_states[start_idx:end_idx], dtype=np.float32).tolist(),
                "actions": np.array(self.all_actions[start_idx:end_idx], dtype=np.float32).tolist(),
                "trajectory_id": traj_idx + 1,   # 从 1 开始顺序编号
                "init_state": self.first_init_state.tolist(),
                "num_steps": steps
            })
            start_idx = end_idx

        json_data = {
            "trajectories": trajectories,
            "obj_init": self.first_init_state.tolist(),
            "metadata": {
                "total_trajectories": len(trajectories),
                "total_steps": sum(t["num_steps"] for t in trajectories),
                "state_dim": len(self.first_init_state),
                "action_dim": 4
            }
        }

        try:
            with open(output_path_json, 'w') as f:
                json.dump(json_data, f, indent=2)
            print(f"\n📁 JSON 数据集已保存到: {output_path_json}")
            return True
        except Exception as e:
            print(f"❌ 保存 JSON 时出错: {e}")
            return False

    def save_results(self, filename=None):
        """保存统计结果到文件"""
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"./data/rule_expert_results_{timestamp}.npz"
        
        np.savez(filename,
                episode_rewards=self.episode_rewards,
                episode_steps=self.episode_steps,
                success_count=self.success_count,
                collision_count=self.collision_count,
                total_episodes=len(self.episode_rewards))
        
        print(f"统计结果已保存到: {filename}")
    
    def cleanup(self):
        """彻底清理资源，解决differential_drive_controller状态残留问题"""
        if self.cleanup_called:
            return
        self.cleanup_called = True
        self.node_running = False
        
        rospy.loginfo("正在进行彻底清理...")
        
        try:
            # 1. 停止车辆运动并清零所有控制命令
            rospy.loginfo("停止车辆运动...")
            if hasattr(self.env, 'vel_pub') and self.env.vel_pub is not None:
                vel_cmd = Twist()
                vel_cmd.linear.x = 0.0
                vel_cmd.linear.y = 0.0
                vel_cmd.linear.z = 0.0
                vel_cmd.angular.x = 0.0
                vel_cmd.angular.y = 0.0
                vel_cmd.angular.z = 0.0
                
                # 发送停止命令多次确保生效
                for _ in range(10):
                    self.env.vel_pub.publish(vel_cmd)
                    rospy.sleep(0.05)
                
                rospy.loginfo("车辆运动已完全停止")
            
            # 2. 清理ROS话题缓存和重置differential_drive_controller
            rospy.loginfo("清理ROS话题缓存...")
            self._clear_ros_topic_cache()
            
            # 3. 重置Gazebo物理时间同步
            rospy.loginfo("重置Gazebo时间同步...")
            self._reset_gazebo_time_sync()
            
            # 4. 重置仿真状态
            rospy.loginfo("重置仿真状态...")
            self._reset_simulation_with_timeout()
            
            # 5. 关闭环境
            rospy.loginfo("关闭环境...")
            if hasattr(self.env, 'close'):
                self.env.close()
            
            # 6. 重置ROS参数和时钟
            rospy.loginfo("重置ROS参数...")
            self._reset_ros_parameters()
            
            # 7. 等待所有清理操作完成
            rospy.sleep(1.0)
            rospy.loginfo("彻底清理完成")
            
        except Exception as e:
            rospy.logerr(f"清理资源时出错: {e}")
            import traceback
            rospy.logerr(traceback.format_exc())
    
    def _clear_ros_topic_cache(self):
        """清理ROS话题缓存和重置differential_drive_controller"""
        try:
            # 清理cmd_vel话题的缓存
            import subprocess
            subprocess.run(['rostopic', 'pub', '-1', '/cmd_vel', 'geometry_msgs/Twist', 
                          '{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}'], 
                         capture_output=True, timeout=5)
            
            # 重置differential_drive_controller
            subprocess.run(['rosservice', 'call', '/controller_manager/reload_controller_libraries', '{}'], 
                         capture_output=True, timeout=5)
            
            rospy.loginfo("ROS话题缓存已清理")
        except Exception as e:
            rospy.logwarn(f"清理ROS话题缓存失败: {e}")
    
    def _reset_gazebo_time_sync(self):
        """重置Gazebo物理时间同步"""
        try:
            rospy.wait_for_service('/gazebo/unpause_physics', timeout=5)
            unpause_physics = rospy.ServiceProxy('/gazebo/unpause_physics', Empty)
            unpause_physics()
            rospy.sleep(0.5)
            
            rospy.loginfo("Gazebo时间同步已重置")
        except Exception as e:
            rospy.logwarn(f"重置Gazebo时间同步失败: {e}")
    
    def _reset_ros_parameters(self):
        """重置ROS参数和时钟"""
        try:
            rospy.sleep(0.2)
            rospy.set_param('/use_sim_time', True)
            
            # 清理ROS时钟缓存
            rospy.get_time()  # 强制更新时钟
            
            rospy.loginfo("ROS参数和时钟已重置")
        except Exception as e:
            rospy.logwarn(f"重置ROS参数失败: {e}")
    
    def _reset_simulation_with_timeout(self, timeout=10):
        """带超时的仿真重置"""
        try:
            try:
                rospy.wait_for_service('/gazebo/reset_world', timeout=5)
                reset_world = rospy.ServiceProxy('/gazebo/reset_world', Empty)
                reset_world()
                rospy.loginfo("reset_world服务调用成功")
            except Exception as e:
                rospy.logwarn(f"reset_world服务调用失败: {e}")
            
            # 短暂等待重置完成
            rospy.sleep(2.0)
            
        except rospy.ROSException as e:
            rospy.logerr(f"重置仿真服务超时或失败: {e}")
        except Exception as e:
            rospy.logerr(f"重置仿真时出错: {e}")

# 全局driver实例，用于信号处理
global_driver = None

def cleanup_on_shutdown():
    """ROS节点关闭时的清理函数"""
    rospy.loginfo("ROS节点正在关闭，执行清理操作...")
    if global_driver is not None:
        global_driver.cleanup()
    rospy.loginfo("清理操作完成")

def signal_handler(signum, frame):
    """信号处理器，处理Ctrl+C中断"""
    rospy.loginfo("接收到中断信号，正在安全退出...")
    if global_driver is not None:
        global_driver.cleanup()
    rospy.signal_shutdown("用户中断")
    sys.exit(0)

def main():
    """ROS节点主函数"""
    global global_driver
    
    # 初始化ROS节点
    rospy.init_node('rule_based_data_collector', anonymous=True, log_level=rospy.INFO)
    rospy.loginfo("规则驾驶数据收集节点已启动")
    
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # 注册ROS shutdown回调
    rospy.on_shutdown(lambda: cleanup_on_shutdown())
    
    parser = argparse.ArgumentParser(description='Collect rule-based expert dataset')
    parser.add_argument('--num_episodes', type=int, default=50, help='Number of episodes to run')
    parser.add_argument('--max_steps', type=int, default=1500, help='Maximum steps per episode')
    parser.add_argument('--output', default='rule_expert_dataset', help='Output file path')
    parser.add_argument('--trajectory_file', default='./path/two_line_trajectory.csv', help='Trajectory file path')
    args = parser.parse_args()
    
    # 创建带时间戳和回合数的数据文件夹
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    data_dir = f"./data/{timestamp}_{args.num_episodes}episodes_rule"
    os.makedirs(data_dir, exist_ok=True)
    
    # 更新输出路径
    output_path_h5 = os.path.join(data_dir, args.output + '.h5')
    output_path_json = os.path.join(data_dir, args.output + '.json')
    
    try:
        # 创建规则驾驶器
        global_driver = RuleBasedDriver(
            trajectory_file=args.trajectory_file,
            max_episodes=args.num_episodes,
            max_steps_per_episode=args.max_steps
        )
        
        rospy.loginfo(f"数据将保存到: {data_dir}")
        
        # 运行数据收集
        results = global_driver.run_multiple_episodes()
        
        # 保存数据集
        if global_driver.save_dataset_h5(output_path_h5):
            rospy.loginfo("HDF5数据集保存成功！")
        if global_driver.save_dataset_json(output_path_json):
            rospy.loginfo("JSON数据集保存成功！")
        # 保存统计结果
        stats_path = os.path.join(data_dir, 'statistics.npz')
        global_driver.save_results(stats_path)
        
        rospy.loginfo("规则驾驶数据收集完成！")
        
    except KeyboardInterrupt:
        rospy.loginfo("用户中断程序")
    except Exception as e:
        rospy.logerr(f"程序运行失败: {e}")
        import traceback
        rospy.logerr(traceback.format_exc())
    
    finally:
        # 清理资源
        if global_driver is not None:
            try:
                global_driver.cleanup()
            except Exception as e:
                rospy.logerr(f"最终清理时出错: {e}")
        
        # ROS节点将通过rospy.on_shutdown自动关闭
        rospy.loginfo("规则驾驶数据收集节点正常退出")

if __name__ == "__main__":
    main()
