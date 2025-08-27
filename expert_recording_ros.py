import argparse
import os
import random
import numpy as np
import rospy
import sys
import signal
from time import sleep
import matplotlib.pyplot as plt
from datetime import datetime

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.velodyne_env import VelodyneEnv
from utils.rule_expert import RuleBasedExpert
from utils.utils_ros import cleanup_on_shutdown_callback, signal_handler_callback, CleanupUtils

# 全局recorder实例，用于信号处理
global_recorder = None
# 全局清理状态标志，防止重复清理
cleaning_up = False

class ROSExpertRecorder:
    """ROS环境下的专家数据记录器"""
    
    def __init__(self, max_episode_steps=500):
        self.max_episode_steps = max_episode_steps
        
        # 创建环境
        env_config = {
            'environment_dim': 20,
            'launchfile': 'velodyne_world.launch'
        }
        self.env = VelodyneEnv(config=env_config, joy_control=False, max_episode_steps=max_episode_steps)
        
        # 创建专家系统（可选择是否使用轨迹文件）
        trajectory_file = "./path/two_line_trajectory.csv"  # CSV文件路径

        # 创建规则专家系统
        self.expert = RuleBasedExpert(trajectory_file=trajectory_file)
        
        print("ROS专家数据记录器初始化完成")
        print(f"状态空间维度: {self.env.observation_space.shape}")
        print(f"动作空间维度: {self.env.action_space.shape}")
    
    def record_episode(self, episode_num):
        """记录单个回合的专家数据"""
        print(f"\n=== 开始记录第 {episode_num + 1} 回合 ===")
        
        # 重置环境和专家系统
        state, _ = self.env.reset()
        self.expert.reset()
        
        # 存储轨迹数据
        obs_list = []
        act_list = []
        
        step_count = 0
        done = False
        target_reached = False
        
        while not done and step_count < self.max_episode_steps:
            # 检查ROS是否还在运行
            if rospy.is_shutdown():
                print("ROS已关闭，结束当前回合")
                break
                
            # 使用规则专家系统预测动作
            action = self.expert.control_vehicle(state)
            
            # 存储当前状态和动作
            obs_list.append(state.copy())
            act_list.append(action.copy())
            
            try:
                # 执行动作
                next_state, reward, done, truncated, info = self.env.step(action)
            except rospy.exceptions.ROSInterruptException:
                print("环境step中检测到ROS中断")
                break
            except Exception as e:
                if "shutdown" in str(e).lower() or "interrupt" in str(e).lower():
                    print(f"环境step中检测到关闭信号: {e}")
                    break
                else:
                    raise e
            
            # 检查任务完成情况
            if info.get('target_reached', False):
                target_reached = True
                # 添加最后一个状态
                obs_list.append(next_state.copy())
                act_list.append(action.copy())
                print(f"✅ 任务成功完成！棉花已举升到目标高度")
                break
            
            if info.get('collision', False):
                print(f"❌ 发生碰撞！")
                break
            
            # 更新状态
            state = next_state
            step_count += 1
        
        print(f"回合结束: 步数={step_count}, 成功={target_reached}")
        
        # 只返回成功的轨迹
        if target_reached and obs_list:
            return np.array(obs_list, dtype=np.float32), np.array(act_list, dtype=np.float32)
        else:
            return None, None
    
    def record_multiple_episodes(self, num_episodes, output_dir):
        """记录多个回合的专家数据"""
        print(f"开始记录 {num_episodes} 个回合的专家数据")
        
        successful_episodes = 0
        
        for episode in range(num_episodes):
            try:
                # 检查ROS是否还在运行
                if rospy.is_shutdown():
                    print("\nROS已关闭，停止记录...")
                    break
                    
                obs, act = self.record_episode(episode)
                
                if obs is not None and act is not None:
                    # 保存成功的轨迹
                    filename = os.path.join(output_dir, f'demo_{successful_episodes + 1}.npz')
                    np.savez(filename, obs=obs, act=act)
                    successful_episodes += 1
                    print(f"✅ 成功轨迹已保存: {filename}")
                
            except KeyboardInterrupt:
                print("\n用户中断，停止记录...")
                break
            except rospy.exceptions.ROSInterruptException:
                print("\nROS中断，停止记录...")
                break
            except SystemExit:
                print("\n系统退出，停止记录...")
                break
            except Exception as e:
                print(f"记录第 {episode + 1} 回合时出错: {e}")
                # 检查是否是严重错误，如果是则退出
                if "shutdown" in str(e).lower() or "interrupt" in str(e).lower():
                    print("检测到关闭信号，停止记录...")
                    break
                continue
        
        print(f"\n=== 数据记录完成 ===")
        print(f"总回合数: {num_episodes}")
        print(f"成功记录: {successful_episodes}")
        print(f"成功率: {successful_episodes/num_episodes*100:.1f}%")
        
        return successful_episodes
    
    def cleanup(self):
        """清理资源"""
        global cleaning_up
        
        # 防止重复清理
        if cleaning_up:
            return
        
        cleaning_up = True
        
        try:
            # 调用 utils_ros.py 中的清理工具
            cleanup_utils = CleanupUtils()
            cleanup_utils.cleanup(env=self.env)
            
            if hasattr(self.env, 'cleanup'):
                self.env.cleanup()
                
        except rospy.exceptions.ROSInterruptException:
            # ROS已经shutdown，忽略这个异常
            rospy.loginfo("ROS已经shutdown，跳过部分清理操作")
        except Exception as e:
            rospy.logwarn(f"清理过程中出现异常: {e}")
        finally:
            cleaning_up = False


def cleanup_on_shutdown():
    """ROS节点关闭时的清理函数"""
    global cleaning_up
    
    if cleaning_up:
        return
        
    rospy.loginfo("ROS节点正在关闭，执行清理操作...")
    if global_recorder is not None:
        try:
            global_recorder.cleanup()
        except Exception as e:
            rospy.logwarn(f"shutdown清理时出现异常: {e}")
    rospy.loginfo("清理操作完成")

def signal_handler(signum, frame):
    """信号处理器，处理Ctrl+C中断"""
    global cleaning_up
    
    if cleaning_up:
        return
        
    rospy.loginfo("接收到中断信号，正在安全退出...")
    
    try:
        if global_recorder is not None:
            global_recorder.cleanup()
    except Exception as e:
        rospy.logwarn(f"信号处理清理时出现异常: {e}")
    
    # 不直接调用 sys.exit(0)，而是设置标志让主循环退出
    rospy.signal_shutdown("用户中断")
    # 使用 os._exit 避免 SystemExit 异常传播
    os._exit(0)

def main(args, scenario, num_episodes, seed):
    """主函数"""
    global global_recorder
    
    # 初始化ROS节点
    rospy.init_node('ros_expert_recorder', anonymous=True)
    rospy.loginfo("专家数据记录节点已启动")
    
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # 注册ROS shutdown回调
    rospy.on_shutdown(lambda: cleanup_on_shutdown())
    
    # 设置随机种子
    random.seed(seed)
    np.random.seed(seed)
    
    # 创建输出目录
    output_dir = f'./expert_data/{scenario}'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 创建记录器
    recorder = ROSExpertRecorder(max_episode_steps=500)
    global_recorder = recorder
    
    try:
        # 记录数据
        successful_count = recorder.record_multiple_episodes(num_episodes, output_dir)
        
        if successful_count > 0:
            print(f"\n数据已保存到: {output_dir}")
            print(f"可用于训练的轨迹数: {successful_count}")
        else:
            print("\n警告: 没有成功记录任何轨迹！")
    
    except KeyboardInterrupt:
        print("\n用户中断，正在安全退出...")
        # KeyboardInterrupt 已经由信号处理器处理，这里不需要额外操作
    except SystemExit:
        print("\n程序正在退出...")
        # SystemExit 异常，正常退出
    except rospy.exceptions.ROSInterruptException:
        print("\nROS中断，正在安全退出...")
        # ROS中断异常，正常退出
    except Exception as e:
        print(f"记录过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 清理资源
        try:
            recorder.cleanup()
            print("资源清理完成")
        except Exception as e:
            print(f"最终清理时出现异常: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Record expert demonstrations in ROS-Gazebo environment')
    parser.add_argument('scenario', choices=['cotton_picking'], help='Scenario name')
    parser.add_argument('--samples', type=int, default=40, help='Number of episodes to record')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    args = parser.parse_args()
    
    # 设置随机种子
    if args.seed is None:
        args.seed = random.randint(0, 100)
    
    print(f"开始记录专家数据:")
    print(f"场景: {args.scenario}")
    print(f"回合数: {args.samples}")
    print(f"随机种子: {args.seed}")
    
    main(args, scenario=args.scenario, num_episodes=args.samples, seed=args.seed)