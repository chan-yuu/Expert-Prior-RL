#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS-Gazebo环境BC模型测试脚本
修复了numpy和TensorFlow版本兼容性问题
"""

import os
import sys
from time import time
import warnings

# 设置环境变量（必须在导入numpy和tensorflow之前）
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

# 抑制警告
warnings.filterwarnings('ignore')

def safe_import_tensorflow():
    """安全导入TensorFlow"""
    try:
        # 尝试导入TensorFlow
        import tensorflow as tf
        import tensorflow_probability as tfp
        from tensorflow.keras.models import load_model
        
        # 设置TensorFlow配置
        tf.config.set_visible_devices([], 'GPU')
        tf.get_logger().setLevel('ERROR')
        
        print(f"TensorFlow版本: {tf.__version__}")
        return tf, tfp, load_model
    except ImportError as e:
        print(f"TensorFlow导入失败: {e}")
        print("可能的解决方案:")
        print("1. 重新安装numpy: pip install numpy --upgrade")
        print("2. 重新安装tensorflow: pip install tensorflow --upgrade")
        print("3. 检查Python环境兼容性")
        sys.exit(1)
    except Exception as e:
        print(f"TensorFlow配置失败: {e}")
        sys.exit(1)

# 安全导入TensorFlow
tf, tfp, load_model = safe_import_tensorflow()

# 导入其他依赖
try:
    import numpy as np
    import csv
    import glob
    import gym
    import pandas as pd
    import argparse
    import rospy
    import json
except ImportError as e:
    print(f"导入其他依赖失败: {e}")
    sys.exit(1)

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.velodyne_env import VelodyneEnv

#### Environment specs for ROS-Gazebo ####
ACTION_SPACE = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,))  # ROS环境4维动作空间
OBSERVATION_SPACE = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(31,))  # ROS环境31维状态空间

#### Testing ####
parser = argparse.ArgumentParser()
parser.add_argument("algo", help="algorithm to test (should be 'bc' for this ROS version)")
parser.add_argument("scenario", help="scenario to test (e.g., 'cotton_picking')")
parser.add_argument('model_path', help='path to the trained BC ensemble models directory')
parser.add_argument('--episodes', type=int, default=50, help='number of test episodes')
parser.add_argument('--max_steps', type=int, default=500, help='maximum steps per episode')
args = parser.parse_args()

# 验证算法类型
if args.algo != 'bc':
    raise ValueError("This ROS test script only supports 'bc' algorithm")

# 初始化ROS节点
rospy.init_node('ros_bc_tester', anonymous=True)
print("ROS节点初始化完成")

# 创建ROS-Gazebo环境
env_config = {
    'environment_dim': 20,
    'launchfile': 'velodyne_world.launch'
}
env = VelodyneEnv(config=env_config, joy_control=False, max_episode_steps=args.max_steps)
env.observation_space = OBSERVATION_SPACE
env.action_space = ACTION_SPACE

print(f"环境创建完成:")
print(f"状态空间: {env.observation_space.shape}")
print(f"动作空间: {env.action_space.shape}")

# 加载BC集成模型
print(f"从 {args.model_path} 加载BC集成模型...")
model_files = glob.glob(os.path.join(args.model_path, '*.h5'))
if not model_files:
    raise FileNotFoundError(f"在 {args.model_path} 中未找到.h5模型文件")

actor_ensemble = []
for model_file in sorted(model_files):
    try:
        model = load_model(model_file)
        actor_ensemble.append(model)
        print(f"已加载模型: {os.path.basename(model_file)}")
    except Exception as e:
        print(f"加载模型 {model_file} 失败: {e}")
        continue

if not actor_ensemble:
    raise RuntimeError("没有成功加载任何模型")

print(f"成功加载 {len(actor_ensemble)} 个集成模型")

# 加载训练信息（如果存在）
training_info_path = os.path.join(args.model_path, 'training_info.json')
if os.path.exists(training_info_path):
    with open(training_info_path, 'r') as f:
        training_info = json.load(f)
    print(f"训练信息: {training_info}")

# 定义BC策略类
class BCPolicy:
    def __init__(self, ensemble_models):
        self.ensemble = ensemble_models
        print(f"BC策略初始化完成，集成模型数量: {len(self.ensemble)}")
        
    def act(self, obs):
        """使用集成模型预测动作"""
        obs = np.expand_dims(obs, axis=0)
        
        means = []
        variances = []
        
        # 对每个集成模型进行预测
        for model in self.ensemble:
            mean, std = model(obs)
            std += 0.1  # 添加最小标准差
            means.append(mean)
            variances.append(tf.square(std))
        
        # 计算集成预测
        mixture_mean = tf.reduce_mean(means, axis=0)
        mixture_var = tf.reduce_mean(variances + tf.square(means), axis=0) - tf.square(mixture_mean)
        
        # 创建动作分布并采样
        action_dist = tfp.distributions.MultivariateNormalDiag(
            loc=mixture_mean, 
            scale_diag=tf.sqrt(mixture_var)
        )
        action = action_dist.mean()
        
        # 限制动作范围到[-1, 1]
        action = tf.clip_by_value(action, -1.0, 1.0)
        
        return action.numpy()[0]

# 创建策略
policy = BCPolicy(actor_ensemble)

# 创建测试结果目录
result_dir = f'./test_results_ros/{args.scenario}/{args.algo}'
if not os.path.exists(result_dir):
    os.makedirs(result_dir)

# 创建测试日志文件
log_file = os.path.join(result_dir, 'test_log.csv')
with open(log_file, 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow([
        'Episode', 'Success', 'Target_Reached', 'Collision', 'Steps', 
        'Episode_Time', 'Total_Reward', 'Final_Cotton_Height', 
        'Min_Distance', 'Action_Mean', 'Action_Std'
    ])

print(f"\n开始测试 {args.episodes} 个回合...")
print(f"最大步数: {args.max_steps}")
print(f"结果将保存到: {log_file}")

# 测试统计
success_count = 0
target_reached_count = 0
collision_count = 0
episode_times = []
episode_steps = []
total_rewards = []

# 开始测试
for episode in range(args.episodes):
    print(f"\n进度: {episode+1}/{args.episodes}")
    
    # 重置环境
    start_time = time()
    observation, _ = env.reset()
    
    step_count = 0
    total_reward = 0.0
    done = False
    success = False
    target_reached = False
    collision = False
    min_distance = float('inf')
    actions_taken = []
    
    while not done and step_count < args.max_steps:
        # 策略预测动作
        action = policy.act(observation)
        actions_taken.append(action.copy())
        
        # 执行动作
        next_observation, reward, done, truncated, info = env.step(action)
        
        total_reward += reward
        step_count += 1
        
        # 更新统计信息
        if 'cotton_distance' in info:
            min_distance = min(min_distance, info['cotton_distance'])
        
        # 检查终止条件
        if info.get('target_reached', False):
            target_reached = True
            success = True
            print(f"✅ 任务成功完成！步数: {step_count}")
            break
        
        if info.get('collision', False):
            collision = True
            print(f"❌ 发生碰撞！步数: {step_count}")
            break
        
        observation = next_observation
    
    # 计算回合时间
    episode_time = time() - start_time
    
    # 更新统计
    if success:
        success_count += 1
    if target_reached:
        target_reached_count += 1
    if collision:
        collision_count += 1
    
    episode_times.append(episode_time)
    episode_steps.append(step_count)
    total_rewards.append(total_reward)
    
    # 计算动作统计
    if actions_taken:
        actions_array = np.array(actions_taken)
        action_mean = np.mean(actions_array, axis=0)
        action_std = np.std(actions_array, axis=0)
    else:
        action_mean = np.zeros(4)
        action_std = np.zeros(4)
    
    # 获取最终棉花高度
    final_cotton_height = info.get('cotton_height', 0.0)
    
    print(f"回合 {episode+1} 结果:")
    print(f"  成功: {success}, 目标达成: {target_reached}, 碰撞: {collision}")
    print(f"  步数: {step_count}, 时间: {episode_time:.2f}s, 奖励: {total_reward:.3f}")
    print(f"  最终棉花高度: {final_cotton_height:.3f}")
    
    # 记录到CSV
    with open(log_file, 'a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([
            episode + 1, success, target_reached, collision, step_count,
            episode_time, total_reward, final_cotton_height, min_distance,
            action_mean.tolist(), action_std.tolist()
        ])

# 计算最终统计结果
success_rate = success_count / args.episodes * 100
target_rate = target_reached_count / args.episodes * 100
collision_rate = collision_count / args.episodes * 100
avg_time = np.mean(episode_times)
std_time = np.std(episode_times)
avg_steps = np.mean(episode_steps)
std_steps = np.std(episode_steps)
avg_reward = np.mean(total_rewards)
std_reward = np.std(total_rewards)

# 打印最终结果
print(f"\n=== 测试结果汇总 ===") 
print(f"场景: {args.scenario}")
print(f"算法: {args.algo}")
print(f"模型路径: {args.model_path}")
print(f"测试回合数: {args.episodes}")
print(f"集成模型数: {len(actor_ensemble)}")
print(f"\n性能指标:")
print(f"成功率: {success_rate:.1f}% ({success_count}/{args.episodes})")
print(f"目标达成率: {target_rate:.1f}% ({target_reached_count}/{args.episodes})")
print(f"碰撞率: {collision_rate:.1f}% ({collision_count}/{args.episodes})")
print(f"平均完成时间: {avg_time:.2f} ± {std_time:.2f} 秒")
print(f"平均步数: {avg_steps:.1f} ± {std_steps:.1f}")
print(f"平均奖励: {avg_reward:.3f} ± {std_reward:.3f}")

# 保存汇总结果
summary_file = os.path.join(result_dir, 'test_summary.json')
summary_data = {
    'scenario': args.scenario,
    'algorithm': args.algo,
    'model_path': args.model_path,
    'test_episodes': args.episodes,
    'ensemble_size': len(actor_ensemble),
    'success_rate': success_rate,
    'target_reached_rate': target_rate,
    'collision_rate': collision_rate,
    'avg_completion_time': avg_time,
    'std_completion_time': std_time,
    'avg_steps': avg_steps,
    'std_steps': std_steps,
    'avg_reward': avg_reward,
    'std_reward': std_reward,
    'successful_episodes': success_count,
    'target_reached_episodes': target_reached_count,
    'collision_episodes': collision_count
}

with open(summary_file, 'w') as f:
    json.dump(summary_data, f, indent=2)

print(f"\n详细结果已保存到: {log_file}")
print(f"汇总结果已保存到: {summary_file}")

# 清理环境资源
if hasattr(env, 'cleanup'):
    env.cleanup()
print("\n环境资源清理完成")
print("测试完成！")
