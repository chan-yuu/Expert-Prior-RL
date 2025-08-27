from tf2rl.algos.sac import SAC
from tf2rl.algos.expert_prior import ExpertPrior
from tf2rl.algos.expert_prior_ros import ROSExpertPrior
from tf2rl.algos.ppo import PPO
from tf2rl.algos.gail import GAIL

from tf2rl.experiments.trainer import Trainer
from tf2rl.experiments.on_policy_trainer import OnPolicyTrainer
from tf2rl.experiments.irl_trainer import IRLTrainer

import tensorflow as tf
import gym
import numpy as np
import glob
import random
import os
import sys
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.velodyne_env import VelodyneEnv

#### Load expert trajectories for ROS environment ####
def load_expert_trajectories_ros(filepath):
    """加载ROS环境的专家轨迹数据"""
    filenames = glob.glob(filepath)
    
    trajectories = []
    for filename in filenames:
        trajectories.append(np.load(filename))
    
    obses = []
    next_obses = []
    actions = []
    
    for trajectory in trajectories:
        obs = trajectory['obs']  # ROS环境的观测数据 (31维)
        action = trajectory['act']  # ROS环境的动作数据 (4维)
        
        for i in range(obs.shape[0]-1):
            obses.append(obs[i])
            next_obses.append(obs[i+1])
            
            # ROS环境的动作处理 - 4维动作空间
            act = action[i].copy()
            
            # 添加噪声以增加数据多样性
            act[0] += random.normalvariate(0, 0.05)  # linear_x
            act[1] += random.normalvariate(0, 0.05)  # angular_z
            act[2] += random.normalvariate(0, 0.05)  # updown_cmd
            act[3] += random.normalvariate(0, 0.05)  # clamp_cmd
            
            # 限制动作范围到[-1, 1]
            act = np.clip(act, -1.0, 1.0)
            
            actions.append(act)
    
    expert_trajs = {
        'obses': np.array(obses, dtype=np.float32),
        'next_obses': np.array(next_obses, dtype=np.float32),
        'actions': np.array(actions, dtype=np.float32)
    }
    
    return expert_trajs

#### Environment specs for ROS-Gazebo ####
# ROS环境的动作空间: [linear_vel, angular_vel, updown_cmd, clamp_cmd]
ACTION_SPACE = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,))

# ROS环境的观测空间: 31维 (lidar(20) + relative_pos(3) + arm_state(2) + cotton_info(2) + action(4))
OBSERVATION_SPACE = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(31,))

# ROS环境不需要适配器，直接使用VelodyneEnv的接口
def observation_adapter_ros(env_obs):
    """ROS环境观测适配器 - 直接返回环境观测"""
    return np.array(env_obs, dtype=np.float32)

def reward_adapter_ros(env_obs, env_reward):
    """ROS环境奖励适配器 - 直接返回环境奖励"""
    return env_reward

def action_adapter_ros(model_action):
    """ROS环境动作适配器 - 直接返回模型动作"""
    return np.clip(model_action, -1.0, 1.0)

def info_adapter_ros(observation, reward, info):
    """ROS环境信息适配器"""
    return info

#### RL training for ROS environment ####
parser = Trainer.get_argument()
parser.add_argument("algo", help="algorithm to run")
parser.add_argument("scenario", help="scenario to run (cotton_picking)")
parser.add_argument("--prior", help="path to the expert prior models", default=None)
parser.add_argument("--expert_data", help="path to expert trajectory data", default="./expert_data_ros/*.npz")
parser.add_argument("--max_episode_steps", type=int, default=500, help="maximum steps per episode")
parser.add_argument("--port", type=int, default=11311, help="ROS master port")
args = parser.parse_args()

# 设置训练参数
args.max_steps = 10e4
args.save_summary_interval = 128
args.use_prioritized_rb = False
args.n_experiments = 10
args.logdir = f'./train_results_ros/{args.scenario}/{args.algo}'

# 验证场景
if args.scenario != 'cotton_picking':
    raise ValueError("ROS环境目前只支持cotton_picking场景")

# 为GAIL算法加载专家轨迹
if args.algo == 'gail':
    expert_trajs = load_expert_trajectories_ros(args.expert_data)
    print(f"加载了 {len(expert_trajs['obses'])} 个专家轨迹样本")

# 创建输出目录
os.makedirs(args.logdir, exist_ok=True)

for i in range(args.n_experiments):
    print(f'Progress: {i+1}/{args.n_experiments}')
    
    # 创建ROS环境
    env_config = {
        'environment_dim': 20,
        'launchfile': 'velodyne_world.launch'
    }
    
    env = VelodyneEnv(
        config=env_config, 
        joy_control=False, 
        max_episode_steps=args.max_episode_steps,
        port=args.port + i  # 为每个实验使用不同的端口
    )
    
    # 设置环境的观测和动作空间
    env.observation_space = OBSERVATION_SPACE
    env.action_space = ACTION_SPACE
    
    # 根据算法创建策略
    if args.algo == 'sac':
        policy = SAC(
            state_shape=OBSERVATION_SPACE.shape, 
            action_dim=ACTION_SPACE.high.size, 
            max_action=ACTION_SPACE.high[0],
            auto_alpha=True, 
            memory_capacity=int(2e4), 
            batch_size=32, 
            n_warmup=5000
        )
        trainer = Trainer(policy, env, args)
    
    elif args.algo == 'value_penalty':
        if args.prior is None:
            raise ValueError("value_penalty算法需要提供--prior参数")
        
        policy = ROSExpertPrior(
            state_shape=OBSERVATION_SPACE.shape, 
            action_dim=ACTION_SPACE.high.size, 
            max_action=ACTION_SPACE.high[0],
            prior=args.prior, 
            memory_capacity=int(2e4), 
            batch_size=32, 
            n_warmup=5000,
            lr=5e-4,
            tau=5e-3,
            alpha=0.002,
            auto_alpha=False,
            epsilon=0.8
        )
        trainer = Trainer(policy, env, args)
    
    elif args.algo == 'policy_constraint':
        if args.prior is None:
            raise ValueError("policy_constraint算法需要提供--prior参数")
        
        policy = ROSExpertPrior(
            state_shape=OBSERVATION_SPACE.shape, 
            action_dim=ACTION_SPACE.high.size, 
            max_action=ACTION_SPACE.high[0],
            prior=args.prior, 
            memory_capacity=int(2e4), 
            batch_size=32, 
            n_warmup=5000,
            lr=5e-4,
            tau=5e-3,
            alpha=0.01,
            auto_alpha=True,
            epsilon=0.8
        )
        trainer = Trainer(policy, env, args)
    
    elif args.algo == 'ppo':
        policy = PPO(
            state_shape=OBSERVATION_SPACE.shape, 
            action_dim=ACTION_SPACE.high.size, 
            max_action=ACTION_SPACE.high[0],
            batch_size=32, 
            clip_ratio=0.2, 
            n_epoch=10, 
            entropy_coef=0.01, 
            horizon=512
        )
        trainer = OnPolicyTrainer(policy, env, args)
    
    elif args.algo == 'gail':
        policy = PPO(
            state_shape=OBSERVATION_SPACE.shape, 
            action_dim=ACTION_SPACE.high.size, 
            max_action=ACTION_SPACE.high[0],
            batch_size=32, 
            clip_ratio=0.2, 
            n_epoch=10, 
            entropy_coef=0.01, 
            horizon=512
        )
        irl = GAIL(
            state_shape=env.observation_space.shape, 
            action_dim=env.action_space.high.size, 
            batch_size=32, 
            n_training=1
        )
        trainer = IRLTrainer(
            policy, env, args, irl, 
            expert_trajs["obses"], 
            expert_trajs["next_obses"], 
            expert_trajs["actions"]
        )
    
    else:
        raise NotImplementedError(f"算法 {args.algo} 尚未实现")
    
    try:
        # 开始训练
        print(f"开始训练实验 {i+1}/{args.n_experiments}")
        trainer()
        print(f"实验 {i+1} 训练完成")
        
    except KeyboardInterrupt:
        print("\n用户中断训练")
        break
    except Exception as e:
        print(f"实验 {i+1} 训练过程中出错: {e}")
    finally:
        # 关闭环境
        try:
            env.close()
            print(f"实验 {i+1} 环境已关闭")
        except Exception as e:
            print(f"关闭环境时出错: {e}")

print("所有训练实验完成")