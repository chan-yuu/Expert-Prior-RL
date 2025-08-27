#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单测试ROS训练脚本的核心组件
"""

import os
import sys
import numpy as np

def test_basic_imports():
    """测试基本导入"""
    print("测试1: 基本导入")
    try:
        import gym
        print("✓ gym导入成功")
        
        from utils.velodyne_env import VelodyneEnv
        print("✓ VelodyneEnv导入成功")
        
        return True
    except Exception as e:
        print(f"✗ 基本导入失败: {e}")
        return False

def test_file_structure():
    """测试文件结构"""
    print("\n测试2: 文件结构")
    
    required_files = [
        "train_ros.py",
        "tf2rl/networks/ros_networks.py",
        "tf2rl/algos/expert_prior_ros.py",
        "utils/velodyne_env.py"
    ]
    
    all_exist = True
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✓ {file_path} 存在")
        else:
            print(f"✗ {file_path} 不存在")
            all_exist = False
    
    return all_exist

def test_action_observation_spaces():
    """测试动作和观测空间"""
    print("\n测试3: 动作和观测空间")
    try:
        import gym
        
        # 定义空间
        ACTION_SPACE = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,))
        OBSERVATION_SPACE = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(31,))
        
        print(f"✓ 动作空间: {ACTION_SPACE}")
        print(f"✓ 观测空间: {OBSERVATION_SPACE}")
        
        # 测试采样
        sample_action = ACTION_SPACE.sample()
        print(f"✓ 动作采样形状: {sample_action.shape}")
        
        # 测试观测
        sample_obs = np.random.randn(31)
        assert OBSERVATION_SPACE.contains(sample_obs), "观测空间包含测试失败"
        print("✓ 观测空间包含测试通过")
        
        return True
    except Exception as e:
        print(f"✗ 空间测试失败: {e}")
        return False

def test_expert_data_format():
    """测试专家数据格式"""
    print("\n测试4: 专家数据格式")
    try:
        # 创建模拟的专家数据
        test_data = {
            'obs': np.random.randn(100, 31).astype(np.float32),
            'act': np.random.randn(100, 4).astype(np.float32)
        }
        
        # 保存测试数据
        test_file = "test_expert_data.npz"
        np.savez(test_file, **test_data)
        
        # 测试加载
        loaded_data = np.load(test_file)
        assert 'obs' in loaded_data and 'act' in loaded_data
        assert loaded_data['obs'].shape == (100, 31)
        assert loaded_data['act'].shape == (100, 4)
        
        print("✓ 专家数据格式正确")
        print(f"✓ 观测数据形状: {loaded_data['obs'].shape}")
        print(f"✓ 动作数据形状: {loaded_data['act'].shape}")
        
        # 清理测试文件
        os.remove(test_file)
        
        return True
    except Exception as e:
        print(f"✗ 专家数据格式测试失败: {e}")
        return False

def test_train_ros_syntax():
    """测试train_ros.py语法"""
    print("\n测试5: train_ros.py语法检查")
    try:
        # 使用Python编译器检查语法
        with open('train_ros.py', 'r') as f:
            code = f.read()
        
        compile(code, 'train_ros.py', 'exec')
        print("✓ train_ros.py语法正确")
        
        return True
    except SyntaxError as e:
        print(f"✗ train_ros.py语法错误: {e}")
        return False
    except Exception as e:
        print(f"✗ train_ros.py检查失败: {e}")
        return False

def main():
    """运行所有测试"""
    print("开始ROS训练脚本简单测试...\n")
    
    tests = [
        test_basic_imports,
        test_file_structure,
        test_action_observation_spaces,
        test_expert_data_format,
        test_train_ros_syntax
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        else:
            print("测试失败，停止后续测试")
            break
    
    print(f"\n测试结果: {passed}/{total} 通过")
    
    if passed == total:
        print("\n🎉 所有基本测试通过！")
        print("\n建议的下一步:")
        print("1. 确保ROS环境正在运行")
        print("2. 准备专家数据文件")
        print("3. 运行训练命令:")
        print("   python train_ros.py sac cotton_picking --max_episode_steps 100")
        print("   python train_ros.py expert_prior cotton_picking --expert_prior_path /path/to/expert/models --expert_data_path /path/to/expert/data")
    else:
        print("\n❌ 部分测试失败，需要修复问题")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)