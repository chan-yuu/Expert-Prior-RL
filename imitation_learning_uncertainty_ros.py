import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import glob
import random
import sys
import argparse
import os
from tensorflow.keras.layers import Dense, Input, Dropout, BatchNormalization
from tensorflow.keras.regularizers import l2

# 读取参数
parser = argparse.ArgumentParser()
parser.add_argument('file_path', help='Path to expert data directory')
parser.add_argument('--samples', type=int, default=40, help='Number of samples to use')
parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
parser.add_argument('--learning_rate', type=float, default=3e-4, help='Learning rate')
args = parser.parse_args()

# GPU设置
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# 创建输出目录
output_dir = f'./expert_model/{args.file_path.split("/")[-1]}_{args.samples}'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 定义适用于ROS环境的模仿学习Actor
def ROSActor(state_shape, action_dim, name='ros_actor'):
    """适用于ROS环境的Actor网络
    
    Args:
        state_shape: 状态空间维度 (31,)
        action_dim: 动作空间维度 (4,)
        name: 网络名称
    """
    tf.random.set_seed(random.randint(1, 1000))
    
    # 输入层
    obs = Input(shape=state_shape, name='state_input')
    
    # 特征提取层
    # 激光雷达数据处理 (前20维)
    lidar_input = obs[:, :20]
    lidar_features = Dense(64, activation='relu', name='lidar_dense1')(lidar_input)
    lidar_features = BatchNormalization()(lidar_features)
    lidar_features = Dense(32, activation='relu', name='lidar_dense2')(lidar_features)
    
    # 其他状态信息处理 (后11维)
    other_input = obs[:, 20:]
    other_features = Dense(32, activation='relu', name='other_dense1')(other_input)
    other_features = BatchNormalization()(other_features)
    other_features = Dense(16, activation='relu', name='other_dense2')(other_features)
    
    # 特征融合
    combined_features = tf.keras.layers.Concatenate()([lidar_features, other_features])
    
    # 共享隐藏层
    hidden1 = Dense(128, activation='relu', kernel_regularizer=l2(1e-4))(combined_features)
    hidden1 = Dropout(0.2)(hidden1)
    hidden1 = BatchNormalization()(hidden1)
    
    hidden2 = Dense(64, activation='relu', kernel_regularizer=l2(1e-4))(hidden1)
    hidden2 = Dropout(0.2)(hidden2)
    hidden2 = BatchNormalization()(hidden2)
    
    hidden3 = Dense(32, activation='relu', kernel_regularizer=l2(1e-4))(hidden2)
    
    # 输出层
    mean = Dense(action_dim, activation='tanh', name='action_mean')(hidden3)  # 使用tanh激活
    std = Dense(action_dim, activation='softplus', name='action_std')(hidden3)
    
    model = tf.keras.Model(obs, [mean, std], name=name)
    
    return model

# 设置网络参数
state_shape = (31,)  # ROS环境的状态维度
action_dim = 4       # ROS环境的动作维度

# 创建集成模型
ensemble_size = 5
ensemble = [ROSActor(state_shape, action_dim, name=f'ros_prior_{i}') for i in range(1, ensemble_size + 1)]
ensemble[0].summary()

print(f"创建了 {ensemble_size} 个集成模型")
print(f"状态空间维度: {state_shape}")
print(f"动作空间维度: {action_dim}")

# 加载和处理数据
OBS = []
ACT = []

print(f"从 {args.file_path} 加载数据...")
files = glob.glob(args.file_path + '/*.npz')
print(f"找到 {len(files)} 个数据文件")

if args.samples < len(files):
    files = random.sample(files, args.samples)
    print(f"随机选择 {args.samples} 个文件进行训练")

for i, file in enumerate(files):
    try:
        data = np.load(file)
        obs = data['obs']
        act = data['act']
        
        print(f"文件 {i+1}/{len(files)}: {file}")
        print(f"  观测形状: {obs.shape}, 动作形状: {act.shape}")
        
        # 检查数据维度
        if obs.shape[1] != state_shape[0]:
            print(f"  警告: 观测维度不匹配! 期望 {state_shape[0]}, 实际 {obs.shape[1]}")
            continue
        
        if act.shape[1] != action_dim:
            print(f"  警告: 动作维度不匹配! 期望 {action_dim}, 实际 {act.shape[1]}")
            continue
        
        # 添加数据
        for j in range(obs.shape[0]):
            OBS.append(obs[j])
            
            # 对动作添加小噪声以增加数据多样性
            action = act[j].copy()
            # 为每个动作维度添加适当的噪声
            action[0] += random.normalvariate(0, 0.05)  # 线速度噪声
            action[1] += random.normalvariate(0, 0.05)  # 角速度噪声
            action[2] += random.normalvariate(0, 0.05)  # 升降命令噪声
            action[3] += random.normalvariate(0, 0.05)  # 夹抱命令噪声
            
            # 限制动作范围到 [-1, 1]
            action = np.clip(action, -1.0, 1.0)
            
            ACT.append(action)
            
    except Exception as e:
        print(f"加载文件 {file} 时出错: {e}")
        continue

OBS = np.array(OBS, dtype=np.float32)
ACT = np.array(ACT, dtype=np.float32)

print(f"\n数据加载完成:")
print(f"总观测数: {OBS.shape[0]}")
print(f"观测维度: {OBS.shape[1]}")
print(f"动作维度: {ACT.shape[1]}")
print(f"观测范围: [{OBS.min():.3f}, {OBS.max():.3f}]")
print(f"动作范围: [{ACT.min():.3f}, {ACT.max():.3f}]")

if len(OBS) == 0:
    print("错误: 没有加载到有效数据!")
    sys.exit(1)

# 模型训练
epochs = args.epochs
batch_size = args.batch_size
learning_rate = args.learning_rate
EPS = 1e-6

print(f"\n开始训练 {ensemble_size} 个集成模型...")
print(f"训练参数: epochs={epochs}, batch_size={batch_size}, lr={learning_rate}")

for idx, model in enumerate(ensemble):
    print(f'\n===== 训练集成模型 {idx+1}/{ensemble_size} =====')
    
    # 设置随机种子
    tf.random.set_seed(random.randint(1, 1000))
    np.random.seed(random.randint(1, 1000))
    
    # 设置优化器
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    
    # 创建数据集
    train_dataset = tf.data.Dataset.from_tensor_slices((OBS, ACT))
    train_dataset = train_dataset.shuffle(OBS.shape[0]).batch(batch_size)
    
    train_loss_results = []
    
    # 开始训练
    for epoch in range(epochs):
        epoch_loss = []
        
        for x, y in train_dataset:
            with tf.GradientTape() as tape:
                mean, std = model(x, training=True)
                var = tf.square(std)
                
                # 计算负对数似然损失
                loss_value = 0.5 * tf.reduce_mean(
                    tf.math.log(var + EPS) + tf.math.square(y - mean) / (var + EPS)
                )
            
            epoch_loss.append(loss_value.numpy())
            gradients = tape.gradient(loss_value, model.trainable_weights)
            optimizer.apply_gradients(zip(gradients, model.trainable_weights))
        
        avg_loss = np.mean(epoch_loss)
        train_loss_results.append(avg_loss)
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")
    
    # 保存训练好的模型
    model_path = os.path.join(output_dir, f'ensemble_{idx+1}.h5')
    model.save(model_path)
    print(f"模型已保存: {model_path}")
    
    # 绘制训练损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(train_loss_results)
    plt.title(f'Training Loss - Ensemble Model {idx+1}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f'training_loss_{idx+1}.png'))
    plt.close()

print(f"\n=== 训练完成 ===")
print(f"所有模型已保存到: {output_dir}")
print(f"集成模型数量: {ensemble_size}")
print(f"训练数据量: {len(OBS)}")

# 保存训练信息
training_info = {
    'state_shape': state_shape,
    'action_dim': action_dim,
    'ensemble_size': ensemble_size,
    'epochs': epochs,
    'batch_size': batch_size,
    'learning_rate': learning_rate,
    'training_samples': len(OBS),
    'data_files': len(files)
}

import json
with open(os.path.join(output_dir, 'training_info.json'), 'w') as f:
    json.dump(training_info, f, indent=2)

print(f"训练信息已保存到: {os.path.join(output_dir, 'training_info.json')}")