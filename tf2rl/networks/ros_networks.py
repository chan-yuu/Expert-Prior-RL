import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
import glob
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Dense

class ROSCriticV(tf.keras.Model):
    """适用于ROS环境1D状态输入的Value Critic网络"""
    
    def __init__(self, state_shape, name='ros_vf'):
        super().__init__(name=name)
        
        # 确保state_shape是1D的
        assert len(state_shape) == 1, f"ROSCriticV期望1D状态输入，但得到了{state_shape}"
        
        # 全连接层网络结构
        self.dense_layers = [
            Dense(256, activation='relu'),
            Dense(256, activation='relu'),
            Dense(128, activation='relu'),
            Dense(64, activation='relu')
        ]
        self.out_layer = Dense(1, name="V", activation='linear')
        
        # 初始化网络
        dummy_state = tf.constant(np.zeros(shape=(1,) + state_shape, dtype=np.float32))
        self(dummy_state)
        
    def call(self, states):
        features = states
        for dense_layer in self.dense_layers:
            features = dense_layer(features)
        
        values = self.out_layer(features)
        return tf.squeeze(values, axis=1)


class ROSCriticQ(tf.keras.Model):
    """适用于ROS环境1D状态输入的Q Critic网络"""
    
    def __init__(self, state_shape, action_dim, name='ros_qf'):
        super().__init__(name=name)
        
        # 确保state_shape是1D的
        assert len(state_shape) == 1, f"ROSCriticQ期望1D状态输入，但得到了{state_shape}"
        
        # 状态处理层
        self.state_layers = [
            Dense(256, activation='relu'),
            Dense(128, activation='relu')
        ]
        
        # 动作处理层
        self.action_layers = [
            Dense(64, activation='relu')
        ]
        
        # 连接层
        self.connect_layers = [
            Dense(128, activation='relu'),
            Dense(64, activation='relu')
        ]
        
        self.out_layer = Dense(1, name="Q", activation='linear')
        
        # 初始化网络
        dummy_state = tf.constant(np.zeros(shape=(1,) + state_shape, dtype=np.float32))
        dummy_action = tf.constant(np.zeros(shape=[1, action_dim], dtype=np.float32))
        self(dummy_state, dummy_action)
        
    def call(self, states, actions):
        # 处理状态
        state_features = states
        for state_layer in self.state_layers:
            state_features = state_layer(state_features)
        
        # 处理动作
        action_features = actions
        for action_layer in self.action_layers:
            action_features = action_layer(action_features)
        
        # 连接状态和动作特征
        features = tf.concat([state_features, action_features], axis=1)
        
        # 通过连接层
        for connect_layer in self.connect_layers:
            features = connect_layer(features)
        
        q_values = self.out_layer(features)
        return tf.squeeze(q_values, axis=1)


class ROSGaussianActor(tf.keras.Model):
    """适用于ROS环境1D状态输入的Gaussian Actor网络"""
    
    LOG_STD_CAP_MAX = 2  # np.e**2 = 7.389
    LOG_STD_CAP_MIN = -20  # np.e**-10 = 4.540e-05
    EPS = 1e-6
    
    def __init__(self, state_shape, action_dim, max_action, squash=False, name='ros_gaussian_policy'):
        super().__init__(name=name)
        
        # 确保state_shape是1D的
        assert len(state_shape) == 1, f"ROSGaussianActor期望1D状态输入，但得到了{state_shape}"
        
        self._squash = squash
        self._max_action = max_action
        
        # 构建网络
        obs = tf.keras.layers.Input(shape=state_shape)
        dense_1 = tf.keras.layers.Dense(256, activation='relu')(obs)
        dense_2 = tf.keras.layers.Dense(256, activation='relu')(dense_1)
        dense_3 = tf.keras.layers.Dense(128, activation='relu')(dense_2)
        dense_4 = tf.keras.layers.Dense(64, activation='relu')(dense_3)
        
        mean = tf.keras.layers.Dense(action_dim, name="L_mean")(dense_4)
        log_std = tf.keras.layers.Dense(action_dim, name="L_logstd")(dense_4)
        
        self.network = tf.keras.Model(obs, [mean, log_std], name='ros_policy_net')
        
    def _compute_dist(self, states):
        mean, log_std = self.network(states)
        log_std = tf.clip_by_value(log_std, self.LOG_STD_CAP_MIN, self.LOG_STD_CAP_MAX)
        
        return tfp.distributions.MultivariateNormalDiag(loc=mean, scale_diag=tf.exp(log_std))
    
    def call(self, states, test=False):
        """计算动作和选择动作的对数概率"""
        dist = self._compute_dist(states)
        entropy = dist.entropy()
        
        if test:
            raw_actions = dist.mean()
        else:
            raw_actions = dist.sample()
        
        log_pis = dist.log_prob(raw_actions)
        
        if self._squash:
            actions = tf.tanh(raw_actions)
            diff = tf.reduce_sum(tf.math.log(1 - actions ** 2 + self.EPS), axis=1)
            log_pis -= diff
        else:
            actions = raw_actions
        
        actions = actions * self._max_action
        
        return actions, log_pis, entropy
    
    def compute_log_probs(self, states, actions):
        raw_actions = actions / self._max_action
        dist = self._compute_dist(states)
        logp_pis = dist.log_prob(raw_actions)
        
        return logp_pis
    
    def compute_entropy(self, states):
        dist = self._compute_dist(states)
        
        return dist.entropy()


class ROSExpertGuidedGaussianActor(tf.keras.Model):
    """适用于ROS环境1D状态输入的Expert Guided Gaussian Actor网络"""
    
    def __init__(self, state_shape, action_dim, max_action, expert_model, uncertainty='ensemble', name='ros_expert_gaussian_policy'):
        super().__init__(name=name)
        
        # 确保state_shape是1D的
        assert len(state_shape) == 1, f"ROSExpertGuidedGaussianActor期望1D状态输入，但得到了{state_shape}"
        
        self._uncertainty = uncertainty
        self._max_action = max_action
        
        # 加载专家模型集合
        expert_model_files = glob.glob(expert_model + '/ensemble*.h5')
        if not expert_model_files:
            print(f"警告: 在 {expert_model} 中未找到专家模型文件 (ensemble*.h5)")
            self._expert_ensemble = []
        else:
            self._expert_ensemble = [load_model(model) for model in expert_model_files]
            print(f"加载了 {len(self._expert_ensemble)} 个专家模型")
        
        # 构建actor网络
        obs = tf.keras.layers.Input(shape=state_shape)
        dense_1 = tf.keras.layers.Dense(256, activation='relu')(obs)
        dense_2 = tf.keras.layers.Dense(256, activation='relu')(dense_1)
        dense_3 = tf.keras.layers.Dense(128, activation='relu')(dense_2)
        dense_4 = tf.keras.layers.Dense(64, activation='relu')(dense_3)
        
        mean = tf.keras.layers.Dense(action_dim, activation='linear')(dense_4)
        std = tf.keras.layers.Dense(action_dim, activation='softplus')(dense_4)
        
        self.network = tf.keras.Model(obs, [mean, std], name='ros_rl_agent')
        
        # 初始化网络
        dummy_state = tf.constant(np.zeros(shape=(1,) + state_shape, dtype=np.float32))
        self(dummy_state)
        
    def _compute_dist(self, states):
        mean, std = self.network(states)
        
        return tfp.distributions.MultivariateNormalDiag(loc=mean, scale_diag=std)
    
    def call(self, states, test=False):
        """计算动作和选择动作的对数概率"""
        dist = self._compute_dist(states)
        entropy = dist.entropy()
        
        if test:
            actions = dist.mean() * self._max_action
            log_pis = dist.log_prob(actions / self._max_action)
            
            return actions, log_pis, entropy
        else:
            actions = dist.sample() * self._max_action
            log_pis = dist.log_prob(actions / self._max_action)
            
            # 如果有专家模型，计算专家策略相关指标
            if self._expert_ensemble:
                expert_dist, mean, std = self._expert_policy(states)
                exp_log_pis = expert_dist.log_prob(actions / self._max_action)
                kl = tfp.distributions.kl_divergence(dist, expert_dist)
                
                return actions, log_pis, entropy, std, exp_log_pis, kl
            else:
                # 如果没有专家模型，返回零值
                batch_size = tf.shape(states)[0]
                action_dim = tf.shape(actions)[1]
                
                dummy_std = tf.ones_like(actions)
                dummy_exp_log_pis = tf.zeros([batch_size])
                dummy_kl = tf.zeros([batch_size])
                
                return actions, log_pis, entropy, dummy_std, dummy_exp_log_pis, dummy_kl
    
    def _expert_policy(self, states):
        """计算专家策略分布"""
        if not self._expert_ensemble:
            # 如果没有专家模型，返回默认分布
            batch_size = tf.shape(states)[0]
            action_dim = 4  # ROS环境的动作维度
            
            mean = tf.zeros([batch_size, action_dim])
            std = tf.ones([batch_size, action_dim]) * 0.2
            
            dist = tfp.distributions.MultivariateNormalDiag(loc=mean, scale_diag=std)
            return dist, mean, std
        
        means = []
        variances = []
        
        for model in self._expert_ensemble:
            model.trainable = False
            mean, std = model(states)
            std += 0.1
            means.append(mean)
            variances.append(tf.square(std))
        
        if self._uncertainty == 'ensemble':
            mixture_mean = tf.reduce_mean(means, axis=0)
            mixture_var = tf.reduce_mean(variances + tf.square(means), axis=0) - tf.square(mixture_mean)
        elif self._uncertainty == 'policy':
            mixture_mean = means[0]
            mixture_var = variances[0]
        elif self._uncertainty == 'fixed':
            mixture_mean = means[0]
            mixture_var = tf.constant(0.2**2, shape=mixture_mean.shape, dtype=tf.float32)
        else:
            raise TypeError(f"不支持的不确定性类型: {self._uncertainty}")
        
        dist = tfp.distributions.MultivariateNormalDiag(loc=mixture_mean, scale_diag=tf.sqrt(mixture_var))
        
        return dist, mixture_mean, tf.sqrt(mixture_var)
    
    def compute_entropy(self, states):
        dist = self._compute_dist(states)
        
        return dist.entropy()
    
    def compute_log_probs(self, states, actions):
        dist = self._compute_dist(states)
        
        return dist.log_prob(actions)