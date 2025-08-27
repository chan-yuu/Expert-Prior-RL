import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow.keras.layers import Dense

from tf2rl.algos.policy_base import OffPolicyAgent
from tf2rl.misc.target_update_ops import update_target_variables
from tf2rl.networks.ros_networks import ROSCriticV, ROSCriticQ, ROSExpertGuidedGaussianActor


class ROSExpertPrior(OffPolicyAgent):
    """适用于ROS环境的Expert Prior算法"""
    
    def __init__(
            self,
            state_shape,
            action_dim,
            prior,
            uncertainty='ensemble',
            name="ROSExpertPrior",
            max_action=1.,
            lr=3e-4,
            tau=5e-3,
            alpha=0.01,
            auto_alpha=False,
            epsilon=0.8,
            n_warmup=int(1e4),
            memory_capacity=int(1e6),
            **kwargs):
        
        # 确保state_shape是1D的
        assert len(state_shape) == 1, f"ROSExpertPrior期望1D状态输入，但得到了{state_shape}"
        
        super().__init__(
            name=name, memory_capacity=memory_capacity, n_warmup=n_warmup, **kwargs)
        
        self._setup_actor(state_shape, action_dim, lr, max_action)
        self._setup_critic_q(state_shape, action_dim, lr)
        self._setup_critic_v(state_shape, lr)
        
        self._expert_prior = prior
        self._uncertainty = uncertainty
        
        # 超参数
        self._tau = tau
        self._auto_alpha = auto_alpha
        self._epsilon = epsilon
        
        if auto_alpha:
            self._log_alpha = tf.Variable(tf.math.log(alpha), trainable=True)
            self._alpha = tf.Variable(alpha, trainable=False)
            self._target_entropy = -action_dim
            self._alpha_optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
        else:
            self._alpha = alpha
    
    def _setup_actor(self, state_shape, action_dim, lr, max_action=1.0):
        self.actor = ROSExpertGuidedGaussianActor(
            state_shape, action_dim, max_action, self._expert_prior, self._uncertainty)
        self.actor_optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    
    def _setup_critic_q(self, state_shape, action_dim, lr):
        self.qf1 = ROSCriticQ(state_shape, action_dim, name="qf1")
        self.qf2 = ROSCriticQ(state_shape, action_dim, name="qf2")
        self.qf1_optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
        self.qf2_optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    
    def _setup_critic_v(self, state_shape, lr):
        self.vf = ROSCriticV(state_shape)
        self.vf_target = ROSCriticV(state_shape)
        update_target_variables(self.vf_target.weights, self.vf.weights, tau=1.0)
        self.vf_optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    
    def get_action(self, state, test=False):
        assert isinstance(state, np.ndarray)
        is_single_state = len(state.shape) == self.state_ndim
        
        state = np.expand_dims(state, axis=0).astype(np.float32) if is_single_state else state
        action = self._get_action_body(tf.constant(state), test)
        
        return action.numpy()[0] if is_single_state else action
    
    @tf.function
    def _get_action_body(self, state, test):
        actions, log_pis, entropy, std, expert_log_pis, kl = self.actor(state, test)
        
        return actions
    
    def train(self, states, actions, next_states, rewards, dones, weights=None):
        if weights is None:
            weights = np.ones_like(rewards)
        
        td_errors, actor_loss, vf_loss, qf_loss, logp_min, logp_max, logp_mean = self._train_body(
            states, actions, next_states, rewards, dones, weights)
        
        tf.summary.scalar(name=self.policy_name + "/actor_loss", data=actor_loss)
        tf.summary.scalar(name=self.policy_name + "/critic_V_loss", data=vf_loss)
        tf.summary.scalar(name=self.policy_name + "/critic_Q_loss", data=qf_loss)
        tf.summary.scalar(name=self.policy_name + "/logp_min", data=logp_min)
        tf.summary.scalar(name=self.policy_name + "/logp_max", data=logp_max)
        tf.summary.scalar(name=self.policy_name + "/logp_mean", data=logp_mean)
        
        return td_errors
    
    @tf.function
    def _train_body(self, states, actions, next_states, rewards, dones, weights):
        with tf.device(self.device):
            assert len(dones.shape) == 2
            assert len(rewards.shape) == 2
            rewards = tf.squeeze(rewards, axis=1)
            dones = tf.squeeze(dones, axis=1)
            
            not_dones = 1. - tf.cast(dones, dtype=tf.float32)
            
            with tf.GradientTape(persistent=True) as tape:
                # Compute critic Q loss
                current_q1 = self.qf1(states, actions)
                current_q2 = self.qf2(states, actions)
                vf_next_target = self.vf_target(next_states)
                
                target_q = tf.stop_gradient(rewards + not_dones * self.discount * vf_next_target)
                
                td_loss_q1 = tf.reduce_mean((target_q - current_q1) ** 2)
                td_loss_q2 = tf.reduce_mean((target_q - current_q2) ** 2)
                qf_loss = td_loss_q1 + td_loss_q2
                
                # Compute critic V loss
                current_v = self.vf(states)
                
                # Sample actions from current policy
                sample_actions, logp, entropy, std, expert_log_pis, kl = self.actor(states, test=False)
                
                current_q1_sample = self.qf1(states, sample_actions)
                current_q2_sample = self.qf2(states, sample_actions)
                current_min_q = tf.minimum(current_q1_sample, current_q2_sample)
                
                if self._auto_alpha:
                    alpha = tf.exp(self._log_alpha)
                else:
                    alpha = self._alpha
                
                target_v = tf.stop_gradient(current_min_q - alpha * logp)
                td_errors = target_v - current_v
                td_loss_v = tf.reduce_mean(td_errors ** 2)
                
                if self._auto_alpha:
                    # Compute alpha loss
                    alpha_loss = -tf.reduce_mean(
                        (tf.exp(self._log_alpha) * tf.stop_gradient(logp + self._target_entropy)))
                
                # Compute actor loss
                if self._auto_alpha:
                    actor_loss = tf.reduce_mean(alpha * logp - current_min_q + self._epsilon * kl)
                else:
                    actor_loss = tf.reduce_mean(alpha * logp - current_min_q + alpha * kl)
            
            # Update critics
            q1_grad = tape.gradient(td_loss_q1, self.qf1.trainable_variables)
            self.qf1_optimizer.apply_gradients(zip(q1_grad, self.qf1.trainable_variables))
            
            q2_grad = tape.gradient(td_loss_q2, self.qf2.trainable_variables)
            self.qf2_optimizer.apply_gradients(zip(q2_grad, self.qf2.trainable_variables))
            
            vf_grad = tape.gradient(td_loss_v, self.vf.trainable_variables)
            self.vf_optimizer.apply_gradients(zip(vf_grad, self.vf.trainable_variables))
            
            # Update actor
            actor_grad = tape.gradient(actor_loss, self.actor.trainable_variables)
            self.actor_optimizer.apply_gradients(zip(actor_grad, self.actor.trainable_variables))
            
            # Update alpha
            if self._auto_alpha:
                alpha_grad = tape.gradient(alpha_loss, [self._log_alpha])
                self.alpha_optimizer.apply_gradients(zip(alpha_grad, [self._log_alpha]))
                self._alpha.assign(tf.exp(self._log_alpha))
            
            # Update target network
            update_target_variables(self.vf_target.weights, self.vf.weights, self._tau)
            
            del tape
        
        return td_errors, actor_loss, td_loss_v, qf_loss, tf.reduce_min(logp), tf.reduce_max(logp), tf.reduce_mean(logp)
    
    def compute_td_error(self, states, actions, next_states, rewards, dones):
        """计算TD误差用于优先经验回放"""
        assert len(dones.shape) == 2
        assert len(rewards.shape) == 2
        rewards = tf.squeeze(rewards, axis=1)
        dones = tf.squeeze(dones, axis=1)
        
        not_dones = 1. - tf.cast(dones, dtype=tf.float32)
        
        # 计算Q值的TD误差
        current_q1 = self.qf1(states, actions)
        current_q2 = self.qf2(states, actions)
        vf_next_target = self.vf_target(next_states)
        
        target_q = tf.stop_gradient(rewards + not_dones * self.discount * vf_next_target)
        
        td_errors_q1 = target_q - current_q1
        td_errors_q2 = target_q - current_q2
        
        # 使用较小的TD误差
        td_errors = tf.minimum(tf.abs(td_errors_q1), tf.abs(td_errors_q2))
        
        # 计算策略函数的KL误差
        sample_actions, logp, entropy, std, expert_log_pis, kl = self.actor(states, test=False)
        kl_errors = tf.abs(kl)
        
        return td_errors, kl_errors
    
    @property
    def alpha(self):
        if self._auto_alpha:
            return self._alpha.numpy()
        else:
            return self._alpha