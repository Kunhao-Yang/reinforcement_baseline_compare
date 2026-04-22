"""
REINFORCE with/without Baseline 对比实验
环境：CartPole-v1
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import matplotlib.pyplot as plt

# ==================== 网络定义 ====================

class Policy(nn.Module):
    """策略网络（Actor）"""
    def __init__(self, state_dim=4, action_dim=2, hidden_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_dim)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return torch.softmax(self.fc2(x), dim=-1)


class ValueNetwork(nn.Module):
    """价值网络（Critic，用作 Baseline）"""
    def __init__(self, state_dim=4, hidden_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


# ==================== REINFORCE 无 Baseline ====================

def train_reinforce_no_baseline(env, episodes=1000, gamma=0.99, lr=1e-3):
    """无 Baseline 的 REINFORCE"""
    policy = Policy()
    optimizer = optim.Adam(policy.parameters(), lr=lr)
    
    rewards_history = []
    
    for episode in range(episodes):
        state, _ = env.reset()
        log_probs = []
        rewards = []
        
        # 收集轨迹
        for t in range(200):
            state_tensor = torch.FloatTensor(state)
            action_probs = policy(state_tensor)
            dist = Categorical(action_probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            
            log_probs.append(log_prob)
            
            state, reward, terminated, truncated, _ = env.step(action.item())
            rewards.append(reward)
            
            if terminated or truncated:
                break
        
        # 计算 G_t（累积折扣奖励）
        G = []
        G_t = 0
        for r in reversed(rewards):
            G_t = r + gamma * G_t
            G.insert(0, G_t)
        
        # 归一化（稳定训练）
        G = torch.FloatTensor(G)
        G = (G - G.mean()) / (G.std() + 1e-9)
        
        # 计算策略梯度
        loss = -sum(lp * g for lp, g in zip(log_probs, G))
        
        # 更新
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 记录
        episode_reward = sum(rewards)
        rewards_history.append(episode_reward)
        
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(rewards_history[-50:])
            print(f"无 Baseline - Episode {episode + 1}/{episodes}, 平均奖励：{avg_reward:.1f}")
    
    return rewards_history


# ==================== REINFORCE 有 Baseline ====================

def train_reinforce_with_baseline(env, episodes=1000, gamma=0.99, lr=1e-3):
    """有 Baseline 的 REINFORCE"""
    policy = Policy()
    value_net = ValueNetwork()
    
    optimizer_policy = optim.Adam(policy.parameters(), lr=lr)
    optimizer_value = optim.Adam(value_net.parameters(), lr=lr)
    
    rewards_history = []
    
    for episode in range(episodes):
        state, _ = env.reset()
        log_probs = []
        rewards = []
        states = []
        
        # 收集轨迹
        for t in range(200):
            state_tensor = torch.FloatTensor(state)
            action_probs = policy(state_tensor)
            dist = Categorical(action_probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            
            log_probs.append(log_prob)
            states.append(state_tensor)
            
            state, reward, terminated, truncated, _ = env.step(action.item())
            rewards.append(reward)
            
            if terminated or truncated:
                break
        
        # 计算 G_t
        G = []
        G_t = 0
        for r in reversed(rewards):
            G_t = r + gamma * G_t
            G.insert(0, G_t)
        G = torch.FloatTensor(G)
        
        # 计算 Baseline（状态价值）
        states_tensor = torch.stack(states)
        baseline = value_net(states_tensor).squeeze()
        
        # Advantage = G_t - Baseline (baseline detach，只更新 critic)
        advantage = G - baseline.detach()
        
        # Actor 更新（策略梯度）
        actor_loss = -sum(lp * a for lp, a in zip(log_probs, advantage))
        optimizer_policy.zero_grad()
        actor_loss.backward()
        optimizer_policy.step()
        
        # Critic 更新（学习 Baseline）
        # 使用 detach 避免梯度回传到策略网络
        critic_loss = ((G - baseline) ** 2).mean()  # MSE loss
        optimizer_value.zero_grad()
        critic_loss.backward()
        optimizer_value.step()
        
        # 记录
        episode_reward = sum(rewards)
        rewards_history.append(episode_reward)
        
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(rewards_history[-50:])
            print(f"有 Baseline - Episode {episode + 1}/{episodes}, 平均奖励：{avg_reward:.1f}")
    
    return rewards_history


# ==================== 运行实验 ====================

def main():
    print("=" * 60)
    print("REINFORCE with/without Baseline 对比实验")
    print("=" * 60)
    
    # 创建环境
    env = gym.make("CartPole-v1")
    
    # 设置随机种子（保证公平对比）
    np.random.seed(42)
    torch.manual_seed(42)
    
    print("\n--- 训练无 Baseline 的 REINFORCE ---")
    rewards_no_baseline = train_reinforce_no_baseline(env, episodes=500)
    
    # 重置种子
    np.random.seed(42)
    torch.manual_seed(42)
    
    print("\n--- 训练有 Baseline 的 REINFORCE ---")
    rewards_with_baseline = train_reinforce_with_baseline(env, episodes=500)
    
    # 画图对比
    plt.figure(figsize=(12, 5))
    
    # 原始曲线
    plt.subplot(1, 2, 1)
    plt.plot(rewards_no_baseline, label='Without Baseline', alpha=0.5)
    plt.plot(rewards_with_baseline, label='With Baseline', alpha=0.5)
    plt.xlabel('Episode')
    plt.ylabel('Episode Reward')
    plt.title('原始训练曲线')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 滑动平均（更清晰）
    plt.subplot(1, 2, 2)
    window = 50
    no_baseline_smooth = np.convolve(rewards_no_baseline, np.ones(window)/window, mode='valid')
    with_baseline_smooth = np.convolve(rewards_with_baseline, np.ones(window)/window, mode='valid')
    
    plt.plot(no_baseline_smooth, label='Without Baseline')
    plt.plot(with_baseline_smooth, label='With Baseline')
    plt.xlabel('Episode')
    plt.ylabel('Average Reward (50-episode window)')
    plt.title('滑动平均曲线')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('baseline_comparison.png', dpi=150)
    print("\n对比图已保存：baseline_comparison.png")
    
    # 统计结果
    print("\n" + "=" * 60)
    print("实验结果统计")
    print("=" * 60)
    print(f"无 Baseline - 最终平均奖励：{np.mean(rewards_no_baseline[-50:]):.1f}")
    print(f"有 Baseline - 最终平均奖励：{np.mean(rewards_with_baseline[-50:]):.1f}")
    print(f"无 Baseline - 达到 450 分所需回合：{next((i for i, r in enumerate(rewards_no_baseline) if r >= 450), '未达成')}")
    print(f"有 Baseline - 达到 450 分所需回合：{next((i for i, r in enumerate(rewards_with_baseline) if r >= 450), '未达成')}")
    
    env.close()


if __name__ == '__main__':
    main()
