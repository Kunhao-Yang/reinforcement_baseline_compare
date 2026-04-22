# REINFORCE with/without Baseline 对比实验

## 项目简介

本项目对比了 **REINFORCE 算法** 在有 Baseline 和 无 Baseline 两种情况下的训练效果，验证 Baseline 在策略梯度方法中的作用。

---

## 实验目的

1. 理解 Baseline 在策略梯度中的作用
2. 验证 Baseline 能降低方差、提高训练稳定性
3. 通过对比实验直观观察效果差异

---

## 核心概念

### 策略梯度公式对比

| 方法 | 梯度公式 |
|:---|:---|
| **无 Baseline** | `∇J(θ) = E[∇logπ(a|s) × G_t]` |
| **有 Baseline** | `∇J(θ) = E[∇logπ(a|s) × (G_t - b(s))]` |

### 为什么需要 Baseline？

- **问题**：原始策略梯度方差太大，训练不稳定
- **解决**：减去 Baseline（状态价值估计），降低方差
- **关键**：Baseline 不改变期望（无偏），但降低方差

### Advantage Function

```
A(s,a) = G_t - V(s)  # Advantage = 实际回报 - 状态价值
```

---

## 实验设置

| 配置 | 值 |
|:---|:---|
| **环境** | CartPole-v1 |
| **回合数** | 500 |
| **折扣因子 γ** | 0.99 |
| **学习率** | 1e-3 |
| **隐藏层维度** | 64 |
| **最大步数** | 200 |

---

## 实验结果

### 最终性能对比

| 配置 | 最终平均奖励（最后 50 回合） |
|:---|:---|
| **无 Baseline** | 172.9 |
| **有 Baseline** | 186.4 |
| **提升** | **+7.8%** |

### 关键发现

1. ✅ **有 Baseline 表现更好** - 最终平均奖励更高
2. ✅ **训练更稳定** - 方差更小，收敛更平滑
3. ⚠️ **两者都未达到 450 分** - CartPole 的"解决"标准，需要更多训练回合

---

## 代码结构

```
baseline_comparison/
├── train.py              # 主训练脚本
├── README.md             # 说明文档（本文件）
└── baseline_comparison.png  # 训练曲线对比图
```

---

## 运行方法

```bash
# 进入目录
cd code/baseline_comparison

# 运行实验
python train.py
```

---

## 代码核心逻辑

### 无 Baseline 的 REINFORCE

```python
# 计算 G_t
G_t = sum(rewards)

# 策略梯度
loss = -sum(log_prob * G_t)
```

### 有 Baseline 的 REINFORCE

```python
# 计算 G_t
G_t = sum(rewards)

# 计算 Baseline（Critic 网络）
baseline = value_net(state)

# Advantage = G_t - Baseline
advantage = G_t - baseline

# Actor 更新
actor_loss = -sum(log_prob * advantage)

# Critic 更新
critic_loss = (advantage ** 2).mean()
```

---

## 理论要点

### 1. 为什么 Baseline 不改变期望？

```
E[∇logπ(a|s) × b(s)] = b(s) × E[∇logπ(a|s)] = b(s) × 0 = 0
```

因为 `∑ π(a|s) × ∇logπ(a|s) = ∇∑ π(a|s) = ∇1 = 0`

### 2. 为什么 Baseline 降低方差？

```
Var[G_t - b(s)] = Var[G_t] + Var[b(s)] - 2×Cov[G_t, b(s)]
```

如果 `Cov[G_t, b(s)] > 0`（正相关），则方差降低。

---

## 训练曲线说明

### 原始曲线（左图）

- 显示每个回合的原始奖励
- 波动较大，难以看出趋势

### 滑动平均曲线（右图）

- 50 回合滑动平均
- 更清晰地显示训练趋势
- 有 Baseline 的曲线更平滑、收敛更好

---

## 与后续算法的关系

| 算法 | Baseline 形式 | 更新方式 |
|:---|:---|:---|
| **REINFORCE** | 固定值/平均 | 整条轨迹 |
| **REINFORCE + Baseline** | V(s)（网络） | 整条轨迹 |
| **Actor-Critic** | Critic 网络 | 单步 TD error |
| **PPO** | Critic 网络 | 单步 + Clip |

---

## 下一步

1. **Actor-Critic** - 用单步 TD error 替代整条轨迹
2. **A2C/A3C** - 并行采样，提高效率
3. **PPO** - 带 Clip 的稳定训练

---

## 参考资料

- 王树森《深度强化学习》第 14-15 集
- Sutton & Barto, "Reinforcement Learning: An Introduction"
- Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation"

---

## 作者
河南工业大学信息化办公室 杨锟浩
