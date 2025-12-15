"""
完整示例: Decision Transformer for IndPenSim
全量合并版 run.py（已把你原 run.py 的所有功能/绘图全保留，并按“所有建议”修复 RTG/return_scale 一致性）

关键修复点：
1) ✅ 先 split，再只用 train_trajs 计算 return_scale（避免 test 泄漏）
2) ✅ train/val/test/evaluate/target-conditioned 全流程统一使用同一个 return_scale（不再在 evaluate 里重算）
3) ✅ return_scale 采用 abs(max/min) 对称（兼容负奖励）
4) ✅ compute_realistic_rtg_sequence 不再强制非负/单调；可选用 train 的 rtg_norm p1/p99 做裁剪
5) ✅ Dataset 的负奖励×3 已在 dataset.py 中真正生效（你之前 bug 的那行已修）
"""

import os
import argparse
import json
import numpy as np
import torch
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader

from model import DecisionTransformer
from dataset import IndPenSimDataProcessor, TrajectoryDataset, discount_cumsum

# 青霉素浓度在 state 中的列名（仅用于你原本的常量保留；实际你现在优先用 traj['penicillin_concentration']）
PENICILLIN_COL_NAME = "Offline Penicillin concentration(P_offline:P(g L^{-1}))"


# =========================
# 数据划分 / DataLoader
# =========================

def split_trajectories(trajectories, train_ratio=0.7, val_ratio=0.15, seed=42):
    """
    将轨迹划分为 train/val/test 三部分（随机shuffle）
    """
    np.random.seed(seed)
    n = len(trajectories)

    indices = np.random.permutation(n)
    print(f'  随机打乱 {n} 条轨迹 (seed={seed})')
    print(f'  原始顺序: [0, 1, 2, ..., {n-1}]')
    print(f'  打乱后前10条索引: {indices[:10].tolist()}')

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    train_trajs = [trajectories[i] for i in train_indices]
    val_trajs = [trajectories[i] for i in val_indices]
    test_trajs = [trajectories[i] for i in test_indices]

    if len(train_indices) > 0:
        print(f'  Train indices范围: {train_indices.min()}-{train_indices.max()}')
    if len(val_indices) > 0:
        print(f'  Val indices范围: {val_indices.min()}-{val_indices.max()}')
    if len(test_indices) > 0:
        print(f'  Test indices范围: {test_indices.min()}-{test_indices.max()}')

    return train_trajs, val_trajs, test_trajs, train_indices, val_indices, test_indices


def create_dataloader_from_trajectories(trajectories, batch_size, max_len, max_ep_len=2000,
                                        shuffle=True, gamma=1.0, return_scale=1.0):
    """从轨迹列表创建 DataLoader（统一 return_scale）"""
    dataset = TrajectoryDataset(
        trajectories,
        max_len=max_len,
        max_ep_len=max_ep_len,
        gamma=gamma,
        return_scale=return_scale,  # ✅ 统一传入
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)
    return loader


# =========================
# Return / RTG 统计（只对 train 计算）
# =========================

def compute_return_statistics(trajectories, gamma=1.0):
    """
    计算轨迹回报统计信息 + 统一 return_scale（建议：只对 train_trajs 调用，避免 test 泄漏）

    return_scale:
      - 使用 top 25% 高质量轨迹（按 total_return）来估计
      - 取 abs(max/min) 对称：max(|rtg|)
    同时保存 rtg_norm 的 p1/p99，供 target-conditioned 做裁剪（可选）
    """
    all_returns = []
    all_rtg = []

    for traj in trajectories:
        total_return = float(np.sum(traj['rewards']))
        all_returns.append(total_return)
        rtg = discount_cumsum(traj['rewards'], gamma=gamma)
        all_rtg.append(rtg)

    if len(all_rtg) == 0:
        all_rtg_flat = np.array([0.0], dtype=np.float32)
    else:
        all_rtg_flat = np.concatenate(all_rtg)

    # top 25% by total return
    if len(all_returns) > 0:
        good_threshold = np.percentile(all_returns, 75)
    else:
        good_threshold = 0.0

    good_rtg = []
    for traj in trajectories:
        if float(np.sum(traj['rewards'])) >= good_threshold:
            good_rtg.append(discount_cumsum(traj['rewards'], gamma=gamma))

    if len(good_rtg) > 0:
        good_rtg_flat = np.concatenate(good_rtg)
        return_scale_good = float(max(np.max(np.abs(good_rtg_flat)), 1.0))
    else:
        return_scale_good = float(max(np.max(np.abs(all_rtg_flat)), 1.0))

    # all traj (for reference)
    return_scale_all = float(max(np.max(np.abs(all_rtg_flat)), 1.0))

    # p1/p99 for normalized rtg
    rtg_norm = all_rtg_flat / return_scale_good
    p1 = float(np.percentile(rtg_norm, 1))
    p99 = float(np.percentile(rtg_norm, 99))

    stats = {
        'total_return': {
            'max': float(np.max(all_returns)) if len(all_returns) else 0.0,
            'min': float(np.min(all_returns)) if len(all_returns) else 0.0,
            'mean': float(np.mean(all_returns)) if len(all_returns) else 0.0,
            'std': float(np.std(all_returns)) if len(all_returns) else 0.0,
            'p90': float(np.percentile(all_returns, 90)) if len(all_returns) else 0.0,
            'p75': float(np.percentile(all_returns, 75)) if len(all_returns) else 0.0,
            'p50': float(np.percentile(all_returns, 50)) if len(all_returns) else 0.0,
            'p25': float(np.percentile(all_returns, 25)) if len(all_returns) else 0.0,
        },
        'rtg': {
            'max': float(np.max(all_rtg_flat)),
            'min': float(np.min(all_rtg_flat)),
            'mean': float(np.mean(all_rtg_flat)),
            'std': float(np.std(all_rtg_flat)),
        },
        'return_scale': float(return_scale_good),
        'return_scale_all': float(return_scale_all),
        'rtg_norm_p1': p1,
        'rtg_norm_p99': p99,
    }

    print(f"  Return scale (top 25%): {stats['return_scale']:.2f}")
    print(f"  Return scale (all): {stats['return_scale_all']:.2f}")
    print(f"  RTG_norm p1/p99: {p1:.3f} / {p99:.3f}")

    return stats


# =========================
# 训练 / 评估（全程使用统一 return_scale）
# =========================

def train(model, train_loader, val_loader, device, n_epochs, lr, save_dir):
    """训练模型"""
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    history = {'train': [], 'val': []}
    best_val = float('inf')

    for epoch in range(1, n_epochs + 1):
        model.train()
        train_losses = []
        for batch in tqdm(train_loader, desc=f'Epoch {epoch} Train', leave=False):
            states = batch['states'].to(device)
            actions = batch['actions'].to(device)
            rtg = batch['returns_to_go'].to(device)
            ts = batch['timesteps'].to(device)
            mask = batch['attention_mask'].to(device)

            _, action_preds, _ = model(states, actions, rtg, ts, mask)

            mask_exp = mask.unsqueeze(-1)
            loss = ((action_preds - actions) ** 2 * mask_exp).sum() / mask_exp.sum()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
            optimizer.step()

            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                states = batch['states'].to(device)
                actions = batch['actions'].to(device)
                rtg = batch['returns_to_go'].to(device)
                ts = batch['timesteps'].to(device)
                mask = batch['attention_mask'].to(device)

                _, action_preds, _ = model(states, actions, rtg, ts, mask)

                mask_exp = mask.unsqueeze(-1)
                loss = ((action_preds - actions) ** 2 * mask_exp).sum() / mask_exp.sum()
                val_losses.append(loss.item())

        scheduler.step()

        train_loss = float(np.mean(train_losses)) if train_losses else float('nan')
        val_loss = float(np.mean(val_losses)) if val_losses else float('nan')
        history['train'].append(train_loss)
        history['val'].append(val_loss)

        if epoch % 5 == 0 or epoch == 1:
            print(f'Epoch {epoch:3d}/{n_epochs} | Train: {train_loss:.6f} | Val: {val_loss:.6f}')

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_model.pt'))

    return history, best_val


def evaluate(model, test_trajectories, device, max_len, return_scale, gamma=1.0, max_ep_len=2000):
    """在测试集上评估模型（使用真实RTG，且不再重算 return_scale）"""
    model.eval()
    results = []

    print(f"\n在 {len(test_trajectories)} 条测试轨迹上评估...")
    for idx, traj in enumerate(tqdm(test_trajectories, desc='Evaluating on Test Set')):
        states = traj['states']
        actions = traj['actions']
        rtg = discount_cumsum(traj['rewards'], gamma=gamma) / return_scale  # ✅ 使用统一 scale

        predicted = []
        T = len(states)

        for t in range(T):
            start = max(0, t - max_len + 1)
            ctx_s = states[start:t+1]
            ctx_a = actions[start:t+1]
            ctx_r = rtg[start:t+1].reshape(-1, 1)
            ctx_t = np.arange(start, t+1)
            ctx_t = np.clip(ctx_t, 0, max_ep_len - 1)

            seq_len = len(ctx_s)

            if seq_len < max_len:
                pad = max_len - seq_len
                ctx_s = np.vstack([np.zeros((pad, states.shape[1])), ctx_s])
                ctx_a = np.vstack([np.zeros((pad, actions.shape[1])), ctx_a])
                ctx_r = np.vstack([np.zeros((pad, 1)), ctx_r])
                ctx_t = np.concatenate([np.zeros(pad, dtype=np.int64), ctx_t])
                attn_mask = np.concatenate(
                    [np.zeros(pad, dtype=np.float32),
                     np.ones(seq_len, dtype=np.float32)]
                )
            else:
                attn_mask = np.ones(max_len, dtype=np.float32)

            s_t = torch.tensor(ctx_s, dtype=torch.float32, device=device).unsqueeze(0)
            a_t = torch.tensor(ctx_a, dtype=torch.float32, device=device).unsqueeze(0)
            r_t = torch.tensor(ctx_r, dtype=torch.float32, device=device).unsqueeze(0)
            t_t = torch.tensor(ctx_t, dtype=torch.long, device=device).unsqueeze(0)
            m_t = torch.tensor(attn_mask, dtype=torch.float32, device=device).unsqueeze(0)

            with torch.no_grad():
                _, a_pred, _ = model(s_t, a_t, r_t, t_t, m_t)

            predicted.append(a_pred[:, -1].cpu().numpy().flatten())

        predicted = np.array(predicted)

        if not np.isfinite(predicted).all() or not np.isfinite(actions).all():
            continue

        mse = np.mean((predicted - actions) ** 2)
        if not np.isfinite(mse):
            continue

        results.append({
            'predicted': predicted,
            'true': actions,
            'mse': float(mse),
            'traj_idx': idx,
            'true_rtg': rtg * return_scale,  # 保存未归一化的 RTG
        })

    return results


# =========================
# Target-conditioned / RTG 预测相关
# =========================

def predict_with_target(model, initial_state, target_rtg, trajectory_length,
                        device, max_len, return_scale, state_dim, action_dim, max_ep_len=2000):
    """
    给定初始状态和目标回报，预测最优控制策略（保留你的原实现）
    """
    model.eval()

    states = [initial_state.copy()]
    actions = [np.zeros(action_dim)]
    rtgs = [target_rtg / return_scale]

    predicted_actions = []
    predicted_rtgs = [target_rtg]

    for t in range(trajectory_length):
        start = max(0, t - max_len + 1)

        ctx_s = np.array(states[start:t+1])
        ctx_a = np.array(actions[start:t+1])
        ctx_r = np.array(rtgs[start:t+1]).reshape(-1, 1)
        ctx_t = np.arange(start, t+1)
        ctx_t = np.clip(ctx_t, 0, max_ep_len - 1)

        seq_len = len(ctx_s)

        if seq_len < max_len:
            pad = max_len - seq_len
            ctx_s = np.vstack([np.zeros((pad, state_dim)), ctx_s])
            ctx_a = np.vstack([np.zeros((pad, action_dim)), ctx_a])
            ctx_r = np.vstack([np.zeros((pad, 1)), ctx_r])
            ctx_t = np.concatenate([np.zeros(pad, dtype=np.int64), ctx_t])
            attn_mask = np.concatenate([
                np.zeros(pad, dtype=np.float32),
                np.ones(seq_len, dtype=np.float32)
            ])
        else:
            attn_mask = np.ones(max_len, dtype=np.float32)

        s_t = torch.tensor(ctx_s, dtype=torch.float32, device=device).unsqueeze(0)
        a_t = torch.tensor(ctx_a, dtype=torch.float32, device=device).unsqueeze(0)
        r_t = torch.tensor(ctx_r, dtype=torch.float32, device=device).unsqueeze(0)
        t_t = torch.tensor(ctx_t, dtype=torch.long, device=device).unsqueeze(0)
        m_t = torch.tensor(attn_mask, dtype=torch.float32, device=device).unsqueeze(0)

        with torch.no_grad():
            state_preds, action_preds, return_preds = model(s_t, a_t, r_t, t_t, m_t)

        pred_action = action_preds[:, -1].cpu().numpy().flatten()
        predicted_actions.append(pred_action)

        actions[-1] = pred_action

        if t < trajectory_length - 1:
            next_state = states[-1].copy()
            states.append(next_state)
            actions.append(np.zeros(action_dim))

            avg_reward_per_step = target_rtg / trajectory_length
            next_rtg = rtgs[-1] - avg_reward_per_step / return_scale
            rtgs.append(next_rtg)
            predicted_rtgs.append(next_rtg * return_scale)

    return {
        'actions': np.array(predicted_actions),
        'rtgs': np.array(predicted_rtgs),
        'target_rtg': target_rtg,
    }


def predict_rtg_trajectory(model, trajectory, device, max_len, return_scale, gamma=1.0, max_ep_len=2000):
    """
    预测轨迹中每个时刻的 RTG（使用真实状态和动作）
    """
    model.eval()

    states = trajectory['states']
    actions = trajectory['actions']
    true_rtg = discount_cumsum(trajectory['rewards'], gamma=gamma)

    T = len(states)
    predicted_rtgs = []

    for t in range(T):
        start = max(0, t - max_len + 1)
        ctx_s = states[start:t+1]
        ctx_a = actions[start:t+1]
        ctx_r = (true_rtg[start:t+1] / return_scale).reshape(-1, 1)
        ctx_t = np.arange(start, t+1)
        ctx_t = np.clip(ctx_t, 0, max_ep_len - 1)

        seq_len = len(ctx_s)

        if seq_len < max_len:
            pad = max_len - seq_len
            ctx_s = np.vstack([np.zeros((pad, states.shape[1])), ctx_s])
            ctx_a = np.vstack([np.zeros((pad, actions.shape[1])), ctx_a])
            ctx_r = np.vstack([np.zeros((pad, 1)), ctx_r])
            ctx_t = np.concatenate([np.zeros(pad, dtype=np.int64), ctx_t])
            attn_mask = np.concatenate([
                np.zeros(pad, dtype=np.float32),
                np.ones(seq_len, dtype=np.float32)
            ])
        else:
            attn_mask = np.ones(max_len, dtype=np.float32)

        s_t = torch.tensor(ctx_s, dtype=torch.float32, device=device).unsqueeze(0)
        a_t = torch.tensor(ctx_a, dtype=torch.float32, device=device).unsqueeze(0)
        r_t = torch.tensor(ctx_r, dtype=torch.float32, device=device).unsqueeze(0)
        t_t = torch.tensor(ctx_t, dtype=torch.long, device=device).unsqueeze(0)
        m_t = torch.tensor(attn_mask, dtype=torch.float32, device=device).unsqueeze(0)

        with torch.no_grad():
            _, _, return_preds = model(s_t, a_t, r_t, t_t, m_t)

        pred_rtg = return_preds[:, -1].cpu().numpy().flatten()[0] * return_scale
        predicted_rtgs.append(pred_rtg)

    return {
        'true_rtg': true_rtg,
        'predicted_rtg': np.array(predicted_rtgs),
        'timesteps': np.arange(T),
    }


def compute_realistic_rtg_sequence(target_rtg, reference_trajectory, return_scale,
                                  gamma=1.0, clip_p1=None, clip_p99=None):
    """
    根据参考轨迹 RTG 形状（ref_rtg / ref_rtg[0]）缩放到 target_rtg，再归一化

    ✅ 不再强制：非负 / 单调递减
    ✅ 可选：在归一化域里用 p1/p99 做裁剪（推荐用 train 的统计）
    """
    ref_rewards = reference_trajectory['rewards']
    ref_rtg = discount_cumsum(ref_rewards, gamma=gamma)

    denom = ref_rtg[0] if abs(ref_rtg[0]) > 1e-8 else 1.0
    ref_shape = ref_rtg / denom  # 允许正负形状

    rtg_sequence = ref_shape * float(target_rtg)
    rtg_norm = rtg_sequence / float(return_scale)

    if clip_p1 is not None and clip_p99 is not None:
        rtg_norm = np.clip(rtg_norm, clip_p1, clip_p99)

    return rtg_norm


def compare_target_policies(model, trajectory, target_levels, device, max_len,
                            return_scale, return_stats, max_ep_len=2000,
                            multipliers=None, gamma=1.0):
    """
    对比不同目标值下的控制策略
    （保留你原功能，但用统一 return_scale，并使用 train p1/p99 裁剪 rtg_norm）
    """
    model.eval()

    states = trajectory['states']
    T = len(states)
    state_dim = states.shape[1]
    action_dim = trajectory['actions'].shape[1]

    current_return = float(np.sum(trajectory['rewards']))

    target_rtgs = {}

    for level in target_levels:
        if isinstance(level, (int, float)):
            target_rtgs[f'target_{level:.1f}'] = float(level)
        elif level == 'high':
            target_rtgs['high (p90)'] = float(return_stats['total_return']['p90'])
        elif level == 'medium':
            target_rtgs['medium (p50)'] = float(return_stats['total_return']['p50'])
        elif level == 'low':
            target_rtgs['low (p25)'] = float(return_stats['total_return']['p25'])
        elif level == 'max':
            target_rtgs['max'] = float(return_stats['total_return']['max'])

    if multipliers is not None:
        for mult in multipliers:
            target_value = current_return * float(mult)
            target_rtgs[f'{mult:.1f}x current ({target_value:.1f})'] = float(target_value)

    results = {'true_actions': trajectory['actions']}

    clip_p1 = return_stats.get('rtg_norm_p1', None)
    clip_p99 = return_stats.get('rtg_norm_p99', None)

    for name, target_rtg in target_rtgs.items():
        print(f"  预测目标 '{name}': RTG = {target_rtg:.2f}")

        rtg_sequence = compute_realistic_rtg_sequence(
            target_rtg, trajectory, return_scale,
            gamma=gamma, clip_p1=clip_p1, clip_p99=clip_p99
        )

        predicted_actions = []

        for t in range(T):
            start = max(0, t - max_len + 1)
            ctx_s = states[start:t+1]

            # 使用预测的动作历史（你的原逻辑保留）
            if t == 0:
                ctx_a = np.zeros((1, action_dim))
            else:
                ctx_a = np.vstack([
                    np.zeros((1, action_dim)) if start == 0 else predicted_actions[start-1:start],
                    np.array(predicted_actions[max(0, start):t]) if t > start else np.zeros((0, action_dim))
                ])
                if len(ctx_a) < t - start + 1:
                    ctx_a = np.vstack([ctx_a, np.zeros((1, action_dim))])

            if len(ctx_a) < len(ctx_s):
                ctx_a = np.vstack([np.zeros((len(ctx_s) - len(ctx_a), action_dim)), ctx_a])
            elif len(ctx_a) > len(ctx_s):
                ctx_a = ctx_a[-len(ctx_s):]

            ctx_r = rtg_sequence[start:t+1].reshape(-1, 1)
            ctx_t = np.arange(start, t+1)
            ctx_t = np.clip(ctx_t, 0, max_ep_len - 1)

            seq_len = len(ctx_s)

            if seq_len < max_len:
                pad = max_len - seq_len
                ctx_s = np.vstack([np.zeros((pad, state_dim)), ctx_s])
                ctx_a = np.vstack([np.zeros((pad, action_dim)), ctx_a])
                ctx_r = np.vstack([np.zeros((pad, 1)), ctx_r])
                ctx_t = np.concatenate([np.zeros(pad, dtype=np.int64), ctx_t])
                attn_mask = np.concatenate([
                    np.zeros(pad, dtype=np.float32),
                    np.ones(seq_len, dtype=np.float32)
                ])
            else:
                attn_mask = np.ones(max_len, dtype=np.float32)

            s_t = torch.tensor(ctx_s, dtype=torch.float32, device=device).unsqueeze(0)
            a_t = torch.tensor(ctx_a, dtype=torch.float32, device=device).unsqueeze(0)
            r_t = torch.tensor(ctx_r, dtype=torch.float32, device=device).unsqueeze(0)
            t_t = torch.tensor(ctx_t, dtype=torch.long, device=device).unsqueeze(0)
            m_t = torch.tensor(attn_mask, dtype=torch.float32, device=device).unsqueeze(0)

            with torch.no_grad():
                _, action_preds, _ = model(s_t, a_t, r_t, t_t, m_t)

            pred_action = action_preds[:, -1].cpu().numpy().flatten()
            predicted_actions.append(pred_action)

        results[name] = {
            'actions': np.array(predicted_actions),
            'target_rtg': float(target_rtg),
            'rtg_sequence': rtg_sequence * return_scale,  # 反归一化保存
        }

    return results


# =========================
# 绘图函数（你的原实现全保留）
# =========================

def plot_rtg_prediction(rtg_results, save_path, traj_idx=0):
    """绘制 RTG 预测对比图"""
    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(rtg_results['timesteps'], rtg_results['true_rtg'],
            '-', linewidth=2, label='True RTG', color='#1f77b4')
    ax.plot(rtg_results['timesteps'], rtg_results['predicted_rtg'],
            '--', linewidth=2, label='Predicted RTG', color='#ff7f0e')

    ax.fill_between(rtg_results['timesteps'],
                    rtg_results['true_rtg'],
                    rtg_results['predicted_rtg'],
                    alpha=0.2, color='gray')

    mse = np.mean((rtg_results['true_rtg'] - rtg_results['predicted_rtg']) ** 2)

    ax.set_xlabel('Timestep', fontsize=12)
    ax.set_ylabel('Return-to-Go', fontsize=12)
    ax.set_title(f'RTG Prediction (Trajectory {traj_idx})\nMSE: {mse:.4f}', fontsize=14)
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_trajectory_predictions(
    result,
    test_idx,
    global_idx,
    save_dir,
    action_names=None,
    penicillin_series=None,
    penicillin_name=None,
):
    """
    为单条测试轨迹绘制所有控制量的预测结果
    """
    true = result['true']
    pred = result['predicted']
    mse = result['mse']

    T = true.shape[0]
    action_dim = true.shape[1]

    folder_name = f'test_{test_idx:03d}_global_{global_idx:03d}'
    traj_dir = os.path.join(save_dir, folder_name)
    os.makedirs(traj_dir, exist_ok=True)

    x = np.arange(T)

    # 1. 为每个控制量单独绘图
    for i in range(action_dim):
        fig, ax = plt.subplots(figsize=(12, 5))

        if action_names is not None and i < len(action_names):
            name = action_names[i]
        else:
            name = f'Action_{i}'

        ax.plot(x, true[:, i], '-', linewidth=2, color='#1f77b4',
                label='True', alpha=0.8)
        ax.plot(x, pred[:, i], '--', linewidth=2, color='#ff7f0e',
                label='Predicted', alpha=0.8)

        action_mse = np.mean((true[:, i] - pred[:, i]) ** 2)

        ax.set_xlabel('Timestep', fontsize=12)
        ax.set_ylabel('Action Value (Normalized)', fontsize=12)
        ax.set_title(
            f'Test Trajectory {test_idx} (Global #{global_idx}) - {name}\nMSE: {action_mse:.6f}',
            fontsize=14,
        )
        ax.grid(True, alpha=0.3)

        if penicillin_series is not None:
            ax2 = ax.twinx()
            ax2.plot(
                x,
                penicillin_series,
                '-',
                linewidth=1.5,
                color='gray',
                alpha=0.6,
                label=penicillin_name or 'Penicillin',
            )
            ax2.set_ylabel(penicillin_name or 'Penicillin concentration', fontsize=12)

            lines1, labels1 = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(
                lines1 + lines2,
                labels1 + labels2,
                loc='best',
                fontsize=10,
            )
        else:
            ax.legend(loc='best', fontsize=10)

        ax.fill_between(x, true[:, i], pred[:, i],
                        alpha=0.2, color='gray')

        plt.tight_layout()

        safe_name = name.replace('/', '_').replace(':', '_').replace(' ', '_')
        save_path = os.path.join(traj_dir, f'{i:02d}_{safe_name}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    # 2. 汇总网格图
    n_cols = 3
    n_rows = (action_dim + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))
    axes = axes.flatten() if action_dim > 1 else [axes]

    for i in range(action_dim):
        ax = axes[i]

        if action_names is not None and i < len(action_names):
            name = action_names[i]
        else:
            name = f'Action_{i}'

        ax.plot(x, true[:, i], '-', linewidth=1.5, label='True', alpha=0.8)
        ax.plot(x, pred[:, i], '--', linewidth=1.5, label='Predicted', alpha=0.8)

        action_mse = np.mean((true[:, i] - pred[:, i]) ** 2)

        ax.set_xlabel('Timestep', fontsize=9)
        ax.set_ylabel('Action', fontsize=9)
        ax.set_title(f'{name}\nMSE: {action_mse:.4f}', fontsize=10)
        ax.grid(True, alpha=0.3)

        if penicillin_series is not None:
            ax2 = ax.twinx()
            ax2.plot(x, penicillin_series, '-', linewidth=0.8,
                     color='gray', alpha=0.5)
            ax2.set_ylabel('Penicillin', fontsize=8)

        if i == 0:
            ax.legend(loc='best', fontsize=8)

    for i in range(action_dim, len(axes)):
        axes[i].set_visible(False)

    plt.suptitle(
        f'Test Trajectory {test_idx} (Global #{global_idx}) - All Control Variables\n'
        f'Overall MSE: {mse:.6f}',
        fontsize=14,
        y=1.01,
    )
    plt.tight_layout()

    grid_name = f'{folder_name}_grid.png'
    save_path = os.path.join(traj_dir, grid_name)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved grid plot: {folder_name}/{grid_name}')

    return traj_dir


def plot_target_comparison(comparison_results, save_dir, action_names=None):
    """绘制不同目标下的控制策略对比图"""

    target_names = [k for k in comparison_results.keys() if k != 'true_actions']
    true_actions = comparison_results['true_actions']

    T = true_actions.shape[0]
    action_dim = true_actions.shape[1]

    comparison_dir = os.path.join(save_dir, 'target_comparison')
    os.makedirs(comparison_dir, exist_ok=True)

    colors = plt.cm.tab10(np.linspace(0, 1, len(target_names) + 1))

    print(f"\n绘制 {action_dim} 个控制量的目标对比图...")

    for i in range(action_dim):
        fig, ax = plt.subplots(figsize=(14, 6))

        if action_names is not None and i < len(action_names):
            name = action_names[i]
        else:
            name = f'Action_{i}'

        ax.plot(np.arange(T), true_actions[:, i], '-', linewidth=2.5,
                label='True Actions', color='black', alpha=0.8)

        for j, target_name in enumerate(target_names):
            pred_actions = comparison_results[target_name]['actions']
            target_rtg = comparison_results[target_name]['target_rtg']
            ax.plot(np.arange(T), pred_actions[:, i], '--', linewidth=1.5,
                    label=f'{target_name} (RTG={target_rtg:.1f})',
                    color=colors[j+1], alpha=0.8)

        ax.set_xlabel('Timestep', fontsize=12)
        ax.set_ylabel('Action Value (Normalized)', fontsize=12)
        ax.set_title(f'{name}\nControl Policy under Different Target Returns', fontsize=14)
        ax.legend(loc='best', fontsize=9, ncol=2)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        safe_name = name.replace('/', '_').replace(':', '_').replace(' ', '_')
        save_path = os.path.join(comparison_dir, f'{i:02d}_{safe_name}_comparison.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"  [{i+1}/{action_dim}] Saved: {safe_name}_comparison.png")

    # 汇总图
    n_cols = 3
    n_rows = (action_dim + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 4*n_rows))
    axes = axes.flatten() if action_dim > 1 else [axes]

    for i in range(action_dim):
        ax = axes[i]

        if action_names is not None and i < len(action_names):
            name = action_names[i]
        else:
            name = f'Action_{i}'

        ax.plot(np.arange(T), true_actions[:, i], '-', linewidth=2,
                label='True', color='black', alpha=0.8)

        for j, target_name in enumerate(target_names):
            pred_actions = comparison_results[target_name]['actions']
            ax.plot(np.arange(T), pred_actions[:, i], '--', linewidth=1.2,
                    label=target_name, color=colors[j+1], alpha=0.7)

        ax.set_xlabel('Timestep', fontsize=9)
        ax.set_ylabel('Value', fontsize=9)
        ax.set_title(name, fontsize=10)
        ax.grid(True, alpha=0.3)

        if i == 0:
            ax.legend(loc='best', fontsize=7)

    for i in range(action_dim, len(axes)):
        axes[i].set_visible(False)

    plt.suptitle('Control Policies under Different Target Returns', fontsize=14, y=1.01)
    plt.tight_layout()

    save_path = os.path.join(save_dir, 'target_comparison_grid.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\nTarget comparison grid saved to {save_path}')


def plot_multiplier_comparison(model, trajectory, multipliers, device, max_len,
                               return_scale, return_stats, max_ep_len, save_dir,
                               action_names=None, gamma=1.0):
    """
    专门绘制基于当前轨迹倍数的目标对比图
    （仅改：rtg_sequence 使用统一 return_scale + train p1/p99 裁剪）
    """
    model.eval()

    states = trajectory['states']
    T = len(states)
    state_dim = states.shape[1]
    action_dim = trajectory['actions'].shape[1]
    true_actions = trajectory['actions']

    current_return = float(np.sum(trajectory['rewards']))
    max_return = float(return_stats['total_return']['max'])

    results = {'true_actions': true_actions, 'current_return': current_return}

    print(f"\n  当前轨迹回报: {current_return:.2f}")
    print(f"  数据集最大回报(Train): {max_return:.2f}")
    print(f"  测试倍数: {multipliers}")

    clip_p1 = return_stats.get('rtg_norm_p1', None)
    clip_p99 = return_stats.get('rtg_norm_p99', None)

    for mult in multipliers:
        target_rtg = current_return * float(mult)
        is_extrapolation = target_rtg > max_return
        status = "⚠️ 外推" if is_extrapolation else "✓ 内插"
        print(f"    {mult:.1f}x = {target_rtg:.2f} {status}")

        rtg_sequence = compute_realistic_rtg_sequence(
            target_rtg, trajectory, return_scale,
            gamma=gamma, clip_p1=clip_p1, clip_p99=clip_p99
        )

        predicted_actions = []

        for t in range(T):
            start = max(0, t - max_len + 1)
            ctx_s = states[start:t+1]

            if t == 0:
                ctx_a = np.zeros((1, action_dim))
            else:
                ctx_a = np.vstack([
                    np.zeros((1, action_dim)) if start == 0 else predicted_actions[start-1:start],
                    np.array(predicted_actions[max(0, start):t]) if t > start else np.zeros((0, action_dim))
                ])
                if len(ctx_a) < t - start + 1:
                    ctx_a = np.vstack([ctx_a, np.zeros((1, action_dim))])

            if len(ctx_a) < len(ctx_s):
                ctx_a = np.vstack([np.zeros((len(ctx_s) - len(ctx_a), action_dim)), ctx_a])
            elif len(ctx_a) > len(ctx_s):
                ctx_a = ctx_a[-len(ctx_s):]

            ctx_r = rtg_sequence[start:t+1].reshape(-1, 1)
            ctx_t = np.arange(start, t+1)
            ctx_t = np.clip(ctx_t, 0, max_ep_len - 1)

            seq_len = len(ctx_s)

            if seq_len < max_len:
                pad = max_len - seq_len
                ctx_s = np.vstack([np.zeros((pad, state_dim)), ctx_s])
                ctx_a = np.vstack([np.zeros((pad, action_dim)), ctx_a])
                ctx_r = np.vstack([np.zeros((pad, 1)), ctx_r])
                ctx_t = np.concatenate([np.zeros(pad, dtype=np.int64), ctx_t])
                attn_mask = np.concatenate([
                    np.zeros(pad, dtype=np.float32),
                    np.ones(seq_len, dtype=np.float32)
                ])
            else:
                attn_mask = np.ones(max_len, dtype=np.float32)

            s_t = torch.tensor(ctx_s, dtype=torch.float32, device=device).unsqueeze(0)
            a_t = torch.tensor(ctx_a, dtype=torch.float32, device=device).unsqueeze(0)
            r_t = torch.tensor(ctx_r, dtype=torch.float32, device=device).unsqueeze(0)
            t_t = torch.tensor(ctx_t, dtype=torch.long, device=device).unsqueeze(0)
            m_t = torch.tensor(attn_mask, dtype=torch.float32, device=device).unsqueeze(0)

            with torch.no_grad():
                _, action_preds, _ = model(s_t, a_t, r_t, t_t, m_t)

            pred_action = action_preds[:, -1].cpu().numpy().flatten()
            predicted_actions.append(pred_action)

        results[f'{mult:.1f}x'] = {
            'actions': np.array(predicted_actions),
            'target_rtg': float(target_rtg),
            'is_extrapolation': bool(is_extrapolation),
        }

    mult_dir = os.path.join(save_dir, 'multiplier_comparison')
    os.makedirs(mult_dir, exist_ok=True)

    cmap = plt.cm.coolwarm
    colors = [cmap(i / (len(multipliers) - 1)) for i in range(len(multipliers))] if len(multipliers) > 1 else [cmap(0.5)]

    print(f"\n绘制 {action_dim} 个控制量的倍数目标对比图...")

    for i in range(action_dim):
        fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [3, 1]})

        if action_names is not None and i < len(action_names):
            name = action_names[i]
        else:
            name = f'Action_{i}'

        ax = axes[0]
        ax.plot(np.arange(T), true_actions[:, i], '-', linewidth=3,
                label='True Actions', color='black', alpha=0.9)

        for j, mult in enumerate(multipliers):
            key = f'{mult:.1f}x'
            pred_actions = results[key]['actions']
            target_rtg = results[key]['target_rtg']
            is_extrap = results[key]['is_extrapolation']

            linestyle = ':' if is_extrap else '--'
            label = f'{mult:.1f}x (RTG={target_rtg:.1f})' + (' ⚠️' if is_extrap else '')

            ax.plot(np.arange(T), pred_actions[:, i], linestyle, linewidth=2,
                    label=label, color=colors[j], alpha=0.8)

        ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
        ax.set_xlabel('Timestep', fontsize=12)
        ax.set_ylabel('Action Value (Normalized)', fontsize=12)
        ax.set_title(
            f'{name}\nControl Policy vs Target Return Multiplier\n'
            f'(Current Return: {current_return:.2f}, Max in Train: {max_return:.2f})',
            fontsize=14
        )
        ax.legend(loc='best', fontsize=10, ncol=2)
        ax.grid(True, alpha=0.3)

        ax2 = axes[1]
        baseline_actions = results['1.0x']['actions'][:, i] if '1.0x' in results else results[f'{multipliers[0]:.1f}x']['actions'][:, i]

        for j, mult in enumerate(multipliers):
            if mult == 1.0:
                continue
            key = f'{mult:.1f}x'
            pred_actions = results[key]['actions'][:, i]
            diff = pred_actions - baseline_actions

            ax2.plot(np.arange(T), diff, '-', linewidth=1.5,
                     label=f'{mult:.1f}x - 1.0x', color=colors[j], alpha=0.8)

        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax2.set_xlabel('Timestep', fontsize=12)
        ax2.set_ylabel('Difference from 1.0x', fontsize=10)
        ax2.set_title('Action Difference (relative to 1.0x baseline)', fontsize=11)
        ax2.legend(loc='best', fontsize=9)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        safe_name = name.replace('/', '_').replace(':', '_').replace(' ', '_')
        save_path = os.path.join(mult_dir, f'{i:02d}_{safe_name}_multiplier.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"  [{i+1}/{action_dim}] Saved: {safe_name}_multiplier.png")

    # 汇总网格图
    n_cols = 3
    n_rows = (action_dim + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 4*n_rows))
    axes = axes.flatten() if action_dim > 1 else [axes]

    for i in range(action_dim):
        ax = axes[i]

        if action_names is not None and i < len(action_names):
            name = action_names[i]
        else:
            name = f'Action_{i}'

        ax.plot(np.arange(T), true_actions[:, i], '-', linewidth=2,
                label='True', color='black', alpha=0.8)

        for j, mult in enumerate(multipliers):
            key = f'{mult:.1f}x'
            pred_actions = results[key]['actions']
            is_extrap = results[key]['is_extrapolation']
            linestyle = ':' if is_extrap else '--'

            ax.plot(np.arange(T), pred_actions[:, i], linestyle, linewidth=1.2,
                    label=f'{mult:.1f}x', color=colors[j], alpha=0.7)

        ax.set_xlabel('Timestep', fontsize=9)
        ax.set_ylabel('Value', fontsize=9)
        ax.set_title(name, fontsize=10)
        ax.grid(True, alpha=0.3)

        if i == 0:
            ax.legend(loc='best', fontsize=7)

    for i in range(action_dim, len(axes)):
        axes[i].set_visible(False)

    plt.suptitle(
        f'Control Policies under RTG Multipliers\n'
        f'(Current: {current_return:.2f}, Max(Train): {max_return:.2f}, Dotted = Extrapolation)',
        fontsize=14, y=1.02
    )
    plt.tight_layout()

    save_path = os.path.join(save_dir, 'multiplier_comparison_grid.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\nMultiplier comparison grid saved to {save_path}')

    # 保存倍数对比统计
    mult_stats = {
        'current_return': float(current_return),
        'max_return_in_train': float(max_return),
        'multipliers': {},
    }

    for mult in multipliers:
        key = f'{mult:.1f}x'
        target_rtg = results[key]['target_rtg']
        pred_actions = results[key]['actions']
        mse = float(np.mean((pred_actions - true_actions) ** 2))

        if mult != 1.0 and '1.0x' in results:
            diff_from_1x = float(np.mean(np.abs(pred_actions - results['1.0x']['actions'])))
        else:
            diff_from_1x = 0.0

        mult_stats['multipliers'][key] = {
            'target_rtg': float(target_rtg),
            'is_extrapolation': bool(results[key]['is_extrapolation']),
            'mse_vs_true': mse,
            'mean_abs_diff_from_1x': diff_from_1x,
        }

    with open(os.path.join(save_dir, 'multiplier_stats.json'), 'w') as f:
        json.dump(mult_stats, f, indent=2)

    print(f'Multiplier statistics saved to {save_dir}/multiplier_stats.json')


def plot_individual_actions(results, save_dir, action_names=None):
    """为每个控制量单独绘制预测vs真实的对比图（已被plot_trajectory_predictions替代）"""
    if len(results) == 0:
        print("[WARN] No valid results to plot individual actions.")
        return

    sample = results[0]
    true = sample['true']
    pred = sample['predicted']
    T = true.shape[0]
    action_dim = true.shape[1]

    actions_dir = os.path.join(save_dir, 'action_plots')
    os.makedirs(actions_dir, exist_ok=True)

    print(f"\n绘制 {action_dim} 个控制量的单独对比图...")

    for i in range(action_dim):
        fig, ax = plt.subplots(figsize=(12, 5))

        if action_names is not None and i < len(action_names):
            name = action_names[i]
        else:
            name = f'Action_{i}'

        ax.plot(np.arange(T), true[:, i], '-', linewidth=2, color='#1f77b4',
                label='True', alpha=0.8)
        ax.plot(np.arange(T), pred[:, i], '--', linewidth=2, color='#ff7f0e',
                label='Predicted', alpha=0.8)

        action_mse = np.mean((true[:, i] - pred[:, i]) ** 2)

        ax.set_xlabel('Timestep', fontsize=12)
        ax.set_ylabel('Value (Normalized)', fontsize=12)
        ax.set_title(f'{name}\nMSE: {action_mse:.6f}', fontsize=14)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

        ax.fill_between(np.arange(T), true[:, i], pred[:, i],
                        alpha=0.2, color='gray')

        plt.tight_layout()

        safe_name = name.replace('/', '_').replace(':', '_').replace(' ', '_')
        save_path = os.path.join(actions_dir, f'{i:02d}_{safe_name}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"  [{i+1}/{action_dim}] Saved: {safe_name}.png (MSE: {action_mse:.6f})")

    print(f"\n所有控制量对比图已保存到: {actions_dir}")


def plot_all(history, results, save_dir, action_names=None, split_info=None):
    """绘制所有结果（主汇总图）"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Training curve
    ax = axes[0, 0]
    if history['train']:
        ax.plot(history['train'], label='Train')
        ax.plot(history['val'], label='Val')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Training Curves')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # 2. MSE distribution (Test Set)
    ax = axes[0, 1]
    mses = [r['mse'] for r in results if np.isfinite(r['mse'])]
    if len(mses) == 0:
        print("[WARN] 所有 MSE 都是 NaN 或 Inf，跳过 MSE 直方图绘制。")
    else:
        ax.hist(mses, bins=15, edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(mses), color='r', linestyle='--', label=f'Mean: {np.mean(mses):.4f}')
        ax.set_xlabel('MSE')
        ax.set_ylabel('Count')
        ax.set_title('Test Set MSE Distribution')
        ax.legend()

    # 3. Sample prediction overview
    ax = axes[1, 0]
    if len(results) > 0:
        sample = results[0]
        true = sample['true']
        pred = sample['predicted']
        T = min(100, true.shape[0])
        action_dim = true.shape[1]
        k = min(3, action_dim)

        for i in range(k):
            if action_names is not None and i < len(action_names):
                name = action_names[i]
            else:
                name = f'Action_{i}'

            ax.plot(np.arange(T), true[:T, i], '-', alpha=0.7, label=f'True {name}')
            ax.plot(np.arange(T), pred[:T, i], '--', alpha=0.7, label=f'Pred {name}')

        ax.set_xlabel('Timestep')
        ax.set_ylabel('Action')
        ax.set_title(f'Test Sample Overview (First {k} Actions)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # 4. Per-action MSE
    ax = axes[1, 1]
    if len(results) > 0:
        per_action = []
        for r in results:
            per_action.append(np.mean((r['predicted'] - r['true']) ** 2, axis=0))
        per_action = np.mean(per_action, axis=0)
        action_dim = len(per_action)

        ax.bar(range(action_dim), per_action, edgecolor='black')
        ax.set_xlabel('Action Dimension')
        ax.set_ylabel('MSE')
        ax.set_title('Per-Action MSE (Test Set)')

        if action_names is not None:
            ax.set_xticks(range(action_dim))
            ax.set_xticklabels(action_names, rotation=45, ha='right', fontsize=8)

        ax.grid(True, alpha=0.3, axis='y')

    if split_info:
        fig.suptitle(
            f"Train: {split_info['train']} | Val: {split_info['val']} | Test: {split_info['test']} trajectories",
            fontsize=11, y=1.02
        )

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'results.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Summary plot saved to {save_dir}/results.png')


def plot_all_actions_grid(results, save_dir, action_names=None):
    """将所有控制量放在一张大图中"""
    if len(results) == 0:
        return

    sample = results[0]
    true = sample['true']
    pred = sample['predicted']
    T = true.shape[0]
    action_dim = true.shape[1]

    n_cols = 3
    n_rows = (action_dim + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    axes = axes.flatten() if action_dim > 1 else [axes]

    for i in range(action_dim):
        ax = axes[i]

        if action_names is not None and i < len(action_names):
            name = action_names[i]
        else:
            name = f'Action_{i}'

        ax.plot(np.arange(T), true[:, i], '-', linewidth=1.5, label='True', alpha=0.8)
        ax.plot(np.arange(T), pred[:, i], '--', linewidth=1.5, label='Predicted', alpha=0.8)

        action_mse = np.mean((true[:, i] - pred[:, i]) ** 2)

        ax.set_xlabel('Timestep', fontsize=9)
        ax.set_ylabel('Value', fontsize=9)
        ax.set_title(f'{name}\nMSE: {action_mse:.4f}', fontsize=10)
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)

    for i in range(action_dim, len(axes)):
        axes[i].set_visible(False)

    plt.suptitle('Test Set: All Actions Predicted vs True', fontsize=14, y=1.01)
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'all_actions_grid.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Grid plot saved to {save_path}')


# =========================
# main（全量保留你的原流程 + 修复 return_scale 逻辑）
# =========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='100_Batches_IndPenSim_V3.csv')
    parser.add_argument('--output_dir', type=str, default='./output')
    parser.add_argument('--hidden_size', type=int, default=128)
    parser.add_argument('--n_layers', type=int, default=3)
    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--max_len', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--n_epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train_ratio', type=float, default=0.7)
    parser.add_argument('--val_ratio', type=float, default=0.15)
    parser.add_argument('--action_tanh', action='store_true')
    parser.add_argument('--skip_training', action='store_true',
                        help='Skip training and load existing model')
    parser.add_argument('--max_test_plots', type=int, default=None,
                        help='Maximum number of test trajectories to plot (default: all)')
    args = parser.parse_args()

    test_ratio = 1.0 - args.train_ratio - args.val_ratio
    if test_ratio <= 0:
        raise ValueError(f"train_ratio + val_ratio must be < 1.0")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.output_dir, exist_ok=True)

    print('='*60)
    print('Decision Transformer for IndPenSim')
    print('='*60)
    print(f'Device: {device}')
    print(f'Data split: Train {args.train_ratio:.0%} | Val {args.val_ratio:.0%} | Test {test_ratio:.0%}')
    print(f'Random seed: {args.seed}')

    config = vars(args).copy()
    config['test_ratio'] = test_ratio
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    gamma = 1.0
    max_ep_len = 2000

    # 1. 加载数据
    print('\n[1/7] Loading data...')
    processor = IndPenSimDataProcessor(normalize=True, gamma=gamma)
    trajectories = processor.load_and_process(args.data_path)
    processor.save(os.path.join(args.output_dir, 'processor.pkl'))

    state_dim = len(processor.state_columns)
    action_dim = len(processor.action_columns)
    print(f'Total trajectories: {len(trajectories)}, State dim: {state_dim}, Action dim: {action_dim}')

    # ✅ 2. 先划分 train/val/test（修复：避免 return_scale 用到 test）
    print('\n[2/7] Splitting data with random shuffle...')
    train_trajs, val_trajs, test_trajs, train_idx, val_idx, test_idx_arr = split_trajectories(
        trajectories, train_ratio=args.train_ratio, val_ratio=args.val_ratio, seed=args.seed
    )

    split_info = {
        'train': len(train_trajs), 'val': len(val_trajs), 'test': len(test_trajs),
        'train_indices': train_idx.tolist(), 'val_indices': val_idx.tolist(), 'test_indices': test_idx_arr.tolist(),
    }
    print(f'  Train: {len(train_trajs)}, Val: {len(val_trajs)}, Test: {len(test_trajs)}')

    with open(os.path.join(args.output_dir, 'split_info.json'), 'w') as f:
        json.dump(split_info, f, indent=2)

    test_indices = split_info['test_indices']

    # ✅ 3. 用 train 计算回报统计信息 / return_scale（修复）
    print('\n[3/7] Computing return statistics (TRAIN ONLY)...')
    return_stats = compute_return_statistics(train_trajs, gamma=gamma)
    return_scale = float(return_stats['return_scale'])
    print(f"  Total Return (Train) - Max: {return_stats['total_return']['max']:.2f}, "
          f"Min: {return_stats['total_return']['min']:.2f}, "
          f"Mean: {return_stats['total_return']['mean']:.2f}")
    print(f"  Unified Return Scale (Train): {return_scale:.2f}")

    with open(os.path.join(args.output_dir, 'return_stats.json'), 'w') as f:
        json.dump(return_stats, f, indent=2)

    # 你原本的奖励分布诊断（保留）
    print('\n*** 奖励分布分析 ***')
    all_rewards = []
    positive_rewards = []
    negative_rewards = []
    zero_rewards = []

    for traj in trajectories:
        for r in traj['rewards']:
            all_rewards.append(r)
            if r > 0:
                positive_rewards.append(r)
            elif r < 0:
                negative_rewards.append(r)
            else:
                zero_rewards.append(r)

    print(f"  总奖励数: {len(all_rewards)}")
    print(f"  正奖励数: {len(positive_rewards)} ({len(positive_rewards)/len(all_rewards)*100:.1f}%)")
    print(f"  负奖励数: {len(negative_rewards)} ({len(negative_rewards)/len(all_rewards)*100:.1f}%)")
    print(f"  零奖励数: {len(zero_rewards)} ({len(zero_rewards)/len(all_rewards)*100:.1f}%)")
    print(f"  平均奖励: {np.mean(all_rewards):.4f}")
    print(f"  奖励标准差: {np.std(all_rewards):.4f}")

    if len(negative_rewards) > 0:
        print(f"  ✅ 包含负奖励 - 模型可以学习避免产量下降")
        print(f"  负奖励范围: [{np.min(negative_rewards):.4f}, {np.max(negative_rewards):.4f}]")
    else:
        print(f"  ⚠️  没有负奖励 - 可能需要检查数据处理")

    reward_stats = {
        'total_count': len(all_rewards),
        'positive_count': len(positive_rewards),
        'negative_count': len(negative_rewards),
        'zero_count': len(zero_rewards),
        'mean': float(np.mean(all_rewards)),
        'std': float(np.std(all_rewards)),
        'min': float(np.min(all_rewards)),
        'max': float(np.max(all_rewards)),
    }
    with open(os.path.join(args.output_dir, 'reward_stats.json'), 'w') as f:
        json.dump(reward_stats, f, indent=2)
    
    # 4. 创建数据加载器并训练（统一 return_scale）
    print('\n[4/7] Training model...')
    model = DecisionTransformer(
        state_dim=state_dim, action_dim=action_dim,
        hidden_size=args.hidden_size, n_layers=args.n_layers, n_heads=args.n_heads,
        max_ep_len=max_ep_len, max_length=args.max_len,
        action_tanh=args.action_tanh, dropout=0.1,
    ).to(device)

    if args.skip_training and os.path.exists(os.path.join(args.output_dir, 'best_model.pt')):
        print('  Loading existing model...')
        model.load_state_dict(torch.load(os.path.join(args.output_dir, 'best_model.pt')))
        history = {'train': [], 'val': []}
        best_val = 0.0
    else:
        train_loader = create_dataloader_from_trajectories(
            train_trajs, args.batch_size, args.max_len, max_ep_len,
            shuffle=True, gamma=gamma, return_scale=return_scale
        )
        val_loader = create_dataloader_from_trajectories(
            val_trajs, args.batch_size, args.max_len, max_ep_len,
            shuffle=False, gamma=gamma, return_scale=return_scale
        )
        print(f'Train batches: {len(train_loader)}, Val batches: {len(val_loader)}')

        n_params = sum(p.numel() for p in model.parameters())
        print(f'Model parameters: {n_params:,}')
        print("Dataset return_scale:", train_loader.dataset.return_scale)
        history, best_val = train(
            model, train_loader, val_loader, device,
            args.n_epochs, args.lr, args.output_dir
        )
        print(f'Best validation loss: {best_val:.6f}')
        model.load_state_dict(torch.load(os.path.join(args.output_dir, 'best_model.pt')))

    # 5. 在测试集上评估（统一 return_scale）
    print('\n[5/7] Evaluating on test set...')
    results = evaluate(model, test_trajs, device, args.max_len, return_scale=return_scale, gamma=gamma, max_ep_len=max_ep_len)

    mses = [r['mse'] for r in results if np.isfinite(r['mse'])]
    mean_mse = float(np.mean(mses)) if mses else float('nan')
    std_mse = float(np.std(mses)) if mses else float('nan')
    print(f'\n*** Test Set Results ***')
    print(f'  Mean MSE: {mean_mse:.6f} ± {std_mse:.6f}')
    print(f'  Valid test cases: {len(mses)}/{len(results)}')

    # 索引映射打印（保留）
    print("\n" + "="*80)
    print("*** Test Trajectory Index Mapping ***")
    print("="*80)
    print(f"{'Case#':<8} {'Test_Idx':<10} {'Global_Idx':<12} {'MSE':<12} {'Batch_ID':<15}")
    print("-"*80)
    for case_idx, r in enumerate(results):
        test_idx = r['traj_idx']
        global_idx = int(test_indices[test_idx])
        batch_id = test_trajs[test_idx].get('batch_id', 'N/A')
        print(f"{case_idx:<8} {test_idx:<10} {global_idx:<12} {r['mse']:<12.6f} {batch_id:<15}")
    print("="*80)
    print(f"\nNote: Case# = 在results中的序号, Test_Idx = 在test_trajs中的序号, Global_Idx = 在完整trajectories中的序号\n")

    # 动作统计（保留）
    print('\n*** 测试轨迹动作统计 (第一条轨迹) ***')
    ref_traj_check = test_trajs[0]
    action_stats = []
    for i, name in enumerate(processor.action_columns):
        action_col = ref_traj_check['actions'][:, i]
        stats = {
            'name': name,
            'min': float(action_col.min()),
            'max': float(action_col.max()),
            'mean': float(action_col.mean()),
            'std': float(action_col.std()),
            'range': float(action_col.max() - action_col.min()),
            'unique_count': int(len(np.unique(np.round(action_col, 6)))),
            'is_constant': bool(action_col.std() < 1e-6),
        }
        action_stats.append(stats)

        status = "⚠️ 常量" if stats['is_constant'] else "✓ 变化"
        print(f"  {name}: min={stats['min']:.4f}, max={stats['max']:.4f}, "
              f"std={stats['std']:.6f}, unique={stats['unique_count']} {status}")

    with open(os.path.join(args.output_dir, 'action_stats.json'), 'w') as f:
        json.dump(action_stats, f, indent=2, ensure_ascii=False)
    print(f'  动作统计已保存到: {args.output_dir}/action_stats.json')

    # 绘制基本结果
    plot_all(history, results, args.output_dir,
             action_names=processor.action_columns, split_info=split_info)
    plot_all_actions_grid(results, args.output_dir, action_names=processor.action_columns)

    # 6. 为测试集中每条轨迹绘制预测结果
    print(f'\n[6/7] Plotting predictions for test trajectories...')
    test_plots_dir = os.path.join(args.output_dir, 'test_trajectories')
    os.makedirs(test_plots_dir, exist_ok=True)

    n_test_plots = len(results) if args.max_test_plots is None else min(args.max_test_plots, len(results))
    print(f'  绘制 {n_test_plots}/{len(results)} 条测试轨迹的预测结果')

    for i, result in enumerate(tqdm(results[:n_test_plots], desc='Plotting test trajectories')):
        test_idx = result['traj_idx']
        global_idx = int(test_indices[test_idx])

        traj = test_trajs[test_idx]

        penicillin_series = None
        penicillin_name = None

        # 方案1: 使用保存的真实青霉素浓度（连续值，未归一化）
        if 'penicillin_concentration' in traj and traj['penicillin_concentration'] is not None:
            penicillin_series = traj['penicillin_concentration']
            penicillin_name = 'Penicillin (P: g/L)'
            if i < 5:
                print(f"  Case {i}: Using continuous penicillin data (shape: {penicillin_series.shape}, "
                      f"range: {penicillin_series.min():.2f}-{penicillin_series.max():.2f})")

        # 方案2: 从 state 中提取 P_offline_last（如果你 state_columns 里有）
        elif 'P_offline_last' in processor.state_columns:
            p_idx = processor.state_columns.index('P_offline_last')
            if processor.normalize and processor._fitted:
                states_denorm = processor.state_scaler.inverse_transform(traj['states'])
                penicillin_series = states_denorm[:, p_idx]
            else:
                penicillin_series = traj['states'][:, p_idx]
            penicillin_name = 'Penicillin (P_offline_last: g/L)'
            if i < 5:
                print(f"  Case {i}: Using P_offline_last from state (shape: {penicillin_series.shape})")
        else:
            if i < 5:
                print(f"  Case {i}: Warning - No penicillin data available")

        traj_dir = plot_trajectory_predictions(
            result,
            test_idx=test_idx,
            global_idx=global_idx,
            save_dir=test_plots_dir,
            action_names=processor.action_columns,
            penicillin_series=penicillin_series,
            penicillin_name=penicillin_name,
        )

        if (i + 1) % 5 == 0 or i == 0:
            print(f"  已完成: {i+1}/{n_test_plots} (Case {i}: Test_Idx={test_idx}, Global_Idx={global_idx})")

    print(f'\n  测试轨迹预测图已保存到: {test_plots_dir}')

    # 生成索引文件（保留）
    index_content = []
    index_content.append('# Test Trajectories Prediction Results\n\n')
    index_content.append(f'Total test trajectories: {len(results)}\n')
    index_content.append(f'Plotted trajectories: {n_test_plots}\n')
    index_content.append(f'Mean MSE: {mean_mse:.6f} ± {std_mse:.6f}\n\n')
    index_content.append('## Index Mapping\n\n')
    index_content.append('- **Case#**: Index in results list (0-based)\n')
    index_content.append('- **Test_Idx**: Index in test_trajs (0-based)\n')
    index_content.append('- **Global_Idx**: Index in complete trajectories (0-based)\n')
    index_content.append('- **Batch_ID**: Original batch identifier\n\n')
    index_content.append('## Trajectory List\n\n')
    index_content.append('| Case# | Test_Idx | Global_Idx | Batch_ID | MSE | Link |\n')
    index_content.append('|-------|----------|------------|----------|-----|------|\n')

    for i, result in enumerate(results[:n_test_plots]):
        test_idx = result['traj_idx']
        global_idx = int(test_indices[test_idx])
        mse = result['mse']
        batch_id = test_trajs[test_idx].get('batch_id', 'N/A')

        folder_name = f'test_{test_idx:03d}_global_{global_idx:03d}'
        grid_name = f'{folder_name}_grid.png'

        index_content.append(
            f'| {i} | {test_idx} | {global_idx} | {batch_id} | {mse:.6f} | '
            f'[View]({folder_name}/{grid_name}) |\n'
        )

    with open(os.path.join(test_plots_dir, 'README.md'), 'w', encoding='utf-8') as f:
        f.writelines(index_content)

    print(f'  索引文件已保存: {test_plots_dir}/README.md')

    # 7. 目标导向评估
    print('\n[7/7] Target-conditioned evaluation...')

    # 7.1 预测 RTG
    print('\n  7.1 Predicting RTG for test trajectories...')
    rtg_dir = os.path.join(args.output_dir, 'rtg_predictions')
    os.makedirs(rtg_dir, exist_ok=True)

    for i, traj in enumerate(test_trajs[:5]):
        rtg_results = predict_rtg_trajectory(model, traj, device, args.max_len, return_scale, gamma=gamma, max_ep_len=max_ep_len)
        plot_rtg_prediction(rtg_results, os.path.join(rtg_dir, f'rtg_traj_{i}.png'), traj_idx=i)

    # 7.2 对比不同目标下的控制策略
    print('\n  7.2 Comparing policies under different targets...')

    ref_traj = test_trajs[0]
    current_return = float(np.sum(ref_traj['rewards']))
    print(f"  参考轨迹的实际回报: {current_return:.2f}")
    print(f"  数据集最大回报(Train): {return_stats['total_return']['max']:.2f}")

    target_levels = ['max', 'high', 'medium', 'low']
    multipliers = [1.0, 1.5, 2.0, 3.0]

    comparison_results = compare_target_policies(
        model, ref_traj, target_levels, device, args.max_len,
        return_scale, return_stats, max_ep_len,
        multipliers=multipliers, gamma=gamma
    )

    plot_target_comparison(comparison_results, args.output_dir, action_names=processor.action_columns)

    # 7.3 单独绘制倍数目标对比图
    print('\n  7.3 Plotting multiplier-based target comparison...')
    plot_multiplier_comparison(
        model, ref_traj, multipliers, device, args.max_len,
        return_scale, return_stats, max_ep_len, args.output_dir,
        action_names=processor.action_columns, gamma=gamma
    )

    # 保存结果汇总
    summary = {
        'best_val_loss': float(best_val),
        'test_mean_mse': mean_mse,
        'test_std_mse': std_mse,
        'state_dim': state_dim,
        'action_dim': action_dim,
        'n_trajectories': len(trajectories),
        'n_train': len(train_trajs),
        'n_val': len(val_trajs),
        'n_test': len(test_trajs),
        'n_test_plots': n_test_plots,
        'return_stats_train': return_stats,          # ✅ 标明：train-only
        'return_scale_unified': float(return_scale), # ✅ 明确保存统一值
        'action_columns': processor.action_columns,
        'state_columns': processor.state_columns,
        'gamma': gamma,
    }
    with open(os.path.join(args.output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print('\n' + '='*60)
    print('Complete!')
    print(f'Output saved to: {args.output_dir}')
    print('  - results.png: 主汇总图')
    print('  - all_actions_grid.png: 所有控制量网格图')
    print(f'  - test_trajectories/: {n_test_plots}条测试轨迹的详细预测结果（含青霉素浓度曲线）')
    print('  - test_trajectories/README.md: 测试轨迹索引映射表')
    print('  - rtg_predictions/: RTG预测对比图')
    print('  - target_comparison/: 不同目标(分位数)下的控制策略')
    print('  - target_comparison_grid.png: 目标对比汇总图')
    print('  - multiplier_comparison/: 不同倍数目标(1x,1.5x,2x,3x)下的控制策略')
    print('  - multiplier_comparison_grid.png: 倍数目标对比汇总图')
    print('  - multiplier_stats.json: 倍数目标统计信息')
    print('  - return_stats.json: 回报统计信息(train-only)')
    print('  - action_stats.json: 动作变量统计信息(诊断用)')
    print('='*60)


if __name__ == '__main__':
    main()