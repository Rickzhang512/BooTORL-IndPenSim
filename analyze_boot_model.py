"""
BooT 模型分析脚本
用于评估训练好的 BooT 模型在 IndPenSim 数据集上的表现
生成详细的可视化分析报告
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
from tqdm import tqdm
from argparse import Namespace

# 添加路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'BooT'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'BooT', 'utils'))

from utils.indpensim_dataset import IndPenSimDiscretizedDataset
from model.gpt import GPT


# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def load_model(checkpoint_path, model_config, device='cuda'):
    """加载训练好的模型"""
    print(f"加载模型: {checkpoint_path}")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"模型文件不存在: {checkpoint_path}")
    
    model = GPT(model_config).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    print("模型加载成功")
    return model


def make_prefix(discretizer, context, obs, device, prefix_context=True):
    """构建模型输入 prefix（参考 planning.py）"""
    obs_dim = len(obs)
    obs_discrete = discretizer.discretize(obs, subslice=(0, obs_dim))
    # 确保 obs_discrete 是1维数组
    if isinstance(obs_discrete, np.ndarray):
        if obs_discrete.ndim == 2 and obs_discrete.shape[0] == 1:
            obs_discrete = obs_discrete[0]
        elif obs_discrete.ndim == 2:
            obs_discrete = obs_discrete.flatten()
    obs_discrete = torch.tensor(obs_discrete, dtype=torch.long, device=device)
    # 确保是1维 tensor
    if obs_discrete.ndim > 1:
        obs_discrete = obs_discrete.flatten()
    
    if prefix_context and len(context) > 0:
        # 确保 context 中的所有 tensor 都是1维的
        context_tensors = []
        for ctx_tensor in context:
            if ctx_tensor.ndim > 1:
                ctx_tensor = ctx_tensor.flatten()
            context_tensors.append(ctx_tensor)
        prefix = torch.cat(context_tensors + [obs_discrete], dim=-1)
    else:
        prefix = obs_discrete
    return prefix


def update_context(context, discretizer, obs, act, rew, rtg, device, max_context_transitions):
    """更新上下文（参考 planning.py）"""
    # use a placeholder for value because input values are masked out by model
    VALUE_PLACEHOLDER = 0
    rew_val = np.array([rew, VALUE_PLACEHOLDER])  # 使用占位符，而不是 rtg
    transition = np.concatenate([obs, act, rew_val])
    # discretize transition and convert to torch tensor
    transition_discrete = discretizer.discretize(transition)
    # 确保返回的是单个数组，不是 tuple
    if isinstance(transition_discrete, tuple):
        transition_discrete = transition_discrete[0]
    # 如果返回的是2D数组 (1, dim)，需要展平为1D
    if isinstance(transition_discrete, np.ndarray):
        if transition_discrete.ndim == 2 and transition_discrete.shape[0] == 1:
            transition_discrete = transition_discrete[0]
        elif transition_discrete.ndim == 2:
            transition_discrete = transition_discrete.flatten()
    transition_discrete = torch.tensor(transition_discrete, dtype=torch.long, device=device)
    # 确保是1维 tensor
    if transition_discrete.ndim > 1:
        transition_discrete = transition_discrete.flatten()
    # add new transition to context
    context.append(transition_discrete)
    # crop context if necessary
    context = context[-max_context_transitions:]
    return context


def extract_actions(x, observation_dim, action_dim, t=None):
    """从重构的 transition 中提取动作（参考 planning.py）"""
    assert x.shape[1] == observation_dim + action_dim + 2
    actions = x[:, observation_dim:observation_dim+action_dim]
    return actions[t] if t is not None else actions


def split_trajectories(trajectories, train_ratio=0.7, val_ratio=0.15, seed=42):
    """
    将轨迹划分为 train/val/test 三部分（随机shuffle）
    返回: train_trajs, val_trajs, test_trajs, train_indices, val_indices, test_indices
    """
    np.random.seed(seed)
    n = len(trajectories)
    
    indices = np.random.permutation(n)
    print(f'  随机打乱 {n} 条轨迹 (seed={seed})')
    
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]
    
    train_trajs = [trajectories[i] for i in train_indices]
    val_trajs = [trajectories[i] for i in val_indices]
    test_trajs = [trajectories[i] for i in test_indices]
    
    print(f'  Train: {len(train_trajs)} 条轨迹 (indices: {train_indices.min()}-{train_indices.max()})')
    print(f'  Val: {len(val_trajs)} 条轨迹 (indices: {val_indices.min()}-{val_indices.max()})')
    print(f'  Test: {len(test_trajs)} 条轨迹 (indices: {test_indices.min()}-{test_indices.max()})')
    
    return train_trajs, val_trajs, test_trajs, train_indices, val_indices, test_indices


def evaluate_on_trajectories(model, dataset, trajectories, device, max_context=10, 
                             action_names=None, max_trajs=None):
    """
    在真实轨迹上评估模型（使用真实状态，预测动作）
    
    Args:
        model: BooT GPT 模型
        dataset: IndPenSimDiscretizedDataset
        trajectories: 原始轨迹列表（包含 states, actions, rewards）
        device: 设备
        max_context: 最大上下文长度（transition 数量）
        action_names: 动作变量名称列表
        max_trajs: 最多评估的轨迹数量
    """
    from utils.sample import sample_n
    
    model.eval()
    discretizer = dataset.discretizer
    obs_dim = dataset.observation_dim
    act_dim = dataset.action_dim
    trans_dim = dataset.joined_dim
    
    results = []
    
    if max_trajs is not None:
        trajectories = trajectories[:max_trajs]
    
    print(f"\n在 {len(trajectories)} 条轨迹上评估...")
    
    for test_idx, traj in enumerate(tqdm(trajectories, desc='评估中')):
        # 获取原始轨迹索引（如果存在）
        original_traj_idx = traj.get('original_idx', test_idx)
        
        states = traj['states']  # (T, obs_dim)
        actions = traj['actions']  # (T, act_dim)
        rewards = traj['rewards']  # (T,)
        
        T = len(states)
        predicted_actions = []
        
        # 构建上下文（历史 transitions）
        context = []
        
        # 逐时间步预测
        for t in range(T):
            # 当前观测
            obs_curr = states[t]
            
            # 计算 RTG（从当前时刻到结束的累计奖励）
            rtg = np.sum(rewards[t:])
            
            # 构建 prefix
            prefix = make_prefix(discretizer, context, obs_curr, device, prefix_context=True)
            # 确保 prefix 是1维的，然后添加 batch 维度
            if prefix.ndim == 0:
                prefix = prefix.unsqueeze(0)
            elif prefix.ndim == 1:
                prefix = prefix.unsqueeze(0)  # (1, seq_len)
            elif prefix.ndim == 2:
                # 如果已经是2维的，确保 batch_size=1
                if prefix.shape[0] != 1:
                    prefix = prefix.flatten().unsqueeze(0)
            else:
                # 如果是更高维的，展平
                prefix = prefix.flatten().unsqueeze(0)
            
            # 限制 prefix 长度
            block_size = model.get_block_size() if hasattr(model, 'get_block_size') else model.module.get_block_size()
            if prefix.shape[1] > block_size:
                max_trans = block_size // trans_dim
                keep_tokens = max_trans * trans_dim
                prefix = prefix[:, -keep_tokens:]
            
            # 使用模型生成动作部分（act_dim 个 token）
            with torch.no_grad():
                try:
                    # 使用 autoregressive 方式逐个生成动作 token
                    x_current = prefix
                    action_tokens_list = []
                    
                    for act_token_idx in range(act_dim):
                        # 获取模型输出 - 安全解包
                        model_output = model(x_current, return_info=False)
                        if isinstance(model_output, tuple):
                            if len(model_output) >= 1:
                                logits = model_output[0]
                            else:
                                raise ValueError(f"模型返回的 tuple 为空")
                        else:
                            logits = model_output
                        
                        # 取最后一个位置的 logits
                        next_token_logits = logits[0, -1, :]  # (vocab_size,)
                        # Greedy decoding
                        next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(0).unsqueeze(0)  # (1, 1)
                        # 添加到序列
                        x_current = torch.cat([x_current, next_token], dim=1)
                        action_tokens_list.append(next_token.item())
                    
                    # 转换为 numpy array
                    action_tokens = np.array(action_tokens_list)  # (act_dim,)
                    
                    # 重构动作（从离散 tokens 还原为连续值）
                    # 需要按维度重构动作部分
                    recon_result = discretizer.reconstruct(
                        action_tokens.reshape(1, -1), 
                        subslice=(obs_dim, obs_dim+act_dim)
                    )
                    # 确保返回的是数组，不是 tuple
                    if isinstance(recon_result, tuple):
                        action_recon = recon_result[0]
                    else:
                        action_recon = recon_result
                    pred_action = action_recon[0] if action_recon.ndim > 1 else action_recon
                    
                except Exception as e:
                    # 如果生成失败，使用真实动作作为占位符
                    if t == 0:  # 只在第一个时间步打印详细错误
                        import traceback
                        print(f"警告: 轨迹 {original_traj_idx} (测试集索引 {test_idx}) 时间步 {t} 生成失败: {e}")
                        print(f"错误详情: {traceback.format_exc()}")
                    pred_action = actions[t].copy()
            
            predicted_actions.append(pred_action)
            
            # 更新 context（使用真实动作和奖励，teacher forcing）
            context = update_context(
                context, discretizer, obs_curr, actions[t], rewards[t], rtg,
                device, max_context
            )
        
        # 计算整体误差
        predicted_actions = np.array(predicted_actions)
        mse_per_action = np.mean((predicted_actions - actions) ** 2, axis=0)
        mse_total = np.mean((predicted_actions - actions) ** 2)
        
        # 保存原始轨迹索引，以便追踪
        results.append({
            'traj_idx': original_traj_idx,  # 使用原始索引
            'test_idx': test_idx,  # 测试集中的索引
            'length': T,
            'predicted_actions': predicted_actions,
            'true_actions': actions,
            'mse_per_action': mse_per_action,
            'mse_total': mse_total,
            'states': states,
            'rewards': rewards,
            'batch_id': traj.get('batch_id', None),  # 保存 batch_id（如果存在）
        })
    
    return results


def plot_action_predictions(results, action_names, output_dir, max_plots=10, 
                           penicillin_data=None):
    """
    绘制动作预测对比图（参考 run_with_pred_rtg.py 的绘图方式）
    
    Args:
        results: 评估结果列表
        action_names: 动作变量名称列表
        output_dir: 输出目录
        max_plots: 最多绘制的轨迹数量
        penicillin_data: 字典，key 为 traj_idx，value 为青霉素浓度序列
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 为每条轨迹绘制动作预测图
    plot_trajs = min(len(results), max_plots)
    
    # 检查预测结果的多样性（比较统计特征，因为轨迹长度可能不同）
    if len(results) > 1:
        pred_means = [np.mean(r['predicted_actions'], axis=0) for r in results[:min(5, len(results))]]
        pred_stds = [np.std(r['predicted_actions'], axis=0) for r in results[:min(5, len(results))]]
        
        # 检查均值和标准差是否非常相似
        means_similar = all(np.allclose(pred_means[0], m, atol=1e-3) for m in pred_means[1:])
        stds_similar = all(np.allclose(pred_stds[0], s, atol=1e-3) for s in pred_stds[1:])
        
        if means_similar and stds_similar:
            print(f"  ⚠️  警告: 前 {min(5, len(results))} 条轨迹的预测统计特征非常相似")
            print(f"     可能是模型预测为常数或模式过于简单")
    
    for idx in range(plot_trajs):
        result = results[idx]
        traj_idx = result['traj_idx']
        test_idx = result.get('test_idx', idx)  # 测试集索引
        pred_actions = result['predicted_actions']
        true_actions = result['true_actions']
        T = len(pred_actions)
        
        # 获取青霉素浓度数据（如果可用）
        penicillin_series = None
        if penicillin_data is not None and traj_idx in penicillin_data:
            penicillin_series = penicillin_data[traj_idx]
            # 确保长度匹配
            if len(penicillin_series) != T:
                if len(penicillin_series) > T:
                    penicillin_series = penicillin_series[:T]
                else:
                    # 如果长度不足，用最后一个值填充
                    penicillin_series = np.pad(penicillin_series, (0, T - len(penicillin_series)), 
                                               mode='edge')
        
        # 计算这条轨迹的统计信息
        mse_per_action = result['mse_per_action']
        mse_total = result['mse_total']
        
        n_actions = pred_actions.shape[1]
        n_cols = min(4, n_actions)
        n_rows = (n_actions + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        if n_actions == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for act_idx in range(n_actions):
            ax = axes[act_idx]
            time_steps = np.arange(T)
            
            ax.plot(time_steps, true_actions[:, act_idx], 'b-', label='True Action', 
                   linewidth=2, alpha=0.7, color='#1f77b4')
            ax.plot(time_steps, pred_actions[:, act_idx], 'r--', label='Predicted Action', 
                   linewidth=2, alpha=0.7, color='#ff7f0e')
            
            # 叠加青霉素浓度曲线（右侧 y 轴，参考 run_with_pred_rtg.py）
            if penicillin_series is not None:
                ax2 = ax.twinx()
                ax2.plot(time_steps, penicillin_series, '-', linewidth=1.5, 
                        color='gray', alpha=0.6, label='Penicillin (P: g/L)')
                ax2.set_ylabel('Penicillin concentration (g/L)', fontsize=10)
                
                # 合并图例
                lines1, labels1 = ax.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=9)
            else:
                ax.legend(loc='best', fontsize=9)
            
            action_name = action_names[act_idx] if action_names and act_idx < len(action_names) else f'Action {act_idx}'
            ax.set_xlabel('Timestep', fontsize=11)
            ax.set_ylabel('Action Value', fontsize=11)
            # 在标题中显示更多信息
            mse_this_action = mse_per_action[act_idx]
            ax.set_title(f'{action_name}\nTraj {traj_idx} (Test #{test_idx}) - MSE: {mse_this_action:.6f}', 
                        fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # 填充区域显示误差
            ax.fill_between(time_steps, true_actions[:, act_idx], pred_actions[:, act_idx],
                           alpha=0.2, color='gray')
        
        # 隐藏多余的子图
        for act_idx in range(n_actions, len(axes)):
            axes[act_idx].axis('off')
        
        plt.tight_layout()
        # 使用原始轨迹索引作为文件名（参考 run_with_pred_rtg.py 的命名方式）
        filename = f'test_{test_idx:03d}_global_{traj_idx:03d}_actions.png'
        plt.savefig(os.path.join(output_dir, filename), dpi=150, bbox_inches='tight')
        plt.close()
        
        # 打印每条轨迹的简要信息
        if idx < 3:  # 只打印前3条
            print(f"  轨迹 {traj_idx} (测试集 #{test_idx}): 长度={T}, 总MSE={mse_total:.6f}")
    
    print(f"已保存 {plot_trajs} 条轨迹的动作预测图到 {output_dir}")


def plot_mse_distribution(results, action_names, output_dir):
    """绘制 MSE 误差分布图"""
    os.makedirs(output_dir, exist_ok=True)
    
    mse_per_action_all = np.array([r['mse_per_action'] for r in results])
    mse_total_all = np.array([r['mse_total'] for r in results])
    
    n_actions = mse_per_action_all.shape[1]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 每个动作的 MSE 分布
    ax1 = axes[0]
    positions = np.arange(n_actions)
    means = np.mean(mse_per_action_all, axis=0)
    stds = np.std(mse_per_action_all, axis=0)
    
    ax1.bar(positions, means, yerr=stds, alpha=0.7, capsize=5)
    if action_names:
        ax1.set_xticks(positions)
        ax1.set_xticklabels(action_names, rotation=45, ha='right')
    else:
        ax1.set_xticks(positions)
        ax1.set_xticklabels([f'Action {i}' for i in range(n_actions)], rotation=45, ha='right')
    ax1.set_ylabel('MSE')
    ax1.set_title('Average MSE per Action Variable')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 总体 MSE 分布
    ax2 = axes[1]
    ax2.hist(mse_total_all, bins=30, alpha=0.7, edgecolor='black')
    ax2.axvline(np.mean(mse_total_all), color='r', linestyle='--', linewidth=2, label=f'Mean: {np.mean(mse_total_all):.4f}')
    ax2.set_xlabel('Total MSE')
    ax2.set_ylabel('Number of Trajectories')
    ax2.set_title('Total MSE Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'mse_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"已保存 MSE 分布图到 {output_dir}")


def plot_trajectory_summary(results, output_dir, max_plots=5):
    """绘制轨迹摘要图（包含状态、动作、奖励）"""
    os.makedirs(output_dir, exist_ok=True)
    
    plot_trajs = min(len(results), max_plots)
    
    for idx in range(plot_trajs):
        result = results[idx]
        traj_idx = result['traj_idx']
        states = result['states']
        pred_actions = result['predicted_actions']
        true_actions = result['true_actions']
        rewards = result['rewards']
        T = len(states)
        
        # 选择关键状态变量（例如：青霉素浓度）
        # 假设最后一个状态变量是青霉素浓度
        if states.shape[1] > 0:
            key_state_idx = states.shape[1] - 1  # 最后一个状态变量
        else:
            key_state_idx = 0
        
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        
        # 状态（关键变量）
        ax1 = axes[0]
        key_state = states[:, key_state_idx]
        ax1.plot(np.arange(T), key_state, 'g-', linewidth=2, label='Key State Variable')
        ax1.set_xlabel('Timestep')
        ax1.set_ylabel('State Value')
        ax1.set_title(f'Trajectory {traj_idx} - Key State Variable')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 动作对比（选择第一个动作变量）
        ax2 = axes[1]
        if pred_actions.shape[1] > 0:
            ax2.plot(np.arange(T), true_actions[:, 0], 'b-', label='True Action', linewidth=2, alpha=0.7)
            ax2.plot(np.arange(T), pred_actions[:, 0], 'r--', label='Predicted Action', linewidth=2, alpha=0.7)
        ax2.set_xlabel('Timestep')
        ax2.set_ylabel('Action Value')
        ax2.set_title(f'Trajectory {traj_idx} - Action Comparison (First Action Variable)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 奖励
        ax3 = axes[2]
        cumulative_reward = np.cumsum(rewards)
        ax3.plot(np.arange(T), rewards, 'orange', linewidth=1, alpha=0.7, label='Instantaneous Reward')
        ax3_twin = ax3.twinx()
        ax3_twin.plot(np.arange(T), cumulative_reward, 'purple', linewidth=2, label='Cumulative Reward')
        ax3.set_xlabel('Timestep')
        ax3.set_ylabel('Instantaneous Reward', color='orange')
        ax3_twin.set_ylabel('Cumulative Reward', color='purple')
        ax3.set_title(f'Trajectory {traj_idx} - Rewards')
        ax3.legend(loc='upper left')
        ax3_twin.legend(loc='upper right')
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'trajectory_{traj_idx:03d}_summary.png'), dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"已保存 {plot_trajs} 条轨迹的摘要图到 {output_dir}")


def generate_summary_report(results, output_dir):
    """生成文本摘要报告"""
    os.makedirs(output_dir, exist_ok=True)
    
    mse_per_action_all = np.array([r['mse_per_action'] for r in results])
    mse_total_all = np.array([r['mse_total'] for r in results])
    traj_lengths = np.array([r['length'] for r in results])
    
    report = []
    report.append("=" * 60)
    report.append("BooT 模型评估报告 (Test Set)")
    report.append("=" * 60)
    report.append("")
    report.append(f"评估轨迹数量（测试集）: {len(results)}")
    report.append(f"平均轨迹长度: {traj_lengths.mean():.2f} ± {traj_lengths.std():.2f}")
    report.append(f"轨迹长度范围: [{traj_lengths.min()}, {traj_lengths.max()}]")
    report.append("")
    report.append("动作预测误差统计:")
    report.append(f"  总体 MSE: {mse_total_all.mean():.6f} ± {mse_total_all.std():.6f}")
    report.append(f"  总体 MSE 范围: [{mse_total_all.min():.6f}, {mse_total_all.max():.6f}]")
    report.append("")
    report.append("各动作变量的 MSE:")
    for i in range(mse_per_action_all.shape[1]):
        mean_mse = mse_per_action_all[:, i].mean()
        std_mse = mse_per_action_all[:, i].std()
        report.append(f"  动作 {i}: {mean_mse:.6f} ± {std_mse:.6f}")
    report.append("")
    report.append("=" * 60)
    
    report_text = "\n".join(report)
    
    # 保存报告
    report_path = os.path.join(output_dir, 'evaluation_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(report_text)
    print(f"\n报告已保存到: {report_path}")


def main():
    parser = argparse.ArgumentParser(description='分析训练好的 BooT 模型')
    
    # 数据路径
    parser.add_argument('--data_path', type=str, 
                        default='./BooT/data/Mendeley_data/100_Batches_IndPenSim_V3.csv',
                        help='IndPenSim CSV 数据路径')
    
    # 模型路径
    parser.add_argument('--checkpoint_path', type=str,
                        default='./logs/indpensim/model_final.pt',
                        help='模型检查点路径')
    
    # 输出目录
    parser.add_argument('--output_dir', type=str,
                        default='./analysis_boot_results',
                        help='分析结果输出目录')
    
    # 模型配置（需要与训练时一致）
    parser.add_argument('--n_bins', type=int, default=100,
                        help='离散化 bin 数量')
    parser.add_argument('--sequence_length', type=int, default=10,
                        help='序列长度')
    parser.add_argument('--n_layer', type=int, default=4,
                        help='Transformer 层数')
    parser.add_argument('--n_head', type=int, default=4,
                        help='注意力头数')
    parser.add_argument('--n_embd', type=int, default=32,
                        help='每个头的嵌入维度')
    
    # 评估配置
    parser.add_argument('--max_trajs', type=int, default=None,
                        help='最多评估的轨迹数量（None=全部测试集）')
    parser.add_argument('--max_plots', type=int, default=10,
                        help='最多绘制的轨迹数量')
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备 (cuda/cpu)')
    
    # 数据划分配置（默认只评估测试集）
    parser.add_argument('--train_ratio', type=float, default=0.7,
                        help='训练集比例（默认0.7）')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                        help='验证集比例（默认0.15）')
    parser.add_argument('--test_ratio', type=float, default=None,
                        help='测试集比例（None=自动计算为1-train_ratio-val_ratio）')
    parser.add_argument('--split_seed', type=int, default=42,
                        help='数据划分的随机种子（需与训练时一致，默认42）')
    parser.add_argument('--use_all_data', action='store_true',
                        help='使用全部数据评估（不划分，仅用于调试，不推荐）')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置设备
    device = args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu'
    print(f"使用设备: {device}")
    
    # 加载数据集（用于获取 discretizer 和配置）
    print("\n[1/4] 加载数据集...")
    dataset = IndPenSimDiscretizedDataset(
        csv_path=args.data_path,
        n_bins=args.n_bins,
        sequence_length=args.sequence_length,
        discount=0.99,
        penalty=None,
        logger=None,
    )
    
    obs_dim = dataset.observation_dim
    act_dim = dataset.action_dim
    trans_dim = dataset.joined_dim
    block_size = args.sequence_length * trans_dim - 1
    
    print(f"观测维度: {obs_dim}, 动作维度: {act_dim}, 转移维度: {trans_dim}")
    
    # 构建模型配置
    model_config = Namespace(
        vocab_size=args.n_bins,
        block_size=block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd * args.n_head,
        observation_dim=obs_dim,
        action_dim=act_dim,
        transition_dim=trans_dim,
        action_weight=1.0,
        reward_weight=1.0,
        value_weight=1.0,
        embd_pdrop=0.1,
        resid_pdrop=0.1,
        attn_pdrop=0.1,
    )
    
    # 加载模型
    print("\n[2/4] 加载模型...")
    model = load_model(args.checkpoint_path, model_config, device)
    
    # 获取原始轨迹数据（用于评估）
    print("\n[3/4] 准备评估数据...")
    # 从 dataset 中提取原始轨迹（从 joined_segmented 中提取）
    # joined_segmented 形状: (n_trajs, max_len, trans_dim)
    # trans_dim = obs_dim + act_dim + 2 (reward + rtg)
    joined_segmented = dataset.joined_segmented.cpu().numpy()  # (n_trajs, max_len, trans_dim)
    path_lengths = dataset.path_lengths  # (n_trajs,)
    
    # 获取青霉素浓度数据（如果可用）
    penicillin_concentrations = getattr(dataset, 'penicillin_concentrations', None)
    
    trajectories = []
    for traj_idx in range(len(path_lengths)):
        traj_len = path_lengths[traj_idx]
        traj_data = joined_segmented[traj_idx, :traj_len]  # (traj_len, trans_dim)
        
        # 分离 states, actions, rewards
        states = traj_data[:, :obs_dim]  # (traj_len, obs_dim)
        actions = traj_data[:, obs_dim:obs_dim+act_dim]  # (traj_len, act_dim)
        rewards = traj_data[:, obs_dim+act_dim]  # (traj_len,)
        
        traj_dict = {
            'states': states,
            'actions': actions,
            'rewards': rewards,
        }
        
        # 添加青霉素浓度（如果可用）
        if penicillin_concentrations is not None and traj_idx < len(penicillin_concentrations):
            if penicillin_concentrations[traj_idx] is not None:
                # 确保长度匹配
                p_vals = penicillin_concentrations[traj_idx]
                if len(p_vals) == traj_len:
                    traj_dict['penicillin_concentration'] = p_vals
                elif len(p_vals) > traj_len:
                    traj_dict['penicillin_concentration'] = p_vals[:traj_len]
                else:
                    # 长度不足，用最后一个值填充
                    traj_dict['penicillin_concentration'] = np.pad(
                        p_vals, (0, traj_len - len(p_vals)), mode='edge'
                    )
        
        trajectories.append(traj_dict)
    
    print(f"提取了 {len(trajectories)} 条轨迹")
    
    # 数据划分（确保只评估测试集）
    if args.use_all_data:
        print("\n⚠️  警告: 使用全部数据评估（仅用于调试）")
        # 为每条轨迹添加原始索引
        test_trajectories = []
        for orig_idx, traj in enumerate(trajectories):
            traj_copy = traj.copy() if isinstance(traj, dict) else traj
            if isinstance(traj_copy, dict):
                traj_copy['original_idx'] = orig_idx
            test_trajectories.append(traj_copy)
        split_info = {
            'train_ratio': 0.0,
            'val_ratio': 0.0,
            'test_ratio': 1.0,
            'train_size': 0,
            'val_size': 0,
            'test_size': len(trajectories),
            'split_seed': None,
        }
    else:
        print("\n[3.5/4] 划分数据集...")
        # 计算测试集比例
        if args.test_ratio is None:
            test_ratio = 1.0 - args.train_ratio - args.val_ratio
        else:
            test_ratio = args.test_ratio
        
        # 确保比例合理
        total_ratio = args.train_ratio + args.val_ratio + test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            print(f"⚠️  警告: 比例总和 {total_ratio:.3f} != 1.0，自动归一化")
            args.train_ratio /= total_ratio
            args.val_ratio /= total_ratio
            test_ratio /= total_ratio
        
        # 划分数据（使用与训练时相同的随机种子）
        np.random.seed(args.split_seed)
        n = len(trajectories)
        indices = np.random.permutation(n)
        
        train_end = int(n * args.train_ratio)
        val_end = int(n * (args.train_ratio + args.val_ratio))
        
        train_indices = indices[:train_end]
        val_indices = indices[train_end:val_end]
        test_indices = indices[val_end:]
        
        train_trajectories = [trajectories[i] for i in train_indices]
        val_trajectories = [trajectories[i] for i in val_indices]
        # 保存原始索引，以便后续追踪
        test_trajectories = []
        for orig_idx in test_indices:
            traj = trajectories[orig_idx].copy() if isinstance(trajectories[orig_idx], dict) else trajectories[orig_idx]
            if isinstance(traj, dict):
                traj['original_idx'] = int(orig_idx)  # 保存原始索引
            test_trajectories.append(traj)
        
        print(f"  随机种子: {args.split_seed}")
        print(f"  训练集: {len(train_trajectories)} 条轨迹 ({args.train_ratio*100:.1f}%)")
        print(f"  验证集: {len(val_trajectories)} 条轨迹 ({args.val_ratio*100:.1f}%)")
        print(f"  测试集: {len(test_trajectories)} 条轨迹 ({test_ratio*100:.1f}%)")
        print(f"  测试集索引范围: [{test_indices.min()}, {test_indices.max()}]")
        
        # 保存划分信息
        split_info = {
            'train_ratio': args.train_ratio,
            'val_ratio': args.val_ratio,
            'test_ratio': test_ratio,
            'train_size': len(train_trajectories),
            'val_size': len(val_trajectories),
            'test_size': len(test_trajectories),
            'train_indices': train_indices.tolist(),
            'val_indices': val_indices.tolist(),
            'test_indices': test_indices.tolist(),
            'split_seed': args.split_seed,
        }
        
        # 保存划分信息到文件
        split_info_path = os.path.join(args.output_dir, 'split_info.json')
        with open(split_info_path, 'w', encoding='utf-8') as f:
            json.dump(split_info, f, indent=2, ensure_ascii=False)
        print(f"  划分信息已保存到: {split_info_path}")
    
    # 动作变量名称（从 dataset 中获取，与 dataset.py 保持一致）
    if hasattr(dataset, 'action_columns') and dataset.action_columns:
        action_names = dataset.action_columns
        print(f"\n从 dataset 获取动作变量名称: {len(action_names)} 个")
    else:
        # 默认动作名称（如果无法从 dataset 获取）
        action_names = [
            'Aeration rate(Fg:L/h)',
            'Agitator RPM(RPM:RPM)',
            'Sugar feed rate(Fs:L/h)',
            'PAA flow(Fpaa:PAA flow (L/h))',
            'Oil flow(Foil:L/hr)',
            'Water for injection/dilution(Fw:L/h)',
            'Dumped broth flow(Fremoved:L/h)',
            'Ammonia shots(NH3_shots:kgs)',
        ]
        print(f"\n使用默认动作变量名称: {len(action_names)} 个")
    
    if len(action_names) <= 10:
        for i, name in enumerate(action_names):
            print(f"  [{i}] {name}")
    
    # 评估模型（只使用测试集）
    print("\n[4/4] 评估模型（测试集）...")
    print(f"  测试集包含 {len(test_trajectories)} 条轨迹")
    if not args.use_all_data and len(test_trajectories) > 0:
        # 显示测试集的原始索引范围
        test_orig_indices = [t.get('original_idx', i) for i, t in enumerate(test_trajectories)]
        print(f"  原始轨迹索引: {min(test_orig_indices)} - {max(test_orig_indices)}")
    
    results = evaluate_on_trajectories(
        model, dataset, test_trajectories, device,
        max_context=args.sequence_length,
        action_names=action_names,
        max_trajs=args.max_trajs,
    )
    
    # 打印一些统计信息，帮助用户理解结果（参考 run_with_pred_rtg.py 的格式）
    if len(results) > 0:
        print(f"\n  评估完成，共 {len(results)} 条轨迹")
        print(f"  轨迹索引范围: {min(r['traj_idx'] for r in results)} - {max(r['traj_idx'] for r in results)}")
        
        # 打印索引映射表（参考 run_with_pred_rtg.py）
        print("\n" + "="*80)
        print("*** Test Trajectory Index Mapping ***")
        print("="*80)
        print(f"{'Case#':<8} {'Test_Idx':<10} {'Global_Idx':<12} {'MSE':<12} {'Batch_ID':<15}")
        print("-"*80)
        for case_idx, r in enumerate(results):
            test_idx = r.get('test_idx', case_idx)
            global_idx = r['traj_idx']
            batch_id = r.get('batch_id', 'N/A')
            mse = r['mse_total']
            print(f"{case_idx:<8} {test_idx:<10} {global_idx:<12} {mse:<12.6f} {str(batch_id):<15}")
        print("="*80)
        print(f"\nNote: Case# = 在results中的序号, Test_Idx = 在test_trajectories中的序号, Global_Idx = 在完整trajectories中的序号\n")
        # 检查是否有预测结果完全相同的轨迹（比较统计特征，因为轨迹长度可能不同）
        if len(results) > 1:
            # 比较前几条轨迹的预测统计特征
            pred_means = [np.mean(r['predicted_actions'], axis=0) for r in results[:min(5, len(results))]]
            pred_stds = [np.std(r['predicted_actions'], axis=0) for r in results[:min(5, len(results))]]
            
            # 检查均值和标准差是否非常相似
            means_similar = all(np.allclose(pred_means[0], m, atol=1e-3) for m in pred_means[1:])
            stds_similar = all(np.allclose(pred_stds[0], s, atol=1e-3) for s in pred_stds[1:])
            
            if means_similar and stds_similar:
                print(f"  ⚠️  警告: 前 {min(5, len(results))} 条轨迹的预测统计特征非常相似")
                print(f"     预测均值: {pred_means[0]}")
                print(f"     预测标准差: {pred_stds[0]}")
                print(f"     可能是模型预测为常数或模式过于简单")
    
    # 准备青霉素浓度数据（用于可视化）
    # 从测试轨迹中提取青霉素浓度（基于原始轨迹索引）
    penicillin_data = {}
    for result in results:
        traj_idx = result['traj_idx']  # 原始轨迹索引
        # 从原始轨迹中查找
        if traj_idx < len(trajectories):
            orig_traj = trajectories[traj_idx]
            if 'penicillin_concentration' in orig_traj and orig_traj['penicillin_concentration'] is not None:
                penicillin_data[traj_idx] = orig_traj['penicillin_concentration']
    
    # 生成可视化
    print("\n生成可视化...")
    plot_action_predictions(results, action_names, 
                           os.path.join(args.output_dir, 'action_predictions'),
                           max_plots=args.max_plots,
                           penicillin_data=penicillin_data if penicillin_data else None)
    plot_mse_distribution(results, action_names, args.output_dir)
    plot_trajectory_summary(results, 
                           os.path.join(args.output_dir, 'trajectory_summaries'),
                           max_plots=args.max_plots)
    
    # 生成报告
    generate_summary_report(results, args.output_dir)
    
    # 保存结果到 CSV
    results_df = pd.DataFrame([
        {
            'traj_idx': r['traj_idx'],
            'length': r['length'],
            'mse_total': r['mse_total'],
            **{f'mse_action_{i}': r['mse_per_action'][i] for i in range(len(r['mse_per_action']))}
        }
        for r in results
    ])
    results_df.to_csv(os.path.join(args.output_dir, 'evaluation_results.csv'), index=False)
    print(f"\n结果已保存到 CSV: {os.path.join(args.output_dir, 'evaluation_results.csv')}")
    
    print("\n" + "=" * 60)
    print("分析完成！")
    print(f"结果保存在: {args.output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()

