"""
IndPenSim 数据处理脚本
用于加载、处理 IndPenSim 数据并保存为可用于 Decision Transformer 训练的格式
"""

import os
import argparse
import pickle
import numpy as np
from dataset import IndPenSimDataProcessor, create_dataloaders


def main():
    parser = argparse.ArgumentParser(description='处理 IndPenSim 数据')
    parser.add_argument(
        '--data_path',
        type=str,
        default='Mendeley_data/100_Batches_IndPenSim_V3.csv',
        help='原始 CSV 数据路径'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='processed_data',
        help='处理后数据的保存目录'
    )
    parser.add_argument(
        '--normalize',
        action='store_true',
        default=True,
        help='是否对 state/action 做标准化'
    )
    parser.add_argument(
        '--min_traj_len',
        type=int,
        default=10,
        help='最小轨迹长度，小于此值的 batch 会被丢弃'
    )
    parser.add_argument(
        '--max_len',
        type=int,
        default=20,
        help='Decision Transformer 上下文序列长度'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=64,
        help='训练 batch size'
    )
    parser.add_argument(
        '--train_ratio',
        type=float,
        default=0.8,
        help='训练集比例'
    )
    parser.add_argument(
        '--max_ep_len',
        type=int,
        default=1000,
        help='最大 episode 长度（用于 timestep embedding）'
    )
    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("IndPenSim 数据处理")
    print("=" * 60)
    print(f"数据路径: {args.data_path}")
    print(f"输出目录: {args.output_dir}")
    print(f"归一化: {args.normalize}")
    print(f"最小轨迹长度: {args.min_traj_len}")
    print("=" * 60)

    # 1. 创建处理器并加载数据
    print("\n[1/4] 加载并处理数据...")
    processor = IndPenSimDataProcessor(
        normalize=args.normalize,
        min_traj_len=args.min_traj_len
    )
    trajectories = processor.load_and_process(args.data_path)

    # 2. 打印数据统计信息
    print("\n[2/4] 数据统计信息:")
    print("-" * 40)
    print(f"  轨迹数量: {len(trajectories)}")
    print(f"  状态维度: {len(processor.state_columns)}")
    print(f"  动作维度: {len(processor.action_columns)}")

    traj_lengths = [len(t['states']) for t in trajectories]
    print(f"  轨迹长度: min={min(traj_lengths)}, max={max(traj_lengths)}, mean={np.mean(traj_lengths):.1f}")

    all_rewards = np.concatenate([t['rewards'] for t in trajectories])
    print(f"  奖励统计: min={all_rewards.min():.4f}, max={all_rewards.max():.4f}, mean={all_rewards.mean():.4f}")

    # 打印状态列名
    print("\n  状态列 (State columns):")
    for i, col in enumerate(processor.state_columns):
        print(f"    [{i:2d}] {col}")

    print("\n  动作列 (Action columns):")
    for i, col in enumerate(processor.action_columns):
        print(f"    [{i:2d}] {col}")

    # 3. 保存处理器和轨迹
    print("\n[3/4] 保存处理后的数据...")

    # 保存处理器（包含归一化参数）
    processor_path = os.path.join(args.output_dir, 'processor.pkl')
    processor.save(processor_path)
    print(f"  处理器已保存: {processor_path}")

    # 保存轨迹数据
    trajectories_path = os.path.join(args.output_dir, 'trajectories.pkl')
    with open(trajectories_path, 'wb') as f:
        pickle.dump(trajectories, f)
    print(f"  轨迹数据已保存: {trajectories_path}")

    # 保存配置信息
    config = {
        'state_dim': len(processor.state_columns),
        'action_dim': len(processor.action_columns),
        'state_columns': processor.state_columns,
        'action_columns': processor.action_columns,
        'num_trajectories': len(trajectories),
        'max_len': args.max_len,
        'max_ep_len': args.max_ep_len,
        'normalize': args.normalize,
    }
    config_path = os.path.join(args.output_dir, 'config.pkl')
    with open(config_path, 'wb') as f:
        pickle.dump(config, f)
    print(f"  配置信息已保存: {config_path}")

    # 4. 创建数据加载器并测试
    print("\n[4/4] 创建数据加载器...")
    train_loader, val_loader = create_dataloaders(
        trajectories,
        batch_size=args.batch_size,
        max_len=args.max_len,
        train_ratio=args.train_ratio,
        max_ep_len=args.max_ep_len
    )

    print(f"  训练集样本数: {len(train_loader.dataset)}")
    print(f"  验证集样本数: {len(val_loader.dataset)}")
    print(f"  训练 batches: {len(train_loader)}")
    print(f"  验证 batches: {len(val_loader)}")

    # 测试一个 batch
    print("\n  测试 batch 形状:")
    batch = next(iter(train_loader))
    for key, value in batch.items():
        print(f"    {key}: {value.shape}")

    print("\n" + "=" * 60)
    print("✅ 数据处理完成！")
    print("=" * 60)
    print(f"\n后续训练可使用以下代码加载数据:")
    print("-" * 40)
    print(f"""
import pickle

# 加载轨迹
with open('{trajectories_path}', 'rb') as f:
    trajectories = pickle.load(f)

# 加载配置
with open('{config_path}', 'rb') as f:
    config = pickle.load(f)

# 创建数据加载器
from dataset import create_dataloaders
train_loader, val_loader = create_dataloaders(
    trajectories,
    batch_size={args.batch_size},
    max_len={args.max_len},
    train_ratio={args.train_ratio}
)

# 获取维度信息
state_dim = config['state_dim']   # {len(processor.state_columns)}
action_dim = config['action_dim'] # {len(processor.action_columns)}
""")


if __name__ == '__main__':
    main()
