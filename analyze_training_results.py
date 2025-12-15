"""
IndPenSim BooT 训练结果分析脚本
分析训练指标并生成可视化图表
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_palette("husl")

def load_data(csv_path):
    """加载训练数据"""
    df = pd.read_csv(csv_path, index_col=0)
    df.index.name = 'Epoch'
    return df

def analyze_data(df):
    """分析训练数据"""
    print("=" * 60)
    print("[训练结果分析]")
    print("=" * 60)
    
    # 基本统计
    print("\n【1. 训练概况】")
    print(f"总 Epoch 数: {len(df)}")
    print(f"原始数据样本数: {df['sequence_num'].iloc[0]:,}")
    print(f"Bootstrap 样本数/epoch: {df['bootstrap_num'].iloc[-1]:,}")
    
    # Loss 分析
    print("\n【2. Loss 趋势】")
    print(f"初始 Loss: {df['loss'].iloc[0]:.4f}")
    print(f"最终 Loss: {df['loss'].iloc[-1]:.4f}")
    print(f"Loss 下降: {df['loss'].iloc[0] - df['loss'].iloc[-1]:.4f} ({((df['loss'].iloc[0] - df['loss'].iloc[-1]) / df['loss'].iloc[0] * 100):.1f}%)")
    
    # Accuracy 分析
    print("\n【3. Accuracy 趋势】")
    print(f"初始 Accuracy: {df['acc'].iloc[0]:.4f} ({df['acc'].iloc[0]*100:.1f}%)")
    print(f"最终 Accuracy: {df['acc'].iloc[-1]:.4f} ({df['acc'].iloc[-1]*100:.1f}%)")
    print(f"Accuracy 提升: {df['acc'].iloc[-1] - df['acc'].iloc[0]:.4f} ({(df['acc'].iloc[-1] - df['acc'].iloc[0])*100:.1f}%)")
    
    # Bootstrap 效果分析
    bootstrap_epochs = df[df['bootstrap_num'] > 0]
    if len(bootstrap_epochs) > 0:
        print("\n【4. Bootstrap 效果分析】")
        print(f"Bootstrap 启动: Epoch {bootstrap_epochs.index[0]}")
        print(f"Bootstrap 样本数/epoch: {bootstrap_epochs['bootstrap_num'].iloc[0]:,}")
        
        # 对比原始数据和 Bootstrap 数据
        last_epoch = bootstrap_epochs.iloc[-1]
        print(f"\n最终 Epoch ({last_epoch.name}) 对比:")
        print(f"  原始数据 Loss: {last_epoch['loss']:.4f} | Bootstrap Loss: {last_epoch['bootstrap_loss']:.4f}")
        print(f"  原始数据 Acc:  {last_epoch['acc']:.4f} | Bootstrap Acc:  {last_epoch['bootstrap_acc']:.4f}")
        print(f"  原始数据 Error: {last_epoch['err']:.4f} | Bootstrap Error: {last_epoch['bootstrap_err']:.4f}")
        
        # Bootstrap 数据质量
        loss_improvement = (last_epoch['loss'] - last_epoch['bootstrap_loss']) / last_epoch['loss'] * 100
        acc_improvement = (last_epoch['bootstrap_acc'] - last_epoch['acc']) / last_epoch['acc'] * 100
        print(f"\n  Bootstrap 数据质量:")
        print(f"    Loss 更低: {loss_improvement:.1f}%")
        print(f"    Accuracy 更高: {acc_improvement:.1f}%")
    
    # 训练阶段划分
    print("\n【5. 训练阶段】")
    pre_bootstrap = df[df['bootstrap_num'] == 0]
    post_bootstrap = df[df['bootstrap_num'] > 0]
    print(f"阶段 1 (无 Bootstrap): Epoch {pre_bootstrap.index[0]}-{pre_bootstrap.index[-1]} ({len(pre_bootstrap)} epochs)")
    if len(post_bootstrap) > 0:
        print(f"阶段 2 (有 Bootstrap): Epoch {post_bootstrap.index[0]}-{post_bootstrap.index[-1]} ({len(post_bootstrap)} epochs)")
    
    return df

def plot_training_curves(df, output_dir='./analysis_plots'):
    """绘制训练曲线"""
    Path(output_dir).mkdir(exist_ok=True)
    
    # 创建 2x2 子图
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('IndPenSim BooT Training metrics analysis', fontsize=16, fontweight='bold')
    
    epochs = df.index.values
    
    # 1. Loss 曲线
    ax1 = axes[0, 0]
    ax1.plot(epochs, df['loss'], 'o-', label='Original Data Loss', linewidth=2, markersize=8)
    if df['bootstrap_loss'].notna().any():
        bootstrap_epochs = df[df['bootstrap_loss'].notna()].index
        bootstrap_losses = df.loc[bootstrap_epochs, 'bootstrap_loss']
        ax1.plot(bootstrap_epochs, bootstrap_losses, 's-', label='Bootstrap Loss', 
                linewidth=2, markersize=8, alpha=0.8)
        # 标记 Bootstrap 启动点
        ax1.axvline(x=bootstrap_epochs[0], color='red', linestyle='--', alpha=0.5, label='Bootstrap Start')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Loss Tendency', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Accuracy 曲线
    ax2 = axes[0, 1]
    ax2.plot(epochs, df['acc'], 'o-', label='Original Data Accuracy', linewidth=2, markersize=8)
    if df['bootstrap_acc'].notna().any():
        bootstrap_epochs = df[df['bootstrap_acc'].notna()].index
        bootstrap_accs = df.loc[bootstrap_epochs, 'bootstrap_acc']
        ax2.plot(bootstrap_epochs, bootstrap_accs, 's-', label='Bootstrap Accuracy', 
                linewidth=2, markersize=8, alpha=0.8)
        ax2.axvline(x=bootstrap_epochs[0], color='red', linestyle='--', alpha=0.5, label='Bootstrap Start')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Accuracy Tendency', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1])
    
    # 3. Error 曲线
    ax3 = axes[1, 0]
    ax3.plot(epochs, df['err'], 'o-', label='Original Data Error', linewidth=2, markersize=8)
    if df['bootstrap_err'].notna().any():
        bootstrap_epochs = df[df['bootstrap_err'].notna()].index
        bootstrap_errs = df.loc[bootstrap_epochs, 'bootstrap_err']
        ax3.plot(bootstrap_epochs, bootstrap_errs, 's-', label='Bootstrap Error', 
                linewidth=2, markersize=8, alpha=0.8)
        ax3.axvline(x=bootstrap_epochs[0], color='red', linestyle='--', alpha=0.5, label='Bootstrap Start')
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Mean Absolute Error', fontsize=12)
    ax3.set_title('Forecast error tendency', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 对比图：原始 vs Bootstrap
    ax4 = axes[1, 1]
    if df['bootstrap_loss'].notna().any():
        bootstrap_epochs = df[df['bootstrap_loss'].notna()].index
        comparison_data = pd.DataFrame({
            'Original Data': [df.loc[e, 'loss'] for e in bootstrap_epochs],
            'Bootstrap': [df.loc[e, 'bootstrap_loss'] for e in bootstrap_epochs]
        }, index=bootstrap_epochs)
        
        x = np.arange(len(bootstrap_epochs))
        width = 0.35
        ax4.bar(x - width/2, comparison_data['Original Data'], width, label='Original Data Loss', alpha=0.8)
        ax4.bar(x + width/2, comparison_data['Bootstrap'], width, label='Bootstrap Loss', alpha=0.8)
        ax4.set_xlabel('Epoch', fontsize=12)
        ax4.set_ylabel('Loss', fontsize=12)
        ax4.set_title('Original Data vs Bootstrap Data Loss Contrast', fontsize=14, fontweight='bold')
        ax4.set_xticks(x)
        ax4.set_xticklabels(bootstrap_epochs)
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis='y')
    else:
        ax4.text(0.5, 0.5, 'No Bootstrap Data', ha='center', va='center', fontsize=14)
        ax4.set_title('Original Data vs Bootstrap Data Comparison', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/training_curves.png', dpi=300, bbox_inches='tight')
    print(f"\n[OK] Figures saved: {output_dir}/training_curves.png")
    plt.close()

def plot_detailed_analysis(df, output_dir='./analysis_plots'):
    """绘制详细分析图"""
    Path(output_dir).mkdir(exist_ok=True)
    
    # 创建详细分析图
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('IndPenSim BooT Detailed training analysis', fontsize=16, fontweight='bold')
    
    epochs = df.index.values
    
    # 1. Loss 下降速度
    ax1 = axes[0, 0]
    loss_change = df['loss'].diff().abs()
    ax1.bar(epochs[1:], loss_change[1:], alpha=0.7, color='steelblue')
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss Change', fontsize=12)
    ax1.set_title('Loss Change per Epoch', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 2. Accuracy 提升速度
    ax2 = axes[0, 1]
    acc_change = df['acc'].diff()
    ax2.bar(epochs[1:], acc_change[1:], alpha=0.7, color='green')
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy Improvement', fontsize=12)
    ax2.set_title('Accuracy Improvement per Epoch', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Neighbor Accuracy (允许 ±2 误差)
    ax3 = axes[1, 0]
    ax3.plot(epochs, df['nei_acc'], 'o-', label='Original Data', linewidth=2, markersize=8)
    if df['bootstrap_nei_acc'].notna().any():
        bootstrap_epochs = df[df['bootstrap_nei_acc'].notna()].index
        ax3.plot(bootstrap_epochs, df.loc[bootstrap_epochs, 'bootstrap_nei_acc'], 
                's-', label='Bootstrap', linewidth=2, markersize=8, alpha=0.8)
        ax3.axvline(x=bootstrap_epochs[0], color='red', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Neighbor Accuracy (±2)', fontsize=12)
    ax3.set_title('Neighbor Accuracy trends', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([0, 1])
    
    # 4. Bootstrap 数据质量趋势
    ax4 = axes[1, 1]
    if df['bootstrap_loss'].notna().any():
        bootstrap_epochs = df[df['bootstrap_loss'].notna()].index
        bootstrap_losses = df.loc[bootstrap_epochs, 'bootstrap_loss']
        original_losses = df.loc[bootstrap_epochs, 'loss']
        
        # 计算相对改进
        improvement = (original_losses - bootstrap_losses) / original_losses * 100
        ax4.plot(bootstrap_epochs, improvement, 'o-', linewidth=2, markersize=8, color='purple')
        ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax4.fill_between(bootstrap_epochs, 0, improvement, alpha=0.3, color='purple')
        ax4.set_xlabel('Epoch', fontsize=12)
        ax4.set_ylabel('Loss change (%)', fontsize=12)
        ax4.set_title('Bootstrap Data quality improvements', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'No Bootstrap Data', ha='center', va='center', fontsize=14)
        ax4.set_title('Bootstrap Data quality improvements', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/detailed_analysis.png', dpi=300, bbox_inches='tight')
    print(f"[OK] 详细分析图已保存: {output_dir}/detailed_analysis.png")
    plt.close()

def generate_summary_report(df, output_dir='./analysis_plots'):
    """生成总结报告"""
    Path(output_dir).mkdir(exist_ok=True)
    
    report = []
    report.append("=" * 60)
    report.append("IndPenSim BooT 训练结果总结报告")
    report.append("=" * 60)
    report.append("")
    
    # 关键指标
    report.append("【关键指标】")
    report.append(f"  最终 Loss: {df['loss'].iloc[-1]:.4f} (下降 {((df['loss'].iloc[0] - df['loss'].iloc[-1]) / df['loss'].iloc[0] * 100):.1f}%)")
    report.append(f"  最终 Accuracy: {df['acc'].iloc[-1]:.4f} ({df['acc'].iloc[-1]*100:.1f}%)")
    report.append(f"  最终 Neighbor Accuracy: {df['nei_acc'].iloc[-1]:.4f} ({df['nei_acc'].iloc[-1]*100:.1f}%)")
    report.append(f"  最终 Error: {df['err'].iloc[-1]:.4f}")
    report.append("")
    
    # Bootstrap 效果
    if df['bootstrap_loss'].notna().any():
        last_epoch = df[df['bootstrap_loss'].notna()].iloc[-1]
        report.append("【Bootstrap 效果】")
        report.append(f"  启动 Epoch: {df[df['bootstrap_loss'].notna()].index[0]}")
        report.append(f"  生成样本数/epoch: {last_epoch['bootstrap_num']:,}")
        report.append(f"  Bootstrap Loss 比原始数据低: {((last_epoch['loss'] - last_epoch['bootstrap_loss']) / last_epoch['loss'] * 100):.1f}%")
        report.append(f"  Bootstrap Accuracy 比原始数据高: {((last_epoch['bootstrap_acc'] - last_epoch['acc']) / last_epoch['acc'] * 100):.1f}%")
        report.append("")
    
    # 训练建议
    report.append("【训练建议】")
    if df['loss'].iloc[-1] > 0.5:
        report.append("  [WARNING] Loss 仍然较高，建议:")
        report.append("    - 增加训练 epoch 数")
        report.append("    - 调整学习率")
        report.append("    - 检查数据质量")
    else:
        report.append("  [OK] Loss 已收敛到较低水平")
    
    if df['acc'].iloc[-1] < 0.8:
        report.append("  [WARNING] Accuracy 仍有提升空间，建议:")
        report.append("    - 增加模型容量")
        report.append("    - 调整离散化 bin 数量")
    else:
        report.append("  [OK] Accuracy 已达到较高水平")
    
    report.append("")
    report.append("=" * 60)
    
    report_text = "\n".join(report)
    print(report_text)
    
    # 保存报告
    with open(f'{output_dir}/summary_report.txt', 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"\n[OK] 总结报告已保存: {output_dir}/summary_report.txt")

def main():
    """主函数"""
    # 自动查找 CSV 文件
    import os
    csv_path = 'train_epoch_info.csv'
    if not os.path.exists(csv_path):
        # 尝试其他可能的位置
        possible_paths = [
            './train_epoch_info.csv',
            './logs/indpensim/train_epoch_info.csv',
            '../train_epoch_info.csv',
        ]
        for path in possible_paths:
            if os.path.exists(path):
                csv_path = path
                break
        else:
            print(f"[ERROR] 找不到 train_epoch_info.csv 文件！")
            print(f"   请确保文件在以下位置之一:")
            for path in possible_paths:
                print(f"   - {path}")
            return
    
    output_dir = './analysis_plots'
    
    print("正在加载数据...")
    df = load_data(csv_path)
    
    print("\n正在分析数据...")
    df = analyze_data(df)
    
    print("\n正在生成图表...")
    plot_training_curves(df, output_dir)
    plot_detailed_analysis(df, output_dir)
    
    print("\n正在生成总结报告...")
    generate_summary_report(df, output_dir)
    
    print("\n" + "=" * 60)
    print("[OK] 分析完成！所有结果已保存到:", output_dir)
    print("=" * 60)

if __name__ == '__main__':
    main()

