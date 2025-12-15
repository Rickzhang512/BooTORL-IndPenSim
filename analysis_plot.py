import os
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------
# 基本配置
# -------------------------
CSV_PATH = "train_epoch_info.csv"  # 按你实际路径修改
OUTPUT_DIR = "logs/indpensim/plots"               # 输出图片目录

os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    # 1. 读取数据
    df = pd.read_csv(CSV_PATH)
    # 如果 index 是 epoch，可以重置一下，保证有 epoch 列
    if "epoch" not in df.columns:
        df.insert(0, "epoch", df.index)

    print("读取到的列：", list(df.columns))

    # 2. 只取数值列
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    # epoch 不算作一个 metric
    if "epoch" in numeric_cols:
        numeric_cols.remove("epoch")

    print("数值型指标列：", numeric_cols)

    # 3. 全量通用绘图：每个数值列一张图
    for col in numeric_cols:
        plt.figure()
        plt.plot(df["epoch"], df[col])
        plt.xlabel("Epoch")
        plt.ylabel(col)
        plt.title(f"{col} vs Epoch")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        out_path = os.path.join(OUTPUT_DIR, f"{col}.png")
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"保存图像: {out_path}")

    # 4. 如果有一些常见字段，组合画在一张图里，方便对比
    # 你可以根据自己的 CSV 列名进行调整
    common_groups = {
        "losses": ["loss", "action_loss", "reward_loss", "value_loss"],
        "lr": ["lr", "learning_rate"],
    }

    for group_name, candidates in common_groups.items():
        cols = [c for c in candidates if c in numeric_cols]
        if not cols:
            continue
        plt.figure()
        for col in cols:
            plt.plot(df["epoch"], df[col], label=col)
        plt.xlabel("Epoch")
        plt.ylabel(group_name)
        plt.title(f"{group_name} curves")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        out_path = os.path.join(OUTPUT_DIR, f"{group_name}_group.png")
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"保存组合图像: {out_path}")


if __name__ == "__main__":
    main()
