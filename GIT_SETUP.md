# Git 仓库设置指南

## 当前状态

你的项目已经是一个 Git 仓库，并且已经连接到远程仓库 `origin/main`。

## 已更新的 .gitignore

我已经更新了 `.gitignore` 文件，添加了以下项目特定的忽略规则：

- `logs/` - 训练日志和模型检查点
- `*.pt`, `*.pth`, `*.ckpt` - PyTorch 模型文件
- `processed_data/` - 处理后的数据
- `*.pkl` - Pickle 文件
- `analysis_boot_results/` - 分析结果（可重新生成）
- `analysis_plots/` - 分析图表
- `*.csv` - CSV 文件（除了数据目录中的）
- `*.zip` - 压缩文件
- `.ipynb_checkpoints/` - Jupyter notebook 检查点
- IDE 配置文件（`.vscode/`, `.idea/`）

## 下一步操作

### 1. 查看当前状态

```bash
git status
```

### 2. 添加文件到暂存区

```bash
# 添加所有修改和新文件（除了 .gitignore 中忽略的）
git add .

# 或者选择性添加
git add BooT/main/train_indpensim.py
git add BooT/utils/indpensim_dataset.py
git add analyze_boot_model.py
git add dataset.py
git add run_with_pred_rtg.py
```

### 3. 提交更改

```bash
git commit -m "Add IndPenSim dataset support and evaluation scripts"
```

### 4. 推送到远程仓库

```bash
git push origin main
```

## 常用 Git 命令

### 查看更改
```bash
git status                    # 查看工作区状态
git diff                      # 查看未暂存的更改
git diff --staged             # 查看已暂存的更改
git log                       # 查看提交历史
```

### 管理分支
```bash
git branch                    # 查看所有分支
git branch <branch-name>      # 创建新分支
git checkout <branch-name>     # 切换到分支
git checkout -b <branch-name> # 创建并切换到新分支
```

### 撤销更改
```bash
git restore <file>            # 撤销工作区的更改
git restore --staged <file>   # 取消暂存
git reset HEAD~1              # 撤销最后一次提交（保留更改）
```

## 注意事项

1. **大文件**: 模型文件（`.pt`）和数据文件（`.csv`, `.zip`）已被忽略，不会提交到仓库
2. **敏感信息**: 确保不要提交包含 API 密钥、密码等敏感信息的文件
3. **提交信息**: 使用清晰的提交信息，描述你做了什么更改

## 如果需要重新初始化仓库

如果当前仓库有问题，可以重新初始化：

```bash
# 删除现有的 .git 目录（谨慎操作！）
rm -rf .git

# 重新初始化
git init
git add .
git commit -m "Initial commit"

# 连接到远程仓库（如果需要）
git remote add origin <your-repo-url>
git push -u origin main
```



