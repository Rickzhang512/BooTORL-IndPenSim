# 如何推送到自己的代码仓库

## 当前状态

你的项目当前连接到 Microsoft 的原始仓库：
- `origin`: https://github.com/microsoft/BooTORL.git

## 方法一：更改远程仓库地址（推荐）

如果你已经创建了自己的 GitHub/GitLab 仓库，可以直接更改远程地址：

### 1. 创建你自己的仓库

在 GitHub/GitLab 上创建一个新仓库（不要初始化 README、.gitignore 等）

### 2. 更改远程仓库地址

```bash
# 将 origin 更改为你自己的仓库地址
git remote set-url origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git

# 或者使用 SSH（如果你配置了 SSH 密钥）
git remote set-url origin git@github.com:YOUR_USERNAME/YOUR_REPO_NAME.git
```

### 3. 验证更改

```bash
git remote -v
```

### 4. 添加并提交你的更改

```bash
# 查看要提交的文件
git status

# 添加所有更改
git add .

# 提交
git commit -m "Add IndPenSim dataset support and evaluation scripts"

# 推送到你的仓库
git push -u origin main
```

## 方法二：添加新的远程仓库

如果你想保留原始仓库的连接，可以添加一个新的远程：

### 1. 添加新的远程仓库

```bash
# 添加你自己的仓库作为新远程（命名为 myrepo）
git remote add myrepo https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git

# 查看所有远程仓库
git remote -v
```

### 2. 推送到你的仓库

```bash
git push -u myrepo main
```

## 方法三：完全重新开始（如果需要）

如果你想完全独立，不保留原始仓库的历史：

### 1. 删除现有的远程连接

```bash
git remote remove origin
```

### 2. 添加你自己的远程仓库

```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
```

### 3. 强制推送（谨慎使用！）

```bash
git push -u origin main --force
```

⚠️ **注意**: `--force` 会覆盖远程仓库的内容，确保你知道自己在做什么！

## 完整操作示例

假设你的 GitHub 用户名是 `yourusername`，仓库名是 `BooTORL-IndPenSim`：

```bash
# 1. 更改远程仓库地址
git remote set-url origin https://github.com/yourusername/BooTORL-IndPenSim.git

# 2. 验证
git remote -v

# 3. 添加所有更改
git add .

# 4. 提交
git commit -m "Add IndPenSim dataset support and evaluation scripts

- Add train_indpensim.py for training BooT on IndPenSim
- Add indpensim_dataset.py for data processing  
- Add analyze_boot_model.py for model evaluation
- Add dataset.py and run_with_pred_rtg.py for Decision Transformer
- Update .gitignore to exclude logs and large files"

# 5. 推送
git push -u origin main
```

## 常见问题

### Q: 如果推送时提示需要认证怎么办？

A: 你需要配置 Git 凭据：

**方法 1: 使用 Personal Access Token (推荐)**
1. GitHub: Settings → Developer settings → Personal access tokens → Generate new token
2. 复制 token，推送时使用 token 作为密码

**方法 2: 使用 SSH 密钥**
```bash
# 生成 SSH 密钥（如果还没有）
ssh-keygen -t ed25519 -C "your_email@example.com"

# 将公钥添加到 GitHub: Settings → SSH and GPG keys
# 然后使用 SSH URL
git remote set-url origin git@github.com:YOUR_USERNAME/YOUR_REPO_NAME.git
```

### Q: 如果推送时提示 "remote: Permission denied"？

A: 确保你有该仓库的写入权限，或者检查远程地址是否正确。

### Q: 如果推送时提示 "Updates were rejected"？

A: 远程仓库可能有你本地没有的提交。你可以：
```bash
# 先拉取远程更改
git pull origin main --rebase

# 然后再推送
git push origin main
```

## 推荐的工作流程

1. ✅ 在 GitHub/GitLab 上创建新仓库
2. ✅ 使用 `git remote set-url` 更改远程地址
3. ✅ 添加并提交你的更改
4. ✅ 推送到你的仓库
5. ✅ 定期同步原始仓库的更新（如果需要）



