# 推送问题排查指南

## 当前问题

**错误信息**: `Failed to connect to github.com port 443: Timed out`

这说明无法连接到 GitHub，可能是网络问题。

## 解决方案

### 方案 1: 配置 Git 代理（如果你有代理）

如果你有 VPN 或代理，可以配置 Git 使用代理：

```bash
# HTTP 代理（根据你的代理设置修改）
git config --global http.proxy http://127.0.0.1:7890
git config --global https.proxy http://127.0.0.1:7890

# 或者 SOCKS5 代理
git config --global http.proxy socks5://127.0.0.1:1080
git config --global https.proxy socks5://127.0.0.1:1080
```

然后重试推送：
```bash
git push -u origin main
```

### 方案 2: 使用 SSH 方式（推荐）

SSH 方式通常更稳定，特别是在网络受限的环境中：

#### 2.1 检查是否已有 SSH 密钥

```bash
ls ~/.ssh
```

如果看到 `id_rsa` 或 `id_ed25519`，说明已有密钥。

#### 2.2 如果没有 SSH 密钥，生成一个

```bash
ssh-keygen -t ed25519 -C "your_email@example.com"
```

按 Enter 使用默认路径，可以设置密码（可选）。

#### 2.3 复制公钥

```bash
# Windows PowerShell
cat ~/.ssh/id_ed25519.pub
# 或者
type ~/.ssh/id_ed25519.pub
```

#### 2.4 将公钥添加到 GitHub

1. 复制刚才显示的公钥内容
2. GitHub → Settings → SSH and GPG keys
3. 点击 "New SSH key"
4. 粘贴公钥，保存

#### 2.5 更改远程地址为 SSH

```bash
git remote set-url origin git@github.com:Rickzhang512/BooTORL-IndPenSim.git
```

#### 2.6 测试 SSH 连接

```bash
ssh -T git@github.com
```

如果看到 "Hi Rickzhang512! You've successfully authenticated..." 说明连接成功。

#### 2.7 推送

```bash
git push -u origin main
```

### 方案 3: 使用 GitHub Desktop（图形界面）

1. 下载安装 GitHub Desktop: https://desktop.github.com/
2. 打开 GitHub Desktop
3. File → Add Local Repository → 选择你的项目目录
4. 点击 "Publish repository" 按钮
5. 输入仓库名称：`BooTORL-IndPenSim`
6. 点击 "Publish repository"

### 方案 4: 使用 GitHub CLI

```bash
# 安装 GitHub CLI (如果还没有)
# Windows: winget install GitHub.cli

# 登录
gh auth login

# 推送
git push -u origin main
```

### 方案 5: 手动上传（最后手段）

如果以上方法都不行，可以：
1. 在 GitHub 网页上点击 "uploading an existing file"
2. 手动上传文件（但会丢失 Git 历史）

## 检查当前状态

你的本地提交已经完成：
- ✅ 提交 ID: `8ebfada`
- ✅ 提交信息: "Add IndPenSim dataset support and evaluation scripts"
- ✅ 17 个文件已提交

只需要推送到远程即可。

## 推荐操作顺序

1. **首先尝试**: 配置代理（如果你有）
2. **其次尝试**: 使用 SSH 方式（最稳定）
3. **备选方案**: 使用 GitHub Desktop

## 验证推送是否成功

推送成功后，运行：
```bash
git status
```

应该显示：
```
On branch main
Your branch is up to date with 'origin/main'.
```

然后在浏览器中刷新你的 GitHub 仓库页面，应该能看到所有文件。



