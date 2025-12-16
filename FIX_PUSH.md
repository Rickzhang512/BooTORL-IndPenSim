# 解决推送问题 - 完整方案

## 问题诊断

错误：`Failed to connect to github.com port 443: Timed out`

这说明 HTTPS 方式被阻止了。已切换到 SSH 方式，但需要配置 SSH 密钥。

## 解决方案（按推荐顺序）

### 方案 1: 配置 SSH 密钥（推荐，一次配置长期使用）

#### 步骤 1: 检查是否有 SSH 密钥

在 PowerShell 中运行：
```powershell
Test-Path $env:USERPROFILE\.ssh\id_ed25519
```

如果返回 `True`，说明已有密钥，跳到步骤 3。

#### 步骤 2: 生成 SSH 密钥

```powershell
ssh-keygen -t ed25519 -C "your_email@example.com"
```

- 按 Enter 使用默认路径：`C:\Users\你的用户名\.ssh\id_ed25519`
- 设置密码（可选，直接 Enter 跳过）

#### 步骤 3: 复制公钥

```powershell
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub | Set-Clipboard
```

这会自动复制公钥到剪贴板。

或者手动查看：
```powershell
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub
```

#### 步骤 4: 添加到 GitHub

1. 打开：https://github.com/settings/keys
2. 点击 **New SSH key**
3. Title: 填写名称（如：`My Windows PC`）
4. Key: 粘贴刚才复制的公钥（以 `ssh-ed25519` 开头）
5. 点击 **Add SSH key**

#### 步骤 5: 测试连接

```powershell
ssh -T git@github.com
```

如果看到 `Hi Rickzhang512! You've successfully authenticated...` 说明成功。

#### 步骤 6: 推送代码

```powershell
cd D:\Code\BooTORL
git push -u origin main
```

---

### 方案 2: 配置 HTTPS 代理（如果你有 VPN/代理）

如果你有代理软件（如 Clash、V2Ray 等），可以配置 Git 使用代理：

#### 查找代理端口

常见端口：
- Clash: `7890` 或 `7891`
- V2Ray: `1080` 或 `10808`
- 其他：查看代理软件设置

#### 配置 Git 代理

```powershell
# HTTP 代理（根据你的实际端口修改）
git config --global http.proxy http://127.0.0.1:7890
git config --global https.proxy http://127.0.0.1:7890

# 或者 SOCKS5 代理
git config --global http.proxy socks5://127.0.0.1:1080
git config --global https.proxy socks5://127.0.0.1:1080
```

#### 改回 HTTPS 地址并推送

```powershell
git remote set-url origin https://github.com/Rickzhang512/BooTORL-IndPenSim.git
git push -u origin main
```

#### 取消代理（如果不需要了）

```powershell
git config --global --unset http.proxy
git config --global --unset https.proxy
```

---

### 方案 3: 使用 GitHub Desktop（最简单，无需配置）

1. **下载安装**：https://desktop.github.com/
2. **打开 GitHub Desktop**
3. **File** → **Add Local Repository**
4. 选择目录：`D:\Code\BooTORL`
5. 点击 **Publish repository**
6. 输入仓库名：`BooTORL-IndPenSim`
7. 点击 **Publish Repository**

GitHub Desktop 会自动处理认证和推送。

---

## 快速操作脚本

### 生成并配置 SSH 密钥（一键执行）

在 PowerShell 中运行：

```powershell
# 检查是否有密钥
if (-not (Test-Path $env:USERPROFILE\.ssh\id_ed25519)) {
    # 生成密钥
    ssh-keygen -t ed25519 -C "your_email@example.com" -f $env:USERPROFILE\.ssh\id_ed25519 -N '""'
    Write-Host "SSH 密钥已生成"
} else {
    Write-Host "SSH 密钥已存在"
}

# 显示公钥（复制这个添加到 GitHub）
Write-Host "`n请复制以下公钥并添加到 GitHub:"
Write-Host "https://github.com/settings/keys`n"
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub
Write-Host "`n公钥已复制到剪贴板"
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub | Set-Clipboard
```

---

## 推荐方案

**最推荐**：方案 1（SSH 密钥）- 一次配置，长期使用，最稳定

**最简单**：方案 3（GitHub Desktop）- 图形界面，无需配置

**临时方案**：方案 2（代理）- 如果你已经有代理软件

---

## 验证推送成功

推送成功后：

```powershell
git status
```

应该显示：`Your branch is up to date with 'origin/main'`

然后在浏览器中刷新：https://github.com/Rickzhang512/BooTORL-IndPenSim

应该能看到所有文件了！



