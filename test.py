# test_install.py
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

import mujoco
print(f"MuJoCo: {mujoco.__version__}")

import gymnasium as gym
env = gym.make("Hopper-v4")
print(f"Gym env created: {env}")
env.close()

print("✅ 安装成功！")