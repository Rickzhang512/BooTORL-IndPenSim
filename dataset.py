"""
Data processing for IndPenSim Decision Transformer
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import pickle


# ====== 列名配置（根据你提供的实际列名） ======

# Manual control -> 作为动作列
MANUAL_CONTROL_COLUMNS = [
    'Aeration rate(Fg:L/h)',
    'Agitator RPM(RPM:RPM)',
    'Sugar feed rate(Fs:L/h)',
    'PAA flow(Fpaa:PAA flow (L/h))',
    'Oil flow(Foil:L/hr)',
    'Water for injection/dilution(Fw:L/h)',
    'Dumped broth flow(Fremoved:L/h)',
    'Ammonia shots(NH3_shots:kgs)',
]

# Automatic control -> 放到 state 中
AUTOMATIC_CONTROL_COLUMNS = [
    'Acid flow rate(Fa:L/h)',
    'Base flow rate(Fb:L/h)',
    'Heating/cooling water flow rate(Fc:L/h)',
    'Heating water flow rate(Fh:L/h)',
]

# On-line measurements + 其他过程状态 -> 也放 state
ONLINE_AND_OTHER_STATE_COLUMNS = [
    'Temperature(T:K)',
    'pH(pH:pH)',
    'Dissolved oxygen concentration(DO2:mg/L)',
    'Vessel Weight(Wt:Kg)',
    'Substrate concentration(S:g/L)',
    'Vessel Volume(V:L)',
    'Generated heat(Q:kJ)',
    'carbon dioxide percent in off-gas(CO2outgas:%)',
    'Oxygen Uptake Rate(OUR:(g min^{-1}))',
    'Oxygen in percent in off-gas(O2:O2  (%))',
    'Carbon evolution rate(CER:g/h)',
    'Air head pressure(pressure:bar)',
    # 有需要可以把这些控制标志也加进 state：
    # 'Fault flag',
    # '0 - Recipe driven 1 - Operator controlled(Control_ref:Control ref)',
    # '2-PAT control(PAT_ref:PAT ref)',
]

# Off-line measurements 原始列（数据中已有）
OFFLINE_RAW_COLUMNS = {
    'P': 'Offline Penicillin concentration(P_offline:P(g L^{-1}))',
    'PAA': 'PAA concentration offline(PAA_offline:PAA (g L^{-1}))',
    'NH3': 'NH_3 concentration off-line(NH3_offline:NH3 (g L^{-1}))',
    'X': 'Offline Biomass concentratio(X_offline:X(g L^{-1}))',
    'VIS': 'Viscosity(Viscosity_offline:centPoise)',
}

# 用于 reward 的真实连续 P 轨迹列
TRUE_P_COLUMN = 'Penicillin concentration(P:g/L)'

# Raman 光谱起始列名（用来拆分 variable_data / raman_spectra）
RAMAN_START_COLUMN = "2400"

# Notebook 里最终用作 batch 划分的列名
BATCH_REF_COLUMN = 'Batch reference(Batch_ref:Batch ref)'


def discount_cumsum(x, gamma=1.0):
    """计算折扣累积和 (returns-to-go)"""
    rtg = np.zeros_like(x)
    rtg[-1] = x[-1]
    for t in reversed(range(len(x) - 1)):
        rtg[t] = x[t] + gamma * rtg[t + 1]
    return rtg


def _select_existing(df, cols):
    """只保留在 df 中实际存在的列"""
    return [c for c in cols if c in df.columns]


def _build_offline_features_from_raw(raw_values: np.ndarray):
    """
    根据一列 offline 原始值（通常只有部分时间点非空）
    构建三类特征：
      - offline_last: 上一次已知化验结果（前向填充）
      - offline_has_new: 这一时刻是否刚有新结果 (0/1)
      - offline_dt_since: 距离上一次化验结果已经过去多少步
    非 NaN / 非缺失值视为“有新化验结果”。
    """
    T = len(raw_values)
    offline_last = np.zeros(T, dtype=np.float32)
    has_new = np.zeros(T, dtype=np.float32)
    dt_since = np.zeros(T, dtype=np.float32)

    last_val = 0.0
    last_idx = -1

    for t in range(T):
        v = raw_values[t]
        # 判断是否为“有效新结果”：不是 NaN
        if not (pd.isna(v) or (isinstance(v, float) and np.isnan(v))):
            last_val = float(v)
            last_idx = t
            has_new[t] = 1.0

        offline_last[t] = last_val
        if last_idx >= 0:
            dt_since[t] = float(t - last_idx)
        else:
            dt_since[t] = 0.0

    return offline_last, has_new, dt_since


class IndPenSimDataProcessor:
    """IndPenSim 数据处理器（针对 Decision Transformer）"""

    def __init__(self, normalize=True, min_traj_len=1):
        """
        :param normalize: 是否对 state / action 做 StandardScaler 归一化
        :param min_traj_len: 最小轨迹长度，小于这个长度的 batch 会被丢弃
        """
        self.normalize = normalize
        self.min_traj_len = min_traj_len
        self.state_scaler = StandardScaler()
        self.action_scaler = StandardScaler()
        self.state_columns = None
        self.action_columns = None
        self._fitted = False

    def _split_and_fix_batch_ref(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        对齐 notebook 的数据处理逻辑：
        1. 按 '2400' 列拆成 variable_data / raman_spectra
        2. 在 variable_data 上做列名对调：
           '2-PAT control(PAT_ref:PAT ref)' <-> 'Batch reference(Batch_ref:Batch ref)'
        3. 返回 variable_data（后续全部以这个 df 为主），Raman 光谱丢弃。
        """
        if RAMAN_START_COLUMN in data.columns:
            split_idx = data.columns.get_loc(RAMAN_START_COLUMN)
            variable_data = data.iloc[:, :split_idx]
            # raman_spectra = data.iloc[:, split_idx:]  # 不需要 Raman，直接丢弃
        else:
            variable_data = data.copy()

        # 对调两列的列名（Reable Batch ID's correctly）
        if (
            '2-PAT control(PAT_ref:PAT ref)' in variable_data.columns
            and 'Batch reference(Batch_ref:Batch ref)' in variable_data.columns
        ):
            variable_data = variable_data.rename(
                columns={
                    '2-PAT control(PAT_ref:PAT ref)': 'Batch reference(Batch_ref:Batch ref)',
                    'Batch reference(Batch_ref:Batch ref)': '2-PAT control(PAT_ref:PAT ref)',
                }
            )

        return variable_data

    def _add_offline_features(self, df, batch_col, time_col):
        """
        在 df 上按 batch 生成 off-line 观测特征：
        对 OFFLINE_RAW_COLUMNS 中的每个变量生成：
          {key}_offline_last
          {key}_offline_has_new
          {key}_offline_dt_since
        原始列自身可以不用再进 state（或者你愿意也可以保留）。
        """
        dfs = []

        for batch_id, batch_data in df.groupby(batch_col):
            batch_sorted = batch_data.sort_values(time_col).copy()

            for key, col_name in OFFLINE_RAW_COLUMNS.items():
                if col_name not in batch_sorted.columns:
                    continue

                raw_vals = batch_sorted[col_name].to_numpy()
                offline_last, has_new, dt_since = _build_offline_features_from_raw(raw_vals)

                batch_sorted[f'{key}_offline_last'] = offline_last
                batch_sorted[f'{key}_offline_has_new'] = has_new
                batch_sorted[f'{key}_offline_dt_since'] = dt_since

            dfs.append(batch_sorted)

        new_df = pd.concat(dfs, axis=0)
        new_df = new_df.sort_index()  # 恢复原来的顺序
        return new_df

    def load_and_process(self, filepath):
        """加载并处理 IndPenSim CSV 数据"""
        data = pd.read_csv(filepath)
        print(f"原始数据形状: {data.shape}")

        # 1. 对齐 notebook：拆 variable_data / raman，并修正 Batch reference 列名
        df = self._split_and_fix_batch_ref(data)
        print(f"去掉 Raman 光谱后的数据形状: {df.shape}")

        # 2. 找到时间列和 batch 列
        time_col = next((c for c in df.columns if 'time' in c.lower()), None)
        if time_col is None:
            raise ValueError("找不到时间列（包含 'time' 的列），请检查数据。")

        # 按你要求：batch 划分采用 Batch reference(Batch_ref:Batch ref)
        if BATCH_REF_COLUMN not in df.columns:
            raise ValueError(
                f"找不到列 '{BATCH_REF_COLUMN}'，请确认数据中包含该列，"
                "并且 _split_and_fix_batch_ref 中的 rename 逻辑已生效。"
            )
        batch_col = BATCH_REF_COLUMN

        print(f"使用的时间列: {time_col}")
        print(f"使用的批次列: {batch_col}")

        # 3. 生成 offline 特征
        df = self._add_offline_features(df, batch_col, time_col)

        # 4. 动作 = Manual control
        manual_cols = _select_existing(df, MANUAL_CONTROL_COLUMNS)
        self.action_columns = manual_cols

        # 5. 状态 = Automatic control + Online + Offline 特征
        auto_cols = _select_existing(df, AUTOMATIC_CONTROL_COLUMNS)
        online_other_cols = _select_existing(df, ONLINE_AND_OTHER_STATE_COLUMNS)

        offline_feature_cols = []
        for key in OFFLINE_RAW_COLUMNS.keys():
            offline_feature_cols.extend(
                [
                    f'{key}_offline_last',
                    f'{key}_offline_has_new',
                    f'{key}_offline_dt_since',
                ]
            )
        offline_feature_cols = _select_existing(df, offline_feature_cols)

        self.state_columns = auto_cols + online_other_cols + offline_feature_cols

        print(f"状态维度: {len(self.state_columns)}")
        print(f"动作维度: {len(self.action_columns)}")

        trajectories = []

        # 6. 按 batch 提取轨迹（用 Batch reference 划分）
        for batch_id in df[batch_col].unique():
            batch_data = df[df[batch_col] == batch_id].sort_values(time_col)

            # 过滤太短的轨迹（可选）
            if len(batch_data) < self.min_traj_len:
                # print(f"Skip batch {batch_id} because len={len(batch_data)} < {self.min_traj_len}")
                continue

            states = batch_data[self.state_columns].to_numpy(dtype=np.float32)

            if self.action_columns:
                actions = batch_data[self.action_columns].to_numpy(dtype=np.float32)
            else:
                actions = np.zeros((len(batch_data), 0), dtype=np.float32)

            states = np.nan_to_num(states, nan=0.0)
            actions = np.nan_to_num(actions, nan=0.0)

            # 奖励：用真实连续的 P 增量
            if TRUE_P_COLUMN in batch_data.columns:
                p_vals = batch_data[TRUE_P_COLUMN].to_numpy(dtype=np.float32)
                rewards = np.diff(p_vals, prepend=p_vals[0])
                rewards = np.clip(rewards, 0, None)
            else:
                rewards = np.ones(len(states), dtype=np.float32)

            trajectories.append(
                {
                    'states': states,
                    'actions': actions,
                    'rewards': rewards,
                    'timesteps': np.arange(len(states), dtype=np.int64),
                    'batch_id': batch_id,
                }
            )

        print(f"最终轨迹条数: {len(trajectories)}")

        # 7. 归一化
        if self.normalize and len(trajectories) > 0:
            all_states = np.vstack([t['states'] for t in trajectories])
            self.state_scaler.fit(all_states)

            if self.action_columns:
                all_actions = np.vstack([t['actions'] for t in trajectories])
                self.action_scaler.fit(all_actions)

            for traj in trajectories:
                traj['states'] = self.state_scaler.transform(traj['states'])
                if self.action_columns:
                    traj['actions'] = self.action_scaler.transform(traj['actions'])

        self._fitted = True
        return trajectories

    def save(self, filepath):
        """保存处理器"""
        with open(filepath, 'wb') as f:
            pickle.dump(
                {
                    'state_scaler': self.state_scaler,
                    'action_scaler': self.action_scaler,
                    'state_columns': self.state_columns,
                    'action_columns': self.action_columns,
                },
                f,
            )

    def load(self, filepath):
        """加载处理器"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.state_scaler = data['state_scaler']
        self.action_scaler = data['action_scaler']
        self.state_columns = data['state_columns']
        self.action_columns = data['action_columns']
        self._fitted = True


class TrajectoryDataset(Dataset):
    """轨迹数据集"""

    def __init__(self, trajectories, max_len=20, gamma=1.0, max_ep_len=1000):
        self.trajectories = trajectories
        self.max_len = max_len
        self.gamma = gamma
        self.max_ep_len = max_ep_len

        for traj in self.trajectories:
            traj['returns_to_go'] = discount_cumsum(traj['rewards'], gamma)
            traj['timesteps'] = np.clip(traj['timesteps'], 0, max_ep_len - 1)

        if len(self.trajectories) > 0:
            all_rtg = np.concatenate([t['returns_to_go'] for t in self.trajectories])
            self.return_scale = max(abs(all_rtg.max()), abs(all_rtg.min()), 1.0)
        else:
            self.return_scale = 1.0

        self.indices = []
        for i, traj in enumerate(self.trajectories):
            for t in range(len(traj['states'])):
                self.indices.append((i, t))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        traj_idx, start = self.indices[idx]
        traj = self.trajectories[traj_idx]

        traj_len = len(traj['states'])
        end = min(start + self.max_len, traj_len)
        start = max(0, end - self.max_len)
        seq_len = end - start

        states = traj['states'][start:end]
        actions = traj['actions'][start:end]
        rtg = traj['returns_to_go'][start:end] / self.return_scale
        timesteps = traj['timesteps'][start:end]
        timesteps = np.clip(timesteps, 0, self.max_ep_len - 1)

        state_dim = states.shape[1]
        action_dim = actions.shape[1] if actions.ndim == 2 else 0

        if seq_len < self.max_len:
            pad = self.max_len - seq_len
            states = np.vstack([np.zeros((pad, state_dim), dtype=np.float32), states])
            if action_dim > 0:
                actions = np.vstack([np.zeros((pad, action_dim), dtype=np.float32), actions])
            else:
                actions = np.zeros((self.max_len, 0), dtype=np.float32)
            rtg = np.concatenate([np.zeros(pad, dtype=np.float32), rtg])
            timesteps = np.concatenate([np.zeros(pad, dtype=np.int64), timesteps])
            mask = np.concatenate([np.zeros(pad, dtype=np.float32), np.ones(seq_len, dtype=np.float32)])
        else:
            mask = np.ones(self.max_len, dtype=np.float32)

        return {
            'states': torch.tensor(states, dtype=torch.float32),
            'actions': torch.tensor(actions, dtype=torch.float32),
            'returns_to_go': torch.tensor(rtg, dtype=torch.float32).unsqueeze(-1),
            'timesteps': torch.tensor(timesteps, dtype=torch.long),
            'attention_mask': torch.tensor(mask, dtype=torch.float32),
        }


def create_dataloaders(trajectories, batch_size=64, max_len=20, train_ratio=0.8, max_ep_len=1000):
    """创建数据加载器"""
    n_train = int(len(trajectories) * train_ratio)
    np.random.shuffle(trajectories)

    train_dataset = TrajectoryDataset(trajectories[:n_train], max_len, max_ep_len=max_ep_len)
    val_dataset = TrajectoryDataset(trajectories[n_train:], max_len, max_ep_len=max_ep_len)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader