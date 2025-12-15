# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""
IndPenSim 数据集适配器，用于与 BooT 框架集成
将 IndPenSim 数据转换为 BooT 的 DiscretizedDataset 格式
"""

import numpy as np
import pandas as pd
import torch
from itertools import accumulate


class Discretizer:
    """离散化器，将连续值转换为离散 token"""
    
    def __init__(self, data, n_bins):
        # Percentile discretization to each dimension of `data`.
        # Expect data shape (N, transition_dim)
        bins = np.percentile(data, np.linspace(0, 100, n_bins + 1), axis=0).T
        discrete_data = [np.digitize(data[..., dim], bins[dim]) - 1 for dim in range(data.shape[-1])]
        discrete_data = np.stack(np.clip(discrete_data, 0, n_bins - 1), axis=-1)

        self.n_tokens = data.shape[-1]
        self.n_bins = n_bins
        self.bins = bins
        self.data = data
        self.discrete_data = discrete_data

        self._test()

    def __call__(self, x):
        indices = self.discretize(x)
        recon = self.reconstruct(indices)
        error = np.abs(recon - x).max(0)
        return indices, recon, error

    def _test(self):
        inds = np.random.randint(0, len(self.data), size=10)
        X = self.data[inds]
        indices = self.discretize(X)
        recon = self.reconstruct(indices)
        # make sure reconstruction error is less than the max allowed per dimension
        error = np.abs(X - recon).max(0)
        diffs = self.bins[:, 1:] - self.bins[:, :-1]
        assert (error <= diffs.max(axis=1)).all()
        # re-discretize reconstruction and make sure it is the same as original indices
        indices_2 = self.discretize(recon)
        assert (indices == indices_2).all()
        return True

    def discretize(self, x, subslice=(None, None)):
        # Discretize `x`` with shape (N, dim) according to the [subslice[0]: subslice[1]] bins
        if torch.is_tensor(x):
            x = x.detach().cpu().numpy()
        if x.ndim == 1:
            x = x[None]
        bins = self.bins[subslice[0]: subslice[1]]
        discrete_data = [np.digitize(x[..., dim], bins[dim]) - 1 for dim in range(x.shape[-1])]
        discrete_data = np.stack(np.clip(discrete_data, 0, self.n_bins - 1), axis=-1)
        return discrete_data

    def reconstruct(self, indices, subslice=(None, None)):
        # Reconstruct (discrete) `x` with shape (N, dim) according to the [subslice[0]: subslice[1]] bins
        if torch.is_tensor(indices):
            indices = indices.detach().cpu().numpy()
        if indices.ndim == 1:
            indices = indices[None]
        indices = np.clip(indices, 0, self.n_bins - 1)
        bin_data = (self.bins[subslice[0]: subslice[1], :-1] + self.bins[subslice[0]: subslice[1], 1:]) / 2
        recon = [bin_data[dim, indices[..., dim]] for dim in range(indices.shape[-1])]
        recon = np.stack(recon, axis=-1)
        return recon

    def expectation(self, probs, subslice):
        # Calculate the expectation of `prob` with shape (N, n_bins) according to the `subslice-th` bins
        if torch.is_tensor(probs):
            probs = probs.detach().cpu().numpy()
        if probs.ndim == 1:
            probs = probs[None]
        bin_data = (self.bins[subslice, :-1] + self.bins[subslice, 1:]) / 2
        exp = probs @ bin_data
        return exp


# ====== IndPenSim 列名配置 ======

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

# On-line measurements + 其他过程状态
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
]

# Off-line measurements
OFFLINE_RAW_COLUMNS = {
    'P': 'Offline Penicillin concentration(P_offline:P(g L^{-1}))',
    'PAA': 'PAA concentration offline(PAA_offline:PAA (g L^{-1}))',
    'NH3': 'NH_3 concentration off-line(NH3_offline:NH3 (g L^{-1}))',
    'X': 'Offline Biomass concentratio(X_offline:X(g L^{-1}))',
    'VIS': 'Viscosity(Viscosity_offline:centPoise)',
}

# 用于 reward 的真实连续 P 轨迹列
TRUE_P_COLUMN = 'Penicillin concentration(P:g/L)'

# Raman 光谱起始列名
RAMAN_START_COLUMN = "2400"

# Batch 划分的列名
BATCH_REF_COLUMN = 'Batch reference(Batch_ref:Batch ref)'


def _select_existing(df, cols):
    """只保留在 df 中实际存在的列"""
    return [c for c in cols if c in df.columns]


def _build_offline_features_from_raw(raw_values: np.ndarray):
    """根据 offline 原始值构建三类特征"""
    T = len(raw_values)
    offline_last = np.zeros(T, dtype=np.float32)
    has_new = np.zeros(T, dtype=np.float32)
    dt_since = np.zeros(T, dtype=np.float32)

    last_val = 0.0
    last_idx = -1

    for t in range(T):
        v = raw_values[t]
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


class IndPenSimDiscretizedDataset(torch.utils.data.Dataset):
    """
    IndPenSim 数据集，兼容 BooT 框架的 DiscretizedDataset 接口
    """

    def __init__(
        self,
        csv_path,
        n_bins=100,
        sequence_length=10,
        discount=0.99,
        max_path_length=1500,  # IndPenSim 轨迹较长
        penalty=None,
        device='cuda:0',
        discretizer=None,
        logger=None,
    ):
        self.logger = logger
        self.csv_path = csv_path
        self.sequence_length = sequence_length
        self.discount = discount
        self.penalty = penalty
        self.max_path_length = max_path_length
        self.device = device

        if self.logger is not None:
            logger.debug(f"Loading IndPenSim data from: {csv_path}")
            logger.debug(f"Sequence length: {sequence_length} | Max path length: {max_path_length}")
        else:
            print(f'[ IndPenSimDataset ] Loading data from: {csv_path}')
            print(f'[ IndPenSimDataset ] Sequence length: {sequence_length} | Max path length: {max_path_length}')

        # 加载并处理数据
        trajectories = self._load_and_process_csv(csv_path)

        # 转换为 BooT 期望的格式
        self._prepare_boot_format(trajectories, n_bins, discretizer)

    def _split_and_fix_batch_ref(self, data: pd.DataFrame) -> pd.DataFrame:
        """对齐 notebook 的数据处理逻辑"""
        if RAMAN_START_COLUMN in data.columns:
            split_idx = data.columns.get_loc(RAMAN_START_COLUMN)
            variable_data = data.iloc[:, :split_idx]
        else:
            variable_data = data.copy()

        # 对调两列的列名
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
        """生成 off-line 观测特征"""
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
        new_df = new_df.sort_index()
        return new_df

    def _load_and_process_csv(self, filepath):
        """加载并处理 IndPenSim CSV 数据"""
        data = pd.read_csv(filepath)
        if self.logger:
            self.logger.debug(f"Raw data shape: {data.shape}")
        else:
            print(f"[ IndPenSimDataset ] Raw data shape: {data.shape}")

        # 1. 拆 variable_data / raman，修正 Batch reference 列名
        df = self._split_and_fix_batch_ref(data)

        # 2. 找到时间列和 batch 列
        time_col = next((c for c in df.columns if 'time' in c.lower()), None)
        if time_col is None:
            raise ValueError("找不到时间列")

        if BATCH_REF_COLUMN not in df.columns:
            raise ValueError(f"找不到列 '{BATCH_REF_COLUMN}'")
        batch_col = BATCH_REF_COLUMN

        # 3. 生成 offline 特征
        df = self._add_offline_features(df, batch_col, time_col)

        # 4. 确定状态和动作列
        manual_cols = _select_existing(df, MANUAL_CONTROL_COLUMNS)
        auto_cols = _select_existing(df, AUTOMATIC_CONTROL_COLUMNS)
        online_other_cols = _select_existing(df, ONLINE_AND_OTHER_STATE_COLUMNS)

        offline_feature_cols = []
        for key in OFFLINE_RAW_COLUMNS.keys():
            offline_feature_cols.extend([
                f'{key}_offline_last',
                f'{key}_offline_has_new',
                f'{key}_offline_dt_since',
            ])
        offline_feature_cols = _select_existing(df, offline_feature_cols)

        self.state_columns = auto_cols + online_other_cols + offline_feature_cols
        self.action_columns = manual_cols

        if self.logger:
            self.logger.debug(f"State dim: {len(self.state_columns)}, Action dim: {len(self.action_columns)}")
        else:
            print(f"[ IndPenSimDataset ] State dim: {len(self.state_columns)}, Action dim: {len(self.action_columns)}")

        # 5. 按 batch 提取轨迹
        trajectories = []
        for batch_id in df[batch_col].unique():
            batch_data = df[df[batch_col] == batch_id].sort_values(time_col)

            if len(batch_data) < 10:
                continue

            states = batch_data[self.state_columns].to_numpy(dtype=np.float64)
            actions = batch_data[self.action_columns].to_numpy(dtype=np.float64)

            states = np.nan_to_num(states, nan=0.0)
            actions = np.nan_to_num(actions, nan=0.0)

            # 奖励：P 增量
            # 同时保存真实的青霉素浓度序列用于后续分析和可视化
            if TRUE_P_COLUMN in batch_data.columns:
                p_vals = batch_data[TRUE_P_COLUMN].to_numpy(dtype=np.float64)
                rewards = np.diff(p_vals, prepend=p_vals[0])
                rewards = np.clip(rewards, 0, None)
            else:
                rewards = np.ones(len(states), dtype=np.float64)
                p_vals = None

            # 终止标志：只有最后一步是 terminal
            terminals = np.zeros(len(states), dtype=bool)
            terminals[-1] = True

            trajectories.append({
                'observations': states,
                'actions': actions,
                'rewards': rewards,
                'terminals': terminals,
                'batch_id': batch_id,
                'penicillin_concentration': p_vals,  # 保存真实青霉素浓度（未归一化，用于可视化）
            })

        if self.logger:
            self.logger.debug(f"Total trajectories: {len(trajectories)}")
        else:
            print(f"[ IndPenSimDataset ] Total trajectories: {len(trajectories)}")

        return trajectories

    def _prepare_boot_format(self, trajectories, n_bins, discretizer):
        """将轨迹转换为 BooT 格式"""
        # 合并所有轨迹数据
        all_s = np.vstack([t['observations'] for t in trajectories])
        all_a = np.vstack([t['actions'] for t in trajectories])
        all_r = np.concatenate([t['rewards'] for t in trajectories])
        
        # 保存青霉素浓度信息（用于后续可视化）
        self.penicillin_concentrations = []
        for traj in trajectories:
            if 'penicillin_concentration' in traj and traj['penicillin_concentration'] is not None:
                self.penicillin_concentrations.append(traj['penicillin_concentration'].copy())
            else:
                self.penicillin_concentrations.append(None)

        # 创建 done indices
        lengths = [len(t['observations']) for t in trajectories]
        done_idxs = np.array(list(accumulate(lengths))) - 1

        # Penalize reward (可选)
        if self.penalty is not None:
            all_r[done_idxs] = self.penalty

        # 计算 return-to-go
        rtgs = np.zeros_like(all_r)
        for i in range(len(done_idxs)):
            start_idx = 0 if i == 0 else done_idxs[i - 1] + 1
            reversed_rewards = all_r[start_idx: done_idxs[i] + 1][::-1]
            cumulative_rewards = list(accumulate(reversed_rewards, lambda x, y: x * self.discount + y))
            rtgs[start_idx: done_idxs[i]] = cumulative_rewards[-2::-1]

        # Concatenate (s, a, r, R)
        joined = np.concatenate([all_s, all_a, all_r[..., None], rtgs[..., None]], axis=-1)

        # 分割轨迹并 padding
        idx_ = [0] + (done_idxs + 1).tolist()
        joined_seg = [joined[idx_[i]: idx_[i + 1]] for i in range(len(idx_) - 1)]
        joined_seg_len = [len(l) for l in joined_seg]

        joined_segmented = np.zeros(
            (len(joined_seg), self.max_path_length + self.sequence_length - 1, joined.shape[-1]),
            dtype=np.float64
        )
        termination_flags = np.zeros(
            (len(joined_seg), self.max_path_length + self.sequence_length - 1),
            dtype=bool
        )

        for i in range(len(joined_seg)):
            seg_len = min(len(joined_seg[i]), self.max_path_length + self.sequence_length - 1)
            joined_segmented[i, :seg_len] = joined_seg[i][:seg_len]
            termination_flags[i, len(joined_seg[i]):] = True

        # 创建索引
        indices = []
        for path_ind, length in enumerate(joined_seg_len):
            for i in range(min(length, self.max_path_length) - 1):
                indices.append((path_ind, i, i + self.sequence_length))
        indices = np.array(indices)

        # 保存属性
        self.indices = indices
        self.observation_dim = all_s.shape[1]
        self.action_dim = all_a.shape[1]
        self.joined_dim = joined_segmented.shape[-1]
        self.joined_segmented = torch.tensor(joined_segmented, device='cpu', dtype=torch.float64).contiguous()
        self.termination_flags = termination_flags
        self.path_lengths = np.array(joined_seg_len)

        # 计算 returns
        raw_returns = [trajectories[i]['rewards'].sum() for i in range(len(trajectories))]
        self.raw_returns = np.array(raw_returns)
        self.returns = self.raw_returns.copy()

        # 初始化 discretizer
        self.discretizer = Discretizer(joined, n_bins) if discretizer is None else discretizer
        self.n_bins = n_bins if discretizer is None else discretizer.n_bins

        joined_discretized = self.discretizer.discretize(joined_segmented)
        joined_discretized[termination_flags] = self.n_bins
        joined_discretized = torch.tensor(joined_discretized, device='cpu', dtype=torch.long).contiguous()
        self.joined_discretized = joined_discretized

        # 用于添加噪声
        self.raw_data_mean = np.mean(joined, axis=0)
        self.raw_data_std = np.std(joined, axis=0)

        self._log()

    def _log(self):
        logger = self.logger
        if logger is None:
            print(f"[ IndPenSimDataset ] Load dataset: IndPenSim")
            print(f"[ IndPenSimDataset ] Observation dim: {self.observation_dim}")
            print(f"[ IndPenSimDataset ] Action dim: {self.action_dim}")
            print(f"[ IndPenSimDataset ] Joined dim: {self.joined_dim}")
            print(f"[ IndPenSimDataset ] Dataset size: {len(self.indices)}")
            print(f"[ IndPenSimDataset ] Return mean / std / max: {self.raw_returns.mean():.2f} / "
                  f"{self.raw_returns.std():.2f} / {self.raw_returns.max():.2f}")
            print(f"[ IndPenSimDataset ] Length mean / std / max: {self.path_lengths.mean():.2f} / "
                  f"{self.path_lengths.std():.2f} / {self.path_lengths.max():.2f}")
        else:
            logger.debug(f"Load dataset: IndPenSim")
            logger.debug(f"Observation dim: {self.observation_dim}")
            logger.debug(f"Action dim: {self.action_dim}")
            logger.debug(f"Joined dim: {self.joined_dim}")
            logger.debug(f"Dataset size: {len(self.indices)}")
            logger.debug(f"Return mean / std / max: {self.raw_returns.mean():.2f} / "
                         f"{self.raw_returns.std():.2f} / {self.raw_returns.max():.2f}")
            logger.debug(f"Length mean / std / max: {self.path_lengths.mean():.2f} / "
                         f"{self.path_lengths.std():.2f} / {self.path_lengths.max():.2f}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        path_ind, start_ind, end_ind = self.indices[idx]
        path_length = self.path_lengths[path_ind]
        joined_discrete = self.joined_discretized[path_ind, start_ind: end_ind]

        # Mask out parts of the trajectories that extend beyond the max path length
        mask = torch.ones(joined_discrete.shape, dtype=torch.bool)
        traj_inds = torch.arange(start_ind, end_ind)
        mask[traj_inds > path_length] = 0

        # Flatten everything
        joined_discrete, mask = joined_discrete.view(-1), mask.view(-1)
        X, Y, mask = joined_discrete[:-1], joined_discrete[1:], mask[1:]
        return X, Y, mask

