"""构建模型的参数和工具"""

import torch
from torch.utils.data import Dataset


class CSVDataset(Dataset):
    """
    数据集

    Args:
        data: 按行存放样本的二维数组或数值型 DataFrame，形状为
            (num_samples, num_features)。DataFrame 使用行位置，忽略索引标签。
    """

    def __init__(self, data):
        self.data = data

    def __len__(self):
        """
        返回数据集的大小
        """
        return len(self.data)

    def __getitem__(self, idx):
        """
        根据索引获取数据
        Args:
            idx: 索引

        Return:
            torch.Tensor: 数据
        """
        if hasattr(self.data, "iloc"):
            # DataFrame[idx] selects a column. The sampler supplies row
            # positions, which need not be labels in the dataframe index.
            row = self.data.iloc[idx].to_numpy(dtype="float32", copy=True)
            return torch.from_numpy(row)
        return torch.tensor(self.data[idx], dtype=torch.float32)

    def __getitems__(self, indices):
        """Gather a sampler batch in order, including repeated positions."""
        if hasattr(self.data, "iloc"):
            rows = self.data.iloc[list(indices)].to_numpy(dtype="float32", copy=True)
            return list(torch.from_numpy(rows).unbind(0))
        return [self[index] for index in indices]
