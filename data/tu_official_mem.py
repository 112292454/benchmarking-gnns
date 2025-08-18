import os
import json
from typing import List, Tuple, Any

import dgl
import torch
import torch.utils.data
from dgl.data import TUDataset


class DGLFormDataset(torch.utils.data.Dataset):
    def __init__(self, graphs: List[dgl.DGLGraph], labels: List[int]):
        assert len(graphs) == len(labels)
        self.graph_lists = graphs
        self.graph_labels = labels

    def __getitem__(self, index: int) -> Tuple[dgl.DGLGraph, Any]:
        return self.graph_lists[index], self.graph_labels[index]

    def __len__(self) -> int:
        return len(self.graph_lists)


class DBLPv1OfficialDataset(torch.utils.data.Dataset):
    """
    轻量原生 TU: DBLP_v1，内存划分，不做任何磁盘 split 文件写入。
    与 superpixels 图分类管线兼容：提供 train/val/test 和 collate。
    """
    def __init__(self, name: str = 'DBLP_v1', val_ratio: float = 0.1, test_ratio: float = 0.1, seed: int = 41):
        self.name = name
        self.val_ratio = float(val_ratio)
        self.test_ratio = float(test_ratio)
        self.seed = int(seed)

        ds = TUDataset(self.name)
        graphs = [g for g, y in ds]
        labels = [int(y) for g, y in ds]

        # 归一化特征：确保存在 ndata/edata['feat'] 并为 float
        for i, g in enumerate(graphs):
            # TU 数据一般将节点标签存在 ndata['feat'] 或 'node_labels'；这里统一到 'feat'
            if 'feat' not in g.ndata:
                if 'node_labels' in g.ndata:
                    g.ndata['feat'] = g.ndata['node_labels'].float().unsqueeze(1) if g.ndata['node_labels'].dim() == 1 else g.ndata['node_labels'].float()
                else:
                    # 若完全无节点属性，使用度作为占位特征
                    deg = g.in_degrees().float().unsqueeze(1)
                    g.ndata['feat'] = deg
            else:
                g.ndata['feat'] = g.ndata['feat'].float()
            if 'feat' not in g.edata:
                g.edata['feat'] = torch.zeros(g.number_of_edges(), 1).float()
            else:
                g.edata['feat'] = g.edata['feat'].float()
            graphs[i] = g

        # 内存划分（分层按标签）
        import numpy as np
        from sklearn.model_selection import StratifiedShuffleSplit
        X_idx = np.arange(len(graphs))
        y = np.array(labels)
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=self.test_ratio, random_state=self.seed)
        train_val_idx, test_idx = next(sss1.split(X_idx, y))
        y_tv = y[train_val_idx]
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=self.val_ratio / (1 - self.test_ratio), random_state=self.seed)
        train_idx, val_idx = next(sss2.split(train_val_idx, y_tv))
        train_idx = train_val_idx[train_idx]
        val_idx = train_val_idx[val_idx]

        self.train = DGLFormDataset([graphs[i] for i in train_idx], [labels[i] for i in train_idx])
        self.val = DGLFormDataset([graphs[i] for i in val_idx], [labels[i] for i in val_idx])
        self.test = DGLFormDataset([graphs[i] for i in test_idx], [labels[i] for i in test_idx])

    def collate(self, samples: List[Tuple[dgl.DGLGraph, int]]):
        graphs, labels = map(list, zip(*samples))
        for i, g in enumerate(graphs):
            graphs[i].ndata['feat'] = g.ndata['feat'].float()
            graphs[i].edata['feat'] = g.edata['feat'].float()
        batched = dgl.batch(graphs)
        labels_t = torch.tensor(labels, dtype=torch.long)
        return batched, labels_t


