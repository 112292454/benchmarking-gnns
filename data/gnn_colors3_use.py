import os
import json
import pickle
from typing import List, Tuple, Any

import dgl
import torch
import torch.utils.data


class DGLFormDataset(torch.utils.data.Dataset):
    def __init__(self, graphs: List[dgl.DGLGraph], labels: List[int]):
        assert len(graphs) == len(labels)
        self.graph_lists = graphs
        self.graph_labels = labels

    def __getitem__(self, index: int) -> Tuple[dgl.DGLGraph, Any]:
        return self.graph_lists[index], self.graph_labels[index]

    def __len__(self) -> int:
        return len(self.graph_lists)


class COLORS3GnnDataset(torch.utils.data.Dataset):
    """
    COLORS-3 dataset (graph classification) loaded from new_data/gnn_use/colors3 with offline splits.

    Expects:
      - data.pkl : list of (graph, int_label)
      - train_index.json / val_index.json / test_index.json

    Provides:
      - train/val/test splits
      - collate() returning (batched_graph, labels LongTensor)
    """
    def __init__(self, name: str = 'COLORS-3'):
        self.name = name

        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        data_dir = os.path.join(base_dir, 'new_data', 'gnn_use', 'colors3')

        data_pkl = os.path.join(data_dir, 'data.pkl')
        train_idx_path = os.path.join(data_dir, 'train_index.json')
        val_idx_path = os.path.join(data_dir, 'val_index.json')
        test_idx_path = os.path.join(data_dir, 'test_index.json')

        with open(data_pkl, 'rb') as f:
            payload = pickle.load(f)
        with open(train_idx_path, 'r') as f:
            train_idx = json.load(f)
        with open(val_idx_path, 'r') as f:
            val_idx = json.load(f)
        with open(test_idx_path, 'r') as f:
            test_idx = json.load(f)

        graphs: List[dgl.DGLGraph] = []
        labels: List[int] = []

        # 确定性路径：payload 为 (graph, int_label)
        for g, y in payload:
            graphs.append(g)
            labels.append(int(y))

        # Split
        self.train = DGLFormDataset([graphs[i] for i in train_idx], [labels[i] for i in train_idx])
        self.val = DGLFormDataset([graphs[i] for i in val_idx], [labels[i] for i in val_idx])
        self.test = DGLFormDataset([graphs[i] for i in test_idx], [labels[i] for i in test_idx])

    def collate(self, samples: List[Tuple[dgl.DGLGraph, int]]):
        graphs, labels = map(list, zip(*samples))
        for idx, g in enumerate(graphs):
            # 分类脚本期望 FloatTensor 连续特征最通用，但多数模型兼容 float；
            # 为安全转换为 float，与现有 superpixels 实现对齐。
            graphs[idx].ndata['feat'] = g.ndata['feat'].float()
            graphs[idx].edata['feat'] = g.edata['feat'].float()
        batched = dgl.batch(graphs)
        labels_t = torch.tensor(labels, dtype=torch.long)
        return batched, labels_t

    # 某些密集 GNN 可能需要
    def collate_dense_gnn(self, samples: List[Tuple[dgl.DGLGraph, int]]):
        graphs, labels = map(list, zip(*samples))
        labels_t = torch.tensor(labels, dtype=torch.long)
        # 简化：当前不实现密集表示，保持接口兼容
        return None, labels_t


