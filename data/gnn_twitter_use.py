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


class TWITTERGnnDataset(torch.utils.data.Dataset):
    def __init__(self, name: str = 'TWITTER-Real-Graph-Partial'):
        self.name = name
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        data_dir = os.path.join(base_dir, 'new_data', 'gnn_use', 'twitter')

        with open(os.path.join(data_dir, 'data.pkl'), 'rb') as f:
            payload = pickle.load(f)
        with open(os.path.join(data_dir, 'train_index.json'), 'r') as f:
            train_idx = json.load(f)
        with open(os.path.join(data_dir, 'val_index.json'), 'r') as f:
            val_idx = json.load(f)
        with open(os.path.join(data_dir, 'test_index.json'), 'r') as f:
            test_idx = json.load(f)

        graphs: List[dgl.DGLGraph] = []
        labels: List[int] = []
        for g, y in payload:
            graphs.append(g)
            labels.append(int(y))

        self.train = DGLFormDataset([graphs[i] for i in train_idx], [labels[i] for i in train_idx])
        self.val = DGLFormDataset([graphs[i] for i in val_idx], [labels[i] for i in val_idx])
        self.test = DGLFormDataset([graphs[i] for i in test_idx], [labels[i] for i in test_idx])

    def collate(self, samples: List[Tuple[dgl.DGLGraph, int]]):
        graphs, labels = map(list, zip(*samples))
        for idx, g in enumerate(graphs):
            graphs[idx].ndata['feat'] = g.ndata['feat'].float()
            graphs[idx].edata['feat'] = g.edata['feat'].float()
        batched = dgl.batch(graphs)
        labels_t = torch.tensor(labels, dtype=torch.long)
        return batched, labels_t


