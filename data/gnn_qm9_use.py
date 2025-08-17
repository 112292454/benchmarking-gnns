import os
import json
import pickle
from typing import List, Tuple, Any

import dgl
import torch
import torch.utils.data


class DGLFormDataset(torch.utils.data.Dataset):
    """
    Minimal wrapper to present lists of (graph, label) as a PyTorch Dataset.
    """
    def __init__(self, graphs: List[dgl.DGLGraph], labels: List[float]):
        assert len(graphs) == len(labels)
        self.graph_lists = graphs
        self.graph_labels = labels

    def __getitem__(self, index: int) -> Tuple[dgl.DGLGraph, Any]:
        return self.graph_lists[index], self.graph_labels[index]

    def __len__(self) -> int:
        return len(self.graph_lists)


class QM9GnnDataset(torch.utils.data.Dataset):
    """
    QM9 dataset (regression) loaded from new_data/gnn_use/qm9 with offline splits.

    - Expects files under new_data/gnn_use/qm9/:
      - data.pkl (list of (graph, properties_dict))
      - train_index.json / val_index.json / test_index.json (list[int])

    - Uses node/edge feature tokens provided in graph.ndata['feat'] / graph.edata['feat'] (LongTensor)
    - Provides num_atom_type / num_bond_type for embedding-based molecule pipelines
    - target_property controls which property to regress (default: 'homo')
    """

    def __init__(self, name: str = 'QM9_GNN', target_property: str = 'homo'):
        self.name = name
        self.target_property = target_property

        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        data_dir = os.path.join(base_dir, 'new_data', 'gnn_use', 'qm9')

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

        # Extract graphs and target labels
        graphs: List[dgl.DGLGraph] = []
        labels: List[float] = []

        # 确定性路径：payload 为 (graph, properties_dict)
        for g, props in payload:
            y = float(props[self.target_property])
            graphs.append(g)
            labels.append(y)

        # Compute type vocab sizes conservatively using max token + 1 (tokens are integers)
        # This avoids a potentially expensive global remap while remaining memory-safe for QM9.
        def _max_token(gs: List[dgl.DGLGraph], is_node: bool) -> int:
            max_val = 0
            for g in gs:
                arr = g.ndata['feat'] if is_node else g.edata['feat']
                max_val = max(max_val, int(arr.max().item()))
            return max_val

        self.num_atom_type = _max_token(graphs, is_node=True) + 1
        self.num_bond_type = _max_token(graphs, is_node=False) + 1

        # Build splits as Datasets
        self.train = DGLFormDataset([graphs[i] for i in train_idx], [labels[i] for i in train_idx])
        self.val = DGLFormDataset([graphs[i] for i in val_idx], [labels[i] for i in val_idx])
        self.test = DGLFormDataset([graphs[i] for i in test_idx], [labels[i] for i in test_idx])

    # Collate for sparse GNNs (regression): batched graph + float labels [B,1]
    def collate(self, samples: List[Tuple[dgl.DGLGraph, float]]):
        graphs, labels = map(list, zip(*samples))
        # molecules 回归管线期望节点为类别索引 1D [N]
        for idx, g in enumerate(graphs):
            if g.ndata['feat'].dim() == 2 and g.ndata['feat'].size(-1) == 1:
                graphs[idx].ndata['feat'] = g.ndata['feat'].squeeze(-1)
        batched_graph = dgl.batch(graphs)
        labels_t = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)
        return batched_graph, labels_t

    # Optional: dense collate for WL-GNNs if needed later
    def collate_dense_gnn(self, samples: List[Tuple[dgl.DGLGraph, float]], edge_feat: bool = True):
        graphs, labels = map(list, zip(*samples))
        labels_t = torch.tensor(labels, dtype=torch.float32)
        # Keeping dense handling out-of-scope for initial integration; can be added on demand.
        return None, None, labels_t


