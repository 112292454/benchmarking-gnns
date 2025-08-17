import argparse
import json
import math
import os
import statistics
from typing import Any, Dict, List, Tuple

import torch

# Ensure local imports work when executed from repo root
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from data.data import LoadData


def _to_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _is_discrete(t: torch.Tensor) -> bool:
    return t.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _shape_1d_or_2d(t: torch.Tensor) -> Tuple[int, int]:
    if t.dim() == 1:
        return t.shape[0], 1
    if t.dim() >= 2:
        return t.shape[0], t.shape[1]
    return 0, 0


def _iter_graphs(ds_split) -> List[Any]:
    # Handle various dataset split container types
    if hasattr(ds_split, 'graph_lists'):
        return ds_split.graph_lists
    # DGLFormDataset-like
    if hasattr(ds_split, '__len__') and hasattr(ds_split, '__getitem__'):
        try:
            g0 = ds_split[0]
            # tuple(graph, label, ...)
            if isinstance(g0, tuple) and len(g0) >= 1:
                return [ds_split[i][0] for i in range(len(ds_split))]
            # direct graph list
            return [ds_split[i] for i in range(len(ds_split))]
        except Exception:
            return []
    return []


def _iter_labels(ds_split) -> List[Any]:
    # Try to get labels from common attributes
    if hasattr(ds_split, 'graph_labels'):
        return ds_split.graph_labels
    if hasattr(ds_split, '__len__') and hasattr(ds_split, '__getitem__'):
        try:
            x0 = ds_split[0]
            if isinstance(x0, tuple) and len(x0) >= 2:
                return [ds_split[i][1] for i in range(len(ds_split))]
        except Exception:
            return []
    return []


def summarize_graphs(graphs: List[Any], sample_limit: int = 1000) -> Dict[str, Any]:
    if not graphs:
        return {}
    n_samples = min(sample_limit, len(graphs))
    ns, es = [], []
    g0 = graphs[0]
    node_feat = g0.ndata.get('feat', None)
    edge_feat = g0.edata.get('feat', None)
    node_feat_dim = None
    edge_feat_dim = None
    node_feat_dtype = None
    edge_feat_dtype = None
    if node_feat is not None:
        _, node_feat_dim = _shape_1d_or_2d(node_feat)
        node_feat_dtype = str(node_feat.dtype)
    if edge_feat is not None:
        _, edge_feat_dim = _shape_1d_or_2d(edge_feat)
        edge_feat_dtype = str(edge_feat.dtype)

    for i in range(n_samples):
        gi = graphs[i]
        ns.append(int(gi.number_of_nodes()))
        es.append(int(gi.number_of_edges()))  # directed edge count in DGL

    def _stats(x: List[int]) -> Dict[str, float]:
        if not x:
            return {}
        mean_v = sum(x) / len(x)
        std_v = float(statistics.pstdev(x)) if len(x) > 1 else 0.0
        return {
            'min': int(min(x)),
            'mean': float(mean_v),
            'max': int(max(x)),
            'std': float(std_v),
            'samples': len(x),
        }

    return {
        'num_graphs_total': len(graphs),
        'nodes': _stats(ns),
        'edges_directed': _stats(es),
        'node_feat': {
            'key': 'feat',
            'dim': node_feat_dim,
            'dtype': node_feat_dtype,
            'type': 'discrete' if (node_feat is not None and _is_discrete(node_feat)) else 'continuous',
        } if node_feat is not None else None,
        'edge_feat': {
            'key': 'feat',
            'dim': edge_feat_dim,
            'dtype': edge_feat_dtype,
            'type': 'discrete' if (edge_feat is not None and _is_discrete(edge_feat)) else 'continuous',
        } if edge_feat is not None else None,
        'note': 'edge count is directed (both directions) if graph is bidirected',
    }


def analyze_dataset(name: str, sample_per_split: int) -> Dict[str, Any]:
    ds = LoadData(name)

    result: Dict[str, Any] = {
        'dataset': name,
        'splits': {},
        'task': None,
        'label_format': None,
        'storage_keys': {
            'node_feat': "g.ndata['feat']",
            'edge_feat': "g.edata['feat']",
            'optional_pos_enc': "g.ndata['pos_enc'] (via _add_positional_encodings)",
        },
        'extra': {},
    }

    # Determine splits and graphs
    if name == 'CSL':
        # CSLDataset has multiple CV splits; use the full pool available at ds.all
        all_graphs = _iter_graphs(ds.all)
        result['splits']['all'] = summarize_graphs(all_graphs, sample_limit=sample_per_split)
        # Task: graph classification; classes = unique of labels
        labels = ds.all.graph_labels if hasattr(ds.all, 'graph_labels') else []
        if labels:
            import numpy as np
            unique = np.unique([int(l) if not isinstance(l, torch.Tensor) else int(l) for l in labels])
            result['task'] = 'graph classification'
            result['label_format'] = {
                'per_graph': 'int (class id)',
                'num_classes': int(len(unique)),
            }
    else:
        splits = [('train', getattr(ds, 'train', None)),
                  ('val', getattr(ds, 'val', None)),
                  ('test', getattr(ds, 'test', None))]
        for split_name, split_obj in splits:
            if split_obj is None:
                continue
            graphs = _iter_graphs(split_obj)
            result['splits'][split_name] = summarize_graphs(graphs, sample_limit=sample_per_split)

        # Infer task and label formats
        if name in ('SBM_PATTERN', 'SBM_CLUSTER'):
            # node classification
            result['task'] = 'node classification'
            # derive number of classes from a few samples
            split = getattr(ds, 'train', None)
            labels = []
            if split is not None:
                # labels may be in split.node_labels or via __getitem__ second element
                if hasattr(split, 'node_labels'):
                    labels = split.node_labels
                elif hasattr(split, '__len__'):
                    m = min(100, len(split))
                    for i in range(m):
                        item = split[i]
                        if isinstance(item, tuple) and len(item) >= 2:
                            labels.append(item[1])
                # flatten labels to 1D ints
                uniques = set()
                for lb in labels[:50]:
                    t = lb if isinstance(lb, torch.Tensor) else torch.as_tensor(lb)
                    uniques.update(torch.unique(t).tolist())
                result['label_format'] = {
                    'per_node': 'int (class id)',
                    'num_classes_estimate': int(len(uniques)) if len(uniques) > 0 else None,
                }
        elif name == 'CYCLES':
            result['task'] = 'graph classification'
            result['label_format'] = {
                'per_graph': 'int (binary: 0/1)',
            }
        elif name.lower() in ('graphtheoryprop', 'graphtheorypropdataset') or name == 'GraphTheoryProp':
            result['task'] = 'multitask regression (graph + node)'
            # try to infer label shapes
            split = getattr(ds, 'train', None)
            if split is not None and hasattr(split, '__len__') and len(split) > 0:
                item = split[0]
                if isinstance(item, tuple) and len(item) == 3:
                    g, graph_label, node_label = item
                    gshape = list(graph_label.shape)
                    nshape = list(node_label.shape)
                    result['label_format'] = {
                        'graph_label': {
                            'dtype': str(graph_label.dtype),
                            'shape': gshape,
                            'note': 'values normalized to [0,1] (per code)'
                        },
                        'node_label': {
                            'dtype': str(node_label.dtype),
                            'shape': nshape,
                            'note': 'values normalized to [0,1] (per code)'
                        }
                    }

            result['extra'] = {
                'loss': 'MSE per task (see nets/GraphTheoryProp_multitask)'
            }

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', required=True,
                        help='Dataset names as accepted by data.data.LoadData')
    parser.add_argument('--sample_per_split', type=int, default=1000,
                        help='Max number of graphs sampled per split for statistics')
    args = parser.parse_args()

    out: Dict[str, Any] = {}
    for name in args.datasets:
        out[name] = analyze_dataset(name, args.sample_per_split)

    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()



