import torch
import pickle
import torch.utils.data
import os
import dgl
import logging
from dgl.data import QM9EdgeDataset as DGLQM9EdgeDataset

# 设置logger
logger = logging.getLogger(__name__)



def get_all_split_idx(dataset):
    """
        - Split total number of graphs into 3 (train, val and test) in 80:10:10
        - Stratified split proportionate to original distribution of data with respect to classes
        - Using sklearn to perform the split and then save the indexes
        - Preparing 10 such combinations of indexes split to be used in Graph NNs
        - As with KFold, each of the 10 fold have unique test set.
    """
    root_idx_dir = './data/QM9Edge/'
    if not os.path.exists(root_idx_dir):
        os.makedirs(root_idx_dir)
    all_idx = {}
    
    # If there are no idx files, do the split and store the files
    if not (os.path.exists(root_idx_dir + 'QM9Edge_train.index')):
        print("[!] Splitting the data into train/val/test ...")
        
        # Using 10-fold cross val for regression (non-stratified)
        from sklearn.model_selection import KFold, train_test_split
        k_splits = 10
        
        # Extract labels for regression (non-stratified split)
        labels = [dataset[i][1] for i in range(len(dataset))]
        
        cross_val_fold = KFold(n_splits=k_splits, shuffle=True, random_state=42)
        
        # this is a temporary index assignment, to be used below for val splitting
        for i in range(len(dataset)):
            # Use a simple attribute instead of lambda function
            dataset[i][0].graph_idx = i
            
        for indexes in cross_val_fold.split(range(len(dataset)), labels):
            remain_index, test_index = indexes[0], indexes[1]    

            remain_set = [dataset[index] for index in remain_index]

            # Gets final 'train' and 'val' (non-stratified for regression)
            train_idx, val_idx = train_test_split(remain_index,
                                                  test_size=0.111,  # 0.111 * 0.9 = 0.1
                                                  random_state=42)

            train = [dataset[i] for i in train_idx]
            val = [dataset[i] for i in val_idx]
            test = [dataset[i] for i in test_index]

            # Extracting only idxs
            idx_train = [item[0].graph_idx for item in train]
            idx_val = [item[0].graph_idx for item in val]
            idx_test = [item[0].graph_idx for item in test]

            import csv
            f_train_w = csv.writer(open(root_idx_dir + 'QM9Edge_train.index', 'a+'))
            f_val_w = csv.writer(open(root_idx_dir + 'QM9Edge_val.index', 'a+'))
            f_test_w = csv.writer(open(root_idx_dir + 'QM9Edge_test.index', 'a+'))
            
            f_train_w.writerow(idx_train)
            f_val_w.writerow(idx_val)
            f_test_w.writerow(idx_test)

        print("[!] Splitting done!")
        
    # reading idx from the files
    import csv
    for section in ['train', 'val', 'test']:
        with open(root_idx_dir + 'QM9Edge_'+ section + '.index', 'r') as f:
            reader = csv.reader(f)
            all_idx[section] = [list(map(int, idx)) for idx in reader]
    return all_idx


class DGLFormDataset(torch.utils.data.Dataset):
    """
        DGLFormDataset wrapping graph list and label list as per pytorch Dataset.
        *lists (list): lists of 'graphs' and 'labels' with same len().
    """
    def __init__(self, *lists):
        assert all(len(lists[0]) == len(li) for li in lists)
        self.lists = lists
        self.graph_lists = lists[0]
        self.graph_labels = lists[1]

    def __getitem__(self, index):
        return tuple(li[index] for li in self.lists)

    def __len__(self):
        return len(self.lists[0])


class QM9EdgeDatasetDGL(torch.utils.data.Dataset):
    """
        QM9Edge dataset for benchmarking GNNs with preprocessing support.
        Supports atom-only features (atomic number only) or full features.
        Supports configurable target properties from QM9 dataset.
    """
    def __init__(self, name='QM9Edge', use_atom_only=False, target_property='homo', **kwargs):
        self.name = name
        self.use_atom_only = use_atom_only  # Whether to use only atomic number
        self.target_property = target_property  # Target property to predict
        
        # QM9 property mapping (from DGL documentation)
        self.property_map = {
            "mu": 0,      # Dipole moment
            "alpha": 1,   # Isotropic polarizability
            "homo": 2,    # Highest occupied molecular orbital energy
            "lumo": 3,    # Lowest unoccupied molecular orbital energy
            "gap": 4,     # Gap between HOMO and LUMO
            "r2": 5,      # Electronic spatial extent
            "zpve": 6,    # Zero point vibrational energy
            "U0": 7,      # Internal energy at 0K
            "U": 8,       # Internal energy at 298.15K
            "H": 9,       # Enthalpy at 298.15K
            "G": 10,      # Free energy at 298.15K
            "Cv": 11,     # Heat capacity at 298.15K
            "U0_atom": 12, # Atomization energy at 0K
            "U_atom": 13,  # Atomization energy at 298.15K
            "H_atom": 14,  # Atomization enthalpy at 298.15K
            "G_atom": 15,  # Atomization free energy at 298.15K
            "A": 16,      # Rotational constant A
            "B": 17,      # Rotational constant B
            "C": 18,      # Rotational constant C
        }
        
        # Validate target property
        if target_property not in self.property_map:
            raise ValueError(f"Invalid target property '{target_property}'. "
                           f"Available properties: {list(self.property_map.keys())}")
        
        self.property_idx = self.property_map[target_property]
        self.graph_lists = []
        self.graph_labels = []
        self.n_samples = 0
        self._prepare()
        
    def _prepare(self):
        """
        Prepare QM9Edge dataset with optional preprocessing.
        """
        logger.info("正在准备QM9Edge数据集...")
        
        # Load QM9Edge dataset from DGL
        qm9_dataset = DGLQM9EdgeDataset()
        
        # Extract graphs and labels
        graphs = []
        labels = []
        
        for i in range(len(qm9_dataset)):
            g, label = qm9_dataset[i]
            
            if self.use_atom_only:
                # For atom-only mode, we need to create a new graph with simplified features
                g_new = dgl.DGLGraph()
                g_new.add_nodes(g.number_of_nodes())
                g_new.add_edges(g.edges()[0], g.edges()[1])
                
                # Use only atomic number (first 5 elements of attr are one-hot atom type)
                full_attr = g.ndata['attr']  # [num_nodes, 11]
                atomic_num = torch.argmax(full_attr[:, :5], dim=1).long()  # [num_nodes] - use Long for embedding compatibility
                g_new.ndata['feat'] = atomic_num
                
                # Handle edge features - use the original edge_attr directly
                full_edge_attr = g.edata['edge_attr']  # [num_edges, 4]
                g_new.edata['feat'] = full_edge_attr
                
                # Add dummy edge feature 'e' for GAT compatibility
                # This will be overwritten by GATConv during forward pass
                # GATConv expects 'e' to be a scalar per edge, not a vector
                g_new.edata['e'] = torch.zeros(g_new.number_of_edges(), dtype=torch.float32)
                
                # Handle positions (optional, can be used for positional encoding)
                g_new.ndata['pos'] = g.ndata['pos']  # [num_nodes, 3]
                
                graphs.append(g_new)
            else:
                # For full features mode, use the original graph directly
                # Just ensure the feature names are correct
                g.ndata['feat'] = g.ndata['attr']
                g.edata['feat'] = g.edata['edge_attr']
                
                # Add dummy edge feature 'e' for GAT compatibility
                # This will be overwritten by GATConv during forward pass
                # GATConv expects 'e' to be a scalar per edge, not a vector
                g.edata['e'] = torch.zeros(g.number_of_edges(), dtype=torch.float32)
                
                graphs.append(g)
            # Extract target property
            property_value = label[0][self.property_idx].item()
            labels.append(property_value)
        
        self.graph_lists = graphs
        self.graph_labels = torch.tensor(labels, dtype=torch.float32)
        self.n_samples = len(graphs)
        
        logger.info("QM9Edge数据集准备完成！")
        logger.info(f"总样本数: {self.n_samples}")
        logger.info(f"节点特征维度: {graphs[0].ndata['feat'].shape[0] if graphs[0].ndata['feat'].dim() == 1 else graphs[0].ndata['feat'].shape[1]}")
        logger.info(f"边特征维度: {graphs[0].edata['feat'].shape[0] if graphs[0].edata['feat'].dim() == 1 else graphs[0].edata['feat'].shape[1]}")
        logger.info(f"模式: {'仅原子特征' if self.use_atom_only else '完整特征'}")
        logger.info(f"目标属性: {self.target_property} (索引 {self.property_idx})")
        
    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return self.graph_lists[idx], self.graph_labels[idx]


class QM9EdgeDataset(torch.utils.data.Dataset):
    def __init__(self, name='QM9Edge', use_atom_only=False, target_property='homo'):
        self.name = name
        self.use_atom_only = use_atom_only
        self.target_property = target_property
        # Keep dataset name simple, property will be handled separately
        self.dataset_name = f"{name}_{'atom_only' if use_atom_only else 'full'}"
        
        # Add these attributes for wandb logging
        self.target_property = target_property
        self.use_atom_only = use_atom_only
        
        # Check if preprocessed data exists
        data_file = f'./data/QM9Edge/{self.dataset_name}_{self.target_property}.pkl'
        
        if not os.path.exists(data_file):
            logger.info(f"正在预处理 {self.dataset_name} 数据集，目标属性: {self.target_property}...")
            self._preprocess_and_save()
        
        with open(data_file, "rb") as f:
            cache_data = pickle.load(f)
            
            # Reconstruct the dataset from scratch using cached indices
            dgl_dataset = QM9EdgeDatasetDGL(self.name, cache_data['use_atom_only'], cache_data['target_property'])
            
            # Create splits using cached indices
            train_idx = cache_data['train_idx']
            val_idx = cache_data['val_idx']
            test_idx = cache_data['test_idx']
            
            # Create DGLFormDataset objects for each split
            self.train = DGLFormDataset(
                [dgl_dataset.graph_lists[i] for i in train_idx],
                [dgl_dataset.graph_labels[i] for i in train_idx]
            )
            self.val = DGLFormDataset(
                [dgl_dataset.graph_lists[i] for i in val_idx],
                [dgl_dataset.graph_labels[i] for i in val_idx]
            )
            self.test = DGLFormDataset(
                [dgl_dataset.graph_lists[i] for i in test_idx],
                [dgl_dataset.graph_labels[i] for i in test_idx]
            )
            
            self.num_atom_type = cache_data['num_atom_type']
            self.num_bond_type = cache_data['num_bond_type']
            
    def _preprocess_and_save(self):
        """Preprocess and save the dataset with splits"""
        # Create DGL dataset
        dgl_dataset = QM9EdgeDatasetDGL(self.name, self.use_atom_only, self.target_property)
        
        # Get split indices
        all_idx = get_all_split_idx(dgl_dataset)
        
        # Calculate num_atom_type and num_bond_type based on actual data
        # These are needed for model initialization
        if self.use_atom_only:
            num_atom_type = 5  # QM9 has 5 atom types (C, N, O, F, H) when using atom-only
            num_bond_type = 4  # QM9 has 4 bond types (single, double, triple, aromatic) when using atom-only
        else:
            num_atom_type = 11  # Full 11-D features
            num_bond_type = 4   # Full 4-D edge features
        
        # Save only the split indices and metadata, not the actual tensors
        os.makedirs('./data/QM9Edge', exist_ok=True)
        
        cache_data = {
            'train_idx': all_idx['train'][0],  # Only save the first fold
            'val_idx': all_idx['val'][0],
            'test_idx': all_idx['test'][0],
            'num_atom_type': num_atom_type,
            'num_bond_type': num_bond_type,
            'use_atom_only': self.use_atom_only,
            'target_property': self.target_property,
        }
        
        with open(f'./data/QM9Edge/{self.dataset_name}_{self.target_property}.pkl', 'wb') as f:
            pickle.dump(cache_data, f)
            
    def collate(self, samples):
        """For MP-GCNs - batching sparse graphs"""
        graphs, labels = map(list, zip(*samples))
        batched_graph = dgl.batch(graphs)
        labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)  # Add dimension to match model output
        return batched_graph, labels
        
    def collate_dense_gnn(self, samples, edge_feat=True):
        """For WL-GNNs - dense tensor representation"""
        graphs, labels = map(list, zip(*samples))
        labels = torch.tensor(labels, dtype=torch.float32)
        
        # Create dense tensors for WL-GNNs
        max_nodes = max([g.number_of_nodes() for g in graphs])
        
        for g in graphs:
            n = g.number_of_nodes()
            adj = torch.zeros(max_nodes, max_nodes)
            adj[:n, :n] = g.adj().to_dense()
            
            if edge_feat:
                # With edge features
                node_feat = torch.zeros(max_nodes, self.num_atom_type)
                node_feat[:n, :] = g.ndata['feat']
                
                edge_feat_tensor = torch.zeros(max_nodes, max_nodes, self.num_bond_type)
                edges = g.edges()
                edge_values = g.edata['feat']
                
                for i, (u, v) in enumerate(zip(edges[0], edges[1])):
                    edge_idx = int(edge_values[i][0]) if edge_values.dim() > 1 else int(edge_values[i])
                    edge_feat_tensor[u, v, edge_idx] = 1
                    edge_feat_tensor[v, u, edge_idx] = 1
                
                combined = torch.cat([
                    adj.unsqueeze(0),
                    node_feat.unsqueeze(0).repeat(max_nodes, 1, 1).transpose(0, 1),
                    edge_feat_tensor.permute(2, 0, 1)
                ], dim=0)
                
                return None, combined, labels
            else:
                # Without edge features
                node_feat = torch.zeros(max_nodes, self.num_atom_type)
                node_feat[:n, :] = g.ndata['feat']
                
                combined = torch.cat([
                    adj.unsqueeze(0),
                    node_feat.unsqueeze(0).repeat(max_nodes, 1, 1).transpose(0, 1)
                ], dim=0)
                
                return combined, None, labels

    def _add_self_loops(self):
        """
            Utility function for adding self loops (central node trick)
            This function will be called only if self_loop flag is True
        """
        for split_name in ['train', 'val', 'test']:
            split = getattr(self, split_name)
            new_graphs = []
            new_labels = []
            for g, label in split:
                new_g = dgl.add_self_loop(g)
                new_graphs.append(new_g)
                new_labels.append(label)
            setattr(self, split_name, DGLFormDataset(new_graphs, new_labels))

    def _add_positional_encodings(self, pos_enc_dim):
        """
            Graph positional encoding using Laplacian eigenvectors
        """
        import numpy as np
        from scipy import sparse as sp
        import torch.nn.functional as F
        
        def _positional_encoding(g, pos_enc_dim):
            # Laplacian
            A = g.adjacency_matrix_scipy(return_edge_ids=False).astype(float)
            N = sp.diags(dgl.backend.asnumpy(g.in_degrees()).clip(1) ** -0.5, dtype=float)
            L = sp.eye(g.number_of_nodes()) - N * A * N
            
            # Eigenvectors
            EigVal, EigVec = np.linalg.eig(L.toarray())
            idx = EigVal.argsort()
            EigVal, EigVec = EigVal[idx], np.real(EigVec[:,idx])
            
            pos_enc = torch.from_numpy(EigVec[:,1:pos_enc_dim+1]).float()
            
            # Padding for smaller graphs
            n = g.number_of_nodes()
            if n <= pos_enc_dim:
                pos_enc = F.pad(pos_enc, (0, pos_enc_dim - n + 1), value=float('0'))
            
            return pos_enc

        for split_name in ['train', 'val', 'test']:
            split = getattr(self, split_name)
            new_graphs = []
            new_labels = []
            for g, label in split:
                pos_enc = _positional_encoding(g, pos_enc_dim)
                g.ndata['pos_enc'] = pos_enc
                new_graphs.append(g)
                new_labels.append(label)
            setattr(self, split_name, DGLFormDataset(new_graphs, new_labels))