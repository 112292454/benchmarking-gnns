"""
    File to load dataset based on user control from main file
"""

# Keep top-level imports lightweight to speed up startup
from data.molecules import MoleculeDataset


def LoadData(DATASET_NAME):
    """
        This function is called in the main.py file 
        returns:
        ; dataset object
    """
    # handling for MNIST or CIFAR Superpixels
    if DATASET_NAME == 'MNIST' or DATASET_NAME == 'CIFAR10':
        from data.superpixels import SuperPixDataset
        return SuperPixDataset(DATASET_NAME)
    
    # handling for (ZINC) molecule dataset
    if DATASET_NAME in ['ZINC', 'ZINC-full', 'AQSOL']:
        return MoleculeDataset(DATASET_NAME)

    # Prefer gnn_use overrides BEFORE falling back to legacy TU datasets
    # (overrides inserted here to take precedence)
    if DATASET_NAME in ['PROTEINS', 'proteins']:
        from data.gnn_proteins_use import PROTEINSGnnDataset
        return PROTEINSGnnDataset('PROTEINS')
    if DATASET_NAME in ['Mutagenicity', 'mutagenicity']:
        from data.gnn_mutagenicity_use import MUTAGENICITYGnnDataset
        return MUTAGENICITYGnnDataset('Mutagenicity')
    if DATASET_NAME in ['COIL-DEL', 'coildel']:
        from data.gnn_coildel_use import COILDELGnnDataset
        return COILDELGnnDataset('COIL-DEL')
    if DATASET_NAME in ['DBLP_v1', 'dblp']:
        from data.gnn_dblp_use import DBLPGnnDataset
        return DBLPGnnDataset('DBLP_v1')
    if DATASET_NAME in ['DD', 'dd']:
        from data.gnn_dd_use import DDGnnDataset
        return DDGnnDataset('DD')
    if DATASET_NAME in ['TWITTER-Real-Graph-Partial', 'twitter']:
        from data.gnn_twitter_use import TWITTERGnnDataset
        return TWITTERGnnDataset('TWITTER-Real-Graph-Partial')
    if DATASET_NAME in ['SYNTHETIC', 'synthetic']:
        from data.gnn_synthetic_use import SYNTHETICGnnDataset
        return SYNTHETICGnnDataset('SYNTHETIC')

    # Optional: official TU dataset access for DBLP_v1 (for debugging/ablation)
    if DATASET_NAME == 'DBLP_v1_official':
        from data.tu_official_mem import DBLPv1OfficialDataset
        return DBLPv1OfficialDataset('DBLP_v1')

    # handling for the TU Datasets (legacy path)
    TU_DATASETS = ['ENZYMES', 'DD', 'PROTEINS_full']
    if DATASET_NAME in TU_DATASETS:
        from data.TUs import TUsDataset
        return TUsDataset(DATASET_NAME)

    # handling for SBM datasets
    SBM_DATASETS = ['SBM_CLUSTER', 'SBM_PATTERN']
    if DATASET_NAME in SBM_DATASETS:
        from data.SBMs import SBMsDataset
        return SBMsDataset(DATASET_NAME)
    
    # handling for TSP dataset
    if DATASET_NAME == 'TSP':
        from data.TSP import TSPDataset
        return TSPDataset(DATASET_NAME)

    # handling for COLLAB dataset
    if DATASET_NAME == 'OGBL-COLLAB':
        from data.COLLAB import COLLABDataset
        return COLLABDataset(DATASET_NAME)

    # handling for the CSL (Circular Skip Links) Dataset
    if DATASET_NAME == 'CSL':
        from data.CSL import CSLDataset
        return CSLDataset(DATASET_NAME)
    
    # handling for the CYCLES Dataset from https://github.com/cvignac/SMP
    if DATASET_NAME == 'CYCLES':
        from data.cycles import CyclesDataset
        return CyclesDataset(DATASET_NAME)
    
    # handling for the GraphTheoryProp Dataset, multitask dataset from https://github.com/lukecavabarrett/pna
    if DATASET_NAME == 'GraphTheoryProp' or DATASET_NAME == 'GRAPHTHEORYPROP':
        from data.graphtheoryprop import GraphTheoryPropDataset
        return GraphTheoryPropDataset('GraphTheoryProp')
    
    if DATASET_NAME == 'WikiCS':
        from data.WikiCS import WikiCSDataset
        return WikiCSDataset(DATASET_NAME)
    
    # handling for QM9Edge dataset
    QM9EDGE_DATASETS = ['QM9Edge', 'QM9Edge_atom_only']
    if DATASET_NAME in QM9EDGE_DATASETS:
        from data.qm9edge import QM9EdgeDataset
        use_atom_only = DATASET_NAME == 'QM9Edge_atom_only'
        target_property = 'homo'
        return QM9EdgeDataset('QM9Edge', use_atom_only=use_atom_only, target_property=target_property)

    # handling for new gnn_use datasets (offline splits) - remaining
    if DATASET_NAME in ['QM9_GNN']:
        from data.gnn_qm9_use import QM9GnnDataset
        # 默认预测 homo，可在需要时扩展读取配置
        return QM9GnnDataset('QM9_GNN', target_property='homo')

    if DATASET_NAME in ['COLORS-3', 'COLORS3', 'Colors3']:
        from data.gnn_colors3_use import COLORS3GnnDataset
        return COLORS3GnnDataset('COLORS-3')

    if DATASET_NAME in ['PROTEINS', 'proteins']:
        from data.gnn_proteins_use import PROTEINSGnnDataset
        return PROTEINSGnnDataset('PROTEINS')

    if DATASET_NAME in ['Mutagenicity', 'mutagenicity']:
        from data.gnn_mutagenicity_use import MUTAGENICITYGnnDataset
        return MUTAGENICITYGnnDataset('Mutagenicity')

    if DATASET_NAME in ['COIL-DEL', 'coildel']:
        from data.gnn_coildel_use import COILDELGnnDataset
        return COILDELGnnDataset('COIL-DEL')

    if DATASET_NAME in ['DBLP_v1', 'dblp']:
        from data.gnn_dblp_use import DBLPGnnDataset
        return DBLPGnnDataset('DBLP_v1')

    if DATASET_NAME in ['DD', 'dd']:
        from data.gnn_dd_use import DDGnnDataset
        return DDGnnDataset('DD')

    if DATASET_NAME in ['TWITTER-Real-Graph-Partial', 'twitter']:
        from data.gnn_twitter_use import TWITTERGnnDataset
        return TWITTERGnnDataset('TWITTER-Real-Graph-Partial')

    if DATASET_NAME in ['SYNTHETIC', 'synthetic']:
        from data.gnn_synthetic_use import SYNTHETICGnnDataset
        return SYNTHETICGnnDataset('SYNTHETIC')

    raise ValueError(f"Unknown dataset name: {DATASET_NAME}")
    