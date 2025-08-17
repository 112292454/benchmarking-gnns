# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview
This is a comprehensive benchmarking framework for Graph Neural Networks (GNNs) supporting multiple GNN architectures across diverse datasets. The framework compares GNN models on tasks like graph classification, node classification, edge classification, and graph regression.

## Project Structure

### Core Components
- **Main Scripts**: `main_*.py` files for each task type (graph classification, node classification, etc.)
- **Configuration**: JSON files in `configs/` define model/dataset parameters
- **Model Architectures**: 
  - Layers in `layers/` (GAT, GCN, GIN, GatedGCN, etc.)
  - Network implementations in `nets/[task]/` directories
- **Datasets**: Data loaders in `data/` for various graph datasets (TUs, SBMs, molecules, etc.)
- **Training**: Training loops in `train/` with task-specific metrics

### Supported GNN Models
- GCN (Graph Convolutional Networks)
- GAT (Graph Attention Networks)
- GIN (Graph Isomorphism Networks)
- GatedGCN (Gated Graph Convolutional Networks)
- GraphSage (Graph Sample and Aggregate)
- MoNet (Mixture Model Networks)
- MLP (baseline)
- RingGNN (Ring Graph Neural Networks)
- 3WLGNN (3-WL Graph Neural Networks)

### Dataset Categories
- **TUs**: ENZYMES, DD, PROTEINS_full
- **Molecules**: ZINC, ZINC-full, AQSOL
- **Superpixels**: MNIST, CIFAR10
- **SBMs**: CLUSTER, PATTERN
- **Others**: TSP, CSL, WikiCS, COLLAB, CYCLES, GraphTheoryProp

## Common Commands

### Environment Setup
```bash
# Create environment
conda env create -f environment_gpu.yml  # or environment_cpu.yml
conda activate benchmark_gnn

# Download datasets
bash data/script_download_all_datasets.sh
```

### Running Experiments
```bash
# Single experiment
python main_TUs_graph_classification.py --dataset PROTEINS_full --config configs/TUs_graph_classification_GCN_PROTEINS_full_100k.json --gpu_id 0 --seed 41

# Batch experiments via scripts
bash scripts/TU/script_main_TUs_graph_classification_100k_seed1.sh
```

### Configuration Files
JSON configs specify:
- `model`: GNN architecture to use
- `dataset`: Dataset name
- `params`: Training hyperparameters (lr, epochs, batch_size, etc.)
- `net_params`: Network architecture parameters (layers, hidden_dim, etc.)

### Key Parameters
- `L`: Number of GNN layers
- `hidden_dim`: Hidden layer dimension
- `readout`: Global pooling method ("mean", "max", "sum")
- `residual`: Whether to use residual connections
- `batch_norm`: Whether to use batch normalization

## Development Tasks

### Adding New GNN Model
1. Create layer in `layers/` directory
2. Implement network in `nets/[task]/[model]_net.py`
3. Add to `nets/[task]/load_net.py` import map
4. Create config files for testing

### Adding New Dataset
1. Create data loader in `data/` directory
2. Add to `data/data.py` LoadData function
3. Create preparation scripts in `data/[dataset]/`
4. Add config files and training scripts

### Running Single Tests
```bash
# Quick test on small dataset
python main_TUs_graph_classification.py --dataset ENZYMES --config configs/TUs_graph_classification_GCN_ENZYMES_100k.json --gpu_id 0 --seed 42 --max_time 1

# Jupyter notebook experiments
jupyter notebook main_TUs_graph_classification.ipynb
```

## File Naming Conventions
- Main scripts: `main_[dataset]_[task].py`
- Configs: `[dataset]_[task]_[model]_[dataset_name]_[epochs].json`
- Network files: `[model]_net.py` in task-specific directories
- Scripts: `script_main_[dataset]_[task]_[params].sh`

## Important Notes
- Uses DGL 0.6.1+ and PyTorch 1.6.0+
- GPU memory requirements vary significantly by model and dataset
- Some datasets (ZINC-full) require substantial disk space
- TensorBoard logs saved to `out/` directory
- Results include accuracy, loss, and timing metrics