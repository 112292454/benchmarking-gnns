# Benchmarking-GNNs 项目结构分析与集成指南

## 项目概述

这是一个用于图神经网络（GNN）基准测试的综合性框架，支持多种数据集、任务类型和GNN模型。项目采用模块化设计，便于扩展新的数据集和模型。

## 项目结构分析

### 核心目录结构

```
benchmarking-gnns/
├── data/                           # 数据集模块
│   ├── data.py                     # 数据集加载统一入口
│   ├── [dataset_name].py           # 各数据集实现文件
│   └── [dataset_name]/             # 数据集数据目录
├── nets/                           # 模型网络模块
│   └── [task_type]/                # 按任务类型组织
│       ├── load_net.py             # 模型加载统一入口
│       └── [model_name]_net.py     # 各模型实现文件
├── configs/                        # 配置文件目录
│   └── [dataset]_[task]_[model]_[epochs].json
├── train/                          # 训练模块
├── main_[dataset]_[task].py        # 主训练脚本
└── utils/                          # 工具函数
```

### 任务类型分类

项目支持以下任务类型：
- **图分类** (graph_classification)
- **节点分类** (node_classification) 
- **边分类** (edge_classification)
- **图回归** (graph_regression)
- **多任务** (multitask)

### 支持的模型

每个任务类型支持以下GNN模型：
- **GCN** (图卷积网络)
- **GAT** (图注意力网络)
- **GIN** (图同构网络)
- **GatedGCN** (门控图卷积网络)
- **GraphSage** (图采样与聚合)
- **MoNet** (混合模型网络)
- **MLP** (多层感知机)
- **RingGNN** (环图神经网络)
- **3WLGNN** (3-Weisfeiler-Lehman图神经网络)

### 数据集集成模式

项目采用统一的数据集接口模式：

```python
class DatasetName(torch.utils.data.Dataset):
    def __init__(self, name, **kwargs):
        # 初始化逻辑
        pass
    
    def _prepare(self):
        # 数据预处理
        pass
    
    def __getitem__(self, idx):
        # 返回单个样本
        pass
    
    def collate(self, samples):
        # 批处理函数
        pass
```

## 新增数据集集成指南

### 步骤1：创建数据集实现文件

在 `data/` 目录下创建 `[dataset_name].py` 文件：

```python
import torch
import torch.utils.data
import os
import dgl

class NewDataset(torch.utils.data.Dataset):
    def __init__(self, name='NewDataset', **kwargs):
        self.name = name
        self.kwargs = kwargs
        self._prepare()
    
    def _prepare(self):
        # 1. 数据下载/加载
        # 2. 数据预处理
        # 3. 图构建
        # 4. 特征提取
        # 5. 标签处理
        pass
    
    def __len__(self):
        return len(self.graph_lists)
    
    def __getitem__(self, idx):
        return self.graph_lists[idx], self.graph_labels[idx]
    
    def collate(self, samples):
        # 实现批处理逻辑
        pass
```

### 步骤2：实现数据分割

```python
def get_all_split_idx(dataset):
    """
    实现训练/验证/测试集分割
    支持分层采样（分类任务）或随机分割（回归任务）
    """
    # 使用KFold或StratifiedKFold
    # 保存分割索引到文件
    pass
```

### 步骤3：注册数据集

在 `data/data.py` 中添加数据集注册：

```python
from data.new_dataset import NewDataset

def LoadData(DATASET_NAME):
    # 添加新的数据集处理逻辑
    if DATASET_NAME == 'NewDataset':
        return NewDataset(DATASET_NAME)
```

### 步骤4：创建配置文件

在 `configs/` 目录下为每个模型创建配置文件：

```json
{
    "gpu": {
        "use": true,
        "id": 0
    },
    "model": "GCN",
    "dataset": "NewDataset",
    "out_dir": "out/NewDataset_task_type/",
    "params": {
        "seed": 41,
        "epochs": 1000,
        "batch_size": 128,
        "init_lr": 7e-4,
        "lr_reduce_factor": 0.5,
        "lr_schedule_patience": 25,
        "min_lr": 1e-6,
        "weight_decay": 0.0,
        "print_epoch_interval": 5,
        "max_time": 12
    },
    "net_params": {
        "L": 4,
        "hidden_dim": 145,
        "out_dim": 145,
        "residual": true,
        "readout": "mean",
        "in_feat_dropout": 0.0,
        "dropout": 0.0,
        "batch_norm": true,
        "self_loop": false,
        "edge_feat": true
    }
}
```

### 步骤5：创建训练脚本

创建 `main_[dataset]_[task].py` 文件：

```python
import argparse
import sys
sys.path.append('.')

from data.data import LoadData
from train.train_[task_type] import train_epoch_sparse, evaluate_network_sparse
from nets.[task_type].load_net import gnn_model

def main():
    # 参数解析
    # 数据加载
    # 模型初始化
    # 训练循环
    pass

if __name__ == '__main__':
    main()
```

### 步骤6：测试所有模型

创建批量测试脚本：

```bash
#!/bin/bash
# test_all_models.sh

DATASET="NewDataset"
TASK="task_type"
MODELS=("GCN" "GAT" "GIN" "GatedGCN" "GraphSage" "MoNet" "MLP" "RingGNN" "3WLGNN")

for MODEL in "${MODELS[@]}"; do
    echo "Testing $MODEL on $DATASET..."
    python main_${DATASET}_${TASK}.py \
        --dataset $DATASET \
        --config configs/${DATASET}_${TASK}_${MODEL}_100k.json \
        --gpu_id 0 \
        --seed 41
done
```

## 新增模型集成指南

### 步骤1：创建模型实现文件

在对应的任务目录下创建 `[model_name]_net.py`：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.function as fn

class NewModelNet(nn.Module):
    def __init__(self, net_params):
        super().__init__()
        # 模型参数
        self.L = net_params['L']
        self.hidden_dim = net_params['hidden_dim']
        self.out_dim = net_params['out_dim']
        self.residual = net_params['residual']
        self.batch_norm = net_params['batch_norm']
        self.dropout = net_params['dropout']
        self.n_classes = net_params['n_classes']
        
        # 层定义
        self.layers = nn.ModuleList()
        # 实现模型层
        
    def forward(self, g, h, e, h0=None):
        # 实现前向传播
        pass
```

### 步骤2：注册模型

在对应的 `load_net.py` 中添加模型注册：

```python
from nets.[task_type].new_model_net import NewModelNet

def NewModel(net_params):
    return NewModelNet(net_params)

def gnn_model(MODEL_NAME, net_params):
    models = {
        # 现有模型...
        'NewModel': NewModel,
    }
    return models[MODEL_NAME](net_params)
```

### 步骤3：创建配置文件

为所有数据集创建新模型的配置文件：

```bash
#!/bin/bash
# create_configs_for_new_model.sh

MODEL="NewModel"
DATASETS=("QM9Edge" "ZINC" "AQSOL" "ENZYMES" "DD" "PROTEINS_full")

for DATASET in "${DATASETS[@]}"; do
    # 根据数据集类型确定任务类型
    if [[ "$DATASET" == *"QM9Edge"* ]] || [[ "$DATASET" == *"ZINC"* ]] || [[ "$DATASET" == *"AQSOL"* ]]; then
        TASK="graph_regression"
    elif [[ "$DATASET" == *"ENZYMES"* ]] || [[ "$DATASET" == *"DD"* ]] || [[ "$DATASET" == *"PROTEINS"* ]]; then
        TASK="graph_classification"
    fi
    
    # 复制现有配置文件并修改
    cp configs/${DATASET}_${TASK}_GCN_100k.json configs/${DATASET}_${TASK}_${MODEL}_100k.json
    
    # 修改模型名称
    sed -i "s/\"model\": \"GCN\"/\"model\": \"${MODEL}\"/" configs/${DATASET}_${TASK}_${MODEL}_100k.json
done
```

### 步骤4：测试所有数据集

创建批量测试脚本：

```bash
#!/bin/bash
# test_new_model_all_datasets.sh

MODEL="NewModel"
DATASETS=("QM9Edge" "ZINC" "AQSOL" "ENZYMES" "DD" "PROTEINS_full")

for DATASET in "${DATASETS[@]}"; do
    # 确定任务类型
    if [[ "$DATASET" == *"QM9Edge"* ]] || [[ "$DATASET" == *"ZINC"* ]] || [[ "$DATASET" == *"AQSOL"* ]]; then
        TASK="graph_regression"
        SCRIPT="main_molecules_graph_regression.py"
    elif [[ "$DATASET" == *"ENZYMES"* ]] || [[ "$DATASET" == *"DD"* ]] || [[ "$DATASET" == *"PROTEINS"* ]]; then
        TASK="graph_classification"
        SCRIPT="main_TUs_graph_classification.py"
    fi
    
    echo "Testing $MODEL on $DATASET ($TASK)..."
    python $SCRIPT \
        --dataset $DATASET \
        --config configs/${DATASET}_${TASK}_${MODEL}_100k.json \
        --gpu_id 0 \
        --seed 41
done
```

## QM9Edge集成案例分析

### 成功集成要点

1. **数据预处理**：
   - 支持全特征和原子唯一两种模式
   - 实现了HOMO属性的提取和标准化
   - 使用KFold进行回归任务的数据分割

2. **模型适配**：
   - 所有现有模型都支持QM9Edge数据集
   - 修复了DGL版本兼容性问题
   - 实现了回归任务的损失函数和评估指标

3. **配置文件管理**：
   - 为每个模型创建了独立的配置文件
   - 支持不同的训练参数设置

### 关键实现细节

```python
# HOMO属性提取
homo_value = label[0][5].item()  # HOMO在QM9中的索引为5

# 原子唯一特征模式
atomic_num = torch.argmax(full_attr[:, :5], dim=1).float().unsqueeze(1)

# 回归任务适配
loss_fn = nn.L1Loss()  # MAE损失
```

## 最佳实践建议

### 数据集集成

1. **统一接口**：遵循现有的数据集接口规范
2. **数据分割**：根据任务类型选择合适的分割方法
3. **特征处理**：支持多种特征模式（如全特征vs原子唯一）
4. **批处理**：实现高效的批处理函数
5. **缓存机制**：预处理数据并缓存以提高效率

### 模型集成

1. **模块化设计**：每个模型独立实现
2. **参数统一**：使用统一的参数接口
3. **版本兼容**：注意DGL等依赖库的API变更
4. **性能优化**：实现高效的图操作

### 配置管理

1. **命名规范**：`[dataset]_[task]_[model]_[epochs].json`
2. **参数复用**：合理设置默认参数
3. **版本控制**：配置文件纳入版本控制

### 测试策略

1. **单元测试**：测试数据集加载和模型前向传播
2. **集成测试**：端到端训练测试
3. **性能基准**：与现有模型进行性能对比
4. **批量测试**：自动化测试所有组合

## 总结

该项目采用高度模块化的设计，使得新增数据集和模型变得相对简单。关键是要遵循现有的接口规范和命名约定，确保与现有代码的兼容性。QM9Edge的成功集成为新增数据集提供了很好的参考模板。 