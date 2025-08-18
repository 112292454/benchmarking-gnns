#!/usr/bin/env python3
"""
测试使用官方DGL DBLP_v1数据集进行训练
"""

import os
import sys
import time
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

# 添加当前目录到路径
sys.path.append('.')

from data.tu_official_mem import DBLPv1OfficialDataset
from nets.superpixels_graph_classification.load_net import gnn_model

class DotDict(dict):
    def __init__(self, **kwds):
        self.update(kwds)
        self.__dict__ = self

def test_official_dblp():
    """使用官方DBLP数据集进行完整训练测试"""
    print("=== 使用官方DBLP_v1数据集训练测试 ===")
    
    # 加载官方数据集
    dataset = DBLPv1OfficialDataset('DBLP_v1', val_ratio=0.1, test_ratio=0.1, seed=41)
    
    print(f"训练集大小: {len(dataset.train)}")
    print(f"验证集大小: {len(dataset.val)}")
    print(f"测试集大小: {len(dataset.test)}")
    
    # 获取特征维度和类别数
    sample_graph, sample_label = dataset.train[0]
    in_dim = sample_graph.ndata['feat'].shape[1]
    in_dim_edge = sample_graph.edata['feat'].shape[1]
    
    # 统计类别
    all_labels = []
    for i in range(len(dataset.train)):
        _, label = dataset.train[i]
        all_labels.append(label)
    num_classes = len(set(all_labels))
    
    print(f"节点特征维度: {in_dim}")
    print(f"边特征维度: {in_dim_edge}")  
    print(f"类别数: {num_classes}")
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 配置参数
    net_params = DotDict(
        device=device,
        in_dim=in_dim,
        in_dim_edge=in_dim_edge,
        n_classes=num_classes,
        L=4,
        hidden_dim=146,
        out_dim=146,
        residual=True,
        readout='mean',
        in_feat_dropout=0.0,
        dropout=0.0,
        batch_norm=True,
        self_loop=False,
        edge_feat=True  # 启用边特征
    )
    
    params = DotDict(
        epochs=100,
        batch_size=128,
        init_lr=0.001,
        weight_decay=0.0,
        seed=41
    )
    
    # 设置随机种子
    torch.manual_seed(params.seed)
    np.random.seed(params.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(params.seed)
    
    # 创建数据加载器
    train_loader = DataLoader(dataset.train, batch_size=params.batch_size, 
                            shuffle=True, collate_fn=dataset.collate)
    val_loader = DataLoader(dataset.val, batch_size=params.batch_size, 
                          shuffle=False, collate_fn=dataset.collate)
    test_loader = DataLoader(dataset.test, batch_size=params.batch_size, 
                           shuffle=False, collate_fn=dataset.collate)
    
    # 创建模型
    model = gnn_model('GCN', net_params)
    model = model.to(device)
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=params.init_lr, 
                         weight_decay=params.weight_decay)
    
    # 损失函数
    criterion = nn.CrossEntropyLoss()
    
    # 训练循环
    best_val_acc = 0
    best_test_acc = 0
    
    print("\\n开始训练...")
    for epoch in range(params.epochs):
        # 训练
        model.train()
        epoch_loss = 0
        epoch_correct = 0
        epoch_total = 0
        
        for batch_graphs, batch_labels in train_loader:
            batch_graphs = batch_graphs.to(device)
            batch_x = batch_graphs.ndata['feat'].to(device)
            batch_e = batch_graphs.edata['feat'].to(device)
            batch_labels = batch_labels.to(device)
            
            optimizer.zero_grad()
            
            # 前向传播
            batch_scores = model(batch_graphs, batch_x, batch_e)
            loss = criterion(batch_scores, batch_labels)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            # 统计
            epoch_loss += loss.item()
            _, predicted = torch.max(batch_scores, 1)
            epoch_total += batch_labels.size(0)
            epoch_correct += (predicted == batch_labels).sum().item()
        
        train_acc = epoch_correct / epoch_total
        train_loss = epoch_loss / len(train_loader)
        
        # 验证
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0
        
        with torch.no_grad():
            for batch_graphs, batch_labels in val_loader:
                batch_graphs = batch_graphs.to(device)
                batch_x = batch_graphs.ndata['feat'].to(device)
                batch_e = batch_graphs.edata['feat'].to(device)
                batch_labels = batch_labels.to(device)
                
                batch_scores = model(batch_graphs, batch_x, batch_e)
                loss = criterion(batch_scores, batch_labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(batch_scores, 1)
                val_total += batch_labels.size(0)
                val_correct += (predicted == batch_labels).sum().item()
        
        val_acc = val_correct / val_total
        val_loss = val_loss / len(val_loader)
        
        # 测试
        if epoch % 10 == 0 or epoch == params.epochs - 1:
            model.eval()
            test_correct = 0
            test_total = 0
            
            with torch.no_grad():
                for batch_graphs, batch_labels in test_loader:
                    batch_graphs = batch_graphs.to(device)
                    batch_x = batch_graphs.ndata['feat'].to(device)
                    batch_e = batch_graphs.edata['feat'].to(device)
                    batch_labels = batch_labels.to(device)
                    
                    batch_scores = model(batch_graphs, batch_x, batch_e)
                    _, predicted = torch.max(batch_scores, 1)
                    test_total += batch_labels.size(0)
                    test_correct += (predicted == batch_labels).sum().item()
            
            test_acc = test_correct / test_total
            
            if test_acc > best_test_acc:
                best_test_acc = test_acc
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                
            print(f"Epoch {epoch:3d}: Train Loss={train_loss:.4f} Acc={train_acc:.4f} | "
                  f"Val Loss={val_loss:.4f} Acc={val_acc:.4f} | Test Acc={test_acc:.4f}")
        else:
            print(f"Epoch {epoch:3d}: Train Loss={train_loss:.4f} Acc={train_acc:.4f} | "
                  f"Val Loss={val_loss:.4f} Acc={val_acc:.4f}")
    
    print(f"\\n=== 最终结果 ===")
    print(f"最佳验证准确率: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    print(f"最佳测试准确率: {best_test_acc:.4f} ({best_test_acc*100:.2f}%)")
    
    # 基线对比
    random_acc = 0.5102  # 从分析中得到的随机准确率
    print(f"随机猜测准确率: {random_acc:.4f} ({random_acc*100:.2f}%)")
    
    improvement = (best_test_acc - random_acc) / random_acc * 100
    print(f"相对随机猜测的改进: {improvement:.2f}%")
    
    return best_test_acc, best_val_acc

def create_official_dblp_config():
    """创建使用官方DBLP数据集的配置文件"""
    config = {
        "gpu": {
            "use": True,
            "id": 0
        },
        "model": "GCN",
        "dataset": "DBLP_v1_official",  # 使用官方数据集
        "out_dir": "out/test_official_dblp/",
        "params": {
            "seed": 41,
            "epochs": 100,
            "batch_size": 128,
            "init_lr": 0.001,
            "lr_reduce_factor": 0.5,
            "lr_schedule_patience": 10,
            "min_lr": 1e-05,
            "weight_decay": 0.0,
            "print_epoch_interval": 5,
            "max_time": 12
        },
        "net_params": {
            "L": 4,
            "hidden_dim": 146,
            "out_dim": 146,
            "residual": True,
            "readout": "mean",
            "in_feat_dropout": 0.0,
            "dropout": 0.0,
            "batch_norm": True,
            "self_loop": False,
            "edge_feat": True
        }
    }
    
    config_path = "configs/official_dblp_test.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"配置文件已保存到: {config_path}")
    return config_path

def main():
    print("DBLP官方数据集测试")
    print("=" * 50)
    
    # 创建配置文件
    config_path = create_official_dblp_config()
    
    # 运行测试
    test_acc, val_acc = test_official_dblp()
    
    print("\\n" + "=" * 50)
    print("测试完成！")

if __name__ == "__main__":
    main()
