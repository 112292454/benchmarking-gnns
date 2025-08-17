#!/usr/bin/env python3

import torch
import dgl
from dgl.data import QM9EdgeDataset as DGLQM9EdgeDataset

def debug_dataset_structure():
    """打印QM9Edge数据集的实际结构"""
    print("=== 调试QM9Edge数据集结构 ===")
    
    # 加载数据集
    dataset = DGLQM9EdgeDataset()
    print(f"数据集大小: {len(dataset)}")
    
    # 检查前几个样本
    for i in range(min(3, len(dataset))):
        g, label = dataset[i]
        print(f"\n--- 样本 {i} ---")
        print(f"图节点数: {g.number_of_nodes()}")
        print(f"图边数: {g.number_of_edges()}")
        
        # 打印节点数据
        print("节点数据 (ndata):")
        for key, value in g.ndata.items():
            print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
            if value.numel() < 20:  # 如果元素数量少，打印具体值
                print(f"    值: {value}")
        
        # 打印边数据
        print("边数据 (edata):")
        for key, value in g.edata.items():
            print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
            if value.numel() < 20:  # 如果元素数量少，打印具体值
                print(f"    值: {value}")
        
        # 打印标签
        print(f"标签: shape={label.shape}, dtype={label.dtype}")
        print(f"标签值: {label}")
        
        if i == 0:  # 只打印第一个样本的详细信息
            break

if __name__ == "__main__":
    debug_dataset_structure() 