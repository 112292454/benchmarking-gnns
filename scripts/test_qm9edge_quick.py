#!/usr/bin/env python3
"""
Quick test script for QM9Edge
快速测试单个模型和属性的组合
"""

import os
import json
import subprocess
import sys

def create_test_config(model, property_name):
    """创建测试配置"""
    config = {
        "gpu": {"use": True, "id": 0},
        "model": model,
        "dataset": "QM9Edge_atom_only",
        "out_dir": f"out/QM9Edge_test/{model}_{property_name}",
        "params": {
            "seed": 42,
            "epochs": 1000,
            "batch_size": 128,
            "init_lr": 7e-4,
            "lr_reduce_factor": 0.5,
            "lr_schedule_patience": 25,
            "min_lr": 1e-6,
            "weight_decay": 0.0,
            "print_epoch_interval": 5,
            "max_time": 0.1  # 6分钟限制，用于快速测试
        },
        "net_params": {
            "L": 4,
            "hidden_dim": 145,
            "out_dim": 145,
            "residual": True,
            "readout": "mean",
            "in_feat_dropout": 0.0,
            "dropout": 0.0,
            "batch_norm": True,
            "self_loop": False,
            "edge_feat": True
        }
    }
    
    # 添加模型特定参数
    if model == 'GAT':
        config['net_params']['n_heads'] = 8
        config['net_params']['gated'] = False
    elif model == 'GIN':
        config['net_params']['learn_eps'] = True
        config['net_params']['neighbor_pooling_type'] = 'sum'
    elif model == 'GraphSage':
        config['net_params']['sage_aggregator'] = 'mean'
    
    return config

def run_quick_test(model, property_name):
    """运行快速测试"""
    print(f"🧪 Testing {model} on {property_name}")
    
    # 创建配置
    config = create_test_config(model, property_name)
    
    # 保存配置文件
    config_dir = "configs/test"
    os.makedirs(config_dir, exist_ok=True)
    config_file = f"{config_dir}/test_{model}_{property_name}.json"
    
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=4)
    
    # 运行实验
    cmd = [
        'python', 'main_QM9Edge_graph_regression.py',
        '--dataset', 'QM9Edge_atom_only',
        '--config', config_file,
        '--target_property', property_name,
        '--gpu_id', '0',
        '--seed', '42'
    ]
    
    print(f"Running: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)  # 10分钟超时
        
        if result.returncode == 0:
            print(f"✅ {model} on {property_name} completed successfully")
            print("Output:")
            print(result.stdout)
        else:
            print(f"❌ {model} on {property_name} failed")
            print("Error:")
            print(result.stderr)
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {model} on {property_name} timed out")
    except Exception as e:
        print(f"💥 {model} on {property_name} crashed: {e}")

def main():
    if len(sys.argv) != 3:
        print("Usage: python test_qm9edge_quick.py <model> <property>")
        print("Example: python test_qm9edge_quick.py GCN homo")
        sys.exit(1)
    
    model = sys.argv[1]
    property_name = sys.argv[2]
    
    # 验证参数
    valid_models = ['GCN', 'GAT', 'GIN', 'GraphSage']
    valid_properties = ['homo', 'mu', 'u0', 'lumo', 'gap', 'r2', 'zpve', 'U0', 'U', 'H', 'G', 'Cv', 'U0_atom', 'U_atom', 'H_atom', 'G_atom', 'A', 'B', 'C']
    
    if model not in valid_models:
        print(f"Invalid model: {model}")
        print(f"Valid models: {valid_models}")
        sys.exit(1)
    
    if property_name not in valid_properties:
        print(f"Invalid property: {property_name}")
        print(f"Valid properties: {valid_properties}")
        sys.exit(1)
    
    run_quick_test(model, property_name)

if __name__ == '__main__':
    main() 