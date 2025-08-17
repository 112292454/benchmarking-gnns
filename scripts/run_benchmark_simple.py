#!/usr/bin/env python3
"""
Simplified QM9Edge Benchmark Script
简化的并行基准测试脚本，避免复杂的并行处理
"""

import os
import json
import subprocess
import time
import pandas as pd
import argparse
import sys
from datetime import datetime

# 添加项目根目录到路径
sys.path.append('.')

# 配置参数
MODELS = ['GCN', 'GAT', 'GIN', 'GraphSage']
PROPERTIES = ['homo', 'mu', 'u0']
DATASET = 'QM9Edge_atom_only'

def create_config(model, property_name, gpu_id=0, epochs=1):
    """创建配置文件"""
    config = {
        "gpu": {"use": True, "id": gpu_id},
        "model": model,
        "dataset": DATASET,
        "out_dir": f"out/QM9Edge_benchmark/{model}_{property_name}",
        "params": {
            "seed": 42,
            "epochs": epochs,
            "batch_size": 128,
            "init_lr": 7e-4,
            "lr_reduce_factor": 0.5,
            "lr_schedule_patience": 25,
            "min_lr": 1e-6,
            "weight_decay": 0.0,
            "print_epoch_interval": 1,
            "max_time": 0.1  # 6分钟限制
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

def save_config(config, model, property_name):
    """保存配置文件"""
    config_dir = "configs/benchmark"
    os.makedirs(config_dir, exist_ok=True)
    
    config_file = f"{config_dir}/QM9Edge_{model}_{property_name}.json"
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=4)
    
    return config_file

def run_experiment(model, property_name, gpu_id, config_file):
    """运行单个实验"""
    try:
        # 设置环境变量
        env = os.environ.copy()
        env['WANDB_MODE'] = 'offline'
        env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        
        cmd = [
            'python', 'main_QM9Edge_graph_regression.py',
            '--dataset', DATASET,
            '--config', config_file,
            '--target_property', property_name,
            '--gpu_id', str(gpu_id),
            '--seed', '42'
        ]
        
        print(f"🚀 Starting {model} on {property_name} (GPU {gpu_id})")
        start_time = time.time()
        
        # 运行命令并实时显示输出
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, 
                                 text=True, env=env)
        
        stdout, stderr = process.communicate(timeout=600)  # 10分钟超时
        duration = time.time() - start_time
        
        if process.returncode == 0:
            print(f"✅ {model} on {property_name} completed in {duration:.1f}s")
            return {
                'model': model,
                'property': property_name,
                'gpu_id': gpu_id,
                'status': 'success',
                'duration': duration,
                'stdout': stdout,
                'stderr': stderr
            }
        else:
            print(f"❌ {model} on {property_name} failed after {duration:.1f}s")
            print(f"   Return code: {process.returncode}")
            print(f"   Error output:")
            print(f"   {stderr}")
            return {
                'model': model,
                'property': property_name,
                'gpu_id': gpu_id,
                'status': 'failed',
                'duration': duration,
                'stdout': stdout,
                'stderr': stderr
            }
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {model} on {property_name} timed out")
        process.kill()
        return {
            'model': model,
            'property': property_name,
            'gpu_id': gpu_id,
            'status': 'timeout',
            'duration': 600,
            'stdout': '',
            'stderr': 'Timeout after 10 minutes'
        }
    except Exception as e:
        print(f"💥 {model} on {property_name} crashed: {e}")
        return {
            'model': model,
            'property': property_name,
            'gpu_id': gpu_id,
            'status': 'crashed',
            'duration': 0,
            'stdout': '',
            'stderr': str(e)
        }

def extract_metrics(result):
    """从实验结果中提取指标"""
    if result['status'] != 'success':
        return {
            'model': result['model'],
            'property': result['property'],
            'test_mae': float('inf'),
            'test_r2': float('-inf'),
            'best_val_mae': float('inf'),
            'status': result['status']
        }
    
    # 尝试从输出中提取指标
    output = result['stdout']
    metrics = {
        'model': result['model'],
        'property': result['property'],
        'test_mae': float('inf'),
        'test_r2': float('-inf'),
        'best_val_mae': float('inf'),
        'status': 'success'
    }
    
    # 查找最终指标
    lines = output.split('\n')
    for line in lines:
        if 'Test MAE:' in line:
            try:
                metrics['test_mae'] = float(line.split('Test MAE:')[1].strip())
            except:
                pass
        elif 'Test R2:' in line:
            try:
                metrics['test_r2'] = float(line.split('Test R2:')[1].strip())
            except:
                pass
    
    return metrics

def run_benchmark_sequential(models, properties, epochs=1, gpu_id=0):
    """顺序运行基准测试"""
    print("🚀 Starting QM9Edge Benchmark (Sequential)")
    print(f"Models: {models}")
    print(f"Properties: {properties}")
    print(f"Dataset: {DATASET}")
    print(f"GPU ID: {gpu_id}")
    print(f"Epochs: {epochs}")
    print("=" * 60)
    
    # 创建输出目录
    os.makedirs("out/QM9Edge_benchmark", exist_ok=True)
    
    results = []
    total_experiments = len(models) * len(properties)
    current_experiment = 0
    
    for model in models:
        for property_name in properties:
            current_experiment += 1
            print(f"\n📊 Experiment {current_experiment}/{total_experiments}")
            
            # 创建配置
            config = create_config(model, property_name, gpu_id, epochs)
            config_file = save_config(config, model, property_name)
            
            # 运行实验
            result = run_experiment(model, property_name, gpu_id, config_file)
            results.append(result)
            
            # 短暂休息，避免资源竞争
            time.sleep(2)
    
    return results

def generate_report(results):
    """生成报告"""
    print("\n" + "=" * 60)
    print("📊 BENCHMARK RESULTS")
    print("=" * 60)
    
    # 提取指标
    metrics_list = [extract_metrics(result) for result in results]
    
    # 创建DataFrame
    df = pd.DataFrame(metrics_list)
    
    # 重新排列列顺序
    df = df[['model', 'property', 'test_mae', 'test_r2', 'best_val_mae', 'status']]
    
    # 按模型和属性排序
    df = df.sort_values(['model', 'property'])
    
    # 打印结果表格
    print("\n📈 Performance Summary:")
    print(df.to_string(index=False, float_format='%.4f'))
    
    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"out/QM9Edge_benchmark/benchmark_results_{timestamp}.csv"
    df.to_csv(results_file, index=False)
    print(f"\n💾 Results saved to: {results_file}")
    
    # 生成详细报告
    report_file = f"out/QM9Edge_benchmark/benchmark_report_{timestamp}.txt"
    with open(report_file, 'w') as f:
        f.write("QM9Edge Benchmark Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Dataset: {DATASET}\n")
        f.write(f"Models: {', '.join(df['model'].unique())}\n")
        f.write(f"Properties: {', '.join(df['property'].unique())}\n")
        f.write(f"Total experiments: {len(results)}\n\n")
        
        # 成功/失败统计
        success_count = sum(1 for r in results if r['status'] == 'success')
        f.write(f"Successful experiments: {success_count}/{len(results)}\n")
        f.write(f"Failed experiments: {len(results) - success_count}/{len(results)}\n\n")
        
        # 性能排名
        f.write("Performance Rankings:\n")
        f.write("-" * 30 + "\n")
        
        for prop in df['property'].unique():
            f.write(f"\n{prop.upper()} Property:\n")
            prop_df = df[df['property'] == prop].copy()
            prop_df = prop_df.sort_values('test_mae')
            for _, row in prop_df.iterrows():
                f.write(f"  {row['model']}: MAE={row['test_mae']:.4f}, R²={row['test_r2']:.4f}\n")
    
    print(f"📄 Detailed report saved to: {report_file}")
    
    return df

def main():
    parser = argparse.ArgumentParser(description='Simplified QM9Edge Benchmark Script')
    parser.add_argument('--models', type=str, default='GCN,GAT,GIN,GraphSage', 
                       help='Comma-separated model names')
    parser.add_argument('--properties', type=str, default='homo,mu,u0', 
                       help='Comma-separated property names')
    parser.add_argument('--epochs', type=int, default=1, help='Number of training epochs')
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU ID to use')
    
    args = parser.parse_args()
    
    # 解析参数
    models = args.models.split(',')
    properties = args.properties.split(',')
    
    print(f"Configuration:")
    print(f"  Models: {models}")
    print(f"  Properties: {properties}")
    print(f"  GPU ID: {args.gpu_id}")
    print(f"  Epochs: {args.epochs}")
    
    # 运行基准测试
    results = run_benchmark_sequential(models, properties, args.epochs, args.gpu_id)
    
    # 生成报告
    df = generate_report(results)
    
    print("\n🎉 Benchmark completed!")
    print(f"Results saved to: out/QM9Edge_benchmark/")

if __name__ == '__main__':
    main() 