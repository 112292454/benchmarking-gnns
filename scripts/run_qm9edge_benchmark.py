#!/usr/bin/env python3
"""
QM9Edge Benchmark Script
并行测试四个模型（GCN、GAT、GIN、GraphSage）在三种属性（homo、mu、u0）上的性能
使用原子唯一特征模式
"""

import os
import json
import subprocess
import time
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import sys

# 添加项目根目录到路径
sys.path.append('.')

# 配置参数
MODELS = ['GCN', 'GAT', 'GIN', 'GraphSage']
PROPERTIES = ['homo', 'mu', 'u0']
DATASET = 'QM9Edge_atom_only'
BASE_CONFIG = {
    "gpu": {"use": True, "id": 0},
    "params": {
        "seed": 42,
        "epochs": 1,  # 设置为1个epoch进行快速测试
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

# 模型特定参数
MODEL_PARAMS = {
    'GCN': {},
    'GAT': {
        "n_heads": 8,
        "gated": False
    },
    'GIN': {
        "learn_eps": True,
        "neighbor_pooling_type": "sum"
    },
    'GraphSage': {
        "sage_aggregator": "mean"
    }
}

def create_config(model, property_name, gpu_id=0, epochs=1):
    """创建配置文件"""
    config = BASE_CONFIG.copy()
    config['model'] = model
    config['dataset'] = DATASET
    config['gpu']['id'] = gpu_id
    config['out_dir'] = f"out/QM9Edge_benchmark/{model}_{property_name}"
    config['params']['epochs'] = epochs
    
    # 添加模型特定参数
    if model in MODEL_PARAMS:
        config['net_params'].update(MODEL_PARAMS[model])
    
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
        # 设置环境变量以避免wandb冲突
        env = os.environ.copy()
        env['WANDB_MODE'] = 'offline'  # 使用离线模式避免网络问题
        env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)  # 限制GPU使用
        
        cmd = [
            'python', 'main_QM9Edge_graph_regression.py',
            '--dataset', DATASET,
            '--config', config_file,
            '--target_property', property_name,
            '--gpu_id', str(gpu_id),
            '--seed', '42'
        ]
        
        print(f"Starting {model} on {property_name} (GPU {gpu_id})")
        start_time = time.time()
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200, env=env)  # 2小时超时
        
        end_time = time.time()
        duration = end_time - start_time
        
        if result.returncode == 0:
            print(f"✅ {model} on {property_name} completed in {duration:.1f}s")
            return {
                'model': model,
                'property': property_name,
                'gpu_id': gpu_id,
                'status': 'success',
                'duration': duration,
                'stdout': result.stdout,
                'stderr': result.stderr
            }
        else:
            print(f"❌ {model} on {property_name} failed after {duration:.1f}s")
            print(f"   Return code: {result.returncode}")
            print(f"   Error output:")
            print(f"   {result.stderr}")
            return {
                'model': model,
                'property': property_name,
                'gpu_id': gpu_id,
                'status': 'failed',
                'duration': duration,
                'stdout': result.stdout,
                'stderr': result.stderr
            }
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {model} on {property_name} timed out")
        return {
            'model': model,
            'property': property_name,
            'gpu_id': gpu_id,
            'status': 'timeout',
            'duration': 7200,
            'stdout': '',
            'stderr': 'Timeout after 2 hours'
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

def run_benchmark(max_workers=4, gpu_ids=None, epochs=1):
    """运行基准测试"""
    if gpu_ids is None:
        gpu_ids = [0] * max_workers
    
    print("🚀 Starting QM9Edge Benchmark")
    print(f"Models: {MODELS}")
    print(f"Properties: {PROPERTIES}")
    print(f"Dataset: {DATASET}")
    print(f"Max workers: {max_workers}")
    print(f"GPU IDs: {gpu_ids}")
    print(f"Epochs: {epochs}")
    print("=" * 60)
    
    # 创建输出目录
    os.makedirs("out/QM9Edge_benchmark", exist_ok=True)
    
    # 生成所有实验配置
    experiments = []
    for model in MODELS:
        for i, property_name in enumerate(PROPERTIES):
            gpu_id = gpu_ids[i % len(gpu_ids)]
            config = create_config(model, property_name, gpu_id, epochs=epochs)
            config_file = save_config(config, model, property_name)
            experiments.append((model, property_name, gpu_id, config_file))
    
    print(f"Generated {len(experiments)} experiments")
    
    # 并行运行实验
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_exp = {
            executor.submit(run_experiment, model, prop, gpu_id, config_file): (model, prop)
            for model, prop, gpu_id, config_file in experiments
        }
        
        # 收集结果
        for future in as_completed(future_to_exp):
            model, prop = future_to_exp[future]
            try:
                result = future.result()
                results.append(result)
                print(f"Completed: {model} on {prop}")
            except Exception as e:
                print(f"Exception for {model} on {prop}: {e}")
                results.append({
                    'model': model,
                    'property': prop,
                    'status': 'exception',
                    'duration': 0,
                    'stdout': '',
                    'stderr': str(e)
                })
    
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
    results_file = "out/QM9Edge_benchmark/benchmark_results.csv"
    df.to_csv(results_file, index=False)
    print(f"\n💾 Results saved to: {results_file}")
    
    # 生成详细报告
    report_file = "out/QM9Edge_benchmark/benchmark_report.txt"
    with open(report_file, 'w') as f:
        f.write("QM9Edge Benchmark Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Dataset: {DATASET}\n")
        f.write(f"Models: {', '.join(MODELS)}\n")
        f.write(f"Properties: {', '.join(PROPERTIES)}\n")
        f.write(f"Total experiments: {len(results)}\n\n")
        
        # 成功/失败统计
        success_count = sum(1 for r in results if r['status'] == 'success')
        f.write(f"Successful experiments: {success_count}/{len(results)}\n")
        f.write(f"Failed experiments: {len(results) - success_count}/{len(results)}\n\n")
        
        # 性能排名
        f.write("Performance Rankings:\n")
        f.write("-" * 30 + "\n")
        
        for prop in PROPERTIES:
            f.write(f"\n{prop.upper()} Property:\n")
            prop_df = df[df['property'] == prop].copy()
            prop_df = prop_df.sort_values('test_mae')
            for _, row in prop_df.iterrows():
                f.write(f"  {row['model']}: MAE={row['test_mae']:.4f}, R²={row['test_r2']:.4f}\n")
    
    print(f"📄 Detailed report saved to: {report_file}")
    
    return df

def main():
    parser = argparse.ArgumentParser(description='QM9Edge Benchmark Script')
    parser.add_argument('--max_workers', type=int, default=4, help='Maximum number of parallel workers')
    parser.add_argument('--gpu_ids', type=str, default='0', help='Comma-separated GPU IDs to use')
    parser.add_argument('--models', type=str, default='GCN,GAT,GIN,GraphSage', help='Comma-separated model names')
    parser.add_argument('--properties', type=str, default='homo,mu,u0', help='Comma-separated property names')
    parser.add_argument('--epochs', type=int, default=1, help='Number of training epochs')
    
    args = parser.parse_args()
    
    # 解析参数
    global MODELS, PROPERTIES
    MODELS = args.models.split(',')
    PROPERTIES = args.properties.split(',')
    gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(',')]
    
    print(f"Configuration:")
    print(f"  Models: {MODELS}")
    print(f"  Properties: {PROPERTIES}")
    print(f"  GPU IDs: {gpu_ids}")
    print(f"  Max workers: {args.max_workers}")
    
    # 运行基准测试
    results = run_benchmark(args.max_workers, gpu_ids, args.epochs)
    
    # 生成报告
    df = generate_report(results)
    
    print("\n🎉 Benchmark completed!")
    print(f"Results saved to: out/QM9Edge_benchmark/")

if __name__ == '__main__':
    main() 