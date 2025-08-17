#!/usr/bin/env python3
"""
QM9Edge Benchmark Results Analysis
分析基准测试结果并生成可视化报告
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import argparse

def load_results(results_file="out/QM9Edge_benchmark/benchmark_results.csv"):
    """加载结果文件"""
    if not os.path.exists(results_file):
        print(f"Results file not found: {results_file}")
        return None
    
    df = pd.read_csv(results_file)
    return df

def create_performance_table(df):
    """创建性能表格"""
    print("\n" + "=" * 80)
    print("📊 PERFORMANCE SUMMARY TABLE")
    print("=" * 80)
    
    # 创建透视表
    mae_pivot = df.pivot(index='model', columns='property', values='test_mae')
    r2_pivot = df.pivot(index='model', columns='property', values='test_r2')
    
    print("\n📈 Test MAE (Lower is Better):")
    print(mae_pivot.round(4))
    
    print("\n📈 Test R² (Higher is Better):")
    print(r2_pivot.round(4))
    
    return mae_pivot, r2_pivot

def create_rankings(df):
    """创建排名表"""
    print("\n" + "=" * 60)
    print("🏆 MODEL RANKINGS BY PROPERTY")
    print("=" * 60)
    
    properties = df['property'].unique()
    
    for prop in properties:
        print(f"\n{prop.upper()} Property:")
        prop_df = df[df['property'] == prop].copy()
        
        # MAE排名（越低越好）
        mae_ranked = prop_df.sort_values('test_mae')[['model', 'test_mae', 'test_r2']]
        print("  MAE Ranking (Best to Worst):")
        for i, (_, row) in enumerate(mae_ranked.iterrows()):
            print(f"    {i+1}. {row['model']}: MAE={row['test_mae']:.4f}, R²={row['test_r2']:.4f}")
        
        # R²排名（越高越好）
        r2_ranked = prop_df.sort_values('test_r2', ascending=False)[['model', 'test_mae', 'test_r2']]
        print("  R² Ranking (Best to Worst):")
        for i, (_, row) in enumerate(r2_ranked.iterrows()):
            print(f"    {i+1}. {row['model']}: R²={row['test_r2']:.4f}, MAE={row['test_mae']:.4f}")

def create_visualizations(df, output_dir="out/QM9Edge_benchmark"):
    """创建可视化图表"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置图表样式
    plt.style.use('default')
    sns.set_palette("husl")
    
    # 1. MAE对比图
    plt.figure(figsize=(12, 6))
    mae_data = df.pivot(index='model', columns='property', values='test_mae')
    mae_data.plot(kind='bar', ax=plt.gca())
    plt.title('Test MAE Comparison Across Models and Properties', fontsize=14, fontweight='bold')
    plt.xlabel('Model', fontsize=12)
    plt.ylabel('Test MAE', fontsize=12)
    plt.xticks(rotation=45)
    plt.legend(title='Property', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/mae_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. R²对比图
    plt.figure(figsize=(12, 6))
    r2_data = df.pivot(index='model', columns='property', values='test_r2')
    r2_data.plot(kind='bar', ax=plt.gca())
    plt.title('Test R² Comparison Across Models and Properties', fontsize=14, fontweight='bold')
    plt.xlabel('Model', fontsize=12)
    plt.ylabel('Test R²', fontsize=12)
    plt.xticks(rotation=45)
    plt.legend(title='Property', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/r2_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. 热力图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # MAE热力图
    sns.heatmap(mae_data, annot=True, fmt='.4f', cmap='Reds_r', ax=ax1)
    ax1.set_title('Test MAE Heatmap (Lower is Better)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Property', fontsize=12)
    ax1.set_ylabel('Model', fontsize=12)
    
    # R²热力图
    sns.heatmap(r2_data, annot=True, fmt='.4f', cmap='Greens', ax=ax2)
    ax2.set_title('Test R² Heatmap (Higher is Better)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Property', fontsize=12)
    ax2.set_ylabel('Model', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/performance_heatmaps.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. 模型综合性能雷达图
    plt.figure(figsize=(10, 8))
    
    # 计算每个模型的平均性能
    model_avg = df.groupby('model').agg({
        'test_mae': 'mean',
        'test_r2': 'mean'
    }).reset_index()
    
    # 标准化MAE（转换为0-1，越低越好）
    mae_min, mae_max = model_avg['test_mae'].min(), model_avg['test_mae'].max()
    model_avg['mae_normalized'] = 1 - (model_avg['test_mae'] - mae_min) / (mae_max - mae_min)
    
    # 标准化R²（0-1，越高越好）
    r2_min, r2_max = model_avg['test_r2'].min(), model_avg['test_r2'].max()
    model_avg['r2_normalized'] = (model_avg['test_r2'] - r2_min) / (r2_max - r2_min)
    
    # 计算综合得分
    model_avg['overall_score'] = (model_avg['mae_normalized'] + model_avg['r2_normalized']) / 2
    
    # 绘制雷达图
    categories = ['MAE (Normalized)', 'R² (Normalized)', 'Overall Score']
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]  # 闭合图形
    
    ax = plt.subplot(111, projection='polar')
    
    for _, row in model_avg.iterrows():
        values = [row['mae_normalized'], row['r2_normalized'], row['overall_score']]
        values += values[:1]  # 闭合图形
        ax.plot(angles, values, 'o-', linewidth=2, label=row['model'])
        ax.fill(angles, values, alpha=0.25)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1)
    ax.set_title('Model Performance Radar Chart', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/model_radar_chart.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n📊 Visualizations saved to: {output_dir}/")
    print("  - mae_comparison.png")
    print("  - r2_comparison.png") 
    print("  - performance_heatmaps.png")
    print("  - model_radar_chart.png")

def generate_summary_report(df, output_dir="out/QM9Edge_benchmark"):
    """生成总结报告"""
    report_file = f"{output_dir}/analysis_report.txt"
    
    with open(report_file, 'w') as f:
        f.write("QM9Edge Benchmark Analysis Report\n")
        f.write("=" * 50 + "\n\n")
        
        # 基本统计
        f.write("Basic Statistics:\n")
        f.write(f"  Total experiments: {len(df)}\n")
        f.write(f"  Models tested: {', '.join(df['model'].unique())}\n")
        f.write(f"  Properties tested: {', '.join(df['property'].unique())}\n")
        f.write(f"  Successful experiments: {len(df[df['status'] == 'success'])}\n\n")
        
        # 性能统计
        f.write("Performance Statistics:\n")
        f.write(f"  Average MAE: {df['test_mae'].mean():.4f}\n")
        f.write(f"  Average R²: {df['test_r2'].mean():.4f}\n")
        f.write(f"  Best MAE: {df['test_mae'].min():.4f}\n")
        f.write(f"  Best R²: {df['test_r2'].max():.4f}\n\n")
        
        # 每个属性的最佳模型
        f.write("Best Model for Each Property:\n")
        for prop in df['property'].unique():
            prop_df = df[df['property'] == prop]
            best_mae = prop_df.loc[prop_df['test_mae'].idxmin()]
            best_r2 = prop_df.loc[prop_df['test_r2'].idxmax()]
            f.write(f"  {prop.upper()}:\n")
            f.write(f"    Best MAE: {best_mae['model']} ({best_mae['test_mae']:.4f})\n")
            f.write(f"    Best R²: {best_r2['model']} ({best_r2['test_r2']:.4f})\n\n")
        
        # 每个模型的平均性能
        f.write("Average Performance by Model:\n")
        model_avg = df.groupby('model').agg({
            'test_mae': 'mean',
            'test_r2': 'mean'
        }).round(4)
        for model, row in model_avg.iterrows():
            f.write(f"  {model}: MAE={row['test_mae']:.4f}, R²={row['test_r2']:.4f}\n")
    
    print(f"📄 Analysis report saved to: {report_file}")

def main():
    parser = argparse.ArgumentParser(description='Analyze QM9Edge benchmark results')
    parser.add_argument('--results_file', type=str, 
                       default="out/QM9Edge_benchmark/benchmark_results.csv",
                       help='Path to results CSV file')
    parser.add_argument('--output_dir', type=str,
                       default="out/QM9Edge_benchmark",
                       help='Output directory for analysis')
    
    args = parser.parse_args()
    
    # 加载结果
    df = load_results(args.results_file)
    if df is None:
        return
    
    print("🔍 Analyzing QM9Edge benchmark results...")
    print(f"Results file: {args.results_file}")
    print(f"Output directory: {args.output_dir}")
    
    # 过滤成功的实验
    df_success = df[df['status'] == 'success'].copy()
    
    if len(df_success) == 0:
        print("❌ No successful experiments found!")
        return
    
    print(f"✅ Found {len(df_success)} successful experiments")
    
    # 创建性能表格
    create_performance_table(df_success)
    
    # 创建排名
    create_rankings(df_success)
    
    # 创建可视化
    create_visualizations(df_success, args.output_dir)
    
    # 生成总结报告
    generate_summary_report(df_success, args.output_dir)
    
    print("\n🎉 Analysis completed!")

if __name__ == '__main__':
    main() 