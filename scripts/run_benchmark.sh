#!/bin/bash

# QM9Edge Benchmark Runner
# 运行完整的基准测试并生成分析报告

set -e  # 遇到错误时退出

echo "🚀 QM9Edge Benchmark Runner"
echo "=========================="

# 检查参数
if [ $# -eq 0 ]; then
    echo "Usage: $0 [options]"
    echo ""
    echo "Options:"
    echo "  --quick-test    运行快速测试（6分钟限制）"
    echo "  --full-test     运行完整测试（2小时限制）"
    echo "  --analyze-only  只分析现有结果"
    echo "  --workers N     设置并行工作进程数（默认4）"
    echo "  --gpus ID1,ID2  设置GPU ID列表（默认0）"
    echo ""
    echo "Examples:"
    echo "  $0 --quick-test"
    echo "  $0 --full-test --workers 2 --gpus 0,1"
    echo "  $0 --analyze-only"
    exit 1
fi

# 默认参数
QUICK_TEST=false
FULL_TEST=false
ANALYZE_ONLY=false
WORKERS=4
GPUS="0"

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --quick-test)
            QUICK_TEST=true
            shift
            ;;
        --full-test)
            FULL_TEST=true
            shift
            ;;
        --analyze-only)
            ANALYZE_ONLY=true
            shift
            ;;
        --workers)
            WORKERS="$2"
            shift 2
            ;;
        --gpus)
            GPUS="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# 检查Python环境
echo "🔍 Checking Python environment..."
python --version
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import dgl; print(f'DGL: {dgl.__version__}')"

# 检查CUDA
if python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"; then
    python -c "import torch; print(f'CUDA devices: {torch.cuda.device_count()}')"
fi

echo ""

# 如果只是分析，跳过训练
if [ "$ANALYZE_ONLY" = true ]; then
    echo "📊 Running analysis only..."
    python scripts/analyze_benchmark_results.py
    exit 0
fi

# 运行基准测试
if [ "$QUICK_TEST" = true ]; then
    echo "⚡ Running quick benchmark test..."
    echo "  - Time limit: 6 minutes per experiment"
    echo "  - Workers: $WORKERS"
    echo "  - GPUs: $GPUS"
    echo ""
    
    # 修改脚本中的时间限制
    sed -i 's/"max_time": 2/"max_time": 0.1/' scripts/run_qm9edge_benchmark.py
    
    python scripts/run_qm9edge_benchmark.py \
        --max_workers $WORKERS \
        --gpu_ids $GPUS
    
elif [ "$FULL_TEST" = true ]; then
    echo "🏃 Running full benchmark test..."
    echo "  - Time limit: 2 hours per experiment"
    echo "  - Workers: $WORKERS"
    echo "  - GPUs: $GPUS"
    echo ""
    
    # 恢复脚本中的时间限制
    sed -i 's/"max_time": 0.1/"max_time": 2/' scripts/run_qm9edge_benchmark.py
    
    python scripts/run_qm9edge_benchmark.py \
        --max_workers $WORKERS \
        --gpu_ids $GPUS
else
    echo "❌ Please specify --quick-test or --full-test"
    exit 1
fi

# 运行分析
echo ""
echo "📊 Running analysis..."
python scripts/analyze_benchmark_results.py

echo ""
echo "🎉 Benchmark completed!"
echo "📁 Results saved to: out/QM9Edge_benchmark/"
echo ""
echo "Files generated:"
echo "  - benchmark_results.csv (原始结果)"
echo "  - benchmark_report.txt (详细报告)"
echo "  - analysis_report.txt (分析报告)"
echo "  - *.png (可视化图表)" 