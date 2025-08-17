#!/bin/bash

# Complete workflow for QM9Edge HOMO property prediction
# Usage: bash scripts/QM9Edge/run_all_homo_experiments.sh [GPU_ID]

GPU_ID=${1:-0}
SEED=${2:-41}

# Set GPU
export CUDA_VISIBLE_DEVICES=$GPU_ID

# Create directories
mkdir -p out/QM9Edge_homo_results
mkdir -p out/QM9Edge_atom_only_homo_results

# Models to test
MODELS=("GCN" "GAT" "GIN" "GatedGCN" "GraphSage")
DATASETS=("QM9Edge" "QM9Edge_atom_only")

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=== QM9Edge HOMO Property Prediction Experiments ===${NC}"
echo "GPU: $GPU_ID"
echo "Seed: $SEED"
echo "Models: ${MODELS[*]}"
echo "Datasets: ${DATASETS[*]}"
echo

# Test dataset first
echo -e "${YELLOW}Testing dataset...${NC}"
python scripts/QM9Edge/script_test_qm9edge_light.py
if [ $? -ne 0 ]; then
    echo -e "${RED}Dataset test failed!${NC}"
    exit 1
fi

# Function to run experiment
run_experiment() {
    local dataset=$1
    local model=$2
    local gpu=$3
    local seed=$4
    
    echo -e "${YELLOW}Running $model on $dataset...${NC}"
    
    local config_file="configs/${dataset}_graph_regression_${model}_homo.json"
    local out_dir="out/${dataset}_homo_results/${model}_seed${seed}"
    
    if [ ! -f "$config_file" ]; then
        echo -e "${RED}Config file not found: $config_file${NC}"
        return 1
    fi
    
    python main_QM9Edge_graph_regression.py \
        --dataset "$dataset" \
        --config "$config_file" \
        --gpu_id "$gpu" \
        --seed "$seed" \
        --out_dir "$out_dir"
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✅ $model on $dataset completed${NC}"
        
        # Extract and display results
        if [ -f "$out_dir/final_metrics.txt" ]; then
            echo "   Results:"
            cat "$out_dir/final_metrics.txt"
        fi
    else
        echo -e "${RED}❌ $model on $dataset failed${NC}"
    fi
    
    echo
}

# Run all experiments
for dataset in "${DATASETS[@]}"; do
    echo -e "${GREEN}=== Dataset: $dataset ===${NC}"
    
    for model in "${MODELS[@]}"; do
        run_experiment "$dataset" "$model" "$GPU_ID" "$SEED"
    done
done

# Create summary
echo -e "${GREEN}=== Creating Summary ===${NC}"
python scripts/QM9Edge/run_homo_experiments.py \
    --dataset QM9Edge \
    --models "${MODELS[@]}" \
    --gpu_id "$GPU_ID" \
    --seed "$SEED" \
    --skip_download

echo -e "${GREEN}=== All experiments completed! ===${NC}"
echo "Results saved in: out/QM9Edge_homo_results/ and out/QM9Edge_atom_only_homo_results/"