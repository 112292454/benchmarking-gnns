import argparse
import os
import sys
import time
import random
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import dgl
import wandb
import logging

# Add project root to path
sys.path.append('.')

# 设置logger
def setup_logger(model_name):
    """设置logger，包含method信息"""
    logger = logging.getLogger(f'QM9Edge_{model_name}')
    logger.setLevel(logging.INFO)
    
    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 创建格式化器，包含method信息
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(formatter)
    
    # 添加处理器到logger
    if not logger.handlers:
        logger.addHandler(console_handler)
    
    return logger

from data.data import LoadData
from train.train_molecules_graph_regression import train_epoch_sparse, evaluate_network_sparse
from train.metrics import MAE
from sklearn.metrics import r2_score
from nets.molecules_graph_regression.load_net import gnn_model


def train_pipeline(dataset, params, net_params, dirs, model_name):
    """Complete training pipeline for QM9Edge regression"""
    
    # 设置logger
    logger = setup_logger(model_name)
    
    # Initialize wandb
    try:
        wandb.init(
            project="qm9edge-benchmark",
            name=f"{model_name}_{dataset.target_property}_{params['seed']}",
            config={
                "model": model_name,
                "target_property": dataset.target_property,
                "use_atom_only": dataset.use_atom_only,
                "seed": params['seed'],
                "epochs": params['epochs'],
                "batch_size": params['batch_size'],
                "learning_rate": params['init_lr'],
                "hidden_dim": net_params['hidden_dim'],
                "num_layers": net_params['L'],
                "readout": net_params['readout'],
                "residual": net_params['residual'],
                "batch_norm": net_params['batch_norm'],
                "dropout": net_params['dropout'],
                "in_feat_dropout": net_params['in_feat_dropout'],
                "num_atom_type": net_params['num_atom_type'],
                "num_bond_type": net_params['num_bond_type'],
                "max_time": params['max_time']
            },
            # mode="offline"  # 使用离线模式
        )
        use_wandb = True
    except Exception as e:
        logger.warning(f"初始化wandb失败: {e}")
        use_wandb = False
    
    # Set random seeds
    random.seed(params['seed'])
    np.random.seed(params['seed'])
    torch.manual_seed(params['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed(params['seed'])
    
    # Create data loaders
    train_loader = DataLoader(dataset.train, batch_size=params['batch_size'], 
                            shuffle=True, collate_fn=dataset.collate)
    val_loader = DataLoader(dataset.val, batch_size=params['batch_size'], 
                          shuffle=False, collate_fn=dataset.collate)
    test_loader = DataLoader(dataset.test, batch_size=params['batch_size'], 
                           shuffle=False, collate_fn=dataset.collate)
    
    # Initialize model
    device = net_params['device']
    model = gnn_model(model_name, net_params)
    model = model.to(device)
    
    # Initialize optimizer and loss
    optimizer = optim.Adam(model.parameters(), lr=params['init_lr'], 
                          weight_decay=params['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                   factor=params['lr_reduce_factor'],
                                                   patience=params['lr_schedule_patience'])
    
    # Loss function for regression
    loss_fn = nn.L1Loss()  # MAE loss for regression
    
    # Training loop
    epoch_train_losses, epoch_val_losses = [], []
    epoch_train_mae, epoch_val_mae = [], []
    epoch_train_r2, epoch_val_r2 = [], []
    
    best_val_mae = float('inf')
    best_model_state = None
    
    logger.info(f"开始训练，限时{params['max_time']}小时...")
    start_time = time.time()
    
    def compute_r2(y_true, y_pred):
        """Compute R² score"""
        y_true_np = y_true.cpu().numpy()
        y_pred_np = y_pred.cpu().numpy()
        return r2_score(y_true_np, y_pred_np)
    
    with open(os.path.join(dirs['out_dir'], 'log.txt'), 'w') as log_file:
        for epoch in range(params['epochs']):
            epoch_start_time = time.time()
            
            # Check max_time constraint
            if 'max_time' in params and params['max_time'] > 0:
                elapsed_time = (time.time() - start_time) / 3600  # Convert to hours
                if elapsed_time >= params['max_time']:
                    print(f"Reached max_time limit of {params['max_time']} hours. Stopping training.")
                    break
            
            # Train
            train_loss, train_mae, _ = train_epoch_sparse(model, optimizer, device, 
                                                        train_loader, epoch)
            
            # Validate
            val_loss, val_mae = evaluate_network_sparse(model, device, val_loader, epoch)
            
            # Compute R² scores
            model.eval()
            with torch.no_grad():
                # R² for training set
                train_preds, train_targets = [], []
                for batch_graphs, batch_targets in train_loader:
                    batch_graphs = batch_graphs.to(device)
                    batch_x = batch_graphs.ndata['feat'].to(device)
                    batch_e = batch_graphs.edata['feat'].to(device)
                    batch_targets = batch_targets.to(device)
                    
                    try:
                        batch_pos_enc = batch_graphs.ndata['pos_enc'].to(device)
                        batch_scores = model.forward(batch_graphs, batch_x, batch_e, batch_pos_enc)
                    except:
                        batch_scores = model.forward(batch_graphs, batch_x, batch_e)
                    
                    train_preds.append(batch_scores)
                    train_targets.append(batch_targets)
                
                train_r2 = compute_r2(torch.cat(train_targets), torch.cat(train_preds))
                
                # R² for validation set
                val_preds, val_targets = [], []
                for batch_graphs, batch_targets in val_loader:
                    batch_graphs = batch_graphs.to(device)
                    batch_x = batch_graphs.ndata['feat'].to(device)
                    batch_e = batch_graphs.edata['feat'].to(device)
                    batch_targets = batch_targets.to(device)
                    
                    try:
                        batch_pos_enc = batch_graphs.ndata['pos_enc'].to(device)
                        batch_scores = model.forward(batch_graphs, batch_x, batch_e, batch_pos_enc)
                    except:
                        batch_scores = model.forward(batch_graphs, batch_x, batch_e)
                    
                    val_preds.append(batch_scores)
                    val_targets.append(batch_targets)
                
                val_r2 = compute_r2(torch.cat(val_targets), torch.cat(val_preds))
            
            epoch_train_losses.append(train_loss)
            epoch_val_losses.append(val_loss)
            epoch_train_mae.append(train_mae)
            epoch_val_mae.append(val_mae)
            epoch_train_r2.append(train_r2)
            epoch_val_r2.append(val_r2)
            
            scheduler.step(val_loss)
            
            # Save best model
            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_model_state = model.state_dict()
                torch.save(best_model_state, os.path.join(dirs['out_dir'], 'best_model.pth'))
            
            # Logging
            log_str = (f'Epoch {epoch:03d} | '
                      f'Train Loss: {train_loss:.4f} | '
                      f'Train MAE: {train_mae:.4f} | '
                      f'Train R2: {train_r2:.4f} | '
                      f'Val Loss: {val_loss:.4f} | '
                      f'Val MAE: {val_mae:.4f} | '
                      f'Val R2: {val_r2:.4f} | '
                      f'Time: {time.time() - epoch_start_time:.2f}s')
            print(log_str)
            log_file.write(log_str + '\n')
            
            # Log to wandb
            if use_wandb:
                try:
                    wandb.log({
                        'epoch': epoch,
                        'train_loss': train_loss,
                        'train_mae': train_mae,
                        'train_r2': train_r2,
                        'val_loss': val_loss,
                        'val_mae': val_mae,
                        'val_r2': val_r2,
                        'learning_rate': optimizer.param_groups[0]['lr'],
                        'epoch_time': time.time() - epoch_start_time
                    })
                except Exception as e:
                    print(f"Warning: Failed to log to wandb: {e}")
    
    # Test evaluation
    print("Evaluating on test set...")
    model.load_state_dict(best_model_state)
    test_loss, test_mae = evaluate_network_sparse(model, device, test_loader, -1)
    
    # Compute test R²
    model.eval()
    with torch.no_grad():
        test_preds, test_targets = [], []
        for batch_graphs, batch_targets in test_loader:
            batch_graphs = batch_graphs.to(device)
            batch_x = batch_graphs.ndata['feat'].to(device)
            batch_e = batch_graphs.edata['feat'].to(device)
            batch_targets = batch_targets.to(device)
            
            try:
                batch_pos_enc = batch_graphs.ndata['pos_enc'].to(device)
                batch_scores = model.forward(batch_graphs, batch_x, batch_e, batch_pos_enc)
            except:
                batch_scores = model.forward(batch_graphs, batch_x, batch_e)
            
            test_preds.append(batch_scores)
            test_targets.append(batch_targets)
        
        test_r2 = compute_r2(torch.cat(test_targets), torch.cat(test_preds))
    
    # Save results
    results = {
        'test_loss': test_loss,
        'test_mae': test_mae,
        'test_r2': test_r2,
        'best_val_mae': best_val_mae,
        'epoch_train_losses': epoch_train_losses,
        'epoch_val_losses': epoch_val_losses,
        'epoch_train_mae': epoch_train_mae,
        'epoch_val_mae': epoch_val_mae,
        'epoch_train_r2': epoch_train_r2,
        'epoch_val_r2': epoch_val_r2,
        'total_time': time.time() - start_time
    }
    
    torch.save(results, os.path.join(dirs['out_dir'], 'results.pth'))
    
    # Save final metrics
    with open(os.path.join(dirs['out_dir'], 'final_metrics.txt'), 'w') as f:
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test MAE: {test_mae:.4f}\n")
        f.write(f"Test R2: {test_r2:.4f}\n")
        f.write(f"Best Val MAE: {best_val_mae:.4f}\n")
        f.write(f"Total Training Time: {results['total_time']:.2f}s\n")
    
    # Log final metrics to wandb
    if use_wandb:
        try:
            wandb.log({
                'test_loss': test_loss,
                'test_mae': test_mae,
                'test_r2': test_r2,
                'best_val_mae': best_val_mae,
                'total_training_time': results['total_time']
            })
            wandb.finish()
        except Exception as e:
            print(f"Warning: Failed to finish wandb: {e}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='QM9Edge Graph Regression')
    parser.add_argument('--dataset', type=str, required=True, 
                       choices=['QM9Edge', 'QM9Edge_atom_only'],
                       help='Dataset to use')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to configuration file')
    parser.add_argument('--target_property', type=str, default='homo',
                       choices=['mu', 'alpha', 'homo', 'lumo', 'gap', 'r2', 'zpve', 'U0', 'U', 'H', 'G', 'Cv', 'U0_atom', 'U_atom', 'H_atom', 'G_atom', 'A', 'B', 'C'],
                       help='Target property to predict from QM9 dataset')
    parser.add_argument('--gpu_id', type=int, default=0,
                       help='GPU ID to use')
    parser.add_argument('--seed', type=int, default=41,
                       help='Random seed')
    parser.add_argument('--out_dir', type=str, default=None,
                       help='Output directory')
    parser.add_argument('--max_time', type=float, default=10,
                       help='Maximum training time in hours')
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config) as f:
        config = json.load(f)
    
    params = config['params']
    net_params = config['net_params']
    
    # Override parameters with arguments
    params['seed'] = args.seed
    if args.max_time is not None:
        params['max_time'] = args.max_time
    net_params['device'] = f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu'
    
    # Create output directory
    if args.out_dir is None:
        model_name = config['model']  # 从config顶层获取model名称
        dataset_name = args.dataset
        property_name = args.target_property
        out_dir = f'./out/QM9Edge_{dataset_name}_{property_name}_{model_name}_seed{args.seed}'
    else:
        out_dir = args.out_dir
    
    os.makedirs(out_dir, exist_ok=True)
    
    # Save configuration
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=4)
    
    print(f"Configuration saved to {out_dir}/config.json")
    
    # Load dataset with target property
    print(f"Loading {args.dataset} dataset for property {args.target_property}...")
    # Create dataset with target property
    from data.qm9edge import QM9EdgeDataset
    use_atom_only = args.dataset == 'QM9Edge_atom_only'
    dataset = QM9EdgeDataset('QM9Edge', use_atom_only=use_atom_only, target_property=args.target_property)
    
    # Update net_params with dataset-specific values
    net_params['num_atom_type'] = dataset.num_atom_type
    net_params['num_bond_type'] = dataset.num_bond_type
    net_params['n_classes'] = 1  # Regression
    
    # Create directories
    dirs = {'out_dir': out_dir}
    
    # Run training pipeline
    results = train_pipeline(dataset, params, net_params, dirs, config['model'])
    
    print(f"\nTraining completed!")
    print(f"Test MAE: {results['test_mae']:.4f}")
    print(f"Test R2: {results['test_r2']:.4f}")
    print(f"Results saved to: {out_dir}")


if __name__ == '__main__':
    import json
    main()