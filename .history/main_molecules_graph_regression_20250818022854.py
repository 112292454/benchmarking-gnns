




"""
    IMPORTING LIBS
"""
import dgl

import numpy as np
import os
import socket
import time
import random
import glob
import argparse, json
import pickle

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.optim as optim
from torch.utils.data import DataLoader

from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import wandb
from sklearn.metrics import r2_score

class DotDict(dict):
    def __init__(self, **kwds):
        self.update(kwds)
        self.__dict__ = self






"""
    IMPORTING CUSTOM MODULES/METHODS
"""
from nets.molecules_graph_regression.load_net import gnn_model # import all GNNS
from data.data import LoadData # import dataset




"""
    GPU Setup
"""
def gpu_setup(use_gpu, gpu_id):
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)  

    if torch.cuda.is_available() and use_gpu:
        print('cuda available with GPU:',torch.cuda.get_device_name(0))
        device = torch.device("cuda")
    else:
        print('cuda not available')
        device = torch.device("cpu")
    return device










"""
    VIEWING MODEL CONFIG AND PARAMS
"""
def view_model_param(MODEL_NAME, net_params):
    model = gnn_model(MODEL_NAME, net_params)
    total_param = 0
    print("MODEL DETAILS:\n")
    #print(model)
    for param in model.parameters():
        # print(param.data.size())
        total_param += np.prod(list(param.data.size()))
    print('MODEL/Total parameters:', MODEL_NAME, total_param)
    return total_param


"""
    UTILITY FUNCTIONS
"""
def compute_r2(y_true, y_pred):
    """Compute R² score"""
    y_true_np = y_true.cpu().numpy()
    y_pred_np = y_pred.cpu().numpy()
    return r2_score(y_true_np, y_pred_np)


"""
    TRAINING CODE
"""

def train_val_pipeline(MODEL_NAME, dataset, params, net_params, dirs):
    t0 = time.time()
    per_epoch_time = []
        
    DATASET_NAME = dataset.name
    
    if MODEL_NAME in ['GCN', 'GAT']:
        if net_params['self_loop']:
            print("[!] Adding graph self-loops for GCN/GAT models (central node trick).")
            dataset._add_self_loops()
            
    if MODEL_NAME in ['GatedGCN']:
        if net_params['pos_enc']:
            print("[!] Adding graph positional encoding.")
            dataset._add_positional_encodings(net_params['pos_enc_dim'])
            print('Time PE:',time.time()-t0)
        
    trainset, valset, testset = dataset.train, dataset.val, dataset.test
    # Extract run dirs early for potential file outputs
    root_log_dir, root_ckpt_dir, write_file_name, write_config_file = dirs
    device = net_params['device']

    # Optionally reduce labeled training data by ratio
    labeled_ratio = float(params.get('labeled_ratio', 1.0))
    label_split_seed = params.get('label_split_seed', None)
    label_indices_path = params.get('label_indices_path', None)
    selected_indices = None

    if labeled_ratio < 1.0:
        # Load precomputed indices if provided
        if label_indices_path is not None and os.path.isfile(label_indices_path):
            try:
                with open(label_indices_path, 'r') as fidx:
                    selected_indices = json.load(fidx)
                print(f"[I] Loaded labeled indices from {label_indices_path} (num={len(selected_indices)})")
            except Exception as e:
                print(f"[W] Could not read label_indices_path '{label_indices_path}': {e}. Will regenerate indices.")
                selected_indices = None

        # Generate indices if not loaded
        if selected_indices is None:
            import numpy as _np
            n_total = len(trainset)
            n_keep = max(1, int(round(n_total * labeled_ratio)))
            rng = _np.random.RandomState(label_split_seed) if label_split_seed is not None else _np.random
            all_idx = _np.arange(n_total)
            rng.shuffle(all_idx)
            selected_indices = _np.sort(all_idx[:n_keep]).tolist()
            print(f"[I] Using labeled_ratio={labeled_ratio:.3f}, seed={label_split_seed} -> labeled {n_keep}/{n_total}")

        # Subset the training set to labeled indices
        trainset = [trainset[i] for i in selected_indices]

        # Persist indices next to config for reproducibility if not provided
        if label_indices_path is None:
            indices_out = write_file_name + '_labeled_indices.json'
            try:
                with open(indices_out, 'w') as fidx_out:
                    json.dump(selected_indices, fidx_out)
                print(f"[I] Saved labeled indices to {indices_out}")
            except Exception as e:
                print(f"[W] Failed to save labeled indices: {e}")
        
    # Dirs and device already set above
    
    # Initialize wandb
    try:
        wandb.init(
            project="molecules-graph-regression",
            name=f"{MODEL_NAME}_{DATASET_NAME}_{params['seed']}",
            config={
                "model": MODEL_NAME,
                "dataset": DATASET_NAME,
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
                "max_time": params.get('max_time', 0)
            },
            mode="offline"  # 使用离线模式
        )
        use_wandb = True
        print("Wandb initialized successfully")
    except Exception as e:
        print(f"Warning: Failed to initialize wandb: {e}")
        use_wandb = False
    
    # Write the network and optimization hyper-parameters in folder config/
    with open(write_config_file + '.txt', 'w') as f:
        f.write("""Dataset: {},\nModel: {}\n\nparams={}\n\nnet_params={}\n\n\nTotal Parameters: {}\n\n"""                .format(DATASET_NAME, MODEL_NAME, params, net_params, net_params['total_param']))
        
    log_dir = os.path.join(root_log_dir, "RUN_" + str(0))
    writer = SummaryWriter(log_dir=log_dir)

    # setting seeds
    random.seed(params['seed'])
    np.random.seed(params['seed'])
    torch.manual_seed(params['seed'])
    if device.type == 'cuda':
        torch.cuda.manual_seed(params['seed'])
    
    print("Training Graphs: ", len(trainset))
    print("Validation Graphs: ", len(valset))
    print("Test Graphs: ", len(testset))

    model = gnn_model(MODEL_NAME, net_params)
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=params['init_lr'], weight_decay=params['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                     factor=params['lr_reduce_factor'],
                                                     patience=params['lr_schedule_patience'],
                                                     verbose=True)
    
    epoch_train_losses, epoch_val_losses = [], []
    epoch_train_MAEs, epoch_val_MAEs = [], []
    epoch_train_r2, epoch_val_r2 = [], []
    
    # Best model tracking
    best_val_mae = float('inf')
    best_model_state = None
    
    # batching exception for Diffpool
    drop_last = True if MODEL_NAME == 'DiffPool' else False
    
    if MODEL_NAME in ['RingGNN', '3WLGNN']:
        # import train functions specific for WLGNNs
        from train.train_molecules_graph_regression import train_epoch_dense as train_epoch, evaluate_network_dense as evaluate_network
        from functools import partial # util function to pass edge_feat to collate function

        train_loader = DataLoader(trainset, shuffle=True, collate_fn=partial(dataset.collate_dense_gnn, edge_feat=net_params['edge_feat']))
        val_loader = DataLoader(valset, shuffle=False, collate_fn=partial(dataset.collate_dense_gnn, edge_feat=net_params['edge_feat']))
        test_loader = DataLoader(testset, shuffle=False, collate_fn=partial(dataset.collate_dense_gnn, edge_feat=net_params['edge_feat']))
        
    else:
        # import train functions for all other GNNs
        from train.train_molecules_graph_regression import train_epoch_sparse as train_epoch, evaluate_network_sparse as evaluate_network
        
        train_loader = DataLoader(trainset, batch_size=params['batch_size'], shuffle=True, drop_last=drop_last, collate_fn=dataset.collate)
        val_loader = DataLoader(valset, batch_size=params['batch_size'], shuffle=False, drop_last=drop_last, collate_fn=dataset.collate)
        test_loader = DataLoader(testset, batch_size=params['batch_size'], shuffle=False, drop_last=drop_last, collate_fn=dataset.collate)
    
    # At any point you can hit Ctrl + C to break out of training early.
    try:
        with tqdm(range(params['epochs'])) as t:
            for epoch in t:

                t.set_description('Epoch %d' % epoch)

                start = time.time()

                if MODEL_NAME in ['RingGNN', '3WLGNN']: # since different batch training function for RingGNN
                    epoch_train_loss, epoch_train_mae, optimizer = train_epoch(model, optimizer, device, train_loader, epoch, params['batch_size'])
                else:   # for all other models common train function
                    epoch_train_loss, epoch_train_mae, optimizer = train_epoch(model, optimizer, device, train_loader, epoch)
                    
                epoch_val_loss, epoch_val_mae = evaluate_network(model, device, val_loader, epoch)
                _, epoch_test_mae = evaluate_network(model, device, test_loader, epoch)
                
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
                
                epoch_train_losses.append(epoch_train_loss)
                epoch_val_losses.append(epoch_val_loss)
                epoch_train_MAEs.append(epoch_train_mae)
                epoch_val_MAEs.append(epoch_val_mae)
                epoch_train_r2.append(train_r2)
                epoch_val_r2.append(val_r2)

                # Save best model
                if epoch_val_mae < best_val_mae:
                    best_val_mae = epoch_val_mae
                    best_model_state = model.state_dict()
                    # Save best model
                    ckpt_dir = os.path.join(root_ckpt_dir, "RUN_")
                    if not os.path.exists(ckpt_dir):
                        os.makedirs(ckpt_dir)
                    torch.save(best_model_state, '{}.pth'.format(ckpt_dir + "/best_model"))

                writer.add_scalar('train/_loss', epoch_train_loss, epoch)
                writer.add_scalar('val/_loss', epoch_val_loss, epoch)
                writer.add_scalar('train/_mae', epoch_train_mae, epoch)
                writer.add_scalar('val/_mae', epoch_val_mae, epoch)
                writer.add_scalar('test/_mae', epoch_test_mae, epoch)
                writer.add_scalar('train/_r2', train_r2, epoch)
                writer.add_scalar('val/_r2', val_r2, epoch)
                writer.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], epoch)

                # Log to wandb
                if use_wandb:
                    try:
                        wandb.log({
                            'epoch': epoch,
                            'train_loss': epoch_train_loss,
                            'train_mae': epoch_train_mae,
                            'train_r2': train_r2,
                            'val_loss': epoch_val_loss,
                            'val_mae': epoch_val_mae,
                            'val_r2': val_r2,
                            'test_mae': epoch_test_mae,
                            'learning_rate': optimizer.param_groups[0]['lr'],
                            'epoch_time': time.time() - start
                        })
                    except Exception as e:
                        print(f"Warning: Failed to log to wandb: {e}")
                        
                t.set_postfix(time=time.time()-start, lr=optimizer.param_groups[0]['lr'],
                              train_loss=epoch_train_loss, val_loss=epoch_val_loss,
                              train_MAE=epoch_train_mae, val_MAE=epoch_val_mae,
                              test_MAE=epoch_test_mae, train_R2=train_r2, val_R2=val_r2)


                per_epoch_time.append(time.time()-start)

                scheduler.step(epoch_val_loss)

                if optimizer.param_groups[0]['lr'] < params['min_lr']:
                    print("\n!! LR EQUAL TO MIN LR SET.")
                    break
                
                # Stop training after params['max_time'] hours
                if time.time()-t0 > params['max_time']*3600:
                    print('-' * 89)
                    print("Max_time for training elapsed {:.2f} hours, so stopping".format(params['max_time']))
                    break
                
    except KeyboardInterrupt:
        print('-' * 89)
        print('Exiting from training early because of KeyboardInterrupt')
    
    # Load best model for final evaluation
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("Loaded best model for final evaluation")
    
    # Final evaluation
    _, test_mae = evaluate_network(model, device, test_loader, epoch)
    _, train_mae = evaluate_network(model, device, train_loader, epoch)
    
    # Compute final R² scores
    model.eval()
    with torch.no_grad():
        # R² for test set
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
        
        # R² for final train set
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
    
    print("Test MAE: {:.4f}".format(test_mae))
    print("Train MAE: {:.4f}".format(train_mae))
    print("Test R²: {:.4f}".format(test_r2))
    print("Train R²: {:.4f}".format(train_r2))
    print("Best Val MAE: {:.4f}".format(best_val_mae))
    print("Convergence Time (Epochs): {:.4f}".format(epoch))
    print("TOTAL TIME TAKEN: {:.4f}s".format(time.time()-t0))
    print("AVG TIME PER EPOCH: {:.4f}s".format(np.mean(per_epoch_time)))

    writer.close()

    # Log final metrics to wandb
    if use_wandb:
        try:
            wandb.log({
                'test_loss': 0,  # We don't have test loss from evaluate_network
                'test_mae': test_mae,
                'test_r2': test_r2,
                'train_mae': train_mae,
                'train_r2': train_r2,
                'best_val_mae': best_val_mae,
                'total_training_time': time.time() - t0
            })
            wandb.finish()
        except Exception as e:
            print(f"Warning: Failed to finish wandb: {e}")

    # Save final results
    results = {
        'test_mae': test_mae,
        'train_mae': train_mae,
        'test_r2': test_r2,
        'train_r2': train_r2,
        'best_val_mae': best_val_mae,
        'epoch_train_losses': epoch_train_losses,
        'epoch_val_losses': epoch_val_losses,
        'epoch_train_mae': epoch_train_MAEs,
        'epoch_val_mae': epoch_val_MAEs,
        'epoch_train_r2': epoch_train_r2,
        'epoch_val_r2': epoch_val_r2,
        'total_time': time.time() - t0
    }
    
    # Save results to file
    results_file = os.path.join(os.path.dirname(write_file_name), 'results.pth')
    torch.save(results, results_file)
    
    # Save final metrics to text file
    with open(os.path.join(os.path.dirname(write_file_name), 'final_metrics.txt'), 'w') as f:
        f.write(f"Test MAE: {test_mae:.4f}\n")
        f.write(f"Train MAE: {train_mae:.4f}\n")
        f.write(f"Test R²: {test_r2:.4f}\n")
        f.write(f"Train R²: {train_r2:.4f}\n")
        f.write(f"Best Val MAE: {best_val_mae:.4f}\n")
        f.write(f"Total Training Time: {time.time() - t0:.2f}s\n")

    """
        Write the results in out_dir/results folder
    """
    with open(write_file_name + '.txt', 'w') as f:
        f.write("""Dataset: {},\nModel: {}\n\nparams={}\n\nnet_params={}\n\n{}\n\nTotal Parameters: {}\n\n
    FINAL RESULTS\nTEST MAE: {:.4f}\nTRAIN MAE: {:.4f}\nTEST R²: {:.4f}\nTRAIN R²: {:.4f}\nBEST VAL MAE: {:.4f}\n\n
    Convergence Time (Epochs): {:.4f}\nTotal Time Taken: {:.4f} hrs\nAverage Time Per Epoch: {:.4f} s\n\n\n"""\
          .format(DATASET_NAME, MODEL_NAME, params, net_params, model, net_params['total_param'],
                  test_mae, train_mae, test_r2, train_r2, best_val_mae, epoch, (time.time()-t0)/3600, np.mean(per_epoch_time)))
        




def main():    
    """
        USER CONTROLS
    """
    
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', help="Please give a config.json file with training/model/data/param details")
    parser.add_argument('--gpu_id', help="Please give a value for gpu id")
    parser.add_argument('--model', help="Please give a value for model name")
    parser.add_argument('--dataset', help="Please give a value for dataset name")
    parser.add_argument('--out_dir', help="Please give a value for out_dir")
    parser.add_argument('--seed', help="Please give a value for seed")
    parser.add_argument('--epochs', help="Please give a value for epochs")
    parser.add_argument('--batch_size', help="Please give a value for batch_size")
    parser.add_argument('--init_lr', help="Please give a value for init_lr")
    parser.add_argument('--lr_reduce_factor', help="Please give a value for lr_reduce_factor")
    parser.add_argument('--lr_schedule_patience', help="Please give a value for lr_schedule_patience")
    parser.add_argument('--min_lr', help="Please give a value for min_lr")
    parser.add_argument('--weight_decay', help="Please give a value for weight_decay")
    parser.add_argument('--print_epoch_interval', help="Please give a value for print_epoch_interval")    
    parser.add_argument('--L', help="Please give a value for L")
    parser.add_argument('--hidden_dim', help="Please give a value for hidden_dim")
    parser.add_argument('--out_dim', help="Please give a value for out_dim")
    parser.add_argument('--residual', help="Please give a value for residual")
    parser.add_argument('--edge_feat', help="Please give a value for edge_feat")
    parser.add_argument('--readout', help="Please give a value for readout")
    parser.add_argument('--kernel', help="Please give a value for kernel")
    parser.add_argument('--n_heads', help="Please give a value for n_heads")
    parser.add_argument('--gated', help="Please give a value for gated")
    parser.add_argument('--in_feat_dropout', help="Please give a value for in_feat_dropout")
    parser.add_argument('--dropout', help="Please give a value for dropout")
    parser.add_argument('--layer_norm', help="Please give a value for layer_norm")
    parser.add_argument('--batch_norm', help="Please give a value for batch_norm")
    parser.add_argument('--sage_aggregator', help="Please give a value for sage_aggregator")
    parser.add_argument('--data_mode', help="Please give a value for data_mode")
    parser.add_argument('--num_pool', help="Please give a value for num_pool")
    parser.add_argument('--gnn_per_block', help="Please give a value for gnn_per_block")
    parser.add_argument('--embedding_dim', help="Please give a value for embedding_dim")
    parser.add_argument('--pool_ratio', help="Please give a value for pool_ratio")
    parser.add_argument('--linkpred', help="Please give a value for linkpred")
    parser.add_argument('--cat', help="Please give a value for cat")
    parser.add_argument('--self_loop', help="Please give a value for self_loop")
    parser.add_argument('--max_time', help="Please give a value for max_time")
    parser.add_argument('--pos_enc_dim', help="Please give a value for pos_enc_dim")
    parser.add_argument('--pos_enc', help="Please give a value for pos_enc")
    # Labeled training subset controls
    parser.add_argument('--labeled_ratio', type=float, default=1.0, help='Fraction of labeled training data to use (0,1]')
    parser.add_argument('--label_split_seed', type=int, default=None, help='Seed for selecting labeled subset')
    parser.add_argument('--label_indices_path', type=str, default=None, help='Path to JSON file with labeled indices (optional)')
    # QM9 specific parameters
    parser.add_argument('--target_property', type=str, default='homo',
                       choices=['mu', 'alpha', 'homo', 'lumo', 'gap', 'r2', 'zpve', 'U0', 'U', 'H', 'G', 'Cv', 'U0_atom', 'U_atom', 'H_atom', 'G_atom', 'A', 'B', 'C'],
                       help='Target property to predict from QM9 dataset')
    parser.add_argument('--use_atom_only', action='store_true',
                       help='Use atom-only features for QM9 dataset')
    args = parser.parse_args()
    with open(args.config) as f:
        config = json.load(f)
        
    # device
    if args.gpu_id is not None:
        config['gpu']['id'] = int(args.gpu_id)
        config['gpu']['use'] = True
    device = gpu_setup(config['gpu']['use'], config['gpu']['id'])
    # model, dataset, out_dir
    if args.model is not None:
        MODEL_NAME = args.model
    else:
        MODEL_NAME = config['model']
    if args.dataset is not None:
        DATASET_NAME = args.dataset
    else:
        DATASET_NAME = config['dataset']
    
    # Load dataset with QM9 support
    if DATASET_NAME in ['QM9', 'QM9Edge', 'QM9Edge_atom_only']:
        try:
            from data.qm9edge import QM9EdgeDataset
            use_atom_only = args.use_atom_only or DATASET_NAME == 'QM9Edge_atom_only'
            target_property = args.target_property
            print(f"Loading QM9 dataset for property {target_property} (atom_only: {use_atom_only})...")
            dataset = QM9EdgeDataset('QM9Edge', use_atom_only=use_atom_only, target_property=target_property)
        except ImportError:
            print("Warning: QM9EdgeDataset not found, falling back to LoadData")
            dataset = LoadData(DATASET_NAME)
    else:
        dataset = LoadData(DATASET_NAME)
    if args.out_dir is not None:
        out_dir = args.out_dir
    else:
        out_dir = config['out_dir']
    # parameters
    params = config['params']
    if args.seed is not None:
        params['seed'] = int(args.seed)
    if args.epochs is not None:
        params['epochs'] = int(args.epochs)
    if args.batch_size is not None:
        params['batch_size'] = int(args.batch_size)
    if args.init_lr is not None:
        params['init_lr'] = float(args.init_lr)
    if args.lr_reduce_factor is not None:
        params['lr_reduce_factor'] = float(args.lr_reduce_factor)
    if args.lr_schedule_patience is not None:
        params['lr_schedule_patience'] = int(args.lr_schedule_patience)
    if args.min_lr is not None:
        params['min_lr'] = float(args.min_lr)
    if args.weight_decay is not None:
        params['weight_decay'] = float(args.weight_decay)
    if args.print_epoch_interval is not None:
        params['print_epoch_interval'] = int(args.print_epoch_interval)
    if args.max_time is not None:
        params['max_time'] = float(args.max_time)
    # inject labeled subset controls
    if args.labeled_ratio is not None:
        params['labeled_ratio'] = float(args.labeled_ratio)
    if args.label_split_seed is not None:
        params['label_split_seed'] = int(args.label_split_seed)
    if args.label_indices_path is not None:
        params['label_indices_path'] = str(args.label_indices_path)
    # network parameters
    net_params = config['net_params']
    net_params['device'] = device
    net_params['gpu_id'] = config['gpu']['id']
    net_params['batch_size'] = params['batch_size']
    if args.L is not None:
        net_params['L'] = int(args.L)
    if args.hidden_dim is not None:
        net_params['hidden_dim'] = int(args.hidden_dim)
    if args.out_dim is not None:
        net_params['out_dim'] = int(args.out_dim)   
    if args.residual is not None:
        net_params['residual'] = True if args.residual=='True' else False
    if args.edge_feat is not None:
        net_params['edge_feat'] = True if args.edge_feat=='True' else False
    if args.readout is not None:
        net_params['readout'] = args.readout
    if args.kernel is not None:
        net_params['kernel'] = int(args.kernel)
    if args.n_heads is not None:
        net_params['n_heads'] = int(args.n_heads)
    if args.gated is not None:
        net_params['gated'] = True if args.gated=='True' else False
    if args.in_feat_dropout is not None:
        net_params['in_feat_dropout'] = float(args.in_feat_dropout)
    if args.dropout is not None:
        net_params['dropout'] = float(args.dropout)
    if args.layer_norm is not None:
        net_params['layer_norm'] = True if args.layer_norm=='True' else False
    if args.batch_norm is not None:
        net_params['batch_norm'] = True if args.batch_norm=='True' else False
    if args.sage_aggregator is not None:
        net_params['sage_aggregator'] = args.sage_aggregator
    if args.data_mode is not None:
        net_params['data_mode'] = args.data_mode
    if args.num_pool is not None:
        net_params['num_pool'] = int(args.num_pool)
    if args.gnn_per_block is not None:
        net_params['gnn_per_block'] = int(args.gnn_per_block)
    if args.embedding_dim is not None:
        net_params['embedding_dim'] = int(args.embedding_dim)
    if args.pool_ratio is not None:
        net_params['pool_ratio'] = float(args.pool_ratio)
    if args.linkpred is not None:
        net_params['linkpred'] = True if args.linkpred=='True' else False
    if args.cat is not None:
        net_params['cat'] = True if args.cat=='True' else False
    if args.self_loop is not None:
        net_params['self_loop'] = True if args.self_loop=='True' else False
    if args.pos_enc is not None:
        net_params['pos_enc'] = True if args.pos_enc=='True' else False
    if args.pos_enc_dim is not None:
        net_params['pos_enc_dim'] = int(args.pos_enc_dim)
        
    
    # ZINC
    net_params['num_atom_type'] = dataset.num_atom_type
    net_params['num_bond_type'] = dataset.num_bond_type
    
    # Set n_classes for regression
    net_params['n_classes'] = 1

    
    if MODEL_NAME == 'DiffPool':
        # calculate assignment dimension: pool_ratio * largest graph's maximum number of nodes in the dataset
        num_nodes = [dataset.train[i][0].number_of_nodes() for i in range(len(dataset.train))]
        max_num_node = max(num_nodes)
        net_params['assign_dim'] = int(max_num_node * net_params['pool_ratio']) * net_params['batch_size']
        
    if MODEL_NAME == 'RingGNN':
        num_nodes = [dataset.train[i][0].number_of_nodes() for i in range(len(dataset.train))]
        net_params['avg_node_num'] = int(np.ceil(np.mean(num_nodes)))
    
    ratio_tag = f"_ratio{params.get('labeled_ratio', 1.0):.3f}"
    root_log_dir = out_dir + 'logs/' + MODEL_NAME + "_" + DATASET_NAME + ratio_tag + "_GPU" + str(config['gpu']['id']) + "_" + time.strftime('%Hh%Mm%Ss_on_%b_%d_%Y')
    root_ckpt_dir = out_dir + 'checkpoints/' + MODEL_NAME + "_" + DATASET_NAME + ratio_tag + "_GPU" + str(config['gpu']['id']) + "_" + time.strftime('%Hh%Mm%Ss_on_%b_%d_%Y')
    write_file_name = out_dir + 'results/result_' + MODEL_NAME + "_" + DATASET_NAME + ratio_tag + "_GPU" + str(config['gpu']['id']) + "_" + time.strftime('%Hh%Mm%Ss_on_%b_%d_%Y')
    write_config_file = out_dir + 'configs/config_' + MODEL_NAME + "_" + DATASET_NAME + ratio_tag + "_GPU" + str(config['gpu']['id']) + "_" + time.strftime('%Hh%Mm%Ss_on_%b_%d_%Y')
    dirs = root_log_dir, root_ckpt_dir, write_file_name, write_config_file

    if not os.path.exists(out_dir + 'results'):
        os.makedirs(out_dir + 'results')
        
    if not os.path.exists(out_dir + 'configs'):
        os.makedirs(out_dir + 'configs')

    net_params['total_param'] = view_model_param(MODEL_NAME, net_params)
    train_val_pipeline(MODEL_NAME, dataset, params, net_params, dirs)

    
    
    
    
    
    
    
if __name__ == '__main__':
    main()    
















