#!/usr/bin/env python3
"""
检查ASQOL数据集格式
"""

import pickle
import numpy as np

def check_asqol_data():
    """检查ASQOL数据集格式"""
    
    # 加载数据
    print("=== 加载ASQOL数据集 ===")
    
    # 加载字典
    try:
        with open('asqol_graph_raw/atom_dict.pickle', 'rb') as f:
            atom_dict = pickle.load(f)
        print("原子字典:", atom_dict)
        print("原子字典类型:", type(atom_dict))
    except Exception as e:
        print("加载原子字典失败:", e)
    
    try:
        with open('asqol_graph_raw/bond_dict.pickle', 'rb') as f:
            bond_dict = pickle.load(f)
        print("键字典:", bond_dict)
        print("键字典类型:", type(bond_dict))
    except Exception as e:
        print("加载键字典失败:", e)
    
    # 加载训练数据
    try:
        with open('asqol_graph_raw/train.pickle', 'rb') as f:
            train_data = pickle.load(f)
        print(f"训练数据长度: {len(train_data)}")
        print(f"训练数据类型: {type(train_data)}")
        
        if len(train_data) > 0:
            sample = train_data[0]
            print(f"第一个样本类型: {type(sample)}")
            print(f"第一个样本内容: {sample}")
            
            if isinstance(sample, tuple):
                print(f"样本元组长度: {len(sample)}")
                for i, item in enumerate(sample):
                    print(f"  项目{i}: 类型={type(item)}, 形状={getattr(item, 'shape', 'N/A')}")
                    if isinstance(item, np.ndarray):
                        print(f"    数组内容: {item}")
    except Exception as e:
        print("加载训练数据失败:", e)

if __name__ == "__main__":
    check_asqol_data() 