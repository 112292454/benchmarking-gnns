# 新增数据集工作流（统一离线划分版）

本指南给出在本基准框架中新增任意图数据集（优先支持图分类/图回归）的标准流程。我们采用“离线划分（预先生成 train/val/test 并直接保存）”作为统一做法，避免运行期划分差异，提升可复现性与简单性。

## 一、目标与基本约定
- 统一入口：在 `data/data.py::LoadData(DATASET_NAME)` 注册数据集名与类。
- 统一图字段（按任务管线区分）：
  - 图分类/通用图任务（如 `main_superpixels_graph_classification.py`）：
    - 必需：`g.ndata['feat']`、`g.edata['feat']` 建议为 `FloatTensor` 连续特征；若无边特征可填充占位（标量/与节点维一致）。
  - 分子图回归管线（`main_molecules_graph_regression.py` 对应 `nets/molecules_graph_regression`）：
    - 必需：`g.ndata['feat']`、`g.edata['feat']` 为离散类别“索引”（`LongTensor`），分别在 `[0, num_atom_type-1]`、`[0, num_bond_type-1]`；并在数据集对象上提供 `num_atom_type/num_bond_type`。
  - 可选：`g.ndata['pos_enc']`（若配置启用位置编码时使用）。
- 统一批处理：数据集类需实现 `collate(samples)`，返回 `(batched_graph, labels)`。
  - 分类任务：`labels` 为 `LongTensor`（形如 `[B]` 或 `[B,1]`）。
  - 回归任务：`labels` 为 `FloatTensor`（形如 `[B]` 或 `[B,1]`）。
- 存储形式（离线）：将 `train/val/test` 三个子集与必要元信息打包保存为单个 `pkl` 文件，加载即用。

## 二、目录与文件组织
- 代码文件：`data/<your_dataset>.py`（实现数据集类）。
- 数据文件：`data/<subdir>/<NAME>.pkl`（建议独立子目录）。
- 配置文件：`configs/<NAME>_<task>_<model>_<tag>.json`（拷贝同任务现有模板修改）。

## 三、最小数据集类模板（离线划分）
```python
# data/<your_dataset>.py
import os, pickle, torch, dgl
from torch.utils.data import Dataset

class NewDataset(Dataset):
    def __init__(self, name='NEW_DATA'):
        self.name = name
        data_path = os.path.join('data', '<subdir>', f'{name}.pkl')
        with open(data_path, 'rb') as f:
            obj = pickle.load(f)
        # 约定前3项为三分数据（可为元组/列表，元素为 (graph, label)）
        self.train, self.val, self.test = obj[0], obj[1], obj[2]

    def collate(self, samples):
        graphs, labels = map(list, zip(*samples))
        # 分类: labels = torch.tensor(labels).long()
        # 回归: labels = torch.tensor(labels).float()
        labels = torch.tensor(labels)
        batched = dgl.batch(graphs)
        return batched, labels
```
> 注意：构图时务必设置 `g.ndata['feat']` 与 `g.edata['feat']`。若原始数据无边特征，可用 `torch.ones(num_edges, 1)` 或 `torch.zeros(num_edges, 1)` 作为占位。

## 四、离线打包建议
- 将原始图数据转换为 `(dgl_graph, label)` 列表，按比例切分为 `train/val/test`，再 `pickle.dump([train, val, test, ...], f)`。
- 对于分类：标签统一为 `int`（0..C-1）。
- 对于回归：标签统一为 `float`。

## 五、在 LoadData 注册
在 `data/data.py::LoadData()` 中添加：
```python
# data/data.py
if DATASET_NAME == 'NEW_DATA':
    from data.<your_dataset> import NewDataset
    return NewDataset(DATASET_NAME)
```

## 六、选择训练脚本（无需新增顶层脚本）
- 图分类（单一离线划分）：
  - 使用 `main_superpixels_graph_classification.py`
  - 要求：数据集类提供 `train/val/test`，`collate()` 返回 `(batched_graph, labels)`；无需 `dataset.all`。
- 图回归（单一离线划分）：
  - 使用 `main_molecules_graph_regression.py`
  - 要求：同上；此外该脚本会读取 `dataset.num_atom_type` 与 `dataset.num_bond_type` 注入模型。该管线下的大多数模型使用 `nn.Embedding`，因此期望节点/边特征为“索引”（`LongTensor`），不是 one-hot 连续向量。
  - 若你的回归数据是连续特征，请参考“十、分子图回归管线的输入约定与适配策略”。
- 可选（10 折图分类需求时）：
  - 使用 `main_TUs_graph_classification.py`，需提供 `dataset.all` 与 `get_all_split_idx` 生成 10 折索引（参考 `data/TUs.py`）。若不需要 K 折，建议使用上面的单一离线划分方案。

## 七、配置与运行示例
- 图分类（例如 GatedGCN）：
```bash
python main_superpixels_graph_classification.py \
  --config configs/NEW_DATA_graph_classification_GatedGCN_100k.json \
  --dataset NEW_DATA \
  --model GatedGCN \
  --gpu_id 0 \
  --seed 41
```
- 图回归（例如 GatedGCN）：
```bash
python main_molecules_graph_regression.py \
  --config configs/NEW_DATA_graph_regression_GatedGCN_100k.json \
  --dataset NEW_DATA \
  --model GatedGCN \
  --gpu_id 0 \
  --seed 41
```
> 提示：如需位置编码或自环，可通过配置文件/命令行打开；训练循环内部已做兼容（若字段不存在会自动跳过）。

## 八、常见易错点与规避
- 特征类型：
  - 图分类/通用：`FloatTensor` 连续特征最通用；离散特征可预先 one-hot 后作为 float。
  - 分子回归管线：必须是离散“索引”（`LongTensor`），不要传 one-hot，否则与 `nn.Embedding` 不匹配。
- 边特征缺失：请补占位特征，否则部分模型（GatedGCN/MoNet/GAT）会报错。
- 形状不一致：分类任务标签应为 `LongTensor`；回归为 `FloatTensor`；确保与损失函数一致。
- DGL 版本差异：若实现位置编码，参考 `data/molecules.py` 中对邻接 API 的多版本兼容写法。

## 九、扩展（需要再现 TU/CSL 风格 K 折）
- 实现 `get_all_split_idx(dataset)` 将索引持久化到 `data/<NAME>/<NAME>_{train,val,test}.index`，并令数据集暴露 `dataset.all` 以及 `dataset.train/val/test` 的多个折版本（参考 `data/TUs.py`、`data/CSL.py`）。

---
以上流程为新增数据集的标准化方案。若你的新数据集来自分子、推荐、电商、IMDB 等领域，只要满足接口与字段约定，即可直接复用上述训练脚本完成图分类/图回归训练。

## 十、分子图回归管线的输入约定与适配策略

- 默认输入约定（索引 + Embedding）：
  - 节点特征：`LongTensor`，形如 `[num_nodes]`（或 `[num_nodes, 1]`），取值范围 `[0, num_atom_type-1]`。
  - 边特征：`LongTensor`，形如 `[num_edges]`（或 `[num_edges, 1]`），取值范围 `[0, num_bond_type-1]`。
  - 数据集需提供：`num_atom_type`、`num_bond_type` 两个元字段。
  - 模型内部使用 `nn.Embedding`，例如（以 GAT 为例）：
```
        self.embedding_h = nn.Embedding(num_atom_type, hidden_dim*num_heads)
```
  - 因此“不要传 one-hot FloatTensor”。

- 连续特征数据的两种接入方式：
  - 方式A（数据侧）：将连续特征离散化/分桶，映射为类别索引；设置正确的 `num_atom_type/num_bond_type`。
  - 方式B（模型侧）：为分子回归模型增加“连续输入分支”，当提供 `in_dim/in_dim_edge` 时走 `nn.Linear` 投影，否则走 Embedding（需要在 `nets/molecules_graph_regression` 下做小改动）。

- 与图分类管线的差异：
  - 图分类脚本会直接从样本图推断 `in_dim/in_dim_edge` 并吃 `FloatTensor` 连续特征；而分子回归脚本固定回归输出为 1，并依赖 `num_atom_type/num_bond_type` 进行 Embedding 初始化。
