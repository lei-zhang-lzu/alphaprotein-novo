# AlphaProtein Novo 代码结构梳理

> 仓库：[`lei-zhang-lzu/alphaprotein-novo`](https://github.com/lei-zhang-lzu/alphaprotein-novo)（fork of [`google-deepmind/alphaprotein-novo`](https://github.com/google-deepmind/alphaprotein-novo)）  
> 默认分支：`main` · 包版本：`0.1.0` · 梳理基于当前工作区只读阅读（未改代码、未开 PR）

---

## 1. 项目是做什么的

**AlphaProtein Novo（AP Novo）** 是一套面向 **de novo 酶设计** 的生成式扩散流水线：在催化 motif（侧链/配体原子构象，通常对应过渡态或反应中间体）与配体上下文条件下，**同时生成蛋白质结构与序列**（motif scaffolding）。

端到端流程通常为四段：

1. **生成**（`run_generator.py`）：扩散模型共生成骨架 + 初始序列  
2. **序列再设计**（`run_ligandmpnn.py`，可选）：LigandMPNN 在固定骨架上优化序列  
3. **结构预测**（`run_alphafold.py`）：用 AlphaFold 3 / AF3-LA 对多反应态折叠  
4. **评估**（`evaluate_design.py`）：自洽性、motif/配体几何、置信度等指标  

总控脚本 `run_pipeline.py` 按 manifest 顺序调用上述阶段。论文：*[Designing enzymes for new-to-nature chemistry and non-natural substrates with AlphaProtein Novo](https://www.biorxiv.org/content/10.64898/2026.10.01.756017v1)*（bioRxiv 2026）。

**预训练权重不在本包内**，需从 Google Cloud Storage 单独下载（见下文「如何运行」）。

---

## 2. 顶层目录结构

```text
alphaprotein-novo/
├── README.md                 # 安装、manifest、示例活动、产物说明
├── pyproject.toml            # 包名 alphaprotein_novo；Python ≥3.12；setuptools src 布局
├── LICENSE / CONTRIBUTING.md
├── WEIGHTS_TERMS_OF_USE.md / WEIGHTS_PROHIBITED_USE_POLICY.md
├── OUTPUT_TERMS_OF_USE.md
│
├── run_pipeline.py           # 端到端编排（子进程调用各阶段）
├── run_generator.py          # Stage 1：扩散生成
├── run_ligandmpnn.py         # Stage 2：LigandMPNN 再序列化
├── run_alphafold.py          # Stage 3：AF3 / AF3-LA 折叠
├── evaluate_design.py        # Stage 4：评估与汇总
│
├── src/alphaprotein_novo/    # 可安装 Python 包（核心库）
│   ├── version.py
│   ├── constants/            # 原子/残基/配体/周期表/条款链接常量
│   ├── data/                 # manifest、motif 规格、特征、结构工具
│   ├── model/                # 去噪网络、采样、权重加载、配置与类型
│   └── metrics/              # 通用 + 酶类型专用评估指标
│
└── examples/                 # 论文相关示例 campaign（manifest + motif CIF）
    ├── kemp_eliminase/
    ├── serine_esterase/
    ├── dehp_esterase_denovo/
    ├── dehp_esterase_partial_diffusion/
    ├── carbene_transferase/
    ├── nitrene_transferase/
    ├── filter_designs.ipynb
    └── visualize_ligands.ipynb
```

说明：

- 根目录五个 `run_*.py` / `evaluate_design.py` 是**可执行入口**；可复用逻辑在 `src/alphaprotein_novo/`。
- `models/`（权重目录）默认期望在仓库根下（`./models/apnovo_generator`、`./models/af3_la`），**不随源码分发**。
- `examples/` 是论文设置的公开移植版；部分采样数/种子数相对原文已缩减以便可跑完。

---

## 3. 关键入口与流水线职责

### 3.1 `run_pipeline.py` — 总控

- 读取一份 JSON **design manifest**，按阶段以**子进程**调用：  
  `run_generator.py` →（可选）`run_ligandmpnn.py` → `run_alphafold.py` → `evaluate_design.py`。
- 子进程设计意图：阶段间释放 GPU 内存；LigandMPNN 可用独立解释器；各阶段可单独重跑。
- 输出按阶段分子目录：`01_generation` / `02_resequence` / `03_folded` / `04_eval`，另有 `pipeline_index.json`、`logs/`、`metadata/`。
- 常用控制：`--resume` / `--noresume`、`--from_stage`、`--only_stage`；多 GPU 时自动按可见设备分片生成与折叠。

### 3.2 `run_generator.py` — 扩散生成（核心模型）

典型路径：manifest → `MotifSpec` / 采样长度 → featurize 为 `DiffusionInput` → 加载 `ProteinDenoiser` → `sampling.sample` 反向扩散 → 写出 CIF/PDB、motif GT、FASTA、metadata。

关键依赖包内模块：`data.design_manifest`、`data.motif_spec`、`data.unindexed_motif`、`model.{config,denoiser,params,sampling,types}`。

### 3.3 `run_ligandmpnn.py` — 可选序列再设计

- 在主环境中编排，实际推理走 **LigandMPNN 专用 Python**（PyTorch 环境）。
- 通过 `--ligandmpnn_dir` / `--python_executable` 或环境变量 `LIGANDMPNN_DIR` / `LIGANDMPNN_PYTHON` 定位安装。
- 默认可启用固定残基侧链上下文（`use_side_chain_context`）；示例 manifest 里为对齐论文常设为 `false`，自用设计一般建议打开。

### 3.4 `run_alphafold.py` — 多状态结构预测

- 对生成或再序列化结构，按 manifest 中 `folding.states`（如 apo monomer、配体复合物、共价中间体等）跑 AlphaFold 3。
- 默认权重目录：`./models/af3_la`（**AF3 Leaving Atom**，更适合含 leaving atom 的共价中间体）；也可换用标准 AF3 权重。
- 默认 `--fix_standalone_glycans=true`。

### 3.5 `evaluate_design.py` — 指标与报告

- 输入折叠产物，输出每设计 `<prefix>_evaluation.json` 与活动级 `evaluation_summary.csv`。
- 通过 `evaluation.suite` 选择酶专用套件：`kemp_eliminase`、`serine_esterase`、`dehp_esterase`、`carbene_transfer`、`nitrene_transfer`。
- 通用指标包括自洽 RMSD/TM/lddt、motif 全原子 RMSD、口袋配体 RMSD、AF3 置信度（plddt/ptm/iptm）等。

---

## 4. 包内模块职责（`src/alphaprotein_novo/`）

### 4.1 `data/` — 设计问题描述与特征管线

| 模块 | 职责 |
| :--- | :--- |
| `design_manifest.py` | Manifest 的 Pydantic 模型：`settings` / `defaults` / `designs` / `resequence` / `folding` / `evaluation`；展开任务、解析元数据路径、GPU worker 生成 |
| `motif_spec.py` | 设计规格：`MotifSpec`、motif 字符串处理、固定残基/配体/tip-atom、unindexed、partial diffusion |
| `residue_mapping.py` | motif 串 ↔ 残基映射；可设计区段长度采样；`seq_length` 约束 |
| `unindexed_motif.py` | 无索引 motif：匹配、参考对齐、样本准备 |
| `structure_features.py` / `ligand_data.py` / `pipeline_utils.py` | CCD/配体特征、填充与链合并等 |
| `structure_utils.py` | Structure 构造、固定原子 mask、再序列化结构写出、条款页眉等 |
| `structure_prediction_spec.py` | 折叠状态规格（配体、键等）序列化 |

**Manifest 心智模型**：一份 JSON 描述整场 campaign；相对路径相对 **manifest 所在目录** 解析。权重路径、LigandMPNN 安装等「机器属性」优先用 CLI/环境变量，便于同一 manifest 在不同机器复用。

**`motif_str` 要点**（详见 README）：链用 `/` 分隔；蛋白链为 motif 段与可设计长度段（如 `5-10`）交替；配体链通常固定；可用 `|` 采样 motif 段顺序；可选 tip-atom（`motif_atoms`）、unindexed、partial diffusion。

### 4.2 `model/` — 扩散模型

| 模块 | 职责 |
| :--- | :--- |
| `types.py` | `Protein`、`DiffusionInput` / `DiffusionOutput`、`DenoiserOutput` 等容器 |
| `config.py` | 全局/采样/注意力/Transformer/去噪器等配置与工厂函数 |
| `modules.py` | Flax 原语：Linear、LayerNorm、Self/Cross-Attention、Transformer |
| `denoiser.py` | `Denoiser` / 条件嵌入（含 unindexed）；坐标增强与特征编码 |
| `sampling.py` | 时间步、结构 EDM 随机步、序列 mask 采样、`sample_trajectory` / `sample` |
| `params.py` | 读取与 AF3 同格式的 `.bin.zst`（可分片）Haiku 参数 |

### 4.3 `metrics/` — 评估

- **通用**：`alignment`、`distance_difference`、`geometry`、`structure_metrics`、`ligand_metrics`、`confidence_metrics`、`sterics`、`hbonds`、`dssp`、`sequence_metrics`、`multi_state_metrics`、`catalytic_motifs`
- **酶专用**：`kemp_metrics`、`serine_esterase_metrics`、`carbene_metrics`、`nitrene_metrics`

### 4.4 `constants/`

原子类型、残基名、配体常量、周期表、条款/仓库链接常量；供 data/model/metrics 共用。

---

## 5. 依赖与如何运行（摘自 README）

### 5.1 运行时依赖（`pyproject.toml`）

- **Python ≥ 3.12**
- 核心：`jax==0.10.2`（Linux 带 `jax[cuda12]`；Apple Silicon 可用 `jax-mps`）、`dm-haiku`、`flax`、`alphafold3`（git）、`rdkit`、`pydantic`、`tokamax`、`zstandard`、`absl-py`、`chex`、`numpy`、`scipy`、`tqdm` 等

推荐 **两个环境**：

1. **`alphaprotein_novo`（主环境）**：JAX — 生成、AF3 折叠、评估、pipeline  
2. **`ligandmpnn`（可选）**：PyTorch 3.11 — 仅 Stage 2

### 5.2 主环境安装摘要

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -U "jax[cuda12]>=0.4.30"   # 或 CPU 版 jax
uv pip install git+https://github.com/google-deepmind/alphafold3.git
uv pip install -e .
build_data   # 编译 AF3 的 ccd.pickle 等；必要时设置 LIBCIFPP_DATA_DIR
```

### 5.3 权重下载

```bash
mkdir -p models/apnovo_generator models/af3_la
wget -P models/apnovo_generator \
  https://storage.googleapis.com/alphaprotein_novo/generator.bin.zst
wget -P models/af3_la \
  https://storage.googleapis.com/alphafold3/af3_leaving_atom.bin.zst
```

（亦可用标准 `af3.bin.zst`，经 `--af3_model_dir` / `--model_dir` 指定。）

### 5.4 一键跑通（Quickstart）

```bash
python run_pipeline.py \
  --manifest=examples/kemp_eliminase/kemp_manifest.json \
  --output_dir=./kemp_campaign \
  --af3_model_dir=./models/af3_la \
  --ligandmpnn_dir=/path/to/LigandMPNN \
  --ligandmpnn_python="/path/to/ligandmpnn/.venv/bin/python"
```

快速验安装可用 `examples/kemp_eliminase/kemp_test_manifest.json`（采样步数大幅减少，**不追求设计质量**）。

### 5.5 示例 campaigns（`examples/`）

| 目录 | 场景要点 |
| :--- | :--- |
| `kemp_eliminase/` | Kemp 消除酶；另有 unindexed 与 test manifest |
| `serine_esterase/` | 4MU-Ac 丝氨酸酯酶；多反应态折叠 |
| `dehp_esterase_denovo/` | DEHPase 全新骨架 |
| `dehp_esterase_partial_diffusion/` | 从亲本设计 partial diffusion 多样化 |
| `carbene_transferase/` | 卡宾转移酶（血红素 + 产物态） |
| `nitrene_transferase/` | 氮宾/哌啶合成酶；多 heme 相关态 |

---

## 6. 注意点

1. **权重与条款分离**：源码 Apache-2.0；生成器权重、输出、AF3-LA 权重各有独立 Terms / Prohibited Use；使用前需合规阅读对应 Markdown。  
2. **双环境**：LigandMPNN 不能与主 JAX 环境混装指望；pipeline 通过另一解释器子进程调用。  
3. **AF3 数据**：安装后必须 `build_data`；缺 CCD 数据会导致配体解析失败。  
4. **路径语义**：manifest 内相对路径相对 manifest 目录；`model_dir` 等可用 CLI 覆盖以便共享 manifest。  
5. **Resume 默认开**：重复运行会跳过已完成设计；要全量重跑用 `--noresume`。  
6. **并行**：生成/折叠随 `CUDA_VISIBLE_DEVICES` 自动多卡；再序列化与评估偏 CPU 多进程；也可手动 `--worker_id` / `--num_workers` 跨节点分片。  
7. **Indexed vs Unindexed**：README 经验上 indexed 略优；unindexed  theoretically 更灵活。  
8. **Partial diffusion**：需同时给 `partial_diffusion_input_file` 与 `partial_diffusion_num_steps`；步数相对总 1000 步，影响与亲本的 TM 相似度。  
9. **示例 ≠ 论文全量**：公开示例为可完成时间做了缩减；侧链上下文等标志也可能与「论文精确复现」或「最佳实践」不一致，读 manifest 注释/README 提示。  
10. **非官方 Google 产品**；输出为理论建模预测，不适用于临床。

---

## 7. 阅读代码的推荐顺序

1. `README.md`（manifest 字段 + 产物布局）  
2. `run_pipeline.py`（阶段边界与目录约定）  
3. `data/design_manifest.py` + `data/motif_spec.py`（问题如何进入模型）  
4. `run_generator.py` → `model/sampling.py` + `model/denoiser.py`（生成主路径）  
5. `run_alphafold.py` / `evaluate_design.py` + 对应 `metrics/*`（下游与打分）  
6. 选一个 `examples/*/…_manifest.json` 对照字段走通端到端心智模型  

---

*本文档为只读结构梳理，不构成对上游 API 稳定性的保证；若上游更新，以仓库 README 与源码为准。*
