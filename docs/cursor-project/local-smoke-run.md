# AlphaProtein Novo：本地最小跑通清单

目标：在 **DESKTOP-QOTHJMN** 已有的 fork 上验安装，并用最小 manifest 跑通 pipeline（**不追求设计质量**）。

## 本机现状（已确认，勿重复）

| 项 | 值 |
| :--- | :--- |
| 机器 | `DESKTOP-QOTHJMN` |
| Fork 目录（Windows） | `F:\cursor_project\cursor_project\deepmind\alphaprotein-novo` |
| Fork 目录（WSL） | `/mnt/f/cursor_project/cursor_project/deepmind/alphaprotein-novo` |
| 远程 | `https://github.com/lei-zhang-lzu/alphaprotein-novo.git` |
| 分支 | `main`，与 `origin/main` 一致（`e7ce276`） |
| AP Novo 权重 | `models/apnovo_generator/generator.bin.zst`（已有） |
| AF3-LA 权重 | `models/af3_la/af3_leaving_atom.bin.zst`（已有） |
| GPU | RTX 5080，约 16 GB；有其它进程时可占约 1.8 GB |

**禁止**：再 `git clone` 覆盖该目录；自动杀掉本机 Windows ComfyUI（VRAM 不够时**仅用户手动**决定）。

官方栈面向 **Linux + CUDA**。在 Windows 上请优先用 **WSL2 Ubuntu** 进入上述 WSL 路径执行。

---

## 1. 进入目录并检查 GPU

```bash
cd /mnt/f/cursor_project/cursor_project/deepmind/alphaprotein-novo
git status -sb
git log -1 --oneline
nvidia-smi
ls -lh models/apnovo_generator/generator.bin.zst models/af3_la/af3_leaving_atom.bin.zst
```

## 2. 主环境（若尚未建好）

```bash
# 如无 uv：curl -LsSf https://astral.sh/uv/install.sh | sh && source "$HOME/.local/bin/env"

uv venv --python 3.12 .venv
source .venv/bin/activate

uv pip install -U "jax[cuda12]>=0.4.30"
python -c "import jax; print(jax.__version__, jax.devices())"   # 须见 cuda / GpuDevice

uv pip install git+https://github.com/google-deepmind/alphafold3.git
uv pip install -e .
build_data   # 缺 components.cif 时：export LIBCIFPP_DATA_DIR=...
```

权重已在本地，**跳过下载**。

## 3. 最小 manifest（跳过 LigandMPNN）

仓库内 `examples/kemp_eliminase/kemp_test_manifest.json` 默认开启 resequence。冒烟用无再序列化版本：

- 若本分支已包含：`examples/kemp_eliminase/kemp_test_noreseq_manifest.json` → 直接用
- 若没有：自行创建该文件，内容如下：

```json
{
  "defaults": {
    "num_designs": 2,
    "seed_start": 0,
    "num_sampling_steps": 50
  },
  "designs": [
    {
      "name": "kemp_eliminase",
      "output_prefix": "kemp",
      "description": "Kemp eliminase smoke test without LigandMPNN",
      "input_file": "set1_tsa_top20_E_S_X_tsa-310.cif",
      "motif_str": "A1,A2|10-100,{},2-80,{},10-100/B1",
      "motif_atoms": "A1:OE2,OE1,CD,CG A2:OG,CB,CA",
      "seq_length": "120-160",
      "is_author_naming": false
    }
  ],
  "resequence": {
    "enabled": false
  },
  "folding": {
    "inputs": ["generated"],
    "seeds": [230],
    "states": [
      {"name": "monomer", "ligands": []},
      {"name": "complex", "ligands": [{"id": "B", "ccd_code": "6NT"}]}
    ]
  },
  "evaluation": {
    "suite": "kemp_eliminase"
  }
}
```

## 4. 冒烟命令

```bash
source .venv/bin/activate
python run_pipeline.py \
  --manifest=examples/kemp_eliminase/kemp_test_noreseq_manifest.json \
  --output_dir=./kemp_smoke \
  --af3_model_dir=./models/af3_la \
  --apn_model_dir=./models/apnovo_generator
```

成功标志：

- `kemp_smoke/01_generation/` 有 `kemp_*.cif` / `.fa`
- `kemp_smoke/03_folded/` 有折叠 CIF 与 confidence JSON
- `kemp_smoke/04_eval/` 有评估产出
- `pipeline_index.json`、`logs/*.log` 无阶段失败

## 5. 失败时优先看

| 现象 | 排查 |
| :--- | :--- |
| WSL 内 `nvidia-smi` 失败 | Windows NVIDIA 驱动 / CUDA on WSL |
| JAX 只有 CPU | 重装 `jax[cuda12]`，核对 CUDA |
| 配体解析失败 | `build_data`、`LIBCIFPP_DATA_DIR` |
| 找不到权重 | 确认在 fork 根目录；`--apn_model_dir` / `--af3_model_dir` |
| VRAM OOM | **用户手动**腾出 5080；或减 `num_designs` |
| 跳过已完成 | 默认 `--resume`；全量 `--noresume` |

## 6. 相关文档

- 结构梳理（Project store）：`alphaprotein-novo-structure.md`
- 本清单与 `project-context.md` 也会落在 fork 的 `docs/cursor-project/`（经对应分支拉取）

条款与完整 README 仍以仓库根目录为准。
