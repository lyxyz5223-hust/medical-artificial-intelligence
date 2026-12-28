# 基于 PTB-XL 的 ECG 五类诊断超类多标签分类

课程作业实现。任务书见 `_assignment.txt`，方案设计见 `docs/设计方案.md`。本仓库包含完整可复现代码、五组对比实验、评估指标、错误分析与图表产物。

---

## 1. 任务与标签定义

对每条 12 导联 10 s 心电图，独立预测 5 个诊断超类是否存在（多标签，非互斥）。

**标签顺序由 `src/labels.py: LABEL_ORDER` 唯一定义，全项目（数据、指标、图表、报告、PPT）均从此处导入，不得在别处重新声明：**

```python
LABEL_ORDER = ("NORM", "MI", "STTC", "CD", "HYP")
```

| 标签 | 含义 |
|---|---|
| NORM | 正常心电图 (Normal ECG) |
| MI | 心肌梗死 (Myocardial Infarction) |
| STTC | ST/T 改变 (ST-T Change) |
| CD | 传导异常 (Conduction Disturbance) |
| HYP | 肥厚相关异常 (Hypertrophy) |

**映射规则**（`src/labels.py: build_code_to_class`）：读 `ptbxl_database.csv` 的 `scp_codes`（字典字面量文本），用 `scp_statements.csv` 中 `diagnostic == 1` 的行（共 44 条）把 SCP 代码映射到 `diagnostic_class`。多码同类取 **OR**（`codes_to_multihot`），不做计数。

两个实现选择，均可在代码中追溯：

- **丢弃 411 条无诊断码记录**（`drop_unlabelled=True`，默认）。这些记录的 SCP 码全为节律/形态描述（如 `SR`），保留会等价于「五类全阴性」，等于注入标签噪声。`python -m src.eda --keep-unlabelled` 可复现保留版本。
- **`NORM` 与其他类互斥性不由规则强制**。数据中确实存在 `NORM` 与异常类共存的记录（由 SCP 码本身决定），代码不额外修正，报告中作为标签噪声讨论。

---

## 2. 环境

实测环境（`outputs/logs/*_env.json` 由训练脚本自动记录）：

| 项目 | 值 |
|---|---|
| Python | 3.12.3 |
| 操作系统 | Windows 11 (10.0.26200) |
| CPU | Intel64 Family 6 Model 170 Stepping 4 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU（1 卡） |
| CUDA | 12.1 |
| PyTorch | 2.5.1 |
| NumPy / pandas | 2.0.2 / 3.0.3 |
| scikit-learn | 1.10.0 |
| wfdb | 6.3.0 |
| matplotlib | 3.10.5 |
| PyYAML | 6.0.2 |

依赖清单（`requirements.txt`）：

```
torch==2.5.1
numpy==2.0.2
pandas==3.0.3
scikit-learn==1.10.0
scipy==1.18.1
wfdb==6.3.0
matplotlib==3.10.5
PyYAML==6.0.2
pytest==9.2.0
```

安装：

```bash
pip install -r requirements.txt
```

> `wfdb` 仅在 `src/data.py: read_record` 的兜底路径和单元测试的参照实现中使用；主读取路径是直接解析 `.dat`（见 §5）。

---

## 3. 数据准备

数据不入库、不随提交打包（任务书明确禁止）。下载 PTB-XL v1.0.3 后，目录应为：

```
data/ptb_xl_1.0.3/
├── ptbxl_database.csv      # 21,799 行 × 27 列，index = ecg_id
├── scp_statements.csv      # 71 行 × 12 列，index = SCP 代码
├── RECORDS
└── records100/             # 100 Hz 波形，按 5 位前缀分目录
    └── 00000/00001_lr.hea + 00001_lr.dat
```

- 官方页：<https://physionet.org/content/ptb-xl/1.0.3/>，许可 ODC-BY 1.0。
- 整包下载：<https://physionet.org/static/published-projects/ptb-xl/ptb-xl-1.0.3.zip>（1.84 GB）。`scripts/download_data.py` 支持断点续传，仅解压 `records100/` 与两张元数据表。
- 使用 `records100/`（100 Hz、10 s、1000 采样点、12 导联），不使用 `records500/`。

**输入张量形状 `(12, 1000)`**，单位 mV。全量波形在首次加载时被物化为一个 int16 memmap（约 52 MB），此后每个 epoch 是纯内存访问。

> **编码提示**：`ptbxl_database.csv` 是严格 UTF-8，`report` 列含德文变音与瑞典语字符（共 17,487 个非 ASCII 字符）。在不指定编码的中文 Windows 环境下 `pd.read_csv` 会解出乱码，读取时请显式传 `encoding="utf-8"`。

---

## 4. 数据划分

使用官方 `strat_fold`，`src/data.py: SPLIT_FOLDS`：

```python
{"train": (1,2,3,4,5,6,7,8), "val": (9,), "test": (10,)}
```

| 集合 | 记录数 | 用途 |
|---|---|---|
| train | 17,084 | 训练 + 拟合归一化参数 |
| val | 2,146 | 选阈值、早停、模型选择 |
| test | 2,158 | **仅最终评估一次** |

`build_splits` 在每次运行时断言：三个集合的记录索引与 `patient_id` 两两无交集。PTB-XL 的 `strat_fold` 本身按患者分组，实测跨折患者数为 **0**（`outputs/tables/eda_summary.json: patients_crossing_folds = 0`）。

`fit_normalizer` **只接受显式传入的 train 索引**，其余集合必须复用同一对象，避免统计量泄漏。归一化为逐导联 `mean/std`，先对每条记录做中位数中心化，再按 `CLIP_MV = 10.0` mV 截断离群值。

---

## 5. 快速读取：绕过 wfdb 的 31 倍加速

`records100/` 的全部头文件结构一致：12 通道、`fmt 16`、增益 1000.0 /mV、1000 采样点。因此 `read_record` 直接按 `<i2` 读 `.dat` 再除以增益，无需 `wfdb`：

| 实现 | 单条耗时 | 全量 21,799 条 |
|---|---|---|
| `wfdb.rdrecord` | 6.16 ms | 134 s |
| `np.fromfile(dtype="<i2") / 1000.0` | 0.198 ms | 4 s |

**关键校验**：300 条抽样上两者 `max abs diff = 0.0`（逐比特一致），且 `tests/test_data.py: test_fast_reader_matches_wfdb_reference` 用 `np.array_equal` 在测试中断言。`_parse_header_gain()` 会校验头文件里的通道数、格式、增益；任何不匹配立即回落 wfdb 路径。因此加速不是以正确性为代价的赌注。

> 注意 `wfdb 6.3.0` 已弃用 `rdrecord`，新 API `read_record(path, *, layout, kind='physical')` 强制关键字参数 `layout`。本项目用 `getattr(wfdb, "rdrecord", None) or wfdb.read_record` 兼容两种签名。

---

## 6. 模型

全部模型输入 `(B, 12, 1000)`，输出 `(B, 5)` **logits**（sigmoid 在损失/指标内部完成，保证数值稳定）。见 `src/models.py`。

| 名称 | 结构 | 参数量 |
|---|---|---|
| `resnet1d` | 1D ResNet（wang 风格）：stem `Conv(k7,s2)+BN+ReLU+MaxPool` → 4 stage × 2 个 BasicBlock1D（宽度 64/128/196/256）→ `AdaptiveAvgPool+Dropout+Linear` | 1.479 M |
| `cnn_lstm` | 4 层 Conv(k5)+BN+ReLU+MaxPool → 2 层双向 LSTM(hidden 128) → 注意力池化 → Linear | 0.797 M |
| `mlp_flat` | 展平 12×1000 → Linear(512) → Linear(256) → Linear(5)，无卷积 | 6.279 M |
| `tiny_cnn` | 3 层小 CNN，仅用于冒烟测试 | — |

损失：`MultiLabelBCELoss` = 5 个标签的 `binary_cross_entropy_with_logits` 求和后按 batch 平均：

$$L = -\frac{1}{B}\sum_{b}\sum_{c}\big[y_{bc}\log\sigma(z_{bc}) + (1-y_{bc})\log(1-\sigma(z_{bc}))\big]$$

`pos_weight` 实现类别权重消融，每个标签的正例项按 **训练集** 的 `N_neg / N_pos` 缩放。`FocalLoss`（α=0.25, γ=2.0）已实现但未纳入主结果。

---

## 7. 数据增强（仅训练期）

`src/data.py: augment`，四种保持形态的扰动：

| 增强 | 范围 |
|---|---|
| 时间平移 | ±100 采样点（±1 s），零填充 |
| 高斯噪声 | σ ∈ [0.005, 0.02] mV |
| 幅度缩放 | ×[0.9, 1.1] |
| 导联丢弃 | p = 0.05 每条导联独立 |

刻意排除随机裁剪+重采样（破坏 QRS 宽度与心率）与强带通滤波（100 Hz 下 Nyquist 为 50 Hz，40 Hz 截止几乎不留余量）。

---

## 8. 运行命令

所有命令在项目根目录执行。设置 `PYTHONPATH` 后可直接用 `-m`：

```bash
export PYTHONPATH="."          # PowerShell: $env:PYTHONPATH = (Get-Location).Path
```

### 8.1 数据探索

```bash
python -m src.eda --data data/ptb_xl_1.0.3 --out outputs
```

输出 `outputs/tables/eda_summary.json`、`label_stats.csv`、`label_cooccurrence.csv`、`fold_composition.csv`、`label_conditional.csv` 与 6 张图（`outputs/figures/`）。

### 8.2 训练

单组：

```bash
python -m src.train --config configs/e1_resnet1d.yaml
```

可覆盖 `--epochs --batch-size --lr --device --num-workers --data-root --output-dir`。

五组全跑：

```bash
python -m src.run_all --data-root data/ptb_xl_1.0.3 --outputs outputs
```

只跑其中几组（子串匹配）+ 按比例缩短 epoch：

```bash
python -m src.run_all --only e1 e2 --epochs-scale 0.2
```

每组产出：`outputs/checkpoints/<name>_best.pt`、`outputs/logs/<name>_history.json`、`outputs/logs/<name>_env.json`、`outputs/tables/train_<name>.json`。

### 8.3 评估

单组（阈值从验证集重选，测试集只打分）：

```bash
python -m src.evaluate --ckpt outputs/checkpoints/resnet1d_best.pt --data-root data/ptb_xl_1.0.3
```

全部 checkpoint：

```bash
python -m src.evaluate_all --data-root data/ptb_xl_1.0.3 --outputs outputs
```

产出 `outputs/tables/metrics_test_<name>.csv`、`metrics_val_<name>.csv`、`eval_<name>.json`、`all_eval_results.json`，以及每个模型独立的 ROC/PR、混淆矩阵、阈值扫描图。

### 8.4 错误分析

```bash
python -m src.error_analysis \
  --preds outputs/tables/preds_test_resnet1d_aug.npz \
  --data  data/ptb_xl_1.0.3 \
  --out   outputs
```

产出 `error_cases_all.csv`（1,289 条标签级错误）、`error_cases_selected.csv`（7 个案例）、`error_diagnostics.json` 与 7 张 `error_case_*.png`（12 导联波形 + 概率条形图 + 临床报告原文）。

### 8.5 单元测试

```bash
python -m pytest tests -q
```

**60 passed。** 覆盖：标签映射正确性（44 条码、每类码数 `MI:14 / STTC:13 / CD:11 / HYP:5 / NORM:1`、多码同类取 OR）、指标与 sklearn 逐项比对、快速读取与 wfdb 逐比特一致、跨折无记录/患者泄漏、归一化只由 train 拟合、全模型输出形状与梯度可达。

### 8.6 生成报告与 PPT

```bash
python scripts/docs_builder/build_report.py      # -> docs/01_实验报告.docx
python scripts/docs_builder/build_ppt.py         # -> docs/02_汇报PPT.pptx
```

两个脚本不含任何手抄数字：正文中的每个值都从 `outputs/tables/` 与 `outputs/figures/` 读出，
因此报告/PPT 与代码产物不会漂移。`scripts/docs_builder/label_noise_probe.py` 与
`scripts/docs_builder/check_error_enrichment.py` 分别产生 §7 中的标签噪声基线与富集统计。

---

## 9. 结果摘要（测试集，阈值在验证集选定）

| 实验 | 模型 | 参数量 | mAUC | mAP | mF1 | micro-F1 |
|---|---|---|---|---|---|---|
| E4 | cnn_lstm | 0.797 M | **0.9254** | **0.8213** | **0.7474** | **0.7785** |
| E2 | resnet1d_aug | 1.479 M | 0.9248 | 0.8160 | 0.7437 | 0.7780 |
| E3 | resnet1d_posw | 1.479 M | 0.9210 | 0.8073 | 0.7365 | 0.7727 |
| E1 | resnet1d | 1.479 M | 0.9206 | 0.8116 | 0.7452 | 0.7756 |
| E5 | mlp_flat | 6.279 M | 0.7591 | 0.5130 | 0.5199 | 0.5623 |

三组结论：

1. **局部感受野是决定性因素**：`resnet1d` vs `mlp_flat` 的 mAUC 为 0.9206 vs 0.7591（差 0.1615），而 MLP 参数量是 ResNet 的 4.2 倍 —— 参数不是瓶颈，形态归纳偏置才是。
2. **数据增强小幅正收益**：mAUC +0.0042（0.9206→0.9248），但训练时间从 166.6 s 增至 423.5 s（2.5×），best epoch 从 12 推到 22。
3. **类别权重对排序指标无益**：`resnet1d_posw` 的 mAUC 为 0.9210，反而略低于基线，且 early stop 提前到第 8 轮。它只把每类优化阈值整体推高（0.44–0.78），不改变 AUC —— 说明 `pos_weight` 影响的是决策点，不是判别能力。

阈值方案对比（测试 macro-F1）：逐标签阈值 > 全局单一阈值 > 固定 0.5，五个模型一致。例如 `cnn_lstm` 为 0.7474 / 0.7293 / 0.7211。

**最弱类为 HYP**：AUROC 0.895–0.902、AP 0.642–0.682，明显低于其他四类，与其 12.4% 的低阳性率（负正比 7.07）一致。

---

## 10. 目录结构

```
.
├── configs/                  # 五组实验的 YAML
│   ├── e1_resnet1d.yaml
│   ├── e2_resnet1d_aug.yaml
│   ├── e3_resnet1d_posw.yaml
│   ├── e4_cnn_lstm.yaml
│   └── e5_mlp_flat.yaml
├── src/
│   ├── labels.py             # LABEL_ORDER + SCP 映射（唯一标签来源）
│   ├── data.py               # 快速读取、memmap、归一化、划分、增强
│   ├── models.py             # ResNet1D / CNNLSTM / MLPFlat / TinyCNN
│   ├── losses.py             # MultiLabelBCELoss / FocalLoss
│   ├── metrics.py            # 逐类 + macro/micro、阈值搜索、混淆矩阵
│   ├── train.py              # 训练循环、早停、OneCycle
│   ├── run_all.py            # 五组实验串行编排
│   ├── evaluate.py           # 单 checkpoint 评估 + 作图
│   ├── evaluate_all.py       # 批量评估，输出带后缀的图
│   ├── eda.py                # 数据探索
│   ├── error_analysis.py     # 错误案例选取与可视化
│   ├── show_history.py       # 打印训练曲线数值
│   └── utils.py              # TrainConfig、种子、JSON IO
├── scripts/
│   ├── download_data.py      # 断点续传下载
│   ├── fetch_ptbxl_parallel.py
│   ├── check_encoding.py     # 元数据编码排查
│   └── docs_builder/         # 报告/PPT 生成与事实统计（与训练无关）
│       ├── collect_facts.py      # 汇总所有实测数字
│       ├── label_noise_probe.py  # 测试集标签噪声基线统计
│       ├── check_error_enrichment.py  # 高置信假阳性中的标签冲突富集
│       ├── build_report.py       # 生成 docs/01_实验报告.docx
│       └── build_ppt.py          # 生成 docs/02_汇报PPT.pptx
├── tests/                    # 60 个单元测试
├── docs/
│   ├── 设计方案.md
│   ├── 01_实验报告.docx
│   └── 02_汇报PPT.pptx
├── outputs/
│   ├── checkpoints/          # 5 个 best.pt
│   ├── figures/              # 全部图表
│   ├── logs/                 # history + env
│   └── tables/               # 指标 CSV/JSON、预测 npz
├── _assignment.txt
└── requirements.txt
```

---

## 11. 复现性

- 全局种子 `seed: 42`（`utils.py` 中统一设置 `random` / `numpy` / `torch`），数据增强使用独立的 `np.random.default_rng`。
- 训练 166–424 s/组，五组串行总计 1,088 s（RTX 4060 Laptop）。
- 硬件与软件版本在每个 `outputs/logs/<name>_env.json` 中留档，报告 §5.4 直接引用该文件而非手抄。
- 提交包含 `outputs/checkpoints/*.pt`，可跳过训练直接复跑 `evaluate_all`。

**已知无害噪声**：`RequestsDependencyWarning: urllib3 (2.5.0) or chardet/charset_normalizer doesn't match a supported version!` 来自 `wfdb` 的传递依赖，不影响任何计算结果。

---

## 12. 数据与代码来源声明

- 数据集：Wagner et al., *PTB-XL, a large publicly available electrocardiography dataset*, Scientific Data 7, 154 (2020). <https://doi.org/10.1038/s41597-020-0495-6>；数据页 <https://physionet.org/content/ptb-xl/1.0.3/>，许可 ODC-BY 1.0。
- 模型结构参考 PTB-XL 基准工作中广泛使用的 1D ResNet 族设计；本项目自行实现，未拷贝第三方仓库代码。
- 全部实验数字由本仓库代码在本机运行产生，对应产物保存在 `outputs/`，可逐项复核。

> 本项目仅用于课程教学与研究，不构成医疗诊断工具。
