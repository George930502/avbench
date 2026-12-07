# 里程碑與實驗工件登錄簿（Experiment & Milestone Ledger）

> **治理依據**：[CHARTER.md](CHARTER.md)（`v5.0`）｜[REPO_STANDARDS.md](REPO_STANDARDS.md)  
> **歷史教訓與早期重置脈絡**：早期探索週期（`Cycles 1–2.5`）之方法學重置決策詳見 [ADR-0001](decisions/0001-problem-first-reset-over-cmsi.md)；所有曾發生之實驗漏洞、撤回處置與已落地防呆閘門詳見 [PITFALLS.md](PITFALLS.md)。

---

## 總體進度總覽（Milestone Status）

| 階段 | 範圍與核心目標 | 狀態 | 總結報告 |
| :--- | :--- | :---: | :--- |
| **Phase 1** | 跨四大典範 × 六大診斷軸（`U1`–`U6`）主流開源主動視覺法醫稽核（12 套模型／配置，13 份驗證 JSON + 1 份零洩漏基準清單） | **`CLOSED — READY FOR PHASE 2 DESIGN (2026-12-07)`** | [00_cross_paradigm_synthesis.md](../reports/00_cross_paradigm_synthesis.md) |
| **Phase 2** | 單一第一性原理原創主動視覺方法設計、實作（`src/avbench/methods/`）與跨基準實證 | **`OPEN — AWAITING PROBLEM SELECTION`** | 待 Gate 1 核准後立案 |

---

## Phase 1 驗證工件總表（`CLOSED — 2026-12-07`）

全部 13 份結果 JSON 與 1 份統一基準清單皆於 `lab-pro6000`（NVIDIA RTX PRO 6000 Blackwell Max-Q, 96 GB GDDR7, 50 Hz NVML）產出，100% 通過 [invariants.py](../src/avbench/core/invariants.py) 自動化不變量防線，並已去除個人路徑且確認零 `None`/`NaN`/`Inf`。

### 0. 統一零洩漏基準清單（Canonical VLM Benchmark Manifest）

| 工件 JSON | 建構腳本 | 涵蓋基準與防洩漏規格 | 對應報告 |
| :--- | :--- | :--- | :--- |
| [vlm_benchmark_manifest.json](../results/manifests/vlm_benchmark_manifest.json) | [prepare_vlm_benchmarks.py](../benchmarks/phase1/prepare_vlm_benchmarks.py) | 總計 **`1,091` 張**確定性清單（全相對路徑，由 `$AVBENCH_DATA_ROOT` 解析）：`V*Bench 191`、`HR-Bench 4K 400`、`POPE 300`（50/50 平衡，隨機下界 `50.0%`）、`vstar_absent_stress 200`（100 存在 + 100 錯配缺席，隨機下界 `50.0%`）；嚴格分離推論欄位與 `gt_audit_only`。 | [02_vlm_training_free_audit.md](../reports/02_vlm_training_free_audit.md) |

### 1. 典範一：專用主動視覺、被動解析度交叉點與序列稽核（7 份驗證 JSON）

分項深度報告：[01_dedicated_active_vision_audit.md](../reports/01_dedicated_active_vision_audit.md)

| 模型／研究項目 | 驗證 JSON 工件 | 執行腳本 | 關鍵 Verbatim 實測指標（兼報優勢與失效模式） |
| :--- | :--- | :--- | :--- |
| **Passive `DINOv2-B/14` Crossover** | [dinov2_passive_crossover.json](../results/dedicated/dinov2_passive_crossover.json) | [dinov2_passive_crossover.py](../benchmarks/phase1/dedicated/dinov2_passive_crossover.py) | `B=1` E2E：`518px` `6.15 ms / 1.39 J`、`2044px` `179.35 ms / 40.30 J`、`4088px` `1,622.45 ms / 408.65 J`（`B=32` `77.33 GB`）；硬體交叉點落於 **`>= 2044 px`**；ADE20K `518px` **`47.76%`**，其中 `112->518` 純再分詞佔 **`86.24%`**（`+12.31 pp`）。 |
| **`aViT` (`Small-ML/aViT`)** | [avit.json](../results/dedicated/avit.json) | [avit_audit.py](../benchmarks/phase1/dedicated/avit_audit.py) | `512px` `B=1` E2E `T16=89.40 ms / 13.67 J`（慢被動 `14.54×`，VRAM 僅 `0.57 GB`）；ADE20K 單調達 `42.90%`（`-4.86 pp` vs 被動），但逐圖 `90.5%` 劣於峰值；Repeat-Crop RMSNorm 鎖 L2（`27.71`）但角度漂 **`21.35°`**、Out-ROI 掉 **`-2.88 pp`**；U5 反事實 `T4 +1.91 pp` → `T8 -1.33 pp`。 |
| **`GFNet` & `AdaptiveNN`** | [gfnet_adaptivenn.json](../results/dedicated/gfnet_adaptivenn.json) | [gfnet_adaptivenn_audit.py](../benchmarks/phase1/dedicated/gfnet_adaptivenn_audit.py) | IN-V2（`1,000` 張）：`GFNet T5` `63.5%`（`92.86%` 新像素，`B=1 13.46 ms` 慢 `2.98×`）、`AdaptiveNN T5` `69.9%`（`86.05%` 新像素，GPU `16.59 ms` 慢 `10.09×`）；`AdaptiveNN` PPO value-net 對 OOD 呈 **`91.5–100.0%`** 災難性早停；Repeat-Crop 翻轉 `25.0%`（`GFNet`）/ `17.5%`（`AdaptiveNN` L2 `2.709×`）。 |
| **`CanViT-B` ADE20K Baseline** | [canvit_ade20k_baseline.json](../results/dedicated/canvit_ade20k_baseline.json) | [canvit_ade20k_baseline.py](../benchmarks/phase1/dedicated/canvit_ade20k_baseline.py) | ADE20K val（`2,000` 張）：`s512_c32` `C2F T21=44.23%`、`EG-C2F` 峰 `44.19%` ($T_{16}$) 退化至 `44.07%` ($T_{21}$)；`s512_c64` `C2F 45.97%` vs `EG-C2F 45.83%→45.74%`；`B=32` `12.23 ms / 3.67 J`（c32）與 `37.16 ms / 11.15 J`（c64），VRAM 僅 `0.70 GB`。 |
| **`CanViT-B` Repeat-Crop Anatomy** | [canvit_repeat_crop_anatomy.json](../results/dedicated/canvit_repeat_crop_anatomy.json) | [canvit_repeat_crop_anatomy.py](../benchmarks/phase1/dedicated/canvit_repeat_crop_anatomy.py) | Repeat-Crop（$k=16$）：`CanViT-B` 全數 8 組條件 Outside-ROI 退化 **`-0.601..-1.867 pp`**；`EG-C2F` $T_{16\to 21}$ Inside-ROI 上升（`+0.276/+0.564 pp`），總體退步完全源自 Outside-ROI 覆寫漂移（`-0.225/-0.217 pp`）。 |
| **`CanViT-B` Write Leakage Anatomy** | [canvit_write_leakage_anatomy.json](../results/dedicated/canvit_write_leakage_anatomy.json) | [canvit_write_leakage_anatomy.py](../benchmarks/phase1/dedicated/canvit_write_leakage_anatomy.py) | `Write-0/1/2` 在細步將 **`64.55%–67.79%`** 寫入能量洩漏至 Outside-ROI（Repeat-Crop 達 `83.2%–95.3%`，Inside-ROI L2 暴增 `5.01×`）；嚴格 `0.0%` 重訪下 ADE20K 零訓練非先知 Where 僅 `+0.36 / -0.24 pp`。 |
| **Phase 1 Preflight & STSD Sequence Audit** | [stsd_sequence_audit.json](../results/dedicated/stsd_sequence_audit.json) | [preflight_readiness.py](../benchmarks/phase1/preflight_readiness.py) | 驗證 `10/10` 主流開源倉庫與 `6/6` HF 權重（HTTP 200、`gated=False`）；揭露舊版 STSD 隨機切分存在 **`89.68%`（113/126）** 行車序列洩漏與 `Set1`（`y=0.7123`）vs `Set2`（`y=0.4173`）零重疊俯仰偏移，確立序列隔離切分標準。 |

### 2. 典範二與典範三：原生高解析被動 VLM ＋ 零訓練主動 VLM（雙跨家族骨幹，3 份驗證 JSON）

分項深度報告：[02_vlm_training_free_audit.md](../reports/02_vlm_training_free_audit.md)（全量 `1,091` 張，零每骨幹超參數重調）

| 模型／對照組 | 驗證 JSON 工件 | 執行腳本 | 關鍵 Verbatim 實測指標（`Qwen2.5-VL-7B` → `LLaVA-OV-7B`） |
| :--- | :--- | :--- | :--- |
| **Passive / Blind / Re-Tokenize Controls** | [passive_controls.json](../results/vlm_training_free/passive_controls.json) | [passive_controls_audit.py](../benchmarks/phase1/vlm_training_free/passive_controls_audit.py) | **Qwen Native**：`V* 80.10%` (`662.1 ms / 192.9 J`), `HR4K 71.00%` (`2,816.4 ms / 806.0 J`, `14,972` vtok), `POPE 89.00%` (FP `4.0%`), `AbsStress 80.50%` (FP `7.0%`); Oracle 增益 **`79.10%`** 為純再分詞。<br>**LLaVA-OV Native**：`V* 73.30%`, `HR4K 66.25%` (`973.1 ms / 239.4 J`, 快 Qwen `2.89×`), `POPE 92.67%` (FP `2.67%`), `AbsStress 82.00%` (FP `13.0%`); Blind `HR4K` 達 **`40.50%`** (`+15.50 pp`)；Oracle 增益 **`59.57%`** 為純再分詞。 |
| **`ViCrop` & `ZoomEye`** | [vicrop_zoomeye.json](../results/vlm_training_free/vicrop_zoomeye.json) | [vicrop_zoomeye_audit.py](../benchmarks/phase1/vlm_training_free/vicrop_zoomeye_audit.py) | **`ViCrop`**：Qwen 4K 達全場唯一真實加速 **`330.1 ms / 70.7 J`**（快 `8.53×`、省能 `11.40×`），但精度落後（`V* 59.69%`, `HR4K 53.25%`）、雙目標 `0.0%`；移至 LLaVA 速度崩潰 `4.21–5.48×`（`38.51 GB` VRAM）。<br>**`ZoomEye`**：Qwen `V* 74.87%` / `HR4K 66.25%`（`11.95 s`, 慢 `4.24×`）；移至 LLaVA `V* 75.92%`（`+2.62 pp` 勝被動，反事實 `+50.0 pp`），但凍結 `upper=0.95` 引爆 **`30.12 s / 105.3 passes`**（慢 `30.95×`）且 `AbsStress` FP 飆至 **`25.0%`**。 |
| **`DyFo` (MCTS + GDINO)** | [dyfo.json](../results/vlm_training_free/dyfo.json) | [dyfo_audit.py](../benchmarks/phase1/vlm_training_free/dyfo_audit.py) | **Qwen**（`1280` cap）：`V* 74.35%`（`RP 77.63%`）、`HR4K 66.75%`（`6.07 s / 1.65 kJ`；未限 4K `52.27 s / 278.8k` vtok）、`POPE 88.00%`、`AbsStress 72.50%`；零訓練最強定位（`IoU≥0.1 34.03%`）與最低 `C1→W`（`2.62%`），但缺席浪費 `11.54–11.84/12` sims。<br>**LLaVA**（去特例提示）：`V*` 暴跌 **`-13.61 pp`** 至 `60.73%`，`HR4K 63.50%`（`7.58 s`），`POPE` 達 **`93.33%`**。 |

### 3. 典範四：訓練式／RL／蒸餾 VLM 主動視覺（3 份驗證 JSON）

分項深度報告：[03_vlm_rl_and_trained_audit.md](../reports/03_vlm_rl_and_trained_audit.md)（全量 `1,091` 張）

| 模型（監督標籤） | 驗證 JSON 工件 | 執行腳本 | 關鍵 Verbatim 實測指標（兼報優勢與失效模式） |
| :--- | :--- | :--- | :--- |
| **`DeepEyes-7B`**<br>（RL 多輪，`IMAGE_LABEL`） | [deepeyes_7b.json](../results/vlm_trained/deepeyes_7b.json) | [deepeyes_7b_audit.py](../benchmarks/phase1/vlm_trained/deepeyes_7b_audit.py) | `V*` **`84.82%`**（`3.28 s`, 慢 `4.96×`）、`HR4K` **`73.75%`**（`8.54 s`, 慢 `3.03×`）、`POPE 87.33%`、`AbsStress 85.50%`；**`100.0%` 強迫縮放**導致 `POPE`/`AbsStress` 缺席 FP 飆至 `17.33% / 26.0%`、雙目標僅 `9.26%`、`V*` 受控 `448px` 再分詞佔 `70.69%`；定位與因果極強（`IoU≥0.1 76.44%`、反事實 `+55.0 pp`、追蹤 `96–98%`）。 |
| **`ZwZ-7B`**<br>（單次蒸餾，`IMAGE_LABEL`） | [zwz_7b.json](../results/vlm_trained/zwz_7b.json) | [zwz_7b_audit.py](../benchmarks/phase1/vlm_trained/zwz_7b_audit.py) | **全場最高精度**：`no-CoT` **`89.01% / 77.00% / 90.00% / 87.00%`**（`V* 635.0 ms` `1.00×`, `HR4K 4.09 s` `20.7k` vtok）；`CoT` `88.48% / 77.00% / 92.00% / 86.50%`（全量 `no-CoT→CoT` 僅 `+0.37 pp`, McNemar `p=0.6358`）；`POPE` FP **`4.0%`**、`ECE 0.063–0.131`、Repeat-Crop **`0.0%`** 翻轉、隱式反事實 **`+63.0 pp`**（僅遮 `0.20%` 面積）。 |
| **`V*/SEAL`**<br>（`2×7B + VSM`, **`GT_BBOX`**） | [vstar_seal.json](../results/vlm_trained/vstar_seal.json) | [vstar_seal_audit.py](../benchmarks/phase1/vlm_trained/vstar_seal_audit.py) | `V* 62.83%`（`+19.90 pp` vs `T0`, `4.05 s`, `VSM 87.7%`, `28.01 GB` VRAM）、`HR4K 34.00%`（全量 `4.90 s`）、`POPE 59.67%`（`-11.00 pp`）；`POPE` 缺席耗 **`15.48×`** 搜尋且 FP **`72.67%`**（`AbsStress 90.0%`）；精準框全場最高（**`IoU≥0.5 57.07%`**、反事實 `+37.0 pp`），但 SFT 觸發率 OOD 崩潰（`97.4%→8.0%`）且 Repeat `k=3,4` 掉 `-18 pp`。 |

---

## Phase 2 實驗註冊區（`OPEN — AWAITING PROBLEM SELECTION`）

> **規則**：任何 Phase 2 GPU 實驗或原創方法開發前，必須先由研究者於 [CHARTER.md](CHARTER.md) Gate 1 拍板單一第一性原理問題，再依下方模板註冊。

```markdown
### Phase 2 — Experiment P2-01: <Semantic Experiment Name>
- **Status**: `PROPOSED (GATE 1 PENDING APPROVAL)`
- **Target Universal Pain Point**: `<U1 / U2 / U3 / U4 / U5 / U6>`
- **Single Irreducible First Principle**: <1-2 sentences>
- **Adapter / Method Module**: `src/avbench/methods/<method_name>.py`
- **Verification Gates**: `avbench.core.invariants` (Gates 1–4) + `make check`
- **Success & Falsification Criteria**: <Pre-registered neutral criteria>
```
