# 里程碑與實驗工件登錄簿（Experiment & Milestone Ledger）

> **治理依據**：[CHARTER.md](CHARTER.md)｜[REPO_STANDARDS.md](REPO_STANDARDS.md)｜[ADR-0005](decisions/0005-shared-gpu-quiescence-and-yield-protocol.md)｜[ADR-0006](decisions/0006-repository-architecture-and-boundaries.md)  
> **歷史教訓與早期重置脈絡**：早期探索週期之方法學重置決策詳見 [ADR-0001](decisions/0001-problem-first-reset-over-cmsi.md)；所有曾發生之實驗漏洞、撤回處置與已落地防呆閘門詳見 [PITFALLS.md](PITFALLS.md)。  
> **定位**：本文件為全專案**唯一**階段進度表與已完成實驗帳本（每一驗證工件對應單一精簡列，所有數據 100% 逐字溯源至 `results/**/*.json`）。

---

## 總體進度總覽（Milestone Status）

| 階段 | 範圍與核心目標 | 狀態 | 總結報告 |
| :--- | :--- | :---: | :--- |
| **Phase 1** | 跨四大典範 × 六大診斷軸（`U1`–`U6`）主流開源主動視覺法醫稽核（12 套模型／配置） | **`CLOSED (2026-12-07)`** | [00_cross_paradigm_synthesis.md](../reports/00_cross_paradigm_synthesis.md) |
| **Phase 2（因果拆解與對齊閉環）** | 三骨幹因果拆解、`E1–E5` 物理牆／定位／載體／共形校準／6-cell 權重交換閉環，與 Phase 1 同口徑對齊重測 | **`COMPLETED & VERIFIED (2026-12-09)`** | [04_causal_disentanglement_and_parity_audit.md](../reports/04_causal_disentanglement_and_parity_audit.md) |
| **Phase 2（原創方法 `P2-01`）** | 單一第一性原理原創主動視覺方法設計、實作（`src/avbench/methods/`）與跨基準實證 | **`READY FOR DESIGN`** | 待設計立案 |

---

## 統一零洩漏基準清單（VLM Benchmark Manifests）

| 清單 JSON | 建構腳本 | 規格與用途 |
| :--- | :--- | :--- |
| [vlm_phase1_frozen.json](../results/manifests/vlm_phase1_frozen.json) | [build_phase1_vlm_manifest.py](../benchmarks/phase1/build_phase1_vlm_manifest.py) | Phase 1 凍結基準清單（`1,091` 題／`385` 張獨立影像：`V*Bench 191`、`HR-Bench 4K 400`、`POPE 300`、`vstar_absent_stress 200`；嚴格分離推論欄位與 `gt_audit_only`）。 |
| [vlm_balanced_canonical.json](../results/manifests/vlm_balanced_canonical.json) | [build_balanced_vlm_manifest.py](../benchmarks/phase2/build_balanced_vlm_manifest.py) | Phase 2+ 標準平衡清單（`549.5 KiB`：`V*Bench 191` 含 `da/rp_dual/rp_single`、`HR4K 200` 去重且 `50/50/50/50` 平衡［`OCR 67` 與 `non-OCR 133` 各自平衡］、`POPE 300/300` 唯一影像、`V* Absent Stress 200` 經 GDINO `< 0.25` 視覺驗證［偶數中位數 `0.1190`］）。 |

---

## Phase 1 已完成實驗帳本（`CLOSED — 2026-12-07`）

### 1. 專用主動視覺與被動解析度交叉點（詳見 [01_dedicated_active_vision_audit.md](../reports/01_dedicated_active_vision_audit.md)）

| 實驗／模型 | 驗證 JSON 工件 | 執行腳本 | 關鍵 Verbatim 實測指標 |
| :--- | :--- | :--- | :--- |
| **Passive `DINOv2-B/14` Crossover** | [dinov2_passive_crossover.json](../results/dedicated/dinov2_passive_crossover.json) | [eval_dinov2_passive_crossover.py](../benchmarks/phase1/dedicated/eval_dinov2_passive_crossover.py) | `B=1` E2E：`518px 6.15 ms / 1.39 J`、`2044px 179.35 ms / 40.30 J`、`4088px 1,622.45 ms / 408.65 J`（`B=32 77.33 GB`）；ADE20K `518px 47.76%`（`112->518` 純再分詞佔 `86.24%`）。 |
| **`aViT` (`Small-ML/aViT`)** | [avit_ade20k.json](../results/dedicated/avit_ade20k.json) | [eval_avit_ade20k.py](../benchmarks/phase1/dedicated/eval_avit_ade20k.py) | `512px B=1` E2E `T16=89.40 ms / 13.67 J`（VRAM `0.56 GB`）；ADE20K `T16=42.90%`（`-4.86 pp` vs `DINOv2 47.76%`）；Repeat-Crop 角度漂 `21.35°`、Out-ROI `-2.88 pp`；後續對齊探針修正至 `44.27%`。 |
| **`GFNet` & `AdaptiveNN`** | [gfnet_adaptivenn.json](../results/dedicated/gfnet_adaptivenn.json) | [eval_gfnet_adaptivenn.py](../benchmarks/phase1/dedicated/eval_gfnet_adaptivenn.py) | IN-V2（`1,000` 張）：`GFNet 63.5%`（`92.86%` 新像素，`B=1 13.46 ms`）、`AdaptiveNN 69.9%`（`86.05%` 新像素，GPU `16.59 ms`）；`AdaptiveNN` PPO value-net OOD 早停 `91.5–100.0%`；Repeat-Crop 翻轉 `25.0% / 17.5%`。 |
| **`CanViT-B` ADE20K Baseline** | [canvit_ade20k_baseline.json](../results/dedicated/canvit_ade20k_baseline.json) | [eval_canvit_ade20k_baseline.py](../benchmarks/phase1/dedicated/eval_canvit_ade20k_baseline.py) | ADE20K val：`s512_c32 C2F T21=44.23%`、`EG-C2F 44.19% (T16) → 44.07% (T21)`；`s512_c64 C2F 45.97%`；`B=1 c32` VRAM `0.70 GB`。 |
| **`CanViT-B` Repeat-Crop Anatomy** | [canvit_repeat_crop_anatomy.json](../results/dedicated/canvit_repeat_crop_anatomy.json) | [eval_canvit_repeat_crop_anatomy.py](../benchmarks/phase1/dedicated/eval_canvit_repeat_crop_anatomy.py) | Repeat-Crop（$k=16$）：全數 8 組條件 Outside-ROI 退化 `-0.601..-1.867 pp`；`EG-C2F` $T_{16\to 21}$ 退步源自 Outside-ROI 覆寫漂移。 |
| **`CanViT-B` Write Leakage Anatomy** | [canvit_write_leakage_anatomy.json](../results/dedicated/canvit_write_leakage_anatomy.json) | [eval_canvit_write_leakage_anatomy.py](../benchmarks/phase1/dedicated/eval_canvit_write_leakage_anatomy.py) | `Write-0/1/2` 洩漏 `64.55%–67.79%` 寫入能量至 Outside-ROI（Repeat-Crop 達 `83.2%–95.3%`，In-ROI L2 `5.01×`）；零重訪 Where 僅 `+0.36 / -0.24 pp`。 |
| **STSD Sequence Splits Audit** | [stsd_sequence_splits.json](../results/dedicated/stsd_sequence_splits.json) | —（歷史稽核快照） | 揭露舊版 STSD 隨機切分含 `89.68%`（`113/126`）行車序列洩漏與 `Set1/Set2` 俯仰偏移，確立序列隔離切分標準。 |

### 2. 原生高解析被動與零訓練主動 VLM（詳見 [02_vlm_training_free_audit.md](../reports/02_vlm_training_free_audit.md)）

| 實驗／模型 | 驗證 JSON 工件 | 執行腳本 | 關鍵 Verbatim 實測指標（`Qwen2.5-VL-7B` → `LLaVA-OV-7B`） |
| :--- | :--- | :--- | :--- |
| **Passive / Blind / Re-Tokenize Controls** | [passive_vlm_controls.json](../results/vlm_training_free/passive_vlm_controls.json) | [eval_passive_vlm_controls.py](../benchmarks/phase1/vlm_training_free/eval_passive_vlm_controls.py) | Qwen Native：`V* 80.10%`（`662.1 ms`）、`HR4K 71.00%`（`2,816.4 ms`, `14,972` vtok）、`POPE 89.00%`、Oracle 再分詞 `79.10%`；LLaVA Native：`V* 73.30%`、`HR4K 66.25%`（`973.1 ms`）、`POPE 92.67%`、再分詞 `59.57%`。 |
| **`ViCrop` & `ZoomEye`** | [vicrop_zoomeye.json](../results/vlm_training_free/vicrop_zoomeye.json) | [eval_vicrop_zoomeye.py](../benchmarks/phase1/vlm_training_free/eval_vicrop_zoomeye.py) | `ViCrop`：Qwen 4K `330.1 ms / 70.7 J`（快 `8.53×`），但 `V* 59.69%`、雙目標 `0.0%`，移至 LLaVA 慢 `1.86×`（`38.51 GB`）；`ZoomEye`：Qwen `11.95 s`，移至 LLaVA `V* 75.92%` 但耗 `30.12 s`、AbsStress FP `25.0%`。 |
| **`DyFo` (MCTS + GDINO)** | [dyfo.json](../results/vlm_training_free/dyfo.json) | [eval_dyfo.py](../benchmarks/phase1/vlm_training_free/eval_dyfo.py) | Qwen：`V* 74.35%`（`RP 77.63%`）、`HR4K 66.75%`（`6.07 s`；未限 `52.27 s`）、`IoU≥0.1 34.03%`、缺席空轉 `11.54–11.84/12`；LLaVA 去特例提示 `V*` 暴跌 `-13.61 pp` 至 `60.73%`，`POPE 93.33%`。 |

### 3. 訓練式／RL／蒸餾 VLM 主動視覺（詳見 [03_vlm_rl_and_trained_audit.md](../reports/03_vlm_rl_and_trained_audit.md)）

| 實驗／模型 | 驗證 JSON 工件 | 執行腳本 | 關鍵 Verbatim 實測指標 |
| :--- | :--- | :--- | :--- |
| **`DeepEyes-7B`**（RL 多輪） | [deepeyes_7b.json](../results/vlm_trained/deepeyes_7b.json) | [eval_deepeyes_7b.py](../benchmarks/phase1/vlm_trained/eval_deepeyes_7b.py) | `V* 84.82%`（`3.28 s`）、`HR4K 73.75%`（`8.54 s`）、`POPE 87.33%`（FP `17.33%`）、`AbsStress 85.50%`（FP `26.0%`）；`100%` 強迫縮放、雙目標 `9.26%`、`IoU≥0.1 76.44%`、反事實 `+55.0 pp`。 |
| **`ZwZ-7B`**（單次蒸餾） | [zwz_7b.json](../results/vlm_trained/zwz_7b.json) | [eval_zwz_7b.py](../benchmarks/phase1/vlm_trained/eval_zwz_7b.py) | `no-CoT` `89.01% / 77.00% / 90.00% / 87.00%`（`V* 635 ms [N=50; 全量 663.7 ms]`）；`no-CoT→CoT` 僅 `+0.37 pp`（`p=0.6358`）；`POPE` FP `4.0%`、隱式反事實 `+56/+63 pp`（僅遮 `0.20%` 面積）。 |
| **`V*/SEAL`**（`2×7B + VSM`, `GT_BBOX`） | [vstar_seal.json](../results/vlm_trained/vstar_seal.json) | [eval_vstar_seal.py](../benchmarks/phase1/vlm_trained/eval_vstar_seal.py) | `V* 62.83%`（`+19.90 pp` vs `T0`，全量 `6.42 s`，`27.36 GB` VRAM）、`POPE 59.67%`（缺席耗 `15.48×` 搜尋、FP `72.67%`）；`IoU≥0.5 57.07%`、反事實 `+37.0 pp`；SFT 觸發率 OOD 崩潰（`97.4%→8.0%`）。 |

---

## Phase 2 已完成實驗帳本（詳見 [04_causal_disentanglement_and_parity_audit.md](../reports/04_causal_disentanglement_and_parity_audit.md)）

| 實驗／研究項目 | 驗證 JSON 工件 | 執行腳本 | 關鍵 Verbatim 實測指標與認證狀態 |
| :--- | :--- | :--- | :--- |
| **三骨幹零訓練因果拆解（`P1a–P3b`）** | [causal_disentanglement.json](../results/phase2/causal_disentanglement.json) | [eval_causal_disentanglement.py](../benchmarks/phase2/eval_causal_disentanglement.py) | `QUIESCENT_CERTIFIED`；驗證 Oracle 單調 2D 流形（`Track A` `93.72% / 95.29%` vs `Detached` `56.6%–60.5%`）、LLM 讀出主導 `ZwZ` 增益，與 Visual PMI 共形拒答方向。 |
| **第一性原理因果閉環（`E1–E5`）** | [causal_closure.json](../results/phase2/causal_closure.json) | [eval_causal_closure.py](../benchmarks/phase2/eval_causal_closure.py) | `QUIESCENT_CERTIFIED`（`159.0 KiB`）；`E1` 批次視窗 SDPA 後 ViT 仍鎖死後段壓縮 Amdahl 上限（4K `1.80×` / 8K `1.63×`）；`E2` Qwen/LLaVA `M1` `all 46.60% / 78.01%`、`RP_dual 24.07% / 59.26%`；`E3` 非 Oracle LLaVA `Track A 1024` 達 `76.96%`（`+3.66 pp`）；`E4` 平衡 `Blind HR4K` `38.0% / 40.0% / 46.5%`、Gricean 偏差 `+30.0 pp`、`ADE20K` 共形 FP `3.0% / 5.0%`；`E5` `LLM` 獨佔 `88.2%` 增益。 |
| **Phase 1 同口徑對齊驗證** | [phase1_parity_verification.json](../results/phase2/phase1_parity_verification.json) | [eval_phase1_parity.py](../benchmarks/phase2/eval_phase1_parity.py) | `TIER1_FUNCTIONAL_ONLY`（`3.2 KiB`）；`aViT` 對齊探針修正 `42.90% → 44.27%`（`+1.37 pp`，距 `DINOv2 47.76%` `-3.49 pp`）；`DeepEyes` 真實 448px 重定位統一淨增益比 `45.49%`（`no-CoT` `POPE AUROC 0.9651`）；`V*/SEAL` `expand2square` 成對檢核 McNemar `p=1.0`。 |

---

## Phase 2 原創方法立案模板（`P2-01` 起適用）

```markdown
### Phase 2 — Experiment P2-01: <Semantic Experiment Name>
- **Status**: `PROPOSED`
- **Target Universal Pain Point**: `<U1 / U2 / U3 / U4 / U5 / U6>`
- **Single Irreducible First Principle**: <1-2 sentences>
- **Adapter / Method Module**: `src/avbench/methods/<method_name>.py`
- **Verification Gates**: `avbench.core.invariants` (Gates 1–4, `require_quiescent_u1=True`) + `make check`
- **Success & Falsification Criteria**: <Pre-registered neutral criteria>
```
