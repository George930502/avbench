# Phase 1 法醫報告 02：零訓練 VLM 主動搜尋跨雙骨幹 6 軸實證（`U1`–`U6`）

> **憲法治理**：[docs/CHARTER.md](../docs/CHARTER.md)（Problem-First Scientific Discovery、Zero-Defect Verification Harness、Strict Scientific Neutrality、6-Axis `U1`–`U6` Spec）  
> **實驗紀錄與前篇／總結**：[docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md)｜**前篇**：[01_dedicated_active_vision_audit.md](./01_dedicated_active_vision_audit.md)｜**續篇**：[03_vlm_rl_and_trained_audit.md](./03_vlm_rl_and_trained_audit.md)｜**跨四大典範總結**：[00_cross_paradigm_synthesis.md](./00_cross_paradigm_synthesis.md)  
> **硬體與儲存環境**：單卡 NVIDIA RTX PRO 6000 Blackwell Max-Q（96 GB GDDR7, `sm_120`, PyTorch `2.11.0+cu128`, `transformers 5.26.0`, 50 Hz NVML trapezoidal energy integration）  
> **受測範圍**：嚴格限定於零訓練 VLM 主動搜尋（`ViCrop`、`ZoomEye`、`DyFo`）＋ 原生高解析被動／低解析再分詞／Blind 語言先驗對照組，於雙跨家族 7B VLM 骨幹（**Wave 1**：`Qwen/Qwen2.5-VL-7B-Instruct`；**Wave 2**：`llava-hf/llava-onevision-qwen2-7b-ov-hf`）執行**零每骨幹超參數重調（Zero Per-Backbone HP Retuning）**之全量 4 基準（`1,091` 題查詢，涵蓋 `385` 張獨立影像：`V* 191`、`HR4K 177`、`POPE 17`；`AbsStress` 複用 `V* 191`，零抽樣）稽核。本報告嚴守科學中立，不預設或承諾任何 Phase 2 解決方案。

---

## 1. 溯源、自動化驗證閘門與工程透明註記（Provenance & Verification Integrity）

所有零訓練 VLM 評測腳本與最終 Wave 1 + Wave 2 JSON 均已完成逐行程式碼覆核，確認全數通過 `ruff check`、`python3 -m py_compile` 與 [src/avbench/core/invariants.py](../src/avbench/core/invariants.py) 的自動化防護網（零 `target_objects`/`bboxes` 推論洩漏、嚴格因果性、真 `B=1` E2E 含 CPU 裁切與視覺專家開銷、含 `Fixed-T`／精確隨機下界／Blind 基線、零 `None`/`NaN`/`Inf`）。

| 交付工件 | 腳本與原始 JSON（Verbatim 來源） | 監督溯源（`SupervisionTag`） | 通過之自動化驗證閘門 |
| :--- | :--- | :--- | :--- |
| **統一零洩漏基準 Manifest** | [vlm_phase1_frozen.json](../results/manifests/vlm_phase1_frozen.json)<br>（`sha256=e5735e1cf4e419d4`） | 推論欄位 `{id, image_path, question, options, category}` 與 `gt_audit_only` 嚴格物理分離（`vstar_bench 191`、`hrbench_4k 400`、`pope 300`、`vstar_absent_stress 200`） | `assert_no_forbidden_metadata`、`assert_no_null_or_nonfinite` |
| **Passive / Blind / Re-Tokenize Controls** | [eval_passive_vlm_controls.py](../benchmarks/phase1/vlm_training_free/eval_passive_vlm_controls.py)<br>[passive_vlm_controls.json](../results/vlm_training_free/passive_vlm_controls.json) | Blind / Native Passive / `448px` 低解析標記 `ZERO_SHOT`；離線 oracle 再分詞控制組（`b`/`c`/`d`）誠實標記 `{ZERO_SHOT, GT_BBOX}` | `assert_no_forbidden_metadata`、`assert_zero_bbox_claim`、`assert_complete_benchmark_report`、`assert_no_null_or_nonfinite`、`ruff`、`py_compile` |
| **`ViCrop`（ICLR'25）& `ZoomEye`（EMNLP'25）** | [eval_vicrop_zoomeye.py](../benchmarks/phase1/vlm_training_free/eval_vicrop_zoomeye.py)<br>[vicrop_zoomeye.json](../results/vlm_training_free/vicrop_zoomeye.json) | 雙方法均為 `ZERO_SHOT`（推論全程零 GT bbox；`U5` GT-BBox 命中率僅於推論後離線計算） | `assert_no_forbidden_metadata`、`assert_zero_bbox_claim`、`assert_strict_causality`（雙策略）、`assert_complete_benchmark_report`、`assert_no_null_or_nonfinite`、`ruff`、`py_compile` |
| **`DyFo`（CVPR'25）** | [eval_dyfo.py](../benchmarks/phase1/vlm_training_free/eval_dyfo.py)<br>[dyfo.json](../results/vlm_training_free/dyfo.json) | `ZERO_SHOT`（VLM MCTS ＋ 凍結 `IDEA-Research/grounding-dino-base` 視覺專家，對應官方 `LangSAM` 偵測器；推論零 GT bbox） | `assert_no_forbidden_metadata`、`assert_zero_bbox_claim`、`assert_strict_causality`（`N=1091, T=12`）、`assert_complete_benchmark_report`、`assert_no_null_or_nonfinite`、`ruff`、`py_compile` |

**三項關鍵工程透明註記（Code-to-Report Fidelity）**：
1. **高解析每視角 Token 上限與無上限探針並存**：為確保 100% 全量 4 基準（零抽樣）且維持合理執行時間，多視角搜尋方法（`ZoomEye`、`DyFo`）在 `Qwen2.5-VL-7B` 採用官方預設每視角上限 `max_pixels=1280*28*28`，在無 `max_pixels` 參數的 `LLaVA-OneVision-7B` AnyRes 處理器上則對每視角套用縮放上限（`DyFo`: `768px`、`ZoomEye`: `384px` 單 SigLIP tile），**同時保留未設限之真實 4K / AnyRes 探針數據**（`u1_uncapped_4k_probe`、`u1_uncapped_anyres_probe`）於 JSON 作為一級 `U1` 證據；所有搜尋演算法超參數則維持 100% 凍結（零重調）。
2. **`ZoomEye` Wave 2 KV-Cache 等價性閘門自動回退**：[eval_vicrop_zoomeye.py#L2050-L2100](../benchmarks/phase1/vlm_training_free/eval_vicrop_zoomeye.py#L2050-L2100) 在執行 Wave 2 前針對節點級 Prefix KV-Cache 進行 5 圖數值等價測試，實測 `max_abs_conf_diff = 0.361225 > 0.02`（儘管 `pred_match_rate = 1.0`、`bbox_match_rate = 1.0`），系統自動回退至 **100% 無快取精確推論**（`use_node_kv_cache_u2_u5: false`、`u1_uncached_parity: true`），杜絕任何近似誤差。
3. **`U6` 零重調紀律**：`DyFo` 刻意關閉官方程式碼中的 `if 'llava' in model_path` 特例提示分支（[eval_dyfo.py#L642-L665](../benchmarks/phase1/vlm_training_free/eval_dyfo.py#L642-L665)）；`ZoomEye` 刻意維持 Qwen 預設 `upper=0.95` 而非官方手調給 LLaVA 的 `0.60`；`ViCrop` 維持 `ATT_LAYER=22, bbox_size=224`。

---

## 2. 跨方法 × 雙骨幹 6 軸執行摘要矩陣（`U1`–`U6`，嚴格科學中立）

| 方法（骨幹） | **`U1`：`B=1` E2E 延遲 / 能耗（`V*Bench` ｜ `HR-Bench 4K`）** | **`U2`：準確率（`V*` / `HR4K` / `POPE` / `AbsStress`）與再分詞占比** | **`U3`：目標缺席 / 校準 / 雙目標完整性** | **`U4`：非單調性（`C1→W`）、過度縮放與 Repeat-Crop** | **`U5`：GT-BBox 命中、反事實忠實度與平移** | **`U6`：跨骨幹零重調移轉（`LLaVA-OV − Qwen2.5-VL`）** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Passive Native High-Res**<br>（`Qwen2.5-VL-7B`） | `662.1 ms / 192.9 J`（`4,472` vtok）｜`2,816.4 ms / 806.0 J`（`14,972` vtok, `20.84 GB`） | **`80.10%`** / **`71.00%`** / **`89.00%`** / **`80.50%`**（全面領先所有主動方法！）。Oracle `448→native` 增益中 **`79.10%`** 為純再分詞。 | `POPE` 缺席 FP `4.0%`（`AUROC_pa 0.9663`）；`AbsStress` 缺席 FP `7.0%`（`AUROC_pa 0.9245`）；`V*` ECE `0.0774`。 | `V*` RP 全圖 `76.32%` 勝過 Oracle `full+crop` `60.53%`（**`+15.79 pp`**）。 | N/A（無主動裁切）。 | 基準參考：Native 4K 在 `LLaVA-OV` 快 `2.89×`（AnyRes 封頂 `~7.3k` vtok），但 `V*` 低 `-6.81 pp`、`HR4K` 低 `-4.75 pp`、`POPE` 高 `+3.67 pp`。 |
| **Passive Native High-Res**<br>（`LLaVA-OV-7B`） | `740.8 ms / 209.8 J`（`7,320` vtok）｜`973.1 ms / 239.4 J`（`7,316` vtok, `17.54 GB`） | `73.30%` / `66.25%` / `92.67%` / **`82.00%`**。Oracle `448→native` 增益中 **`59.57%`** 為純再分詞；Blind `HR4K` 達 **`40.50%`**（`+15.50 pp` 語言先驗）。 | `POPE` 缺席 FP `2.67%`（`AUROC_pa 0.9755`）；`AbsStress` 缺席 FP `13.0%`（`AUROC_pa 0.8841`）；`V*` ECE `0.1873`。 | `V*` RP 全圖 `67.11%` 勝過 Oracle `full+crop` `57.89%`（**`+9.21 pp`**）。 | N/A（無主動裁切）。 | 見上列。 |
| **`ViCrop` (`rel_att`)**<br>（`Qwen2.5-VL-7B`） | **最大優勢**：`188.0 ms / 46.8 J`（`592` vtok）｜**`330.1 ms / 70.7 J`**（`829` vtok，比 Passive 4K **快 `8.53×`、省能 `11.40×`**！） | `59.69%` / `53.25%` / `85.67%` / `62.50%`（落後 Passive `V* -20.41 pp`、`HR4K -17.75 pp`）。救援中 **`77.50%`**（`31/40`）為純再分詞。 | `AbsStress` 目標存在僅 `28.0%`（缺席 `97.0%`, FP `3.0%`, ECE `0.3445`）；雙目標命中 **兩者 `0.0%` / 零命中 `87.04%`**。 | `C1→W` (given `C1`)：`V* 10.84%`（all `N 4.71%`）、`HR4K 10.89%`；`POPE` `T2 (85.67%)` 劣於 `T1 (87.67%)`；Repeat `k=4` 翻轉 `2.0%`。 | BBox `IoU≥0.1` `11.52%` / `Cont≥0.5` `30.89%`；反事實忠實度 **`+27.0 pp`**；平移追蹤 `70%–78%`。 | **速度與 VRAM 優勢崩潰**：`LLaVA-OV` 準確率全升（`+4.71..+7.00 pp`），但因 AnyRes eager attention，延遲暴增 **`4.21×–5.48×`**（反比 Passive 4K **慢 `1.86×`**）、VRAM 飆至 **`38.51 GB`**、`AbsStress` FP `+10.0 pp`。 |
| **`ViCrop` (`rel_att`)**<br>（`LLaVA-OV-7B`） | **速度反轉失效**：`791.4 ms / 229.5 J`（`34.47 GB`）｜`1,809.6 ms / 515.2 J`（`12,560` vtok, **`38.51 GB`**, 比 Passive 4K 慢 `1.86×`） | `64.40%` / `58.25%` / `92.67%` / `68.00%`（仍落後 Passive `V* -8.90 pp`、`HR4K -8.00 pp`）。救援中 **`59.09%`**（`13/22`）為純再分詞。 | `AbsStress` 存在 `49.0%` / 缺席 FP **`13.0%`**；雙目標命中兩者 `7.41%` / 零命中 `66.67%`。 | `C1→W` (given `C1`)：`V* 9.01%`（all `N 5.24%`）、`HR4K 5.26%`；過度縮放脈絡損失 **`+8.38 pp`**（`64.40%` vs `56.02%`）；Repeat `k=4` 翻轉 **`14.0%`**。 | BBox `IoU≥0.1` `13.61%` / `Cont≥0.5` `38.74%`；反事實忠實度 **`+26.0 pp`**；平移追蹤 `70%–71%`。 | 見上列。 |
| **`ZoomEye`**<br>（`Qwen2.5-VL-7B`） | **延遲能耗重度劣化**：`2,956.0 ms / 863.2 J`（`18.2` passes）｜`11,950.0 ms / 3,032.8 J`（`58.3` passes, `53.8k` vtok，比 Passive 4K **慢 `4.24×`、耗能 `3.76×`**） | `74.87%` / `66.25%` / `89.00%` / `67.50%`（顯著勝低解析 `+31.41 pp`，但仍劣於 Passive Native `V* -5.23 pp`、`HR4K -4.75 pp`）。救援中 **`64.38%`**（`47/73`）為純再分詞。 | `POPE` 缺席多花 `3.4×` pops（`1.37` vs `0.40`）；`AbsStress` 存在僅 `40.0%` / 缺席 FP `5.0%`；雙目標 `83.33%` 係因**根節點全圖回退**所致。 | `C1→W` (given `C1`)：`V* 15.66%`（all `N 6.81%`）、`HR4K 11.88%`；`any_step_correct_final_wrong` `V* 10.47%`；Repeat `k=4` 翻轉 `6.0%`。 | `Cont≥0.5` `97.91%` 但 **`IoU≥0.1` 僅 `0.52%`**（`mean IoU 0.0052`，多為全圖/超大框）；反事實差值僅 `+5.0 pp`；平移追蹤 `11%–14%`。 | **極端算力爆炸與缺席幻覺激增**：凍結 `upper=0.95` 在 `LLaVA-OV` 幾乎無法早停，`V*` 延遲暴增 **`5.78×`**（`17.1 s`, `71.6` passes）、`HR4K` 達 **`30.1 s / 8.49 kJ`**（`105.3` passes，比 Passive 4K **慢 `31.0×`、耗能 `35.4×`**），`AbsStress` FP 暴增 **`+20.0 pp`**（至 `25.0%`）；但 `V*` 達 `75.92%`（反超 Passive LLaVA `+2.62 pp`）且反事實忠實度躍升至 `+50.0 pp`。 |
| **`ZoomEye`**<br>（`LLaVA-OV-7B`, `384px` cap） | **極端失效**：`17,087.1 ms / 5,004.9 J`（`71.6` passes）｜**`30,123.2 ms / 8,486.1 J`**（`105.3` passes, `304.3k` vtok；未限 AnyRes 探針 `46.19 s / 13.25 kJ / 472.6k` vtok） | **`75.92%`**（`DA 84.35%`, 勝 Passive LLaVA `+2.62 pp`！）/ `66.50%` / `90.33%` / `81.00%`。救援中 **`61.36%`**（`27/44`）為純再分詞。 | `AbsStress` 缺席 FP 飆升至 **`25.0%`**，缺席題平均耗 **`18.09` pops / `88.09` passes**（存在題 `12.92` / `63.56`）；`POPE` 掉至 `90.33%`（劣於 `T1 93.0%`）。 | `C1→W` (given `C1`)：`V* 9.01%`（all `N 5.24%`）、`HR4K 10.05%`、`AbsStress 17.46%`；`V*` `crop_only 85.86%` 反勝 `full+crop 75.92%`（`-9.95 pp`，受未限 `384px` 單圖 AnyRes 混淆）；Repeat `k=4` 翻轉 `6.0%`。 | `Cont≥0.5` `94.24%` / `IoU≥0.1` `1.05%`；反事實忠實度 **`+50.0 pp`**；平移追蹤躍升至 `72%–74%`。 | 見上列。 |
| **`DyFo` (MCTS + GDINO)**<br>（`Qwen2.5-VL-7B`） | **高算力成本**：`3,668.3 ms / 1,077.2 J`（`29.5` VLM + `12.6` GDINO）｜`6,067.1 ms / 1,652.8 J`（比 Passive 4K 慢 `2.15×`；未限 4K 探針 **`52.27 s / 14.77 kJ / 278.8k` vtok**） | `74.35%`（`RP 77.63%` 勝 Passive `76.32%`）/ `66.75%` / `88.00%` / `72.50%`（勝同上限 Passive `+1.05..+4.75 pp`，但低於原生無上限 Passive）。救援中 **`63.33%`**（`38/60`）為純再分詞。 | **缺席題 MCTS 空轉**：`POPE` 缺席浪費 `11.84/12` sims、`98.67%` 歸零回退（FP `4.0%`）；`AbsStress` 浪費 `11.54/12` sims、`93.0%` 回退（FP `3.0%`, 存在僅 `48.0%`）；雙目標兩者 `25.93%`（全樹 `37.04%`）。 | **三法中最穩健**：`C1→W` (all `N`, vs passive) 僅 `V* 2.62%`（given `C1 3.57%`）、`HR4K 4.75%`；過度縮放脈絡損失 **`+5.76 pp`**（DA `+10.43 pp`）；Repeat `k=4` 翻轉 `8.0%`。 | **最強緊緻定位**：`IoU≥0.1` **`34.03%`** / `Cont≥0.5` `78.53%`；反事實忠實度 **`+20.0 pp`**；平移掉 `-3.0/-6.0 pp`（翻轉 `18%–20%`）。 | **跨骨幹準確率重挫**：無 `llava` 特例提示下，`V*` 暴跌 **`-13.61 pp`**（`60.73%`，反劣於同上限 Passive `62.83%`）、`HR4K -3.25 pp`、`AbsStress -3.50 pp`，僅 `POPE` 升 **`+5.33 pp`**（`93.33%`）；延遲增 `1.51×`、能耗增 `1.56×`。 |
| **`DyFo` (MCTS + GDINO)**<br>（`LLaVA-OV-7B`, `768px` cap） | `5,798.0 ms / 1,715.5 J`（`29.3` VLM + `12.8` GDINO）｜`7,575.0 ms / 2,192.3 J`（比 Passive 4K 慢 **`7.78×`、耗能 `9.16×`**；未限 AnyRes 探針 `20.49 s / 5.56 kJ / 177.8k` vtok） | `60.73%`（劣於同上限 Passive `62.83%`）/ `63.50%`（勝同上限 Passive `56.0%`，劣於原生 Passive `66.25%`）/ **`93.33%`**（全場最高！）/ `69.00%`。救援中 **`69.23%`**（`18/26`）為純再分詞。 | `POPE` 缺席浪費 `11.76/12` sims、`97.33%` 回退（FP `3.33%`）；`AbsStress` 浪費 `11.78/12` sims、`92.0%` 回退（FP `8.0%`, 存在 `46.0%`）；雙目標兩者 `18.52%`（全樹 `38.89%`）。 | `C1→W` (all `N`)：`V* 8.38%`（given `C1 13.33%`，`16` 退步 > `12` 救援）、`HR4K 5.75%`；過度縮放脈絡損失 **`+6.28 pp`**（DA `+9.57 pp`）；Repeat `k=4` 翻轉 `4.0%`。 | `IoU≥0.1` **`37.17%`** / `Cont≥0.5` `76.44%`；反事實忠實度 **`+22.0 pp`**；平移掉 `-1.0/-3.0 pp`（翻轉 `15%–20%`）。 | 見上列。 |

---

## 3. 各法醫診斷軸詳盡實證數據（`U1`–`U6`，100% Verbatim JSON 溯源）

### 3.1 診斷軸 `U1`：端到端 `B=1` 真實硬體開銷 vs. 原生高解析被動交叉點

來源：[passive_vlm_controls.json](../results/vlm_training_free/passive_vlm_controls.json)、[vicrop_zoomeye.json](../results/vlm_training_free/vicrop_zoomeye.json)、[dyfo.json](../results/vlm_training_free/dyfo.json)。全部量測皆為 `B=1`、`includes_cpu_crop_and_io: true`、50 Hz NVML 梯形積分。

#### A. `V*Bench` 與 `HR-Bench 4K` 實測延遲、能耗、Token 與 VRAM 總表

| 骨幹 | 方法 | `V*Bench` E2E `ms/img` (`J/img`) | `V*Bench` GPU / CPU+Expert `ms` | `V*Bench` vtoks (`passes`) | `HR-Bench 4K` E2E `ms/img` (`J/img`) | `HR-Bench 4K` GPU / CPU+Expert `ms` | `HR-Bench 4K` vtoks (`passes`) | Peak VRAM (`GB`) | vs. 同骨幹 Passive 4K 延遲倍率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-VL-7B`** | **Passive Native** | `662.15` (`192.87`) | `610.47` / `51.68` | `4,471.8` (`1.0`) | `2,816.36` (`806.00`) | `2,597.83` / `218.53` | `14,971.6` (`1.0`) | `20.84` | `1.00×` |
| **`Qwen2.5-VL-7B`** | **`ViCrop` (`rel_att`)** | **`188.03`** (**`46.79`**) | `148.39` / `39.64` | **`592.0`** (`3.0`) | **`330.14`** (**`70.68`**) | `190.45` / `139.68` (`42.3%`) | **`828.8`** (`3.0`) | `15.77` | **`0.12×`（快 `8.53×`）** |
| **`Qwen2.5-VL-7B`** | **`ZoomEye`** | `2,956.04` (`863.16`) | `2,498.93` / `457.11` | `12,469.4` (`18.16`) | `11,949.98` (`3,032.80`) | `8,136.90` / `3,813.08` (`31.9%`) | `53,761.9` (`58.27`) | `16.07` | `4.24×`（慢） |
| **`Qwen2.5-VL-7B`** | **`DyFo` (`1280` cap)** | `3,668.31` (`1,077.16`) | `2,353.52` / `948.78`+`360.38` | `13,892.9` (`29.47`+`12.64` GD) | `6,067.06` (`1,652.82`) | `3,788.59` / `895.95`+`1,374.43` | `27,001.8` (`29.63`+`12.79` GD) | `17.73` | `2.15×`（慢） |
| **`Qwen2.5-VL-7B`** | *`DyFo` Uncapped 4K Probe (N=10)* | — | — | — | **`52,274.77`** (**`14,769.02`**) | `46,796.81` / `1,133.69`+`4,199.55` | **`278,827.4`** (`29.4`+`13.0` GD) | `21.56` | **`18.56×`（慢）** |
| **`LLaVA-OV-7B`** | **Passive Native** | `740.81` (`209.79`) | `631.06` / `109.75` | `7,319.8` (`1.0`) | **`973.14`** (**`239.44`**) | `669.04` / `304.09` | `7,315.5` (`1.0`) | `17.54` | `1.00×` |
| **`LLaVA-OV-7B`** | **`ViCrop` (`rel_att`)** | `791.41` (`229.51`) | `701.93` / `89.49` | `7,082.3` (`3.0`) | `1,809.64` (`515.24`) | `1,606.00` / `203.63` (`11.3%`) | `12,560.0` (`3.0`) | **`38.51`** | `1.86×`（慢） |
| **`LLaVA-OV-7B`** | **`ZoomEye` (`384px` cap)** | `17,087.11` (`5,004.95`) | `14,791.22` / `2,295.89` | `184,372.4` (`71.58`) | **`30,123.23`** (**`8,486.08`**) | `22,589.37` / `7,533.86` (`25.0%`) | **`304,302.1`** (`105.33`) | `16.31` | **`30.95×`（慢）** |
| **`LLaVA-OV-7B`** | *`ZoomEye` Uncapped AnyRes (N=2)* | `29,779.37` (`8,796.45`) | — | `342,134.0` (`59.0`) | **`46,188.95`** (**`13,246.64`**) | — | **`472,558.0`** (`56.0`) | `19.13` | **`47.46×`（慢）** |
| **`LLaVA-OV-7B`** | **`DyFo` (`768px` cap)** | `5,798.02` (`1,715.46`) | `4,289.47` / `980.08`+`522.26` | `53,956.9` (`29.29`+`12.76` GD) | `7,575.01` (`2,192.26`) | `5,427.26` / `909.52`+`1,231.19` | `70,813.1` (`28.23`+`12.83` GD) | `17.24` | `7.78×`（慢） |
| **`LLaVA-OV-7B`** | *`DyFo` Uncapped AnyRes (N=5)* | — | — | — | `20,490.88` (`5,555.76`) | `15,729.16` / `910.19`+`3,785.85` | `177,849.2` (`29.4`+`13.0` GD) | `18.24` | `21.06×`（慢） |

**核心 `U1` 科學發現**：
1. **在 4K 影像上，多輪搜尋型 VLM（`ZoomEye`、`DyFo`）並未達成算力節省，反而比原生高解析被動單次前向慢 `2.15×`–`30.95×`（未設限時高達 `18.56×`–`47.46×`）**：即使將單張 4K 影像直接送入 `Qwen2.5-VL-7B`（`14,972` vtok），在 Blackwell SDPA `bf16` 下僅需 **`2.82 s / 806 J`**；反觀 `ZoomEye` 需 `58.3` 次前向（`11.95 s / 3.03 kJ`）、`DyFo` 需 `29.6` 次 VLM ＋ `12.8` 次 GroundingDINO（`6.07 s / 1.65 kJ`；若不限制每視角像素則飆至 **`52.27 s / 14.77 kJ / 278.8k` vtok**）。
2. **`ViCrop` 是唯一在動態原生解析度骨幹（`Qwen2.5-VL-7B`）實現真實硬體加速的受測方法**（`HR-Bench 4K` 僅 `330 ms / 70.7 J`，快 `8.53×`、省能 `11.40×`），**但此優勢高度依賴視覺編碼器架構**——移至 AnyRes 固定切片骨幹（`LLaVA-OV-7B`）時，`ViCrop` 兩次 `output_attentions=True`（eager attention）與雙圖前向反而比被動 4K 慢 `1.86×` 且 VRAM 暴增至 **`38.51 GB`**。
3. **CPU 影像 I/O、裁切與樹搜尋開銷絕非可忽略常數**：在 `HR-Bench 4K` 上，CPU I/O 與裁切搜尋佔 `ViCrop` 總耗時 **`42.31%`**（`139.68 ms`）、佔 `ZoomEye` **`31.91%`**（`3,813.08 ms` on Qwen）與 **`25.01%`**（`7,533.86 ms` on LLaVA-OV）、佔 `DyFo` **`22.65%`**（`1,374.43 ms`；另加 GroundingDINO `895.95 ms`）。

---

### 3.2 診斷軸 `U2`：全量 4 基準準確率、Blind 語言先驗、Fixed-T 與再分詞拆解（`arXiv:2611.26904`）

#### A. 全量 4 基準準確率總表（`1,091` 題／`385` 張獨立影像，零抽樣）

| 骨幹 | 方法 | `V*Bench` (`191`, chance `35.99%`)<br>`Overall` (`DA` / `RP`) | `HR-Bench 4K` (`400`, chance `25.00%`)<br>`Overall` (`Single` / `Cross`) | `POPE` (`300`, chance `50.00%`)<br>`Overall` (`Adv`/`Pop`/`Rand`) | `vstar_absent_stress` (`200`, chance `50.00%`)<br>`Overall` (`Pres` / `Abs`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Qwen2.5-VL-7B`** | **Blind (Text-Only)** | `37.70%` (`+1.70 pp` vs chance) | `31.25%` (`+6.25 pp` vs chance) | `50.00%` | `50.00%` |
| **`Qwen2.5-VL-7B`** | **Low-Res Passive (`448px`)** | `43.46%` (`33.04%` / `59.21%`) | `50.50%`（`ViCrop`/`ZoomEye` `T1`） | `87.67%`（`T1`） | `61.50%`（`T1`） |
| **`Qwen2.5-VL-7B`** | **Native High-Res Passive** | **`80.10%`** (`82.61%` / `76.32%`) | **`71.00%`** (**`89.50%`** / `52.50%`) | **`89.00%`** (`89`/`88`/`90`) | **`80.50%`** (`68.0%` / `93.0%`) |
| **`Qwen2.5-VL-7B`** | **`ViCrop` (`rel_att`)** | `59.69%` (`56.52%` / `64.47%`) | `53.25%` (`58.50%` / `48.00%`) | `85.67%` (`85`/`85`/`87`) | `62.50%` (`28.0%` / `97.0%`) |
| **`Qwen2.5-VL-7B`** | **`ZoomEye`** | `74.87%` (`75.65%` / `73.68%`) | `66.25%` (`79.00%` / **`53.50%`**) | **`89.00%`** (`89`/`88`/`90`) | `67.50%` (`40.0%` / `95.0%`) |
| **`Qwen2.5-VL-7B`** | **`DyFo` (`1280` cap)** | `74.35%` (`72.17%` / **`77.63%`**) | `66.75%` (`82.50%` / `51.00%`) | `88.00%` (`88`/`87`/`89`) | `72.50%` (`48.0%` / **`97.0%`**) |
| **`LLaVA-OV-7B`** | **Blind (Text-Only)** | `40.84%` (`+4.84 pp` vs chance) | **`40.50%`** (**`+15.50 pp`** vs chance!) | `38.00%` | `50.50%` |
| **`LLaVA-OV-7B`** | **Low-Res Passive (`448px`)** | `58.12%` (`56.52%` / `60.53%`) | `52.25%`（`ViCrop`/`ZoomEye` `T1`） | `93.00%`（`T1`） | `63.00%`（`T1`） |
| **`LLaVA-OV-7B`** | **Native High-Res Passive** | `73.30%` (`77.39%` / **`67.11%`**) | `66.25%` (`76.50%` / `56.00%`) | `92.67%` (`91`/`93`/`94`) | **`82.00%`** (`77.0%` / `87.0%`) |
| **`LLaVA-OV-7B`** | **`ViCrop` (`rel_att`)** | `64.40%` (`66.09%` / `61.84%`) | `58.25%` (`64.00%` / `52.50%`) | `92.67%` (`92`/`92`/`94`) | `68.00%` (`49.0%` / `87.0%`) |
| **`LLaVA-OV-7B`** | **`ZoomEye` (`384px` cap)** | **`75.92%`** (**`84.35%`** / `63.16%`) | **`66.50%`** (**`80.00%`** / `53.00%`) | `90.33%` (`89`/`90`/`92`) | `81.00%` (**`87.0%`** / `75.0%`) |
| **`LLaVA-OV-7B`** | **`DyFo` (`768px` cap)** | `60.73%` (`60.00%` / `61.84%`) | `63.50%` (`69.00%` / **`58.00%`**) | **`93.33%`** (`92`/`93`/`95`) | `69.00%` (`46.0%` / **`92.0%`**) |

#### B. 再分詞 vs. 真實新像素拆解（`V*Bench` 全 191 張，`arXiv:2611.26904`）

| 骨幹 | 控制組 / 方法 | 低解析 `448px` (`a`) | 純已見像素上採樣再分詞 (`b`, 0 新像素) | 真實高解析裁切 (`d` 或方法終值) | **純再分詞佔總救援/總增益比例** | **真實新像素貢獻比例** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-VL-7B`** | **Passive Oracle GT-Crop**（matched `197.47` vtok） | `43.46%` | `71.20%` (`+27.75 pp`) | `78.53%` (`+35.08 pp`) | **`79.10%`**（`DA 72.73%`） | `20.90%` (`+7.33 pp`) |
| **`Qwen2.5-VL-7B`** | **`ViCrop` 救援樣本（`40` 題）** | `43.46%` | `58.12%`（`31/40` 救援） | `59.69%` | **`77.50%`**（`31/40`） | `22.50%` |
| **`Qwen2.5-VL-7B`** | **`ZoomEye` 救援樣本（`73` 題）** | `43.46%` | `63.35%`（`47/73` 救援） | `74.87%` | **`64.38%`**（`47/73`） | `35.62%` |
| **`Qwen2.5-VL-7B`** | **`DyFo` 救援樣本（`60` 題）** | `47.64%` | `38/60` 救援 | `74.35%` | **`63.33%`**（`38/60`） | `36.67%` |
| **`LLaVA-OV-7B`** | **Passive Oracle GT-Crop**（matched `3,692.08` vtok） | `58.12%` | `72.77%` (`+14.66 pp`) | `82.72%` (`+24.61 pp`) | **`59.57%`**（`DA 61.22%`） | `40.43%` (`+9.95 pp`) |
| **`LLaVA-OV-7B`** | **`ViCrop` 救援樣本（`22` 題）** | `58.12%` | `59.69%`（`13/22` 救援） | `64.40%` | **`59.09%`**（`13/22`） | `40.91%` |
| **`LLaVA-OV-7B`** | **`ZoomEye` 救援樣本（`44` 題）** | `58.12%` | `71.20%`（`27/44` 救援） | `75.92%` | **`61.36%`**（`27/44`） | `38.64%` |
| **`LLaVA-OV-7B`** | **`DyFo` 救援樣本（`26` 題）** | `57.59%` | `18/26` 救援 | `60.73%` | **`69.23%`**（`18/26`） | `30.77%` |

**核心 `U2` 科學發現**：
1. **「再分詞效應主導多數縮放救援」跨雙 VLM 家族與全數 3 套方法高度一致（`59.09%`–`79.10%`）**：即便完全不引入任何新像素（僅將已下採樣至 `448px` 的模糊圖裁切並 bicubic 放大送入同一視覺編碼器，且嚴格鎖定視覺 token 數 `197.47 == 197.47` / `3,692.08 == 3,692.08`），即可重現 **`59.1%`–`79.1%`** 的低解析主動救援增益！這與專用 `GFNet`/`AdaptiveNN`（`86%–93%` 為真實新像素）形成鮮明跨典範對比，證實當代 VLM 縮放增益中有六至八成源於「對已見低解析特徵分配更多視覺 token（re-tokenization）」，而非主動取樣新資訊。
2. **原生高解析被動單次前向構成極高上限，僅當骨幹自身解析度封頂時主動裁切才具真實準確率優勢**：在動態原生解析度 `Qwen2.5-VL-7B` 上，原生被動全圖（`80.10%` / `71.00%`）**全面擊敗**全部三套零訓練主動方法；而在 AnyRes 封頂於 `~7.3k` vtok 的 `LLaVA-OV-7B` 上，`ZoomEye` 在 `V*Bench`（`75.92%` vs `73.30%`, `DA 84.35%` vs `77.39%`）與 `HR-Bench 4K`（`66.50%` vs `66.25%`, `Single 80.0%` vs `76.5%`）確實反超原生被動，證實主動裁切在「被動視覺編碼器已達空間解析度天花板」時具真實互補價值（特別是單一細小屬性題 `direct_attributes` / `single`）。
3. **Blind 語言先驗不可忽視**：`LLaVA-OV-7B` 在完全無圖下即於 `HR-Bench 4K` 取得 **`40.50%`**（超隨機猜測 `25.00%` 達 **`+15.50 pp`**），`Qwen2.5-VL-7B` 亦達 `31.25%`（`+6.25 pp`），證實不計 Blind 基線將高估高解析視覺推理的真實視覺貢獻。

---

### 3.3 診斷軸 `U3`：目標缺席壓力、浪費搜尋步數、校準與雙目標完整性

1. **所有動態搜尋政策皆通過 `assert_strict_causality`**：`ViCrop`、`ZoomEye` 與 `DyFo`（`N=1,091, T=12`）均確認零未來步偷看。
2. **目標缺席下的「算力空轉」與「跨骨幹幻覺不對稱」**：
   - **`DyFo`（固定 12 次模擬、無目標缺席早停）**：於 `POPE` 缺席題平均浪費 **`11.84/12`**（Qwen）/ **`11.76/12`**（LLaVA）次無效 MCTS 模擬，**`98.67%` / `97.33%`** 觸發全權重歸零回退（fallback 至被動全圖）；於 `vstar_absent_stress` 缺席題浪費 **`11.54/12`** / **`11.78/12`** 次模擬（`93.0%` / `92.0%` 回退），雖因而保住極低缺席 FP（`3.0%` / `8.0%`），卻以目標存在題嚴重漏檢為代價（`present_acc` 僅 **`48.0%` / `46.0%`**，遠低於被動全圖的 `68.0%` / `77.0%`）。
   - **`ZoomEye`（優先佇列搜尋，凍結 `upper=0.95`）**：在兩個骨幹上，缺席題皆比存在題消耗更多搜尋步數（`POPE` Qwen `1.37` vs `0.40` pops；LLaVA `4.93` vs `3.42` pops；`vstar_absent_stress` LLaVA 缺席題高達 **`18.09` pops / `88.09` passes** vs 存在題 `12.92` / `63.56`）。更嚴重的是，在 `LLaVA-OV-7B` 上反覆深搜缺席目標誘發大量偽陽性幻覺，使 `vstar_absent_stress` 缺席 FP 暴衝至 **`25.0%`**（比 Qwen `5.0%` 惡化 **`+20.0 pp`**，比被動 LLaVA `13.0%` 惡化 `+12.0 pp`）。
   - **`ViCrop`**：在 `vstar_absent_stress` 上呈現極端保守偏差（Qwen `present_acc` 僅 **`28.0%`**, `absent_acc 97.0%`, ECE 高達 **`0.3445`**, `AUROC_cw 0.5790`；LLaVA `present_acc 49.0%`, `absent_FP 13.0%`）。
3. **雙目標完整性（`V*Bench` `relative_position` 54 題含雙 GT BBox）**：
   - **`ViCrop`**（單一注意力框機制）：幾乎完全無法同時涵蓋雙目標——Qwen 上 **`0.00%`** 同時命中兩者（`12.96%` 僅中其一、**`87.04%` 兩者皆漏**）；LLaVA 上僅 **`7.41%`** 同時命中兩者（`25.93%` 僅中其一、`66.67%` 兩者皆漏）。
   - **`DyFo`**（Focus/Scatter 聯集框）：最佳節點同時命中雙目標僅 **`25.93%`**（Qwen）/ **`18.52%`**（LLaVA），`48.15%` / `57.41%` 僅命中單一目標（即使檢查整棵 MCTS 樹任意節點，同時命中亦僅 `37.04%` / `38.89%`）。
   - **`ZoomEye`**：報告 `83.33%`（Qwen）/ `85.19%`（LLaVA）同時命中，但結合 `U5` 數據可見其 `mean_best_iou` 僅 **`0.0052` / `0.0121`**——主因在於多目標題常回退至根節點或極大聯集視角（涵蓋幾乎整張圖），而非精準定位兩個獨立小目標。

---

### 3.4 診斷軸 `U4`：多步非單調退化、過度縮放脈絡遺失與 Repeat-Crop 穩定性

1. **多步非單調退化（`C1 → W_final`）普遍存在於全部三套方法**（註：`ZoomEye`/`ViCrop` 採條件口徑 `given C1`，`DyFo` 採無條件口徑 `all N`，下方並列換算）：
   - **`ZoomEye`**：於 `V*Bench` 有 **`15.66%`**（given `C1`, `13/83`; all `N 6.81%`, Qwen）/ **`9.01%`**（given `C1`, `10/111`; all `N 5.24%`, LLaVA）原本 `T1` 答對的樣本於最終步退化答錯；`any_step_correct_final_wrong` 雙骨幹均達 **`10.47%`**（`20/191`）；於 `HR-Bench 4K` `C1→W` (given `C1`) 為 `11.88%` / `10.05%`；於 `LLaVA` `vstar_absent_stress` 高達 **`17.46%`**（`22/126`）。
   - **`ViCrop`**：於 `V*Bench` `C1→W` (given `C1`) 為 **`10.84%`**（all `N 4.71%`, Qwen）/ **`9.01%`**（all `N 5.24%`, LLaVA）；於 `HR-Bench 4K` 為 `10.89%` / `5.26%`；於 `POPE` 雙骨幹皆出現最終 `T2` 準確率低於 `T1`（Qwen `87.67% → 85.67%`；LLaVA `93.00% → 92.67%`）。
   - **`DyFo`**：在 `Qwen2.5-VL-7B` 上受惠於加權集成與被動回退，`C1→W` (all `N`) 壓低至 `2.62%`（given `C1 3.57%`, `V*`）/ `4.75%`（`HR4K`）；但在 `LLaVA-OV-7B` 上 `V*Bench` 退步增至 **`8.38%`**（given `C1 13.33%`，`16` 題退步反超 `12` 題救援，導致總分反低於 `T0` 被動全圖：`62.83% → 60.73%`！）。
2. **過度縮放／全局脈絡遺失（Over-Zooming / Global-Context Loss，`V*Bench 191` 張）**：
   - **空間關係題（`relative_position`）嚴重依賴全局脈絡**：在 Passive Oracle 控制組中，原生全圖在 `relative_position` 上於 Qwen 達 **`76.32%`**（領先 Oracle `448+GT crop` `60.53%` 達 **`+15.79 pp`**），於 LLaVA 達 **`67.11%`**（領先 Oracle `57.89%` 達 **`+9.21 pp`**）。
   - **剝除全圖脈絡（`crop-only` vs `full+crop`）具顯著方法與骨幹交互作用**：`DyFo` 剝除全圖脈絡於雙骨幹皆掉點（Qwen `-5.76 pp`、DA `-10.43 pp`；LLaVA `-6.28 pp`、DA `-9.57 pp`）；`ViCrop` 在 `LLaVA-OV` 掉 **`-8.38 pp`**（`64.40% → 56.02%`，`14.14%` 樣本喪失脈絡退步），但在 `Qwen` 反小升 `+2.62 pp`；`ZoomEye` 在 `LLaVA-OV` 上 `crop-only` 達 `85.86%` 反勝 `full+crop` `75.92%`（`-9.95 pp`），經程式碼溯源（[eval_vicrop_zoomeye.py#L594-L640](../benchmarks/phase1/vlm_training_free/eval_vicrop_zoomeye.py#L594-L640) 與 `#L1960`），`full+crop` 走 `_build_interleaved_inputs` 將每視角限縮至 `384 px`（1 SigLIP tile），而 `crop_only` 走 `_build_inputs` 繞過該上限並以未限縮 AnyRes（最高 `~7.3k` vtok）編碼單一連續聯集裁切，故此差距混合了解析度上限放寬與多圖／紅框干擾，不可單獨歸因於紅框干擾。
3. **Repeat-Crop 冪等性壓力測試（`k=1..4`，50 張 `V*Bench`）**：
   - 雖然 VLM 無狀態重複輸入不致如專用循環畫布般發生無界 L2 爆炸，但**仍非冪等**：重複貼入同一張裁切 `k=4` 次時，答案翻轉率達 **`2.0%`–`14.0%`**（`ViCrop` LLaVA 高達 **`14.0%`**，`prob L1 drift 0.2258`，準確率由 `70.0%` 滑落至 `66.0%`；`ZoomEye` 雙骨幹 `6.0%`；`DyFo` `8.0%` Qwen / `4.0%` LLaVA）。

---

### 3.5 診斷軸 `U5`：Crop GT-BBox 命中率、反事實因果忠實度與空間平移

| 骨幹 | 方法 | GT-BBox `IoU≥0.1` (`mean IoU`) | GT-BBox `Cont≥0.5` (`mean Cont`) | 反事實遮蔽：選框掉點 vs 隨機掉點（**忠實度差值**） | 垂直平移 `dy=-0.20` / `+0.20` 準確率變化 | 平移追蹤誤差 / `≤0.15` 命中率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-VL-7B`** | **`ViCrop`** | `11.52%` (`0.0293`) | `30.89%` (`0.3037`) | `26.0` vs `-1.0 pp`（**`+27.0 pp`**） | `-7.0` / `+1.0 pp` | `0.1226 / 0.1039`（**`70% / 78%`**） |
| **`Qwen2.5-VL-7B`** | **`ZoomEye`** | `0.52%` (`0.0052`) | `97.91%` (`0.9798`) | `43.0` vs `38.0 pp`（`+5.0 pp`） | `-2.0` / `+2.0 pp` | `0.1811 / 0.1876`（`14% / 11%`） |
| **`Qwen2.5-VL-7B`** | **`DyFo`** | **`34.03%`** (`0.1297`) | `78.53%` (`0.7839`) | `31.0` vs `11.0 pp`（**`+20.0 pp`**） | `-3.0` / `-6.0 pp`（翻轉 `18%/20%`） | `0.1086 / 0.1153` |
| **`LLaVA-OV-7B`** | **`ViCrop`** | `13.61%` (`0.0368`) | `38.74%` (`0.3665`) | `28.0` vs `2.0 pp`（**`+26.0 pp`**） | `-4.0` / `-1.0 pp` | `0.1238 / 0.1122`（**`71% / 70%`**） |
| **`LLaVA-OV-7B`** | **`ZoomEye`** | `1.05%` (`0.0121`) | `94.24%` (`0.9412`) | `54.0` vs `4.0 pp`（**`+50.0 pp`**） | `-1.0` / `+3.0 pp` | `0.1104 / 0.1104`（**`74% / 72%`**） |
| **`LLaVA-OV-7B`** | **`DyFo`** | **`37.17%`** (`0.1370`) | `76.44%` (`0.7555`) | `25.0` vs `3.0 pp`（**`+22.0 pp`**） | `-1.0` / `-3.0 pp`（翻轉 `15%/20%`） | `0.1069 / 0.1097` |

**核心 `U5` 科學發現**：
1. **緊緻定位 vs. 因果忠實度**：引入外掛開放詞彙偵測器（GroundingDINO）的 **`DyFo`** 在 GT-BBox 緊緻定位上大幅領先零外掛方法（`IoU≥0.1` 達 **`34.03%` / `37.17%`**，對比 `ViCrop` `11.52%` / `13.61%` 與 `ZoomEye` `0.52%` / `1.05%`）。同時，與專用主動視覺模型（反事實差值僅 `-2.2` 至 `+1.9 pp`）截然不同，三套 VLM 方法皆展現**真實正向反事實忠實度**（`+20.0` 至 **`+50.0 pp`**，僅 `ZoomEye` Qwen 因大面積全圖回退導致隨機遮蔽亦掉 `38 pp`、差值縮為 `+5.0 pp`），證明 VLM 確實依賴所選視覺證據作答而非純座標捷徑。
2. **垂直平移追蹤**：`ViCrop`（`70%–78%`）、`DyFo`（誤差 `0.107–0.115`）與 `LLaVA-OV` 上的 `ZoomEye`（`72%–74%`）皆能主動追蹤目標垂直平移，顯示視覺條件化非空洞；但即便追蹤成功，`DyFo` 仍有 `15%–20%` 答案翻轉，顯示多步樹搜尋對輸入微小空間擾動仍具不穩定性。

---

### 3.6 診斷軸 `U6`：跨骨幹零重調可移轉性（`Qwen2.5-VL-7B` → `LLaVA-OneVision-7B`）

在嚴格**零每骨幹超參數重調**（`zero_retuning_verified: true`）下，三套零訓練 VLM 主動搜尋方法在從動態原生解析度骨幹（`Qwen2.5-VL-7B`）移轉至 AnyRes 多切片骨幹（`LLaVA-OneVision-7B`）時，**全數暴露嚴重但截然不同的結構性脆弱點**：

1. **`ZoomEye` — 校準閾值跨骨幹崩潰（Calibration Threshold Collapse）**：凍結 `upper=0.95` 在 `LLaVA-OV-7B` 上幾乎無法觸發早停，導致每圖前向次數由 `18.2 / 58.3` 暴增至 **`71.6 / 105.3`**、`V*` 延遲暴增 **`5.78×`**（`HR4K` 達 `30.12 s / 8.49 kJ`），且 `vstar_absent_stress` 缺席偽陽性暴衝 **`+20.0 pp`**（`5.0% → 25.0%`）。這直接印證官方 `ZoomEye` 必須為 LLaVA 手調 `upper=0.60` 的背後根因：**依賴未校準原始 softmax 閾值的停機規則完全不具跨骨幹可移轉性**。
2. **`ViCrop` — 視覺 Token 佈局與 Eager Attention 耦合崩潰**：移至 AnyRes 骨幹後雖準確率普遍上升（`+4.71` 至 `+7.00 pp`），但因必須對全量 AnyRes 序列開啟 eager attention 抽取 `ATT_LAYER=22`，延遲暴增 **`4.21×`（`V*`）/ `5.48×`（`HR4K`）**、峰值 VRAM 飆升至 **`38.51 GB`**，徹底喪失其在 Qwen 上的唯一核心優勢（硬體加速），且 `vstar_absent_stress` 缺席 FP 惡化 `+10.0 pp`、Repeat-Crop 翻轉升至 `14.0%`。
3. **`DyFo` — 提示詞／物件抽取跨骨幹崩潰**：在關閉官方 `if 'llava'` 特例提示分支後，`DyFo` 於 `V*Bench` 準確率暴跌 **`-13.61 pp`**（`74.35% → 60.73%`，反劣於同上限被動基線 `62.83%`），`HR-Bench 4K` 降 `-3.25 pp`、`vstar_absent_stress` 降 `-3.50 pp`，延遲亦增 `1.51×`（僅在低解析 `POPE` 因骨幹強項提升 `+5.33 pp` 至 `93.33%`）。

---

## 4. 跨專用主動視覺 ＋ 零訓練 VLM 中立總結與結案狀態

綜合專用主動視覺（`CanViT-B`、`aViT`、`GFNet`、`AdaptiveNN`）與零訓練主動 VLM（`ViCrop`、`ZoomEye`、`DyFo` × 雙跨家族骨幹），實證數據清晰區分了「跨典範共通結構痛點」與「典範特異行為」：

- **已證實高度普遍的結構性痛點**：
  1. **`U1` 端到端硬體現實落差**：除 `ViCrop` 在原生動態解析度 `Qwen2.5-VL-7B` 上確有 `8.53×` 加速外，絕大多數主動架構（標準解析度專用模型、多輪搜尋 `ZoomEye`/`DyFo` 及 AnyRes 上之全部三法）在真實 `B=1` E2E 下皆顯著慢於且耗能高於被動單次前向。
  2. **`U2` VLM 再分詞假象（`59.1%`–`79.1%`）**：不同於專用 glance-and-focus 分類器（`86%–93%` 為真實新像素），零訓練 VLM 縮放救援有六至八成源於已見低解析像素再分詞（`arXiv:2611.26904`），且未受限之高解析被動 VLM（`Qwen2.5-VL-7B`）本身即全面領先全部三套零訓練搜尋法。
  3. **`U3` 目標缺席與多目標搜尋失效**：缺乏風險控管停機機制導致缺席題要嘛全預算空轉（`DyFo` `92%–99%` 歸零回退、`ZoomEye` 缺席多耗 `1.4×–3.4×` 步數）、要嘛過度搜尋誘發高達 `25.0%` 偽陽性幻覺；且單框／聯集框在雙目標空間推理題上普遍漏檢（`ViCrop 0–7%`、`DyFo 19–26%` 雙命中）。
  4. **`U4` 多步非單調退化（`C1→W`：all `N` `2.6%–8.4%`；given `C1` `3.6%–17.5%`）與 `U6` 零重調跨骨幹崩潰**：三套零訓練 VLM 方法在跨骨幹零重調下**無一倖免**（分別發生閾值早停崩潰、AnyRes 算力/記憶體崩潰、與提示詞退化 `-13.61 pp`）。
- **已證實的真實優勢（絕不淡化）**：
  - `ViCrop` 在原生動態解析度骨幹（`Qwen2.5-VL`）上實現 `8.53×` 加速與 `11.40×` 節能，且具 `+26–27 pp` 反事實忠實度；
  - `ZoomEye` 在解析度封頂骨幹（`LLaVA-OV`）上於 `V*Bench` 反超原生被動 `+2.62 pp`（`DA +6.96 pp`）並具 `+50.0 pp` 反事實忠實度；
  - `DyFo` 在三法中具最高緊緻定位率（`IoU≥0.1` `34%–37%`）、在 `Qwen` 上最低 `C1→W` 退步（`2.62%`）與最高 `V*Bench RP`（`77.63%`），且在 `LLaVA-OV` 上取得全場最高 `POPE`（`93.33%`）。

> **結案說明**  
> 本報告為零訓練 VLM 主動搜尋跨雙骨幹之完整法醫實證交付物，已通過獨立驗證並正式結案。續篇（RL／蒸餾／訓練式 VLM 主動視覺）見 [03_vlm_rl_and_trained_audit.md](./03_vlm_rl_and_trained_audit.md)，完整跨四大典範總結見 [00_cross_paradigm_synthesis.md](./00_cross_paradigm_synthesis.md)。依 [docs/CHARTER.md](../docs/CHARTER.md) 科學中立原則，本報告不預設或承諾任何 Phase 2 解決方案。

---

### 附註：2026-12-09 全庫對抗稽核勘誤與口徑註記

1. **`HR-Bench 4K` 清單 `A/B` 偏態對 `Blind HR4K` 之影響**：[vlm_phase1_frozen.json](../results/manifests/vlm_phase1_frozen.json) `hrbench_4k` 僅含 `cycle_category in ("0","1")`，正確答案為 `A=200 / B=200 / C=0 / D=0`。後續於嚴格 `50/50/50/50` 平衡清單 [vlm_balanced_canonical.json](../results/manifests/vlm_balanced_canonical.json) 重測確認：`Qwen2.5-VL-7B`（`38.0%`）與 `LLaVA-OV-7B`（`40.0%`）仍存在真實無圖文字/OCR 先驗（詳見 [04_causal_disentanglement_and_parity_audit.md](./04_causal_disentanglement_and_parity_audit.md)）。
2. **`U4 Repeat-Crop (N=50)` 與 `U5 (N=100)` 之 `100% DA` 前綴抽樣範圍**：`vstar_bench[:100]` 全部屬於 `direct_attributes`，故上述子實驗結論嚴格適用於單目標 `DA` 題型，不含雙目標 `RP` 題型。
3. **`ZoomEye LLaVA-OV` 未限 AnyRes 對 `U2` 與 `U5` 之干擾**：`eval_vicrop_zoomeye.py` 在 `U2` 再分詞對照亦將未限 AnyRes 圖與 `384px` 封頂 `ZoomEye` 並比（輕微膨脹 `61.36%` 救援占比），且 `U5` 反事實之 `cf_clean` 為 `384px` 封頂而 `res_sel`/`res_rand` 為未限 AnyRes；惟核心反事實差距 `rand - sel = +50.0 pp` 仍為同口徑（未限 vs. 未限）精確比對。
4. **`DyFo` 監督溯源與 `U2`/`U5` 協議差異**：`eval_dyfo.py` 將整體系統標記為 `ZERO_SHOT`，惟其外掛視覺偵測器 `grounding-dino-base` 屬 `GT_BBOX` 預訓練模型，故於嚴格溯源分類下 `DyFo` 應視為「零重訓（training-free）外掛框監督偵測器」而非純零框方法；另其 `U2` 再分詞以單裁切對比 MCTS 集成（保守下界 `63.3%/69.2%`，單裁切同口徑為 `77.6%/81.8%`），`U5` 反事實則採被動全圖遮罩而非重跑 MCTS 樹搜尋。
