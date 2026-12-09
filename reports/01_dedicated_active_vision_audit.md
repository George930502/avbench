# Phase 1 法醫報告 01：專用主動視覺模型與被動解析度交叉點（`U1`–`U5`）

> **憲法治理**：[docs/CHARTER.md](../docs/CHARTER.md)（Problem-First Scientific Discovery、Zero-Defect Verification Harness、Strict Scientific Neutrality）  
> **實驗紀錄與總結**：[docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md)｜[docs/PITFALLS.md](../docs/PITFALLS.md)｜**跨四大典範總結**：[00_cross_paradigm_synthesis.md](./00_cross_paradigm_synthesis.md)  
> **硬體環境**：單卡 NVIDIA RTX PRO 6000 Blackwell Max-Q（96 GB GDDR7, `sm_120`, PyTorch `2.11.0+cu128`, 50 Hz NVML trapezoidal energy integration）  
> **範圍**：嚴格限定於專用主動視覺模型（`CanViT-B`、`aViT`、`GFNet`、`AdaptiveNN`）＋ 被動單次前向（`DINOv2-B/14`、`ResNet-50`、`DeiT-S`）之 `U1`–`U5` 法醫稽核。本報告嚴守科學中立，不預設或承諾任何 Phase 2 解決方案。  
> **同口徑補充對齊（2026-12-09）**：經 [phase1_parity_verification.json](../results/phase2/phase1_parity_verification.json) 以與 `DINOv2` 完全對齊之 16-epoch `CanViTParityProbe`（`LN+Drop+BN2d+Conv1x1`、`ScaleJitter[0.5,2.0]`、`T=1,4,8,16` 監督）重測後，`aViT` ADE20K val mIoU 自 Phase 1 實測 `42.90%` 提升至 **`44.27%`**（`+1.37 pp`；`T1=36.43% / T4=41.74% / T8=43.18% / T16=44.27%`），與被動 `DINOv2-B/14`（`47.76%`）之真實差距縮小為 **`-3.49 pp`**（原 `-4.86 pp`；詳見 [04_causal_disentanglement_and_parity_audit.md](./04_causal_disentanglement_and_parity_audit.md)）。

---

## 1. 溯源、驗證閘門與文碼一致性（Provenance, Verification Gates & Code-to-Report Integrity）

所有專用主動視覺評測腳本均已通過逐行覆核，並全面比對 [src/avbench/core/invariants.py](../src/avbench/core/invariants.py) 的四大自動化閘門、`ruff check` 與 `python3 -m py_compile`。驗證期間於 [eval_gfnet_adaptivenn.py](../benchmarks/phase1/dedicated/eval_gfnet_adaptivenn.py)（`profile_e2e_and_gpu`）攔截一項量測瑕疵（原先在 GPU-only 動態早停計時中僅重複推論第 #0 張影像）；修正為預載全部 128 張影像並於獨佔鎖定下重新執行後，始獲最終放行。

| 交付工件 | 腳本與原始 JSON（Verbatim 來源） | 監督溯源（`SupervisionTag`） | 通過之驗證閘門 |
| :--- | :--- | :--- | :--- |
| **Passive `DINOv2-B/14` Crossover** | [eval_dinov2_passive_crossover.py](../benchmarks/phase1/dedicated/eval_dinov2_passive_crossover.py)<br>[dinov2_passive_crossover.json](../results/dedicated/dinov2_passive_crossover.json) | 凍結 `SELF_SUPERVISED` 骨幹 ＋ 16-ep ADE20K 訓練集線性分割探針（`118,422` params，與 `CanViT` 精確對等；`train_val_stem_overlap=0`） | `assert_no_null_or_nonfinite`、`assert_complete_benchmark_report`、`ruff`、`py_compile` |
| **`aViT` (`Small-ML/aViT`)** | [eval_avit_ade20k.py](../benchmarks/phase1/dedicated/eval_avit_ade20k.py)<br>[avit_ade20k.json](../results/dedicated/avit_ade20k.json) | `SELF_SUPERVISED`（`avit_dinov2_vitb14_reg_512.pt`）＋ 16-ep ADE20K 訓練集密集分割探針（`IMAGE_LABEL`, `116,886` params；HF 上無官方 ADE20K 探針） | `assert_strict_causality`、`assert_zero_bbox_claim`、`assert_cal_set_untouched`、`assert_no_forbidden_metadata`、`assert_no_null_or_nonfinite`、`assert_complete_benchmark_report`、`ruff`、`py_compile` |
| **`GFNet` & `AdaptiveNN`** | [eval_gfnet_adaptivenn.py](../benchmarks/phase1/dedicated/eval_gfnet_adaptivenn.py)<br>[gfnet_adaptivenn.json](../results/dedicated/gfnet_adaptivenn.json) | 官方 ImageNet-1k 權重（`IMAGE_LABEL`，零 bbox）；`AdaptiveNN` 無公開 STSD 權重（已透明登錄） | 全數四大閘門（`assert_strict_causality`、`assert_session_disjoint_splits`、`assert_cal_set_untouched`、`assert_zero_bbox_claim`、`assert_no_forbidden_metadata`、`assert_no_null_or_nonfinite`、`assert_complete_benchmark_report`）、`ruff`、`py_compile` |
| **`CanViT-B`（前期已驗證）** | [canvit_ade20k_baseline.json](../results/dedicated/canvit_ade20k_baseline.json)<br>[canvit_write_leakage_anatomy.json](../results/dedicated/canvit_write_leakage_anatomy.json)<br>[canvit_repeat_crop_anatomy.json](../results/dedicated/canvit_repeat_crop_anatomy.json) | `SELF_SUPERVISED`（`canvitb16-add-vpe`, 512px）＋ 官方 ADE20K 線性分割探針（`s512_c32` / `s512_c64`） | 已於前期基準與畫布解剖實驗驗證（註：前期 `CanViT-B` 硬體計時採 GPU-staged tensor；為求嚴格公平，下文同時並列被動模型之 GPU-only 與 E2E 數據） |

---

## 2. 跨模型執行摘要矩陣（`U1`–`U5`，嚴格科學中立）

| 模型（領域） | **`U1`：真實硬體（`B=1` 與 Batched）vs. 被動** | **`U2`：主動增益 vs. 再分詞 / `Fixed-T`** | **`U3`：目標缺席 / OOD / 偏移停機** | **`U4`：多步凝視單調性與 Repeat-Crop（`k=16`）** | **`U5`：反事實忠實度（Fixated vs. Random Mask）** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Passive `DINOv2-B/14`**<br>（ADE20K `518px`, 1,369 toks） | **優勢（`<=1022px`）**：`B=1` E2E `6.15 ms` / `1.392 J`（GPU `3.27 ms` / `0.897 J`）；`B=32` GPU `2.27 ms` / `0.607 J`。<br>**失效（`>=2044px`）**：`2044px`（`21,316` toks）升至 `179.35 ms` / `40.30 J`（`B=1`）；`4088px`（`85,264` toks）高達 `1,622.45 ms` / `408.65 J`（`B=32` 佔 `77.33 GB`）。 | `518px` = **`47.76%`**（領先 `CanViT-B c32 T21` `+3.54..+3.70 pp`、領先 `aViT T16` `+4.86 pp`）。<br>**再分詞占比**：`112->518` bicubic（0 新像素）即達 `45.80%`（`+14.27 pp` 總增益中 **`86.24%`** 為再分詞；僅 **`13.76%`** `+1.96 pp` 為真實新像素）。 | N/A（`T=1` 單次前向）。 | N/A（`T=1` 單次前向）。 | N/A（單次前向）。 |
| **`CanViT-B` (`s512_c32` / `c64`)**<br>（ADE20K `512px`, 64 toks/glimpse） | **於 `512px` 失效**：`c32 T21` GPU-only `101.15 ms` / `15.76 J`（`B=1`，比被動 `518px` GPU 慢 `31.0×`）與 `12.23 ms` / `3.67 J`（`B=32`，慢 `5.38×`）。<br>**優勢**：低 `B=1` VRAM（`0.70 GB`）；當被動輸入達 `2044px`（`B=1` E2E 與 `B=32` GPU；註：`CanViT-B` 同口徑 `B=1` GPU-only 交叉點為 `4088px`，因 `2044px` 被動 GPU-only `96.00 ms < 101.15 ms`）時，硬體交叉點轉為有利於 `CanViT`。 | `c32` `C2F` `38.55% (T1) -> 44.23% (T21)`；`EG-C2F` 峰於 `44.19% (T16) -> 44.07% (T21)`。`c64` `C2F` `39.58% -> 45.97%`。精確隨機下界 `0.6667%`。 | （已於前期 STSD 去混淆稽核：回顧性 `pred_kl` 於漏看步崩潰；見 [docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md) 與 [docs/PITFALLS.md](../docs/PITFALLS.md)。） | **失效**：`EG-C2F` 於 `T16->T21` 退化 `-0.12 pp`。Repeat-Crop（`k=16`）：`83.2%–95.3%` 寫入能量洩漏至 Outside-ROI（`Write-1` `95.3%`），In-ROI L2 暴增 **`4.945×–5.014×`**，Out-ROI mIoU 掉落 **`-0.60..-1.87 pp`**。 | 未重跑（前期 [canvit_write_leakage_anatomy.json](../results/dedicated/canvit_write_leakage_anatomy.json) 顯示嚴格 `0.0%` 重訪之 ADE20K 非先知 Where 增益於 `T4` 為 `+0.36 pp`、`T8` 為 `-0.24 pp`）。 |
| **`aViT` (`dinov2_vitb14_reg_512`)**<br>（ADE20K `512px`, 平均 `74.59` toks/glimpse） | **於 `512px` 失效**：`B=1` E2E `24.82 ms` / `3.56 J`（`T4`）、`89.40 ms` / `13.67 J`（`T16`，比被動 `518px` E2E 慢 `14.5×`）；`B=32` E2E `11.97 ms` / `3.38 J`（`T16`）。<br>**優勢**：低 `B=1` VRAM（`0.56 GB`［`574.1 MiB`］）；STT 中心凹化平均 `74.59` 個有效 token（為 CanViT 64 tokens 之 `1.165×`）。 | **優勢**：資料集層級 mIoU 於 `T1..T16` 嚴格單調上升（`EG-C2F` `37.56% -> 42.90%`、`C2F` `37.56% -> 42.56%`、`RFS` `35.16% -> 42.58%`）。但仍低於被動 `518px`（`47.76%`）`-4.86 pp`。 | 因果性已驗證（`EG-C2F` 通過 `assert_strict_causality`）。無原生停止頭。 | **混合（關鍵發現）**：Per-cell RMSNorm（`rho_c=1.0`）**消除 L2 暴增**（鎖定於 `27.7128 = sqrt(768)`），**但無法阻止角度／語意漂移**：`k=16` Out-ROI canvas 角度漂移達 `21.35°`（`zoom=1`）/ `14.71°`（`zoom=2`）、readout 漂移 `14.75°` / `23.10°`、Out-ROI mIoU 掉 `-0.25 pp` / **`-2.88 pp`**。逐圖 `EG-C2F`：`34.0%` 於 `T16` 劣於 `T1`、`90.5%` 劣於逐圖峰值（均值掉 `3.64 pp`）。 | **混合**：於 `T=4` 為正向（`18.75%` 面積：fixated 掉 `9.21 pp` vs random `7.30 pp`，差值 **`+1.91 pp`**），於 `T=8` 反轉（`39.06%` 面積：`16.05 pp` vs `17.38 pp`，差值 **`-1.33 pp`**）。 |
| **`GFNet` (`ResNet50-96`, `T=5`)**<br>（ImageNet-V2 `224px` ＋ STSD） | **於 `224px` 失效**：`T5 B=1` E2E `13.46 ms` / `1.517 J`（比被動 `ResNet-50` `4.53 ms` / `0.827 J` 慢 `2.98×`、耗能 `1.84×`）；`dyn(tau=0.80, 2.35 steps)` `7.38 ms` / `0.842 J`（仍慢 `1.63×`、耗能 `1.02×`）；`B=32 T5` `2.90 ms` vs `2.39 ms`（慢 `1.21×`）。 | **優勢**：追平被動 `ResNet-50`（`63.5%` vs `63.2%`，隨機下界 `0.1%`）。500 張對照組中，**`+7.8 pp`**（佔 `+8.4 pp` 總增益之 `92.86%`）來自**真實新取得之高解析像素**（上採樣重算僅 `+1.4 pp`）。 | **混合**：於空白／高斯雜訊 `0.0%` 誤停（`tau>=0.70`，優勢）；**於結構化 OOD 失效**：`scrambled_4x4` 於 `tau=0.80` 觸發 **`21.0%`** 早停（`official_idx_15` 達 `44.0%`）；STSD 道路影像觸發 `5.0%`（`official_idx_15` 達 `14.0%`）。垂直平移 `dy=±0.20`：具部分追蹤能力（`-0.073 / +0.086`），`T5` 掉 `-5.0 / -6.4 pp`。 | **混合**：`C1->W5` 翻轉全體 `3.0%`（給定 `C1` 為 `5.33%`）。GRU 鎖住狀態 L2 norm 有界（`1.085× -> 1.210×` at `k=16`），**但** logit L2 漂移仍達 **`28.82`**、`25.0%` 預測翻轉、準確率 `64.0% -> 60.5%`。 | **弱正向**：遮蔽 `50.06%` 面積：自身掉 `51.6 pp` vs random `50.6 pp`（差值 **`+1.0 pp`**；被動 `ResNet-50` 參考差值 **`+3.8 pp`**）。 |
| **`AdaptiveNN` (`DeiT-S-112`, `T=5`)**<br>（ImageNet-V2 `288px` ＋ STSD） | **於 `224/288px` 失效**：`T5 B=1` E2E `20.69 ms` / `2.447 J`（GPU `16.59 ms` = 被動 `DeiT-S` GPU `1.64 ms` 之 `10.09×`；E2E 為被動 `11.17 ms` 之 `1.85×`，後者具高 CPU 抖動）；`dyn(tau=0.80, 2.89 steps)` `14.21 ms` / `1.469 J`（GPU `9.15 ms` = 被動 GPU 之 `5.57×`）；`B=32 T5` `9.15 ms` vs `3.07 ms`（慢 `2.98×`）。 | **優勢**：追平被動 `DeiT-S`（`69.9%` vs `70.0%`，隨機下界 `0.1%`）。500 張對照組中，**`+7.4 pp`**（佔 `+8.6 pp` 總增益之 `86.05%`）來自**真實新取得之高解析像素**（上採樣重算僅 `+1.2 pp`）。 | **混合／Value-Net 災難性失效**：信心閾值於空白／雜訊 `0.0%` 早停、`scrambled_4x4` 達 **`29.0%`**、STSD 達 `5.5%`（`tau=0.80`）。**原生 PPO value-net（`q40`）對 `100.0%` 空白／雜訊、`94.0%` 拼貼與 `91.5%` STSD 道路場景過早停機**並輸出錯誤 ImageNet 預測！平移 `dy=±0.20`：具部分追蹤（`-0.071 / +0.091`），`T5` 掉 `-2.6 / -2.8 pp`。 | **失效**：`C1->W5` 翻轉全體 `3.6%`（給定 `C1` 為 `5.81%`）。Eq. 20–23 加法狀態 L2 norm **無界暴增**：`1.047× (k=1) -> 1.297× (k=4) -> 1.731× (k=8) -> 2.709× (k=16)`，cosine 跌至 `0.585`，logit 漂移 `13.88`，`17.5%` 預測翻轉，準確率 `69.0% -> 65.5%`。 | **負向／零效應**：遮蔽 `51.19%` 面積：自身掉 `19.6 pp` vs random `21.8 pp`（差值 **`-2.2 pp`**；被動 `DeiT-S` 參考差值 **`0.0 pp`**）。 |

---

## 3. 各診斷軸詳盡實證結果（Verbatim JSON 溯源）

### 3.1 診斷軸 `U1`：端到端硬體縮放與被動交叉點（`B=1` 與 Batched，50 Hz NVML）

#### A. 被動 `DINOv2-B/14` 解析度縮放（`224 px` → `4088 px`, SDPA `bf16`）
來源：[dinov2_passive_crossover.json](../results/dedicated/dinov2_passive_crossover.json)（`u1_passive_resolution_scaling`、`u1_u2_ade20k_passive_accuracy_parity`）。

| 標稱 → 實際解析度 | Patch Tokens（`+5` CLS/reg） | `B=1` E2E `ms/img`（`J/img`） | `B=1` GPU-Only `ms/img`（`J/img`） | `B=32` E2E `ms/img`（`J/img`） | `B=32` GPU-Only `ms/img`（`J/img`） | `B=32` Peak VRAM | ADE20K Val mIoU（16-ep 等價探針） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `112 → 112` | `64` | `3.6616`（`0.6503`） | `2.3530`（`0.3822`） | `1.2353`（`0.1573`） | `0.1325`（`0.0330`） | — | `33.4902%` |
| `224 → 224` | `256` | `3.9379`（`0.7600`） | `2.3799`（`0.5179`） | `1.9436`（`0.3083`） | `0.3963`（`0.1023`） | `0.571 GB` | `42.6793%` |
| `392 → 392` | `784` | `5.3509`（`1.1808`） | `3.0873`（`0.8326`） | `4.1735`（`0.7429`） | `1.1862`（`0.3123`） | `1.048 GB` | `46.5925%` |
| `512 → 518` | `1,369` | `6.1484`（`1.3919`） | `3.2675`（`0.8967`） | `7.6801`（`1.3093`） | `2.2749`（`0.6068`） | `1.578 GB` | **`47.7647%`** |
| `1024 → 1022` | `5,329` | `25.8152`（`5.8067`） | `12.4161`（`3.3445`） | `30.9090`（`5.5779`） | `12.2038`（`3.5879`） | `5.152 GB` | — |
| `2048 → 2044` | `21,316` | `179.3454`（`40.2995`） | `95.9954`（`26.6124`） | `191.2078`（`38.0201`） | `99.3248`（`29.7987`） | `19.590 GB` | — |
| `4096 → 4088` | `85,264` | **`1622.4538`**（`408.6543`） | `1208.0193`（`362.4802`） | `1620.9631`（`397.2720`） | `1206.5553`（`361.9632`） | **`77.334 GB`** | — |

**關鍵 `U1` 交叉點發現**：
1. **於標準解析度基準（`224–518 px`），被動單次模型在準確率與實測耗時／能耗兩端皆全面支配全數四套受測主動視覺架構**：
   - 於 ADE20K（`512/518 px`），被動 `DINOv2-B/14`（`47.76%`）領先 `CanViT-B s512_c32` `T=21`（`44.07%` EG-C2F / `44.23%` C2F）達 **`+3.70 / +3.54 pp`**，同時在 `B=1` E2E 快 **`16.45×`**（`6.15 ms` vs `CanViT` GPU-only `101.15 ms`）、GPU-only 快 **`30.96×`**（`3.27 ms` vs `101.15 ms`）、`B=32` GPU-only 快 **`5.38×`**（`2.27 ms` vs `12.23 ms`）。其亦領先 `aViT T=16`（`42.90%`, `B=1` E2E `89.40 ms` / `13.67 J`）達 **`+4.86 pp`**，且 `B=1` E2E 延遲快 **`14.54×`**、能耗低 **`9.82×`**；並領先先前 `Pyramid-MSB T=21`（`44.29%`）達 **`+3.48 pp`** 且 `B=1` E2E 快 **`9.88×`**。
   - 於 ImageNet-V2（`224/288 px`），儘管具理論 FLOPs 節省，`GFNet`（`T=5` `13.46 ms`、`dyn(tau=0.80, 2.35 steps)` `7.38 ms`）仍比被動 `ResNet-50`（`4.53 ms` E2E、`1.42 ms` GPU-only）慢 **`2.98×` / `1.63×`**；而 `AdaptiveNN`（`T=5` `20.69 ms` E2E / `16.59 ms` GPU、`dyn(tau=0.80, 2.89 steps)` `14.21 ms` E2E / `9.15 ms` GPU）在 GPU 運算上比被動 `DeiT-S`（`1.64 ms` GPU-only；`B=32` E2E `9.15 ms` vs `3.07 ms` = 慢 `2.98×`）慢 **`10.09×` / `5.57×`**。序列式 Python/CUDA kernel launch 延遲與 CPU-GPU 同步開銷在 `B=1` 下徹底抵銷了小裁切塊的理論 FLOPs 減量。
2. **主動視覺真正的硬體優勢區間（`>= 2044 px`）**：
   - 二次自注意力導致被動 `DINOv2-B/14` 延遲自 `518 px`（`6.15 ms`）躍升 `29.2×` 至 `2044 px`（`179.35 ms`, `40.30 J`），並躍升 `263.9×` 至 `4088 px`（`1,622.45 ms`, `408.65 J`, `B=32` 佔 `77.33 GB`）。
   - 因此，固定 token 數主動視覺（`CanViT-B` / `aViT`）擊敗被動單次 ViT 的**實體硬體交叉點**落於 `B=1` E2E（`aViT`）與 `B=32` GPU（`CanViT-B`）的 **`2044 px`**（`CanViT-B` 同口徑 `B=1` GPU-only 交叉點為 **`4088 px`**，因 `2044 px` 被動 GPU-only `96.00 ms` 仍略快於 `CanViT-B` `101.15 ms`；對 `Pyramid-MSB` 之 `B=32` 則為 `1022 px`）。主動視覺真正的硬體價值區間在於**數百萬像素（`>= 2K–4K+`）高解析場景**，而非 `224–512 px` 分類／分割。

---

### 3.2 診斷軸 `U2`：主動新像素增益 vs. 再分詞控制組（`arXiv:2611.26904`）與 `Fixed-T`

密集分割（ADE20K 上之 `DINOv2`）與專用一瞥／掃視分類（ImageNet-V2 上之 `GFNet`/`AdaptiveNN`）呈現截然不同的**典範分歧**：

1. **被動 `DINOv2-B/14` 於 ADE20K（2,000 張驗證影像）**：
   - 原生 `112 px`（64 toks）：`33.4902%`（matched probe）/ `31.4642%`（shared 518 probe）。
   - `112 px -> 518 px` bicubic 上採樣（**0 新像素**，1,369 toks，以原生 `518 px` 訓練之 `probe_518` 評測）：**`45.8010%`**。
   - 原生 `518 px`（1,369 toks）：**`47.7647%`**。
   - **增益拆解**：在 `+14.2745 pp` matched-probe 增益（`+16.3005 pp` shared-probe）中，**`+12.3108 pp`（matched `86.24%` / shared `87.95%`）**純粹源自*將已見的 112px 像素重新分詞為更細的 37×37 token 網格*，僅 **`+1.9637 pp`（`13.76%` / `12.05%`）**來自*真正取得的新高解析像素*！（註：由於 `probe_518` 係訓練於原生 `518 px` 而非上採樣影像，`45.80%` 實為再分詞占比的保守下界。）
2. **`GFNet` 與 `AdaptiveNN` 於 ImageNet-V2（500 張分層對照組，精確隨機下界 `0.1%`）**：
   - **`GFNet-ResNet50-96`**：原生 `Fixed-T`（`1,000 imgs`）`56.3% -> 61.8% -> 61.2% -> 62.5% -> 63.5%`。於 500 張對照組：原生 `53.0% (T1) -> 61.4% (T5)`（總計 `+8.4 pp`）；上採樣 96px 控制組 `52.2% (T1) -> 53.6% (T5)`（重算 `+1.4 pp`）。真實新像素增益 `61.4% - 53.6% = +7.8 pp`（佔總增益 **`92.86%`**）。
   - **`AdaptiveNN-DeiT-S-112`**：原生 `Fixed-T`（`1,000 imgs`）`62.0% -> 68.4% -> 69.7% -> 69.4% -> 69.9%`。於 500 張對照組：原生 `59.6% (T1) -> 68.2% (T5)`（總計 `+8.6 pp`）；上採樣 112px 控制組 `59.6% (T1) -> 60.8% (T5)`（重算 `+1.2 pp`）。真實新像素增益 `68.2% - 60.8% = +7.4 pp`（佔總增益 **`86.05%`**）。
   - **中立判讀**：不同於被動 ViT 密集 token 縮放（`112->518`），專用 glance-and-focus 架構（`GFNet`、`AdaptiveNN`）確實有 **`86%–93%`** 的多步準確率增益源自取得真正的新高解析像素，而非單純多步重複計算。

---

### 3.3 診斷軸 `U3`：目標缺席 / OOD 停機與空間偏移（已通過嚴格因果驗證）

所有停機策略皆通過 `assert_strict_causality`，且 STSD 切分通過 `assert_session_disjoint_splits`（`Set1_train`：243 序列 / 1,263 張；`Set1_cal`：61 序列 / 707 張；`Set2`：178 序列 / 1,807 張；`0` 重疊）。

1. **於非結構化 OOD（`blank_gray`、`gaussian_noise`）之優勢**：
   - 在 softmax 信心閾值（`tau in {0.70, 0.80, 0.90, 0.95}`）下，`GFNet` 與 `AdaptiveNN` 兩者於空白灰圖與高斯雜訊上皆達成 **`0.0%` 誤早停**（`mean_steps = 5.0`；`mean_max_conf_t1`：`GFNet` 為 `0.0387 / 0.1679`，`AdaptiveNN` 為 `0.0035 / 0.0569`）。
2. **失效模式 1 — 結構化 OOD 高信心誤早停（`scrambled_4x4`、`stsd_set2_road`）**：
   - 於 `scrambled_4x4`（100 張），信心閾值 `tau=0.80` 在 `GFNet` 觸發 **`21.0%`** 早停（`T1` 即達 `12.0%`，於 `GFNet` 官方 `idx_15` 閾值下更升至 **`44.0%`**），在 `AdaptiveNN` 觸發 **`29.0%`**（`tau=0.70` 達 `45.0%`）。
   - 於真實世界非 ImageNet 之 `stsd_set2_road`（200 張序列隔離行車記錄器影格），`tau=0.80` 觸發 **`5.0%`**（`GFNet`，`official_idx_15` 下為 `14.0%`）與 **`5.5%`**（`AdaptiveNN`）高信心錯誤早停。
3. **失效模式 2 — `AdaptiveNN` PPO Value-Net 於目標缺席 / OOD 之災難性停機**：
   - 因 `AdaptiveNN` 之 PPO value-net 估計的是*剩餘預期準確率增益*，目標缺席／OOD 輸入會獲得極低價值估計（空白灰圖 `mean_sv_t1 = 0.0181` vs 乾淨影像 `q40 = 0.2047`）。因此，採乾淨影像第 40 百分位價值閾值（`q40`）停機時，會於 **`100.0%`** 空白灰圖（`mean_steps = 1.0`）、**`100.0%`** 高斯雜訊（`1.85` 步）、**`94.0%`** 拼貼圖（`3.08` 步）與 **`91.5%`** STSD 道路影像（`3.045` 步）上過早停機——揭露「*目標已解出*」與「*因場景無解／OOD 而預期無後續增益*」兩者之根本混淆。
4. **垂直空間平移（`dy = ±0.20`, 500 張 ImageNet-V2 影像）**：
   - 兩模型之裁切座標皆呈現部分平移追蹤（`GFNet`：`mean_action_y_shift = -0.0730 / +0.0861`；`AdaptiveNN`：`-0.0712 / +0.0911`），證實具備非空洞視覺條件化而非純靜態先驗，但 `T5` 準確率仍下滑 **`-5.0 / -6.4 pp`**（`GFNet`：`61.4% -> 56.4% / 55.0%`）與 **`-2.6 / -2.8 pp`**（`AdaptiveNN`：`68.2% -> 65.6% / 65.4%`）。

---

### 3.4 診斷軸 `U4`：多步凝視非單調性與 Repeat-Crop 狀態穩定性（`k=1..16`）

本軸揭露**橫跨全部四套專用主動視覺架構最普遍的結構性失效**——不論狀態更新採無界加法（`CanViT-B`、`AdaptiveNN`）、RMS 正規化（`aViT`）或 GRU 閘控（`GFNet`）皆無一倖免：

| 模型 | 狀態更新機制 | Repeat-Crop `k=16` 狀態 L2 Norm 倍率 | Repeat-Crop `k=16` 語意 / 角度 / Logit 漂移 | Repeat-Crop `k=16` 準確率 / mIoU 影響 | 多步凝視逐圖非單調性 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`CanViT-B`**（`s512_c32` / `c64`） | 無界加法 `CanvasAttentionWrite`（每步 3 次寫入） | **`4.945×–5.014×`**（In-ROI）；`83.2%–95.3%` 寫入能量洩漏至 Out-ROI | 嚴重全局寫入洩漏（`Write-1` `95.3%` Out-ROI） | 全數 8 組條件 Out-ROI mIoU 掉落 **`-0.60..-1.87 pp`** | `EG-C2F` 資料集 mIoU 於 `T16`/`T18` 見頂，至 `T21` 退化 `-0.12/-0.08 pp` |
| **`aViT`**（`512px`, `rho_c=1.0`） | Per-cell RMSNorm（`rho_c=1.0`, `write_null_slot=False`, 每步 3 passes） | **`1.000×`**（鎖定於 `27.7128 = sqrt(768)` — **成功阻止 L2 暴增**） | **無法阻止角度漂移**：Out-ROI canvas **`21.35°`**（`zoom=1`）/ **`14.71°`**（`zoom=2`）；readout 特徵 **`14.75°`** / **`23.10°`**；registers `29.41°–30.72°` | Out-ROI mIoU 掉落 **`-0.25 pp`**（`zoom=1`）與 **`-2.88 pp`**（`zoom=2`，整體 `-1.76 pp`） | 資料集 mIoU 單調上升（`37.56%->42.90%`），但 **`34.0%`** 影像 `T16` 劣於 `T1`，**`90.5%`** 劣於逐圖峰值（均值掉 `3.64 pp`, p90 `9.31 pp`） |
| **`AdaptiveNN`**（`DeiT-S-112`） | 無界加法空間累積（Eq. 20–23） | **`2.7088×`**（`1.047×` at `k=1` → `1.731×` at `k=8` → `2.709×` at `k=16`） | 與 `k=1` 之 Cosine 跌至 **`0.5847`**、logit L2 漂移 **`13.88`**、**`17.5%`** 預測翻轉 | Top-1 準確率自 `69.0% (k=1) -> 65.5% (k=16)`（**`-3.5 pp`**） | `C1->W5`：全體 `3.6%`（給定 `C1` 為 `5.81%`）；`T3 (69.7%) -> T4 (69.4%)` 回跌 |
| **`GFNet`**（`ResNet50-96`） | 有界 GRU（`Full_layer` 與 `ActorCritic`） | **`1.2104×`**（受 GRU 閘控約束） | 與 `k=1` 之 Cosine 跌至 **`0.8662`**、logit L2 漂移 **`28.82`**、**`25.0%`** 預測翻轉 | Top-1 準確率自 `64.0% (k=1) -> 60.5% (k=16)`（**`-3.5 pp`**） | `C1->W5`：全體 `3.0%`（給定 `C1` 為 `5.33%`）；`T2 (61.8%) -> T3 (61.2%)` 回跌 |

**關鍵 `U4` 洞察**：僅修復 L2 norm 膨脹（透過 `aViT` 的 per-cell RMSNorm 或 `GFNet` 的 GRU 閘控）雖為**防止範數爆炸之必要條件，卻不足以保證冪等信念穩定性（idempotent belief stability）**。重複觀測完全相同的視覺證據仍會引發 `14.7°–23.1°` Outside-ROI 角度漂移（`aViT` `zoom=2` Out-ROI mIoU `-2.88 pp`）、`17.5%–25.0%` 預測翻轉（`GFNet`/`AdaptiveNN` 皆掉 `-3.5 pp`），以及 `aViT` 中高達 `34.0%–90.5%` 的逐圖非單調性。

---

### 3.5 診斷軸 `U5`：反事實忠實度（遮蔽凝視裁切 vs. 等面積隨機裁切）

- **`aViT`（ADE20K 200 張 D3a 分層子集，`sha256=d11c8d0bae3450ad`，`128×128` 主動 `EG-C2F` 凝視）**：
  - 於 `T=4`（`18.75%` 遮蔽面積）：乾淨 `33.99%`，fixated-masked `24.78%`（`-9.21 pp`）vs random-masked `26.69%`（`-7.30 pp`）→ **正向忠實度差值 `+1.91 pp`**。
  - 於 `T=8`（`39.06%` 遮蔽面積）：乾淨 `34.50%`，fixated-masked `18.45%`（`-16.05 pp`）vs random-masked `17.12%`（`-17.38 pp`）→ 隨凝視覆蓋飽和**反轉為 `-1.33 pp`**。
- **`GFNet`（500 張 ImageNet-V2 影像，`50.06%` 遮蔽面積）**：
  - 自身 `T5`：乾淨 `61.4%`，fixated-masked `9.8%`（`-51.6 pp`）vs random-masked `10.8%`（`-50.6 pp`）→ **弱正向差值 `+1.0 pp`**（被動 `ResNet-50` 參考差值 `+3.8 pp`）。
- **`AdaptiveNN`（500 張 ImageNet-V2 影像，`51.19%` 遮蔽面積）**：
  - 自身 `T5`：乾淨 `68.2%`，fixated-masked `48.6%`（`-19.6 pp`）vs random-masked `46.4%`（`-21.8 pp`）→ **負向差值 `-2.2 pp`**（被動 `DeiT-S` 參考差值 `0.0 pp`）。由於 `AdaptiveNN` 於 `T=1` 的 `112×112` 全局一瞥即已捕捉目標，且 `51.19%` 聯集遮蔽仍保留近半張場景，遮蔽其所選裁切區域並不比等面積隨機遮蔽造成更大傷害。

---

## 4. 中立綜合研判與結案狀態（`CLOSED — READY FOR PHASE 2 DESIGN`）

1. **已確認之跨模型結構性問題（橫跨專用主動視覺）**：
   - **`U1`（低解析度延遲陷阱）**：在 `224–518 px` 下，全數 4 套專用主動視覺模型（`CanViT-B`、`aViT`、`GFNet`、`AdaptiveNN`）於 `B=1` 皆比被動單次骨幹更慢且更耗能（`CanViT`/`aViT`/`AdaptiveNN` 於 `B=32` 亦然）。主動視覺的實體硬體交叉點起於 **`>= 2044 px`**（`aViT B=1` E2E 與 `CanViT-B B=32` GPU；`CanViT-B` 同口徑 `B=1` GPU-only 為 **`4088 px`**，被動 `21k–85k` tokens）。
   - **`U4`（非冪等狀態漂移）**：全數 4 套模型皆未通過 `k=1..16` Repeat-Crop 穩定性測試——即便 `aViT` 的 per-cell RMSNorm 與 `GFNet` 的 GRU 仍無法阻止語意／角度漂移（`aViT zoom=2` Out-ROI mIoU `-2.88 pp`；`AdaptiveNN`/`GFNet` `17.5%–25.0%` 預測翻轉與 `-3.5 pp`；`CanViT-B` `83%–95%` Out-ROI 寫入洩漏）。
   - **`U3`（目標缺席 / OOD 停機缺口）**：信心閾值能抵禦空白／雜訊（`0%`），卻在結構化 OOD 誤觸發（`scrambled_4x4` `21%–29%`、STSD `5%–14%`）；而 RL value-net 停機（`AdaptiveNN`）更在 `91.5%–100%` 的 OOD 輸入上災難性過早停機。
2. **已確認之模型優勢與細微差別（對一概而論主張的反例）**：
   - **`U2` 具典範相依性**：被動 `DINOv2` 於 ADE20K 的解析度縮放（`112->518`）有 `86.24%` 屬再分詞，但專用 glance/saccade 模型（`GFNet`、`AdaptiveNN`）確實有 `86.05%–92.86%` 的多步準確率增益源自**真實新高解析像素**。
   - **記憶體足跡優勢**：主動模型（`B=1` 下 `CanViT-B` `0.70 GB`、`aViT` `0.56 GB`（`574.1 MiB`））維持不隨場景解析度膨脹的平坦 VRAM，而被動 `DINOv2-B/14` 於 `4088 px`（`B=32`）即飆升至 `77.33 GB`。
   - **`aViT` 資料集層級單調性與早期忠實度**：`aViT` 在資料集 mIoU 上直至 `T=16` 維持單調上升（`37.56% -> 42.90%`），且於 `T=4` 展現正向反事實忠實度（`+1.91 pp`）。

> **結案說明**：專用主動視覺與被動解析度交叉點稽核已完成並通過獨立驗證。續篇見 [02_vlm_training_free_audit.md](./02_vlm_training_free_audit.md)（零訓練 VLM 主動搜尋）與 [00_cross_paradigm_synthesis.md](./00_cross_paradigm_synthesis.md)（跨四大典範總結）；本報告維持嚴格科學中立，不預設 Phase 2 解法。

---

### 附註：2026-12-09 全庫對抗稽核範圍勘誤

經獨立程式碼與能量守恆（$E=\bar{P}\cdot T$ 比值 `1.0000–1.0052`）逐檔複驗，本分項 7 份 JSON 之主要硬體交叉點與失效結論全數成立，另補充三項實作邊界註記：
1. **`U5` 隨機面積配對遮罩之鹽椒微孔偏壓**：`eval_avit_ade20k.py` 與 `eval_gfnet_adaptivenn.py` 在修剪隨機遮罩超額面積時會反遮蔽離散 1-px 像素孔洞，使隨機遮罩污染之 ViT patch 數額外增加 `+2.14–3.81 pp`，輕微向下偏壓 `faithfulness_delta_pp`（如 `aViT T8 -1.33 pp`、`AdaptiveNN -2.20 pp`；不影響「專用模型反事實效應遠低於 VLM」之定性判準）。
2. **`GFNet`/`AdaptiveNN` `B=1` 固定步計時與 `DeiT-S` CPU 尖峰**：`eval_gfnet_adaptivenn.py` 固定步迴圈內部未逐圖同步 CUDA，且 `DeiT-S` `B=1` E2E 受單次 `9.53 ms` CPU 排程尖峰影響；同檔 `gpu_only` 對照（`AdaptiveNN` 慢 `10.09×`）則不受影響。
3. **`CanViT-B` 基線 `rollout()` 畫布保留記憶體**：[canvit_ade20k_baseline.json](../results/dedicated/canvit_ade20k_baseline.json) 之 `B=32` VRAM（`8.34 / 25.79 GB`）因腳本保留全部 21 步畫布作診斷回放所致；真實串流推論記憶體為 [canvit_write_leakage_anatomy.json](../results/dedicated/canvit_write_leakage_anatomy.json) 實測之 `5.54 / 5.97 GB`（與 `B=1` `0.70 GB` 趨勢一致）。
