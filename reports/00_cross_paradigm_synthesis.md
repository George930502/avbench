# Phase 1 法醫報告 00：跨四大典範 × 六大診斷軸（`U1`–`U6`）實證總結

> **憲法治理**：[docs/CHARTER.md](../docs/CHARTER.md)（Problem-First Scientific Discovery、Zero-Defect Verification Harness、Strict Scientific Neutrality、6-Axis `U1`–`U6` Spec）  
> **實驗紀錄與前車之鑑**：[docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md)｜[docs/PITFALLS.md](../docs/PITFALLS.md)｜[ADR-0001](../docs/decisions/0001-problem-first-reset-over-cmsi.md)  
> **分項法醫報告**：
> - **專用主動視覺 ＋ 被動解析度交叉點**：[01_dedicated_active_vision_audit.md](./01_dedicated_active_vision_audit.md)
> - **零訓練 VLM 主動搜尋 × 雙跨家族骨幹**：[02_vlm_training_free_audit.md](./02_vlm_training_free_audit.md)
> - **RL／蒸餾／訓練式 VLM 主動視覺**：[03_vlm_rl_and_trained_audit.md](./03_vlm_rl_and_trained_audit.md)
> - **Phase 2 第一性原理因果拆解與 Phase 1 對齊驗證**：[04_causal_disentanglement_and_parity_audit.md](./04_causal_disentanglement_and_parity_audit.md)（含平衡標準清單、`aViT` 對齊探針重測 `42.90% → 44.27%`、`DeepEyes` 真實 448px 重定位與 `V*/SEAL` `expand2square` 成對驗證）
>
> **嚴格科學中立聲明（Zero Premature Solution Commitment）**：本報告為 Phase 1 問題發現階段之最終實證彙整，所有數據 100% 逐字溯源至經獨立驗證通過之 JSON 工件（靜態圖表可由 [scripts/plot_phase1_figures.py](../scripts/plot_phase1_figures.py) 從 JSON 重現）。**本報告維持嚴格科學中立，不預設、不推銷、不拼裝任何 Phase 2 解決方案架構。**

---

## 1. Phase 1 全景稽核範圍與 100% 可溯源工件總覽

Phase 1 橫跨 **4 大主動與被動視覺典範、12 套代表性主流開源模型／配置（10 主動＋2 原生被動 VLM，另含 3 專用被動對照）、5 大基準域**（ADE20K `2,000` 張、ImageNet-V2 `1,000` 張、序列隔離 STSD `Set2 1,807` 張序列隔離集［抽測 `200` 張 OOD 停機壓力］，以及凍結 Phase 1 零洩漏高解析 VLM 清單 `1,091` 題（`385` 張獨立影像：`V*Bench 191`、`HR-Bench 4K 400`［`177` 張］、`POPE 300`［`17` 張］、`vstar_absent_stress 200`［複用 `V* 191` 張］）），全程於單卡 NVIDIA RTX PRO 6000 Blackwell Max-Q（96 GB GDDR7, 50 Hz NVML）執行，並全數通過 [src/avbench/core/invariants.py](../src/avbench/core/invariants.py) 自動化不變量防線。

| 典範 | 分項報告 | 受測模型 | 驗證 JSON 工件（100% Verbatim 來源） |
| :--- | :---: | :--- | :--- |
| **典範 1：專用主動視覺**（＋被動交叉點） | **01** | `CanViT-B`、`aViT`、`GFNet`、`AdaptiveNN`、Passive `DINOv2-B/14`（`112→4088 px`）/`ResNet-50`/`DeiT-S` | [dinov2_passive_crossover.json](../results/dedicated/dinov2_passive_crossover.json)、[avit_ade20k.json](../results/dedicated/avit_ade20k.json)、[gfnet_adaptivenn.json](../results/dedicated/gfnet_adaptivenn.json)、[canvit_ade20k_baseline.json](../results/dedicated/canvit_ade20k_baseline.json) |
| **典範 2：原生高解析被動 VLM**（＋對照組） | **02** | `Qwen2.5-VL-7B`（動態原生解析度）、`LLaVA-OV-7B`（AnyRes 切片）之 Native / Low-Res / Re-Tokenize / Blind | [passive_vlm_controls.json](../results/vlm_training_free/passive_vlm_controls.json)、[vlm_phase1_frozen.json](../results/manifests/vlm_phase1_frozen.json) |
| **典範 3：零訓練主動 VLM**（雙跨家族骨幹） | **02** | `ViCrop`（ICLR'25）、`ZoomEye`（EMNLP'25）、`DyFo`（CVPR'25）× `Qwen2.5-VL-7B` & `LLaVA-OV-7B` | [vicrop_zoomeye.json](../results/vlm_training_free/vicrop_zoomeye.json)、[dyfo.json](../results/vlm_training_free/dyfo.json) |
| **典範 4：訓練式／RL／蒸餾 VLM** | **03** | `DeepEyes-7B`（ICLR'26 RL 多輪縮放）、`ZwZ-7B`（單次區域蒸餾）、`V*/SEAL`（CVPR'24 2×7B `VQA+VSM`） | [deepeyes_7b.json](../results/vlm_trained/deepeyes_7b.json)、[zwz_7b.json](../results/vlm_trained/zwz_7b.json)、[vstar_seal.json](../results/vlm_trained/vstar_seal.json) |

---

## 2. 跨四大典範 `Model × 6-Axis (U1–U6)` 總診斷熱圖矩陣

圖例：`🟢` 已驗證真實優勢 ｜ `🟡` 混合表現／顯著條件權衡 ｜ `🔴` 嚴重結構性失效或瓶頸 ｜ `⚪` 不適用／未測

| 典範 | 模型（基準域 / 骨幹） | `U1` 真實 `B=1` E2E 延遲能耗 | `U2` 真實新像素增益 vs. 再分詞/被動 | `U3` 缺席/OOD 停機、校準與雙目標 | `U4` 多步單調性、脈絡與 Repeat-Crop | `U5` 定位與反事實因果忠實度 | `U6` 跨骨幹／跨任務可移轉性 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 專用主動** | **`CanViT-B`** (`512px` ADE20K) | `🔴` `512px` 慢 `31×` GPU (`101ms`); `🟢` `B=32 ≥2044px` / `B=1 GPU 4088px` 反超, `0.70GB` | `🟡` `44.23%` 劣於被動 `47.76%` | `🔴` STSD `pred_kl` 漏看崩潰 (`-8.3..-9.0pp`) | `🔴` `T16→21` 退步; Repeat L2 `5.0×`, Out-ROI 掉 `-1.87pp` | `🟡` ADE20K 非先知 Where `+0.36/-0.24pp` | `🔴` 專用預訓練權重 |
| **1. 專用主動** | **`aViT`** (`512px` ADE20K) | `🔴` `512px` 慢 `14.5×` (`89.4ms`); `🟢` `≥2044px` 反超, `0.56GB` | `🟡` 單調至 `42.90%`, 劣於被動 `-4.86pp` | `⚪` 無原生停止頭（因果性 PASS） | `🔴` RMSNorm 鎖 L2 但角度漂 `21°`, Out-ROI `-2.88pp`, `90.5%` 劣於峰值 | `🟡` `T4 +1.91pp` → `T8 -1.33pp` | `🔴` 專用預訓練權重 |
| **1. 專用主動** | **`GFNet`** (`224px` IN-V2 / STSD) | `🔴` `B=1` 慢 `2.98×` (`13.5ms`), 動態仍慢 `1.63×` | `🟢` 追平被動 (`63.5%`), **`92.86%`** 真實新像素 | `🟡` 空白 `0%` 誤停, 但拼貼 `21–44%` / STSD `5–14%` 誤停 | `🔴` GRU 鎖 L2 但 logit 漂 `28.8`, 翻轉 `25.0%` (`-3.5pp`) | `🟡` 反事實僅 `+1.0pp`（被動 `+3.8pp`） | `🔴` 專用架構 |
| **1. 專用主動** | **`AdaptiveNN`** (`288px` IN-V2 / STSD) | `🔴` GPU 慢 `10.1×` (`16.6ms`), 動態慢 `5.57×` | `🟢` 追平被動 (`69.9%`), **`86.05%`** 真實新像素 | `🔴` PPO value-net 對 `91.5–100%` OOD 災難性早停 | `🔴` 加法狀態 L2 暴增 `2.71×`, 翻轉 `17.5%` (`-3.5pp`) | `🔴` 反事實 `-2.2pp`（零效應） | `🔴` 專用架構（無公開 STSD 權重） |
| **2. 被動 VLM** | **Native Passive `Qwen2.5-VL-7B`** | `🟢` `V* 662ms`, `HR4K 2.82s` (`15k` vtok, `20.8GB`) | `🟢` `80.1% / 71.0% / 89.0% / 80.5%`; `🔴` Oracle **`79.1%`** 再分詞 | `🟢` `POPE` FP `4.0%`, `AbsStress` FP `7.0%`, `ECE 0.077` | `🟢` `V* RP 76.3%` 勝 Oracle crop `+15.8pp` | `⚪` 單次全圖基準 | `🟢` 強泛化基準（但 4K 仍 `2.82s`） |
| **2. 被動 VLM** | **Native Passive `LLaVA-OV-7B`** | `🟢` `HR4K 973ms` (`7.3k` vtok, 快 Qwen `2.89×`) | `🟡` `73.3% / 66.3% / 92.7% / 82.0%`; Blind `HR4K 40.5%`; **`59.6%`** 再分詞 | `🟢` `POPE` FP `2.67%`; `🟡` `AbsStress` FP `13.0%` | `🟢` `V* RP 67.1%` 勝 Oracle crop `+9.2pp` | `⚪` 單次全圖基準 | `🟢` AnyRes 固定切片上限 |
| **3. 零訓練 VLM** | **`ViCrop`** (`Qwen` → `LLaVA`) | `🟢` Qwen 4K **`330ms` (`8.53×`快)**; `🔴` LLaVA 慢 `1.86×` (`38.5GB`) | `🔴` 劣於被動 `-8.9..-20.4pp`; **`59.1–77.5%`** 再分詞 | `🔴` `AbsStress` 存在 `28–49%`; 雙目標命中 **`0.0–7.4%`** | `🟡` `C1→W` (given `C1`) `5.3–10.9%` (`V*` all `N 4.7–5.2%`); LLaVA Repeat `k=4` 翻轉 **`14.0%`** | `🟡` `IoU≥0.1 11.5–13.6%`; `🟢` 反事實 **`+26–27pp`**, 追蹤 `70–78%` | `🔴` 移轉 LLaVA 速度崩潰 `4.2–5.5×` |
| **3. 零訓練 VLM** | **`ZoomEye`** (`Qwen` → `LLaVA`) | `🔴` Qwen 慢 `4.24×` (`11.95s`); LLaVA 爆慢 **`30.95×` (`30.1s`, 未限 `46.2s`)** | `🟡` Qwen 劣於被動; `🟢` LLaVA `V* 75.9%` (`+2.6pp`); **`61.4–64.4%`** 再分詞 | `🔴` LLaVA `AbsStress` 耗 `88` passes, FP 飆至 **`25.0%`** | `🔴` `C1→W` (given `C1`) `9.0–17.5%` (`V*` all `N 5.2–6.8%`); `any_step→W 10.5%` | `🔴` `IoU≥0.1 0.5–1.1%` (全圖回退); `🟢` LLaVA 反事實 `+50pp` | `🔴` 凍結 `upper=0.95` 觸發 `5.8×` 算力爆炸 |
| **3. 零訓練 VLM** | **`DyFo`** (`Qwen` → `LLaVA`) | `🔴` 慢 `2.15–7.78×` (`6.1–7.6s`); 未限 4K 達 **`52.3s / 279k` vtok** | `🟡` 勝同上限被動, 劣於原生被動; `🟢` LLaVA `POPE 93.3%`; **`63.3–69.2%`** 再分詞 | `🔴` 缺席浪費 `11.5–11.8/12` sims, `92–99%` 回退; 雙目標 `18.5–25.9%` | `🟢` Qwen `C1→W` (all `N`) `2.6%` (`3.6%` given `C1`); `🔴` LLaVA `8.4%` (`13.3%` given `C1`) 淨退步; 脈絡掉 `-6pp` | `🟢` 零訓練最強 `IoU≥0.1 34–37%`, 反事實 `+20–22pp` | `🔴` 去 `llava` 特例提示後 `V*` 暴跌 **`-13.6pp`** |
| **4. 訓練式 VLM** | **`DeepEyes-7B`** (RL 多輪, `Qwen`) | `🔴` `V* 3.28s` (`4.96×`), `HR4K 8.54s` (`3.03×`, `38.4GB` res) | `🟢` 破被動天花板 (`V* 84.8%`, `HR4K 73.8%`); `🔴` `V*` 原生 `100%` / `448px 70.7%` 再分詞 | `🔴` **`100%` 強迫縮放**; FP 飆 `17.3%/26.0%`; 雙目標 **`9.26%`** (ECE 擷取假象) | `🟡` `POPE` 淨退步 (all `N` `6.7% vs 5.0%`); 過度縮放 RP 掉 **`-17.1pp`**; Repeat `4%` | `🟢` **`IoU≥0.1 76.4%`**, 反事實 **`+55.0pp`**, 追蹤 **`96–98%`** (`err 0.013`) | `🔴` 權重鎖死 `Qwen2.5-VL-7B` |
| **4. 訓練式 VLM** | **`ZwZ-7B`** (單次蒸餾, `Qwen`) | `🟢` `no-CoT V* 635ms` (`N=50`; 全量 `664ms`, `1.00×`), `CoT 1.18s`; `🟡` `HR4K 4.09–4.50s` (`N=30`, `20.7k` vtok; 全量 `3.47–4.11s`, `18.0k`) | `🟢` **全場最高** `no-CoT 89.0% / 77.0% / 90.0% [CoT 92.0%] / 87.0%`; 再分詞降至 `63.5%`; `🟡` Blind `HR4K 40.8%` | `🟢` `POPE` FP **`4.0%`**, `ECE 0.063–0.131`, 無 CoT 膨脹, 雙目標 `V* RP 86.8%` | `🟢` Repeat **`0.0%` 翻轉** (crop-only Oracle GT 框); `🟡` `no-CoT→CoT` 僅 `+0.37pp` (McNemar **`p=0.636`**) | `🟢` 免縮放隱式反事實 **`+63.0pp`** (`no-CoT +56pp`, 僅遮 `0.20%` 面積!) | `🔴` 權重鎖死 `Qwen2.5-VL-7B` |
| **4. 訓練式 VLM** | **`V*/SEAL`** (`2×7B + VSM`, **`GT_BBOX`**) | `🔴` `27.36GB` VRAM (`14.5B`), `V* 4.05s` (`N=50`; 全量 `6.42s`, `VSM 88%`), `HR4K 4.90s` 全量 | `🟡` `V* 62.8%` (`+19.9pp` vs `T0`, `59.6%` 救援再分詞); `🔴` `POPE -11.0pp` | `🔴` `POPE` 缺席耗 **`15.5×`** 搜尋, FP **`72.7%`**; `AbsStress` FP **`90.0%`**; `🟡` 雙目標 `48.2%` | `🔴` `POPE` 觸發 `C1→W` **`66.7%`**; Repeat `k=3,4` 斷崖掉 **`-18pp`** (`30%` 翻轉) | `🟢` **`IoU≥0.5 57.1%`**, `IoU≥0.1 71.2%`, 反事實 **`+37.0pp`**, 追蹤 `86–91%` | `🔴` SFT 觸發率 OOD 崩潰 (`97%→8%`) + 雙模型耦合 |

---

## 3. 嚴格四分類科學診斷（Universal vs. Paradigm-Specific vs. Single-Model vs. Real Strengths）

### (a) 跨四大典範普遍結構性痛點（Universal Cross-Paradigm Structural Pain Points）

以下 **四項痛點** 在至少三個不同典範中均獲得 100% 實證復現，構成當前主動視覺領域最核心的共性瓶頸：

1. **痛點 1（`U3` — 目標缺席／OOD 下的「無效停機、算力空轉與確認偏誤幻覺」跨全典範普遍失守）**：
   - **專用主動視覺（1A）**：`GFNet` / `AdaptiveNN` 信心閾值在結構化 OOD（`scrambled_4x4` `21–44%`、STSD `5–14%`）誤早停；`AdaptiveNN` PPO value-net 在 `91.5–100%` OOD 災難性停機；`CanViT-B` / `MSB` 的回顧性 `pred_kl` 在 STSD 真實漏看步中位數為 `0.00000`（`AUROC 0.36`）。
   - **零訓練主動 VLM（1B）**：`DyFo` 於 `POPE`/`AbsStress` 缺席題浪費 **`11.54–11.84 / 12`** 次模擬並有 `92–99%` 歸零回退；`ZoomEye` 於 LLaVA 缺席題狂耗 **`88.09` passes** 並使缺席 FP 飆至 **`25.0%`**。
   - **訓練式主動 VLM（1C）**：`DeepEyes-7B` 陷入 **`100.0%` 強迫縮放**（`0%` 0-turn），使 `POPE` 缺席 FP 自 `4.0% → 17.33%`、`AbsStress` 自 `7.0% → 26.0%`；`V*/SEAL` 在 `POPE` 缺席題消耗存在題 **`15.48×`** 的 VSM 搜尋並使缺席 FP 達 **`72.67%`**（`AbsStress 90.0%`）。
   - **唯一例外**：免顯式縮放的單次蒸餾模型 `ZwZ-7B`（`POPE` FP `4.0%`、零 CoT 膨脹），反證問題根源在於**多步搜尋／工具決策本身缺乏「缺席憑證與停止校準」機制**。

2. **痛點 2（`U1` — 「真實 `B=1` 端到端算力悖論」：多數主動視覺比原生被動更慢且更耗能）**：
   - 在標準解析度（`224–518 px`），全部 4 套專用主動模型（`CanViT-B` `31×`、`aViT` `14.5×`、`AdaptiveNN` `10.1×`、`GFNet` `2.98×`）於 `B=1` 皆慢於被動單次骨幹。
   - 在 `2K–4K` VLM 基準上，幾乎所有多輪主動搜尋方法均遠慢於原生高解析被動 `Qwen2.5-VL-7B`（`V* 662 ms`, `HR4K 2.82 s`）：`DeepEyes-7B`（`4.96× / 3.03×`）、`ZoomEye`（`4.24×` Qwen / `30.95×` LLaVA）、`DyFo`（`2.15×` Qwen / `7.78×` LLaVA；未限 4K 達 `18.56×–21.06×`）、`V*/SEAL`（`V* 4.05 s [N=50; 全量 6.42 s]`, `27.36 GB` VRAM）。
   - 僅 `ViCrop`（於 `Qwen2.5-VL` 快 `8.53×`）以犧牲 `-17.75..-20.41 pp` 準確率換取速度；而 `ZwZ-7B` 雖於 `V*` 持平被動（`635 ms [N=50; 全量 663.7 ms]`），在 4K 仍須處理 `20.7K` visual tokens（`N=30` `4.09–4.50 s`；全量 `18.0K` vtok、`3.47–4.11 s`）。**目前尚無單一主流方法能在 4K 同時兼得「顯著快於原生被動」與「不掉準確率」。**

3. **痛點 3（`U2` — VLM 視覺領域「再分詞效應（Re-Tokenization）主導多數縮放救援」跨被動、零訓練與 RL 全典範成立）**：
   - 橫跨被動 `DINOv2` ADE20K（**`86.24%`**）、被動 VLM Oracle（`Qwen` **`79.10%`** / `LLaVA` **`59.57%`**）、零訓練 VLM（`ViCrop 59.1–77.5%`、`ZoomEye 61.4–64.4%`、`DyFo 63.3–69.2%`），乃至訓練式 VLM（`DeepEyes-7B` 原生 `V*` **`100%`** / 受控 `448px` **`70.69%`**、`ZwZ-7B` **`63.49%`**、`V*/SEAL` **`59.57%`** 救援占比），六至八成以上的縮放救援均無須引入任何新像素即可由「將已見低解析特徵分配更多 token」重現。
   - 僅專用小裁切分類模型（`GFNet 92.86%`、`AdaptiveNN 86.05%`）與低解析固定編碼器 `V*/SEAL`（總增益占比 `57.89%`）展現以真實新像素為主的增益結構。

4. **痛點 4（`U3`/`U4` — 顯式單框／序列縮放對「雙目標空間關係」與「全局脈絡」的結構性破壞）**：
   - 凡依賴單一焦點框或循序裁切的方法，在 `V*Bench relative_position`（54 題雙 GT BBox）上皆面臨嚴重漏檢：`ViCrop` 同時命中 **`0.0%–7.4%`**、`DeepEyes-7B` 僅 **`9.26%`**（導致 `RP` 準確率 `T0 → T_final` 零增益 `+0.00 pp`）、`DyFo` 僅 `18.5%–25.9%`；僅 `V*/SEAL` 藉多目標清單達 `48.15%`（但受限於 `224px` VQA 空間推理僅 `53.85%` 準確率）。
   - 同時，剝除全局脈絡（`crop_only` vs `full+crop`）在 `DeepEyes-7B` 造成 `RP` 暴跌 **`-17.11 pp`**、在 `DyFo`/`ViCrop (LLaVA)` 造成 `-5.8..-8.4 pp` 損失；在原生被動與 `ZwZ-7B` 中，保留完整高解析全局圖（`Qwen 76.3%`, `ZwZ 86.8%`）皆大幅擊敗 Oracle `full_448 + GT_crop`（`60.5%`, `61.8%`）。

---

### (b) 典範特定權衡與結構性失效模式（Paradigm-Specific Trade-offs / Failure Modes）

| 典範 | 特有結構性失效與權衡（Verbatim 實證） |
| :--- | :--- |
| **典範 1：專用主動視覺**（`CanViT-B`, `aViT`, `GFNet`, `AdaptiveNN`） | • **循環狀態非冪等漂移（`U4`）**：無論無界加法（`CanViT 5.0×`, `AdaptiveNN 2.71×`）、RMSNorm（`aViT` 角度漂 `21.35°`, Out-ROI `-2.88 pp`）或 GRU（`GFNet` logit 漂 `28.8`, 翻轉 `25%`），全數未通過 `k=1..16` Repeat-Crop。<br>• **微弱反事實忠實度（`U5`）**：遮蔽凝視區與隨機區差值僅 `-2.2` 至 `+1.91 pp`（遠低於 VLM 的 `+20` 至 `+63 pp`）。 |
| **典範 3：零訓練主動 VLM**（`ViCrop`, `ZoomEye`, `DyFo`） | • **跨骨幹零重調極度脆弱（`U6`）**：同一套超參數由 `Qwen2.5-VL` 移轉至 `LLaVA-OV` 時，三法分別爆發 VRAM/速度反轉（`ViCrop 5.48×`, `38.5 GB`）、早停失效算力爆炸（`ZoomEye 30.1 s`, `30.95×`）與準確率崩跌（`DyFo V* -13.61 pp`）。<br>• **定位粗糙且未突破強被動上限（`U2`/`U5`）**：在動態原生 `Qwen2.5-VL` 上全數落後被動；無外掛偵測器時 `IoU≥0.1` 僅 `0.5%–13.6%`。 |
| **典範 4：訓練式主動 VLM**（`DeepEyes-7B`, `ZwZ-7B`, `V*/SEAL`） | • **強骨幹鎖死（`U6`）**：三者均無法零重訓移轉至其他 VLM 骨幹；且 SFT 觸發策略（`V*/SEAL` `97%→8%`）與 RL 獎勵策略（`DeepEyes 100%` 強迫縮放）各有嚴重的行為對齊稅。<br>• **CoT 邊際效益遞減（`U4`）**：`ZwZ-7B` 證實蒸餾收益已存於單次權重，`no-CoT → CoT` 全量 `1,091` 題（`385` 張獨立影像）僅 `+0.37 pp`（McNemar `p=0.6358`）卻多耗 `1.85×` `V*` 延遲。 |

---

### (c) 單一模型工程／訓練特例（Single-Model Artifacts — 不可誤判為全領域普遍痛點）

1. **`AdaptiveNN` PPO Value-Net `100%` OOD 停機**：源於其將「預期剩餘準確率增益」誤作「任務已解出」之單一模型價值頭設計，同梯次 `GFNet` 信心閾值在空白／雜訊即為 `0.0%` 誤停。
2. **`V*/SEAL` Repeat-Crop `k=3,4` `-18 pp` 斷崖**：精確源於官方程式碼 `objects_long = [True]*len if len<=2 else [False]*len` 在 `k>2` 時壓縮裁切 token 的硬編碼門檻。
3. **`ViCrop` 於 `LLaVA-OV` 的 `38.51 GB` VRAM 與 `5.48×` 延遲暴增**：源於 AnyRes 多切片被迫退回 `eager` attention（`output_attentions=True`），在 `Qwen2.5-VL` 上並不存在。
4. **`ZoomEye` 於 `LLaVA-OV` 的 `30.1 s / 105.3 passes` 爆炸**：源於凍結 Qwen 預設 `upper=0.95`（而非官方手調給 LLaVA 的 `0.60`）觸發了無早停窮舉。
5. **`DeepEyes-7B` JSON 中 `calibration_u3` (`ECE ~0.51`)**：經對齊覆核確認係自由文字 `<answer>` 首 token 擷取假象（不影響 `99.82%` 文本選項解析率［`1,089/1,091`］），非模型真實低信心校準失效。

---

### (d) 已驗證之真實優勢與有效運作區間（Verified Real Strengths & Operating Regimes）

嚴守科學中立，Phase 1 亦明確證實了各典範在特定物理區間內的真實價值：

1. **極高解析硬體交叉點與平坦記憶體（`U1`）**：當被動 ViT（`DINOv2-B/14`）進入 **`>= 2044 px`**（`21.3K–85.3K` tokens、`179–1,622 ms`、`B=32` 高達 `77.33 GB`），固定 token 專用主動架構（`CanViT-B` `0.70 GB`［註：同口徑 `B=1` GPU-only 交叉點為 `4088 px`，`B=32` 為 `2044 px`］、`aViT` `0.56 GB`［`B=1` E2E 交叉點 `2044 px`］）即達成真實硬體與記憶體支配。
2. **動態解析度骨幹上的極速壓縮（`U1`）**：`ViCrop` 於 `Qwen2.5-VL-7B` 4K 影像僅耗 **`330.1 ms / 70.7 J`**（快原生被動 **`8.53×`**、省能 **`11.40×`**），證實低解析導引裁切在純速度維度上具真實潛力。
3. **封頂編碼器上的主動解析度補償（`U2`）**：當底層視覺編碼器空間解析度封頂（如 `V*/SEAL` `224px` 與 `LLaVA-OV` AnyRes `~7.3k` vtok）時，顯式裁切確實帶來真實新像素增益（`V*/SEAL` `V* +19.90 pp`；`ZoomEye` 於 `LLaVA-OV` `V* 75.92%` 反超被動 `+2.62 pp`）。
4. **訓練式 VLM 的高精度、強定位與強因果忠實度（`U2`/`U5`）**：
   - **`ZwZ-7B`（`no-CoT`）**於同源 `Qwen2.5-VL-7B` 上以 `1.00×` `V*` 延遲（`N=50` `635 ms`；全量 `663.7 ms`）達成全場最高精度（`V* 89.01%`, `HR4K 77.00%`, `POPE 90.00% [CoT 92.00%]`, `AbsStress 87.00%`）、零缺席幻覺稅（`POPE` FP `4.0%`）、`crop-only Oracle GT 框` Repeat-Crop 零翻轉（`0.0%`）與最強隱式反事實忠實度（`no-CoT +56.0 pp`，`CoT +63.0 pp`）。
   - **`DeepEyes-7B`**（`IoU≥0.1 76.44%`, 追蹤 **`96–98%`**, 反事實 **`+55.0 pp`**）與 **`V*/SEAL`**（`IoU≥0.5 57.07%`, 反事實 **`+37.0 pp`**）證實訓練式顯式定位在真實視覺接地能力上遠超零訓練方法（`+40 pp` 以上差距）。

---

## 4. Phase 1 結案與 Phase 2 設計入口（`CLOSED — READY FOR PHASE 2 DESIGN`）

本報告與三份分項法醫報告（[01](./01_dedicated_active_vision_audit.md)、[02](./02_vlm_training_free_audit.md)、[03](./03_vlm_rl_and_trained_audit.md)）已完整呈現主流開源主動視覺跨越 4 大典範、6 大診斷軸的 100% 實證全貌。**Phase 1 實證診斷階段正式結案**，所有驗證工件與標準化評估基礎設施均已就緒，可作為 Phase 2 研究方向選擇之客觀基準。依 [docs/CHARTER.md](../docs/CHARTER.md) 科學中立原則，本報告僅客觀呈現上述四項跨典範普遍結構性痛點（`U3` 缺席停機與確認偏誤幻覺、`U1` 4K 精度－延遲帕累托缺口、`U2` 再分詞 vs. 空間注意力稀釋、`U3`/`U4` 雙目標與全局脈絡保全），不預設任何 Phase 2 解法架構，留待 Phase 2 設計階段針對單一選定根因展開原創研究。

---

## 5. 全庫對抗稽核勘誤與解釋邊界註記（Adversarial Audit Caveats — 2026-12-09）

2026-12-09 執行之跨五代理全庫程式碼與 JSON 對抗稽核（詳見 [docs/PITFALLS.md](../docs/PITFALLS.md) `P11`）確認 Phase 1 全部 13 份驗證 JSON 零 GT 洩漏、數學公式精確，且四大跨典範主線結論與排名完整成立；惟下列量測邊界條件須於引用子指標時一併透明揭露：

1. **`HR-Bench 4K` 清單答案偏態與真實無圖先驗**：[vlm_phase1_frozen.json](../results/manifests/vlm_phase1_frozen.json) 之 `hrbench_4k`（`N=400`）因僅篩選 `cycle_category in ("0", "1")`，正確選項全落於 **`A=200 / B=200 / C=0 / D=0`**（而非均勻 25% `A/B/C/D`）。Phase 2 改採嚴格 4 週期平衡清單 [vlm_balanced_canonical.json](../results/manifests/vlm_balanced_canonical.json)（`50/50/50/50`）重測後，確認除 Phase 1 偏態外，各 VLM 仍存在真實無圖文字/OCR 推論先驗（`Qwen 38.0%`、`LLaVA-OV 40.0%`、`ZwZ-7B 46.5%`；詳見 [04_causal_disentanglement_and_parity_audit.md](./04_causal_disentanglement_and_parity_audit.md)）。
2. **前綴切片取樣偏差**：`vstar_bench[:115]` 全為 `direct_attributes`（`100% DA / 0% RP`），故 Phase 1 五份主動 VLM 腳本之 `U4 Repeat-Crop (N=50)`、`U5` 反事實（`N=100`）與 `U5` 垂直平移（`N=100`）實質僅涵蓋 **`DA` 單目標題**（未涵蓋雙目標 `RP`）；另 `V*/SEAL` `U1` 採樣 `[:50]`／`[:30]` 低估全量延遲約 `1.58×`（`V*` `4.05 s` vs. 全量 `6.42 s`）與 `2.04×`（`HR4K` `2.40 s` vs. 全量 `4.90 s`，報告正文已註記全量實測值）。
3. **分項報告細部邊界註記**：專用主動視覺之 `U5` 鹽椒遮罩偏壓與 `CanViT` 串流 VRAM 差異見 [01_dedicated_active_vision_audit.md](./01_dedicated_active_vision_audit.md)；`ZoomEye LLaVA-OV` 未限 AnyRes 干擾與 `DyFo` `GroundingDINO` 框監督溯源註記見 [02_vlm_training_free_audit.md](./02_vlm_training_free_audit.md)；`V*/SEAL` `T0` `expand2square` 不對稱與 `DeepEyes-7B` `P08` 影響範圍延伸至 `Brier`/`AUROC_cw` 及 `"A "` 正則邊界見 [03_vlm_rl_and_trained_audit.md](./03_vlm_rl_and_trained_audit.md)。
