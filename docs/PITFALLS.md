# 實驗踩坑與自動化防呆紀錄（Experimental Pitfalls & Postmortem Ledger）

> **定位**：本文件為專案永久性事故覆盤與防呆知識庫（取代過往散落的撤回通知檔）。凡在本專案歷史中發生過、足以扭曲科學結論或工程可靠度之實作／統計／系統陷阱，均須登錄其**底層根因**與**已落地之自動化防呆閘門**，確保團隊與 AI 代理永不再犯。  
> **關聯防線**：[src/avbench/core/invariants.py](../src/avbench/core/invariants.py)｜[scripts/check_repo_hygiene.py](../scripts/check_repo_hygiene.py)｜[tests/test_invariants.py](../tests/test_invariants.py)

---

## 歷史踩坑與防呆閘門總表（Summary Matrix）

| ID | 類別 | 症狀與陷阱 | 底層根因 | 影響範圍 | 已落地自動化防呆閘門 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **P01** | 監督溯源 | 將 GT-BBox 監督之空間 MIL 探針（`23.053×` 富集度）誤標為「零框（zero-bbox）」 | `SpatialMILLinearProbe` 訓練損失實含 `gt_masks_cpu`（`loss_bg + loss_fg_loc`），報告與程式碼溯源脫鉤 | 撤回全部零框富集度主張 | `SupervisionTag` + `assert_zero_bbox_claim`（[invariants.py](../src/avbench/core/invariants.py)） |
| **P02** | 因果偷看 | `SCoRE-MDR` / `SCoRE-SDR` 呈現 `12/12` 非空洞大幅節能假象 | 對每張測試圖以未來全時程 `argmin(axis=1)` 偷看後回溯記帳，並跨全測試集執行 batch e-BH | 撤回全部 `12/12` SCoRE 數據 | `assert_strict_causality` 未來步隨機擾動測試（[invariants.py](../src/avbench/core/invariants.py)） |
| **P03** | 數學漏洞 | `DtACI` 線上更新回報 `12/12` 控險假象 | 將二元 `err in {0,1}` 誤代 pinball loss（導數反向獎勵 $\alpha_k=0$）且截斷 $\alpha_k \in [0,1]$ 破壞誤差債守恆 | 撤回全部 `12/12` DtACI 數據 | `assert_pinball_minimizer_proper` 合成數值單測（[invariants.py](../src/avbench/core/invariants.py)） |
| **P04** | 資料洩漏 | STSD 校準集高度虛高與跨集崩潰 | 行車影片相鄰影格（$\le 5$ 幀）隨機切分跨 `train`/`cal`（**`89.68%`** 序列洩漏），且於 `D_cal` 上擬合溫度 $T^*$ 與 ECDF | 早期 STSD 全部校準結論失效 | `assert_session_disjoint_splits` + `assert_cal_set_untouched`（[invariants.py](../src/avbench/core/invariants.py)） |
| **P05** | 基線遺漏 | 複雜停止演算法看似節能，實則慘輸零演算法 `Fixed-T=4` | `corridor_scan` `98.23%` 命中於 $T\le 4$ 完成（$T=5..7$ 零命中死尾假象），報告遺漏 `Fixed-T` 基線 | 早期 STSD 停止優越性主張撤回 | `assert_complete_benchmark_report` 強制 `Fixed-T`、隨機下界與首中直方圖（[invariants.py](../src/avbench/core/invariants.py)） |
| **P06** | 記憶與計時 | 單帶特徵覆寫導致解析度－脈絡反轉；早期動態早停計時過度樂觀 | 細裁切覆寫全局特徵抹除語境；GPU-only 假張量重複量測忽略 `B=1` CPU 裁切、縮放與 I/O 開銷 | 早期 `MSB` 誤判與 `GFNet`/`AdaptiveNN` 初版重跑 | 3-Band 解耦金字塔經驗 + `assert_complete_benchmark_report` 強制 `B=1` E2E 含 CPU/IO（[profiling.py](../src/avbench/core/profiling.py)） |
| **P07** | VLM 資源與數值漂移 | `LLaVA-OV` 未限縮 AnyRes 引爆 `472.6k` vtok；`ZoomEye` KV-Cache 數值漂移 `0.3612` | 多圖切片未設解析度上限導致二次記憶體爆炸；跨輪 KV-Cache 重用與無快取推論存在浮點／位置編碼落差 | `ZoomEye` Wave 2 自動攔截並保真完成 | 5 圖 KV-Cache 等價性閘門（`max_abs_conf_diff <= 0.02` 自動回退無快取精確推論）＋ 顯式解析度上限探針 |
| **P08** | 校準擷取假象 | `DeepEyes-7B` `calibration_u3` 出現 `ECE ~0.51` 異常高值 | 自自由格式 `<answer>` 文本擷取首詞元機率作為選項置信度，遭空白／冠詞詞元稀釋（不影響 `99.82%` 文本判對） | 透明註記 `DeepEyes-7B` ECE 為擷取假象 | VLM 機率校準強制採用獨立 `no-CoT` 單選項詞元前向傳遞（如 `ZwZ-7B` 實證 `ECE 0.063–0.131`） |
| **P09** | 跨機協作汙染 | 程式碼、JSON 與 Markdown 散落本機絕對路徑與 `file://` 連結 | 早期開發腳本硬編碼工作站資料目錄、報告連結採本機 URI，導致換機與 GitHub 瀏覽全數失效 | 全倉庫基礎設施重構清零 | `$AVBENCH_DATA_ROOT` 環境變數 ＋ [scripts/check_repo_hygiene.py](../scripts/check_repo_hygiene.py) CI 強制阻斷 |

---

## 詳細事故覆盤卡（Postmortem Details）

### `P01`–`P05`：早期 `Audit 2.6` 全面撤回事件（2026-12-05）

- **背景**：在早期 `CMSI` 原型驗證後，獨立唯讀對抗稽核逐行檢驗實作程式碼，一口氣揭露 6 項致命漏洞（假性零框 `SpatialMILLinearProbe`、`SCoRE-MDR/SDR` 未來 `argmin` 偷看與 batch e-BH、`DtACI` 反向二元 pinball loss 與 `[0,1]` 截斷、`Set1_cal` 溫度擬合與 STSD `89.68%` 影格級序列洩漏、`corridor_scan` $T\le 4$ 死尾假象與遺漏 `Fixed-T=4` 基線，以及報告宣稱刪除 `u_pos[:, 0] = 1.0` 但程式碼仍啟用之文碼不符）。
- **處置與永久收穫**：
  1. 該批瑕疵腳本與 JSON 已永久移出活躍目錄（僅封存於本機 gitignored `.local/archive/retracted/` 供歷史備查，嚴禁引用）。
  2. 直接催生**憲法 `v4.0` 問題優先重置**（見 [ADR-0001](decisions/0001-problem-first-reset-over-cmsi.md)）與四大自動化驗證先行閘門（現已產品化為 [src/avbench/core/invariants.py](../src/avbench/core/invariants.py) 及 [tests/test_invariants.py](../tests/test_invariants.py) 迴歸測試）。

### `P06`：專用主動視覺單帶覆寫與 GPU-Only 計時失真

- **根因**：(a) 將高解析局部裁切直接覆寫低解析全局特徵槽位，會抹除大尺度空間語境造成 Inside-ROI 準確率反轉；(b) 初版 `GFNet`/`AdaptiveNN` 動態早停計時僅對已駐留 GPU 之張量重複前向，漏計逐圖 CPU 裁切、縮放與動態控制開銷，嚴重低估 `B=1` 真實延遲。
- **處置與防呆**：獨立驗證器於 Phase 1 稽核期間即時攔截並要求重跑修正；永久強制於 [src/avbench/core/profiling.py](../src/avbench/core/profiling.py) 與 `assert_complete_benchmark_report` 中標記 `includes_cpu_crop_and_io=True` 並量測真實 `B=1` 端到端 wall-clock 與 50 Hz NVML 能耗。

### `P07`：VLM AnyRes Token 爆炸與 KV-Cache 數值漂移

- **根因**：(a) `LLaVA-OneVision` 在未限縮 4K 多輪切片時單題視覺詞元飆升至 **`472.6k` vtok**（`46.19 s / 13.25 kJ`）；(b) `ZoomEye` 跨樹節點複用 KV-Cache 時，在 5 圖驗證子集上偵測到 `max_abs_conf_diff = 0.3612`（遠超 `0.02` 容許值）。
- **處置與防呆**：內建 5 圖 KV-Cache 等價性閘門，一旦超標自動無縫回退至 100% 無快取精確推論；同時以受控上限搭配未限縮 4K 探針雙軌透明回報真實硬體代價。

### `P08`：自由格式 CoT 輸出之首詞元校準假象

- **根因**：`DeepEyes-7B` 採多輪自由格式 `<think>...</think><answer>...</answer>` 生成，直接讀取 `<answer>` 後首詞元機率無法代表真實多選選項置信度，產生 `ECE ~0.51` 的量測雜訊。
- **處置與防呆**：於 [03_vlm_rl_and_trained_audit.md](../reports/03_vlm_rl_and_trained_audit.md) 與 [00_cross_paradigm_synthesis.md](../reports/00_cross_paradigm_synthesis.md) 透明標記為擷取假象；凡評測 VLM 機率校準（ECE / Brier / AUROC），強制額外執行單詞元限制之 `no-CoT` 前向傳遞（如 `ZwZ-7B` 所示範）。

### `P09`：跨機絕對路徑與本機 `file://` URI 汙染

- **根因**：早期實驗腳本硬編碼遠端工作站目錄，且本地產出之 Markdown 報告使用本機 `file://` 連結，使任何外部協作者或 GitHub 讀者點擊皆為死連結。
- **處置與防呆**：全面改採 `$AVBENCH_DATA_ROOT` 環境變數與倉庫相對 Markdown 連結，並透過 [scripts/check_repo_hygiene.py](../scripts/check_repo_hygiene.py) 與 [.github/workflows/ci.yml](../.github/workflows/ci.yml) 在每次提交自動攔截。
