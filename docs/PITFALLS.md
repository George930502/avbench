# 實驗踩坑與自動化防呆紀錄（Experimental Pitfalls & Postmortem Ledger）

> **定位**：本文件為專案永久性事故覆盤與防呆知識庫（嚴守「一坑一閘門」原子條目原則）。凡在本專案歷史中發生過、足以扭曲科學結論或工程可靠度之實作／統計／系統陷阱，均須登錄其**底層根因**與**已落地之自動化防呆閘門**，確保團隊永不再犯。  
> **關聯防線**：[src/avbench/core/invariants.py](../src/avbench/core/invariants.py)｜[scripts/check_repo_hygiene.py](../scripts/check_repo_hygiene.py)｜[tests/test_invariants.py](../tests/test_invariants.py)

---

## 歷史踩坑與防呆閘門總表（Atomic 1-Pitfall-1-Gate Matrix）

| ID | 類別 | 症狀與陷阱 | 底層根因 | 已落地自動化防呆閘門 |
| :---: | :--- | :--- | :--- | :--- |
| **P01** | 監督溯源 | 將 GT-BBox 監督探針誤標為「零框（zero-bbox）」 | 訓練損失實含 `gt_masks_cpu`，報告與程式碼溯源脫鉤 | `SupervisionTag` + `assert_zero_bbox_claim`（[invariants.py](../src/avbench/core/invariants.py)） |
| **P02** | 因果偷看 | 動態停機策略呈現非空洞大幅節能假象 | 對測試樣本以未來全時程 `argmin(axis=1)` 偷看並跨測試集 batch e-BH | `assert_strict_causality` 未來步與跨樣本擾動測試（[invariants.py](../src/avbench/core/invariants.py)） |
| **P03** | 數學漏洞 | 線上控險更新回報假性覆蓋率 | 將二元 `err in {0,1}` 誤代 pinball loss 且截斷 $\alpha_k \in [0,1]$ 破壞誤差債守恆 | `assert_pinball_minimizer_proper` 合成數值單測（[invariants.py](../src/avbench/core/invariants.py)） |
| **P04** | 資料洩漏 | STSD 校準集虛高與跨集崩潰 | 行車影片同序列影格隨機切分跨 `train`/`cal`（`89.68%` 序列洩漏）且於 `D_cal` 擬合參數 | `assert_session_disjoint_splits` + `assert_cal_set_untouched`（[invariants.py](../src/avbench/core/invariants.py)） |
| **P05** | 基線遺漏 | 複雜停止演算法看似節能，實則輸給 `Fixed-T=4` | 任務於 $T\le 4$ 即飽和，報告遺漏 `Fixed-T` 與精確隨機下界 | `assert_complete_benchmark_report` 強制 `Fixed-T` 與 `chance_floor`（[invariants.py](../src/avbench/core/invariants.py)） |
| **P06** | 記憶與計時 | 單帶覆寫導致脈絡反轉；GPU-only 假張量計時過度樂觀 | 細裁切覆寫全局特徵槽；重複計時忽略 `B=1` CPU 裁切、縮放與 I/O | `assert_complete_benchmark_report` 強制 `includes_cpu_crop_and_io=True`（[profiling.py](../src/avbench/core/profiling.py)） |
| **P07** | 資源與漂移 | `LLaVA-OV` 未限縮 AnyRes 引爆 `472.6k` vtok；`ZoomEye` KV-Cache 漂移 `0.3612` | 多圖切片未設解析度上限；跨節點 KV-Cache 重用存在位置編碼與浮點落差 | 5 圖 KV-Cache 等價性閘門（`max_abs_conf_diff <= 0.02` 自動回退無快取）＋ 雙軌探針 |
| **P08** | 校準假象 | `DeepEyes-7B` 自由格式 `<answer>` 出現 `ECE ~0.51` | 讀取自由文字首詞元機率遭冠詞／空白稀釋（不影響文本答案解析） | 機率校準強制採獨立 `no-CoT` 單選項詞元前向傳遞（見 [eval_phase1_parity.py](../benchmarks/phase2/eval_phase1_parity.py)） |
| **P09** | 跨機汙染 | 程式碼、JSON 與報告散落本機絕對路徑、個人主機名與 `file://` URI | 硬編碼本機資料目錄與編輯器 URI，導致跨機與 GitHub 瀏覽全數失效 | `$AVBENCH_DATA_ROOT` ＋ [scripts/check_repo_hygiene.py](../scripts/check_repo_hygiene.py) CI 強制阻斷 |
| **P10** | 共用 GPU 汙染 | 共用單卡共跑造成 `U1` 延遲膨脹 `2.0×–3.8×`、整板功耗與全卡 VRAM 混算 | 無 MIG/MPS 下外部任務觸發 TDP 降頻與時分切換；整卡 NVML 指標無法歸因 | 四重連續靜默守衛 ＋ Yield-on-Arrival（`exit 75`）＋ `U1Certification`（[ADR-0005](decisions/0005-shared-gpu-quiescence-and-yield-protocol.md)） |
| **P11** | 基準清單偏態與汙染 | Phase 1 `HR4K` 呈 `A=200/B=200/C=0/D=0`、`POPE` 僅 17 圖、`AbsStress` 含 5–10% 誤標且 ID 洩漏類別 | `cycle_category in (0,1)` 截斷、未限制同圖重複、缺席干擾詞未經視覺預篩 | 平衡清單建構（[build_balanced_vlm_manifest.py](../benchmarks/phase2/build_balanced_vlm_manifest.py)）＋ [test_vlm_manifests.py](../tests/test_vlm_manifests.py) 平衡與零洩漏斷言 |
| **P12** | 幾何與解析度錯位 | `P1b` 遺漏 RoPE、`LLaVA` AnyRes 方形 `isqrt` 錯置、`QWEN_MIN_PIXELS` `16×` 膨脹、`max_pixels` 算式少 `6.25%` | 忽略 `image_newline` 矩形 `(H_unpad, W_unpad+1)` 佈局與算式常數筆誤（`1280*12 != 16384`） | 抽離純 CPU 元件至 [src/avbench/methods/components/](../src/avbench/methods/components/) ＋ [test_method_components.py](../tests/test_method_components.py) 精確幾何單測 |
| **P13** | 評測口徑與子集失配 | `P3a` 分裂閾值、子集錯比全量基線、單詞元遠距雙目標坍縮、`aViT` 探針未對齊 | 未配對同 FPR `tau_05` 控制組、未於篩選子集後重平衡、單查詢詞元無法覆蓋雙目標 | 統一配對 `raw_tau05` / 同子集基線 / `CanViTParityProbe` 對齊（[eval_causal_closure.py](../benchmarks/phase2/eval_causal_closure.py)、[eval_phase1_parity.py](../benchmarks/phase2/eval_phase1_parity.py)） |
| **P14** | 驗證防線盲點與 CLI 倒置 | `check_repo_hygiene.py`/`cli.py` 全域 `allow_none=True`、`leaderboard` `Gate` 狀態倒置、`NVMLPowerMonitor.__exit__` 丟棄結果 | 遺漏集中式 `LEGACY_NULL_ALLOWED_JSONS` 白名單與 `else` 分支預設 `PASS` 邏輯漏洞 | 單一來源白名單（[invariants.py](../src/avbench/core/invariants.py)）＋ `cli.py` / `profiling.py` 修復 ＋ [test_repo_hygiene.py](../tests/test_repo_hygiene.py) 迴歸單測 |
| **P15** | `.gitignore` 誤吞套件目錄 | 本地 `make check` 全過但 GitHub Actions CI 缺失 `src/avbench/datasets/` 報 `I001` | `.gitignore` 使用未錨定 `datasets/` 誤匹配 `src/avbench/datasets/*.py` 導致 `git add` 跳過 | 根目錄錨定 `/datasets/`、`/data/`、`/assets/` ＋ `GITIGNORED_SOURCE` 檢查（[check_repo_hygiene.py](../scripts/check_repo_hygiene.py)） |

---

## 關鍵覆盤摘要（Selected Postmortem Notes）

- **`P01`–`P05`（早期撤回事件，2026-12-05）**：早期原型經逐行對抗覆核揭露 5 項方法學漏洞，所有瑕疵工件已永久移出活躍倉庫，直接催生問題優先重置（[ADR-0001](decisions/0001-problem-first-reset-over-cmsi.md)）與 [src/avbench/core/invariants.py](../src/avbench/core/invariants.py) 四大自動化閘門。
- **`P10`（共用 GPU 靜默認證，2026-12-08）**：單卡無 MIG/MPS 環境共跑會徹底破壞 `U1` 延遲與能耗歸因，確立 [ADR-0005](decisions/0005-shared-gpu-quiescence-and-yield-protocol.md) 四重連續靜默守衛、`exit 75` 即刻讓卡與 `QUIESCENT_CERTIFIED` 強制認證。
- **`P11`–`P14`（Phase 2 因果閉環與基礎設施加固，2026-12-09）**：兩輪全庫對抗審查後建構去重平衡且經 GroundingDINO 視覺驗證之 [vlm_balanced_canonical.json](../results/manifests/vlm_balanced_canonical.json)，將所有純 CPU 幾何／校準／平衡元件收斂進 `src/avbench/methods/components/`，並透過 [ADR-0006](decisions/0006-repository-architecture-and-boundaries.md) 永久鎖定倉庫衛生、語意化命名與個人－團隊邊界。
