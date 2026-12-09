# 研究憲法（Research Charter）

> **專案**：`avbench`（Active-Vision Foundation Models — Problem-First Scientific Discovery）  
> **定位**：本文件為整個研究專案的最高方法論、科學中立與評測協議憲法（穩定方法論之單一事實來源；階段進度與實驗帳本見 [EXPERIMENTS.md](EXPERIMENTS.md)）。  
> **核心關聯文件**：[REPO_STANDARDS.md](REPO_STANDARDS.md)｜[EXPERIMENTS.md](EXPERIMENTS.md)｜[PITFALLS.md](PITFALLS.md)｜[decisions/README.md](decisions/README.md)｜[invariants.py](../src/avbench/core/invariants.py)｜[00_cross_paradigm_synthesis.md](../reports/00_cross_paradigm_synthesis.md)

---

## 支柱一：先問題發現、後極簡原創解法（Problem-First Scientific Discovery）

1. **禁止過早鎖定或拼裝解決方案（No Premature Solution Stitching）**：
   - 歷史上的多組件拼裝提案（`CMSI`）已正式凍結並歸檔，決策脈絡詳見 [ADR-0001](decisions/0001-problem-first-reset-over-cmsi.md)。
   - 任何研究痛點必須先經跨典範實證檢驗其**普遍性與承重度**，嚴禁將單一模型特例誤判為全領域痛點。
2. **Phase 2 解法設計紅線（Single Irreducible First Principle）**：
   - Phase 2 原創方法必須源自**單一不可約的第一性原理數學洞察**，拒絕將多組既有具名技術硬拼為拼裝管線。
   - 若引入任何超參數或常數，一律遵循三層治理（Tier 1 全域公理不變量／Tier 2 物理指紋確定性公式／Tier 3 獨立校準集自動標定），永久禁止未治理魔數，並強制執行零跨資料集手調與 $0.25\times$–$4\times$ 平坦敏感度掃描。
   - 所有 Phase 2 原創方法與可重用元件應以獨立模組實作於 `src/avbench/methods/`，並實作統一 `ActiveVisionAdapter` 介面以接受相同 `U1`–`U6` 協議檢驗。

---

## 支柱二：零缺陷「驗證先行」工程防護網（Zero-Defect Verification-Before-Claim Protocol）

歷史撤回與事故覆盤（詳見 [PITFALLS.md](PITFALLS.md)）證實，單一程式碼漏洞、切分洩漏或擷取假象即可推翻科學結論。**所有實驗與評測腳本在產出可引用 JSON 前，必須匯入並通過 [src/avbench/core/invariants.py](../src/avbench/core/invariants.py) 的四大自動化閘門**：

1. **閘門一：嚴格因果性擾動測試（`assert_strict_causality`）**：
   - 隨機擾動任意未來步 $t+1\dots T_{\max}$ 之全部輸入張量後，必須斷言 $\mathbb{I}\{\tau \le t\}$、評分序列 $S_{1:t}$ 與預測 $P_{1:t}$ **位元級完全一致**（從源頭杜絕未來步 `argmin` 偷看與跨樣本 batch 偷看）。
2. **閘門二：場次／序列隔離與監督溯源標籤（`assert_session_disjoint_splits`, `assert_cal_set_untouched`, `assert_zero_bbox_claim`, `assert_no_forbidden_metadata`）**：
   - 影片或連續拍攝資料集（如 STSD）**強制採序列／場次隔離切分（sequence-disjoint）**，嚴禁僅檢查檔名重疊而讓相鄰影格分跨 `train`/`cal`/`test`。
   - 任何擬合參數（溫度 $T^*$、分位數 ECDF、探針權重）**嚴禁碰觸校準集 `D_cal`**。
   - 所有訊號、特徵與模型皆須標記 `SupervisionTag`（`GT_BBOX`、`IMAGE_LABEL`、`ZERO_SHOT`、`SELF_SUPERVISED`），系統自動阻斷將含 `GT_BBOX` 血緣之訊號誤標為零框。
   - 推論載荷嚴禁夾帶標註欄位（`target_objects`, `target_object`, `bboxes`, `bboxes_xywh`, `gt_mask`, `label`）；真值欄位僅限獨立 `gt_audit_only` 區塊供推論後稽核使用。
3. **閘門三：演算法數學不變量單元測試（`assert_pinball_minimizer_proper`, `assert_no_null_or_nonfinite`）**：
   - 任何統計界、校準指標或線上更新演算法須先於合成資料通過數值單元測試，確認最小值、單調性與邊界條件完全正確。
   - 輸出 JSON **嚴禁任何靜默 `None`、`NaN`、`Inf`**（僅 2 份早期 CanViT 解剖 JSON 列入 `LEGACY_NULL_ALLOWED_JSONS` 白名單）。
4. **閘門四：端到端硬體與分析完整性閘門（`assert_complete_benchmark_report`）**：
   - 凡回報延遲與能耗，**強制量測 `B=1`（真實逐圖動態推論）之端到端 wall-clock `ms/img` 與 50 Hz NVML `J/img`**，且**必須計入 CPU 影像裁切／縮放、I/O、分詞、搜尋／MCTS 與視覺專家開銷**（`includes_cpu_crop_and_io=True`）。
   - 凡回報準確率或停機節能，**強制並列 `Fixed-T` 基線、精確隨機猜測下界（exact chance floor）**，VLM 任務並須並列 **Blind language-prior baseline**（無圖純文字基線）與已見像素再分詞對照組。

---

## 支柱三：嚴格科學中立準則（Strict Scientific Neutrality）

1. **絕不誇大（No Overclaiming）、絕不淡化（No Understating）**：
   - 所有實證報告必須以科學中立語氣同時呈現**每個受測模型的真實優勢、適用區間與失效模式**，絕不為預設敘事篩選有利子集或隱藏失敗案例。
2. **「文字結論 vs. 程式碼／JSON」強制逐項核對**：
   - 任何數據或技術定性寫入報告或 `README.md` 前，必須逐行核對對應驗證 JSON 與程式碼，確保零抄錄誤差與零文碼不符。
3. **透明事故登錄與永久防呆紀律**：
   - 一旦發現已落盤腳本或 JSON 含實作／邏輯漏洞，立即移除或隔離，**並將根因與自動化防呆閘門永久登錄至 [PITFALLS.md](PITFALLS.md)**，絕不掩蓋或留存於活躍結果目錄。

---

## 支柱四：六大統一法醫診斷軸（`U1`–`U6`）與共用 GPU 靜默認證

完整設計脈絡與基準清單規格見 [ADR-0002](decisions/0002-six-axis-forensic-protocol.md)。所有主流與原創主動視覺方法均須接受同一套 6 軸法醫檢驗：

- **`U1`（端到端真實延遲能耗與 `B=1` 現實）**：實測 `B=1`（及適用時 batch）端到端 wall-clock `ms/img`、50 Hz NVML `J/img` 與行程內 VRAM 峰值（含 CPU 裁切縮放、搜尋與外掛視覺專家開銷），對照原生高解析被動單次推論之解析度交叉點。
- **`U2`（真實新像素主動增益 vs. 主動假象）**：拆解縮放救援中「純已見像素上採樣再分詞（re-tokenization）」與「真正取得新像素」的占比，強制並列 **Blind language-prior baseline**、`Fixed-T` 與精確隨機下界。
- **`U3`（目標缺席／OOD／空間偏移下之停機、校準與雙目標完整性）**：於 `POPE`、配對錯配缺席壓力題（`vstar_absent_stress`）與序列隔離 STSD 上量測存在 vs. 缺席不對稱性、浪費搜尋步數、誤報率（FP）、獨立無假象校準（ECE/AUROC），以及 VLM **雙目標完整性（dual-object completeness，`V*Bench` `relative_position`）**。
- **`U4`（多步凝視非單調退化、過度縮放／全局脈絡遺失與重複裁切漂移）**：量測隨步數 $T$ 增加之軌跡遷移（`C1->W_final` 退步率）、**過度縮放／全局脈絡遺失（over-zooming / global-context loss）**與重複裁切穩定性（Repeat-Crop）。
- **`U5`（定位精度、反事實因果忠實度與空間捷徑稽核）**：推論後稽核 **Crop GT-BBox hit rate**（`gt_audit_only` 嚴禁洩漏至推論輸入）、反事實遮蔽（fixated vs. area-matched random masking）與目標垂直平移追蹤（$\Delta y \in [-0.25, +0.25]$）。
- **`U6`（跨骨幹／跨任務可移轉性，Zero Per-Backbone HP Retuning）**：以**零每骨幹超參數重調**之同一套程式碼與超參數，跨不同視覺編碼器／語言模型家族與不同解析度基準檢驗穩定性。

**共用 GPU 靜默與即刻禮讓協議（詳見 [ADR-0005](decisions/0005-shared-gpu-quiescence-and-yield-protocol.md)）**：
- **純靜默獨佔窗與即刻禮讓（Yield-on-Arrival）**：所有正式 `U1` 延遲與能耗評測僅於四重連續 NVML 靜默守衛（`check_gpu_quiescence`）通過時啟動，絕不干擾外部任務；若中途偵測外部任務進場，立即刷寫 JSONL 斷點、丟棄受擾 `U1` 樣本、釋放全部 VRAM 並以 `exit 75` 優雅讓卡。Phase 2+ 正式 `U1` 報告一律強制 `u1_certification == "QUIESCENT_CERTIFIED"`，純功能驗證則誠實標記 `TIER1_FUNCTIONAL_ONLY`（Gate 4 攔截 `CONTENTION_DETECTED`）。

---

## 支柱五：永久倉庫基礎設施與品質閘門

為確保本專案長期可維護、可供團隊與社群直接複現及擴充，所有開發與里程碑結案均須嚴格遵守 [REPO_STANDARDS.md](REPO_STANDARDS.md) 與 [ADR-0006](decisions/0006-repository-architecture-and-boundaries.md)：

1. **7 層單一事實來源（7-Layer SSOT）與雙語分工**：英文用於程式碼、測試、CLI、`README.md`、`CONTRIBUTING.md`、`CHANGELOG.md`、`results/README.md` 與 `benchmarks/*/README.md`；繁體中文用於 `docs/**/*.md` 與 `reports/*.md`。
2. **語意化命名與零個人路徑紀律**：全面採用語意化檔名（嚴禁 `_v2`/`_v3`/`_final`/`_sprint`/`cycle*`/`tranche*`），資料根目錄透過 `$AVBENCH_DATA_ROOT` 注入，受追蹤檔案零個人絕對路徑、零 `file://` URI、零個人 AI 工具組態。
3. **自動化品質閘門**：所有提交與里程碑結案均須通過 `make check`（`ruff check`、`ruff format --check`、全庫 `py_compile`、CPU-only import 隔離、`pytest -v`、`avbench check`、[scripts/check_repo_hygiene.py](../scripts/check_repo_hygiene.py) 與 `git ls-files -ci --exclude-standard` 為空）。
