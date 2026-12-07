# 活體研究憲法（Research Charter）

> **專案**：`avbench` / `003-Human-Vision-Research`（Active-Vision Foundation Models — Problem-First Scientific Discovery）  
> **定位**：本文件為整個研究專案的最高方法論、科學中立與工程治理憲法（單一事實來源，無疊加補丁）。所有實驗設計、評測腳本、統計分析、研究報告與版本釋出皆必須嚴格遵循本憲法。  
> **生效版本**：`v5.0`（Phase 1 Closed ＋ `avbench` Hybrid Plugin Infrastructure ＋ Pillar 6 Permanent Repository Governance & Gate 4 Tech-Debt Closeout，2026-12-07）  
> **核心關聯文件**：[REPO_STANDARDS.md](REPO_STANDARDS.md)｜[EXPERIMENTS.md](EXPERIMENTS.md)｜[PITFALLS.md](PITFALLS.md)｜[decisions/README.md](decisions/README.md)｜[invariants.py](../src/avbench/core/invariants.py)｜[00_cross_paradigm_synthesis.md](../reports/00_cross_paradigm_synthesis.md)

---

## 專案階段狀態（Current Phase Status）

- **Phase 1（跨四大典範 × 六大診斷軸 `U1`–`U6` 法醫稽核）**：**`CLOSED (2026-12-07)`** — 全部 4 大典範、12 套主流模型／配置與 13 份驗證 JSON 工件皆已通過獨立驗證與最終結案，總結報告見 [00_cross_paradigm_synthesis.md](../reports/00_cross_paradigm_synthesis.md)，完整實驗登錄表見 [EXPERIMENTS.md](EXPERIMENTS.md)。
- **Phase 2（單一第一性原理原創解法設計與驗證）**：**`OPEN — AWAITING USER-APPROVED PROBLEM SELECTION`** — 嚴格等待研究者審閱 Phase 1 實證並指定單一普遍且承重之底層問題後，方得依 Gate 1 程序立案啟動。

---

## 支柱一：先問題發現、後極簡原創解法（Problem-First Scientific Discovery）

1. **禁止過早鎖定或拼裝解決方案（No Premature Solution Stitching）**：
   - 歷史上的多組件拼裝提案（`CMSI v3.0`）已正式凍結並歸檔，決策脈絡詳見 [ADR-0001](decisions/0001-problem-first-reset-over-cmsi.md)。
   - 任何研究痛點必須先經跨典範實證檢驗其**普遍性與承重度**，嚴禁將單一模型特例誤判為全領域痛點。
2. **Phase 2 解法設計紅線（Single Irreducible First Principle）**：
   - Phase 2 必須源自**單一不可約的第一性原理數學洞察**，拒絕將多組既有具名技術硬拼為「拼裝管線（Frankenstein stitching）」。
   - 若引入任何超參數或常數，一律遵循三層治理（Tier 1 全域公理不變量／Tier 2 物理指紋確定性公式／Tier 3 獨立校準集自動標定），永久禁止未治理 Tier-4 魔數，並強制執行零跨資料集手調與 $0.25\times$–$4\times$ 平坦敏感度掃描。
   - 所有 Phase 2 原創方法應以獨立外掛模組實作於 `src/avbench/methods/`，並實作統一 `ActiveVisionAdapter` 介面以接受相同 `U1`–`U6` 協議檢驗。

---

## 支柱二：零缺陷「驗證先行」工程防護網（Zero-Defect Verification-Before-Claim Protocol）

歷史撤回與事故覆盤（詳見 [PITFALLS.md](PITFALLS.md)）證實，單一程式碼漏洞、切分洩漏或擷取假象即可推翻科學結論。**所有實驗與評測腳本在產出可引用 JSON 前，必須匯入並通過 [src/avbench/core/invariants.py](../src/avbench/core/invariants.py) 的四大自動化閘門**：

1. **閘門一：嚴格因果性擾動測試（`assert_strict_causality`）**：
   - 隨機擾動任意未來步 $t+1\dots T_{\max}$ 之全部輸入張量後，必須斷言 $\mathbb{I}\{\tau \le t\}$、評分序列 $S_{1:t}$ 與預測 $P_{1:t}$ **位元級完全一致**（從源頭杜絕未來步 `argmin` 偷看、跨樣本 batch 偷看與非法先知目標 $\mathbb{E}[\max_{\tau>t} U(C_\tau) - U(C_t)]$）。
2. **閘門二：場次／序列隔離與監督溯源標籤（`assert_session_disjoint_splits`, `assert_cal_set_untouched`, `assert_zero_bbox_claim`, `assert_no_forbidden_metadata`）**：
   - 影片或連續拍攝資料集（如 STSD）**強制採序列／場次隔離切分（sequence-disjoint）**，嚴禁僅檢查檔名重疊而讓相鄰影格分跨 `train`/`cal`/`test`。
   - 任何擬合參數（溫度 $T^*$、分位數 ECDF、探針權重）**嚴禁碰觸校準集 `D_cal`**。
   - 所有訊號、特徵與模型皆須標記 `SupervisionTag`（`GT_BBOX`、`IMAGE_LABEL`、`ZERO_SHOT`、`SELF_SUPERVISED`），系統自動阻斷將含 `GT_BBOX` 血緣之訊號誤標為零框。
   - 推論載荷嚴禁夾帶標註欄位（`target_objects`, `target_object`, `bboxes`, `bboxes_xywh`, `gt_mask`, `label`）；真值欄位僅限獨立 `gt_audit_only` 區塊供推論後稽核使用。
3. **閘門三：演算法數學不變量單元測試（`assert_pinball_minimizer_proper`, `assert_no_null_or_nonfinite`）**：
   - 任何統計界、校準指標或線上更新演算法（如 pinball loss、誤差債守恆、鞅排列不變性）須先於合成資料通過數值單元測試，確認最小值、單調性與邊界條件完全正確。
   - 輸出 JSON **嚴禁任何靜默 `None`、`NaN`、`Inf`**。
4. **閘門四：端到端硬體與分析完整性閘門（`assert_complete_benchmark_report`）**：
   - 凡回報延遲與能耗，**強制量測 `B=1`（真實逐圖動態推論）之端到端 wall-clock `ms/img` 與 50 Hz NVML `J/img`**，且**必須計入 CPU 影像裁切／縮放、I/O、分詞、搜尋／MCTS 與視覺專家開銷**（`includes_cpu_crop_and_io=True`，禁止 GPU-only 假張量計時）。
   - 凡回報準確率或停機節能，**強制並列 `Fixed-T` 基線、精確隨機猜測下界（exact chance floor）**，VLM 任務並須並列 **Blind language-prior baseline**（無圖純文字基線）與已見像素再分詞對照組。

---

## 支柱三：嚴格科學中立準則（Strict Scientific Neutrality）

1. **絕不誇大（No Overclaiming）、絕不淡化（No Understating）**：
   - 所有實證報告必須以科學中立語氣同時呈現**每個受測模型的真實優勢、適用區間與失效模式**，絕不為預設敘事篩選有利子集或隱藏失敗案例。
2. **「文字結論 vs. 程式碼／JSON」強制逐項核對**：
   - 任何數據或技術定性寫入報告或 `README.md` 前，必須逐行核對對應驗證 JSON 與程式碼，確保零抄錄誤差與零文碼不符。
3. **透明事故登錄與永久防呆紀律**：
   - 一旦發現已落盤腳本或 JSON 含實作／邏輯漏洞，立即移除或封存於本機 `.local/` 隔離區，**並將根因與自動化防呆閘門永久登錄至 [PITFALLS.md](PITFALLS.md)**，絕不掩蓋或留存於活躍結果目錄。

---

## 支柱四：六大統一法醫診斷軸（`U1`–`U6`）與遠端 GPU 儲存衛生

完整設計脈絡與基準清單規格見 [ADR-0002](decisions/0002-six-axis-forensic-protocol.md)。所有主流與原創主動視覺方法均須接受同一套 6 軸法醫檢驗：

- **`U1`（端到端真實延遲能耗與 `B=1` 現實）**：實測 `B=1`（及適用時 batch）端到端 wall-clock `ms/img`、50 Hz NVML `J/img` 與 VRAM 峰值（含 CPU 裁切縮放、搜尋與外掛視覺專家開銷），對照原生高解析被動單次推論之解析度交叉點。
- **`U2`（真實新像素主動增益 vs. 主動假象）**：拆解縮放救援中「純已見像素上採樣再分詞（re-tokenization）」與「真正取得新像素」的占比，強制並列 **Blind language-prior baseline**、`Fixed-T` 與精確隨機下界。
- **`U3`（目標缺席／OOD／空間偏移下之停機、校準與雙目標完整性）**：於 `POPE`、配對錯配缺席壓力題（`vstar_absent_stress`）與序列隔離 STSD 上量測存在 vs. 缺席不對稱性、浪費搜尋步數、誤報率（FP）、獨立無假象校準（ECE/AUROC），以及 VLM **雙目標完整性（dual-object completeness，`V*Bench` `relative_position`）**。
- **`U4`（多步凝視非單調退化、過度縮放／全局脈絡遺失與重複裁切漂移）**：量測隨步數 $T$ 增加之軌跡遷移（`C1->W_final` 退步率）、**過度縮放／全局脈絡遺失（over-zooming / global-context loss）**與重複裁切穩定性（Repeat-Crop）。
- **`U5`（定位精度、反事實因果忠實度與空間捷徑稽核）**：推論後稽核 **Crop GT-BBox hit rate**（`gt_audit_only` 嚴禁洩漏至推論輸入）、反事實遮蔽（fixated vs. area-matched random masking）與目標垂直平移追蹤（$\Delta y \in [-0.25, +0.25]$）。
- **`U6`（跨骨幹／跨任務可移轉性，Zero Per-Backbone HP Retuning）**：以**零每骨幹超參數重調**之同一套程式碼與超參數，跨不同視覺編碼器／語言模型家族（如 `Qwen/Qwen2.5-VL-7B-Instruct` → `llava-hf/llava-onevision-qwen2-7b-ov-hf`）與不同解析度基準檢驗穩定性。

**遠端 GPU 儲存衛生護欄（`lab-pro6000`）**：
- 硬體節點：`lab-pro6000`（1× NVIDIA RTX PRO 6000 Blackwell Max-Q, 96 GB GDDR7, `sm_120`, 300W TDP）；本地 NVMe 硬上限 **250 GB**。
- **大型 VLM 序列清快取紀律**：每完成一組 16–28 GB 大型 VLM 評估並確認驗證 JSON 落盤後，立即清除該模型之 HF 權重快取，將遠端工作目錄長期維持於 **`< 45 GB / 250 GB`**（結案常駐空間 `< 20 GB`）。

---

## 支柱五：假設驅動科學發現迴圈（HDRC 四閘門紀律）

| 閘門 | 名稱 | 核心交付物與強制紀律 |
| :---: | :--- | :--- |
| **Gate 1** | **Hypothesis Charter** | 動工前於 [EXPERIMENTS.md](EXPERIMENTS.md) 註冊科學中立之研究問題、診斷設計、驗證閘門與預期判準；**須獲研究者核准後方可執行任何 GPU 任務或下載大型權重**。 |
| **Gate 2** | **Focused Minimal Execution** | 實作通過 [invariants.py](../src/avbench/core/invariants.py) 的最小可重現程式碼；零模擬、零幻覺並落盤驗證 JSON。 |
| **Gate 3** | **Mandatory Scientific Review** | **任何階段結束後絕不自動推進！** 逐項核對原始數據、反例與實作溯源，共同拍板下一步。 |
| **Gate 4** | **Process Retro & Tech-Debt Closeout** | 完成方法學覆盤、登錄新踩坑至 [PITFALLS.md](PITFALLS.md)、必要時新增 [ADR](decisions/README.md)，並**強制通過支柱六之倉庫衛生與技術債結案檢核（`make check`）**。 |

---

## 支柱六：永久倉庫基礎設施與 Gate 4 技術債結案規範

為確保本專案長期可維護、可供團隊與社群直接複現及擴充，所有開發與里程碑結案均須嚴格遵守 [REPO_STANDARDS.md](REPO_STANDARDS.md)：

1. **雙語分工規範（Bilingual Split）**：
   - **英文（English）**：`README.md`、`CONTRIBUTING.md`、`CHANGELOG.md`、`AGENTS.md`、程式碼註解／docstrings、CLI 輸出、測試與 Git commit 訊息，以利跨團隊與國際社群協作。
   - **繁體中文（Traditional Chinese）**：`reports/*.md` 與 `docs/**/*.md`（保留英文專有名詞、模型名稱、指標符號、JSON 鍵名與相對路徑原樣不譯），確保深度科學論述與團隊閱讀一致性。
2. **語意化命名與零個人路徑紀律**：
   - 嚴禁於受追蹤檔名使用不透明版本前綴（如 `cycle2_5`、`tranche1a`、`diag_2_5_a`、`v3_final`）。
   - 所有受追蹤檔案（程式碼、文件、JSON、CI）**嚴禁包含任何個人本機絕對路徑或 `file://` URI**；資料根目錄一律透過 `$AVBENCH_DATA_ROOT` 注入，所有 Markdown 連結一律採**倉庫相對路徑**。
3. **Gate 4 強制自動化驗證與技術債清零**：
   - 每個里程碑或階段結案前，必須在本地與 CI 雙重通過 **`make check`**（含 `ruff check`、`ruff format --check`、`pytest -v` 與 [scripts/check_repo_hygiene.py](../scripts/check_repo_hygiene.py)），確保零破損連結、零個人路徑、零 `NaN`/`Inf` JSON、零超大檔案誤入 Git。
4. **四層 Coding Agent Harness 確定性防線（[ADR-0004](decisions/0004-coding-agent-harness-architecture.md)）**：
   - 倉庫以「分層精簡 [AGENTS.md](../AGENTS.md)（根目錄 `< 80` 行、三份子目錄各 `< 30` 行）＋三套按需技能（`.agents/skills/avbench-*/SKILL.md`）＋確定性 [.agents/hooks.json](../.agents/hooks.json)（`PreToolUse` 安全攔截與 `Stop` 自動驗證）＋ `make install-hooks` Git `pre-commit`」作為人機共治之自動化護欄，確保研究憲法與工程紀律於每次修改時被強制落實而非僅停留在文字提醒。

---

## 憲法修訂摘要（Revision History）

| 版本 | 日期 | 觸發事件 | 內化至憲法之核心修訂 |
| :---: | :---: | :--- | :--- |
| **v1.0–v3.0** | 2026-12-04/05 | 早期探索與初次審查 | 建立 HDRC 四閘門、去混淆紀律與三層超參數治理（早期 CMSI 拼裝方案其後已凍結，見 [ADR-0001](decisions/0001-problem-first-reset-over-cmsi.md)）。 |
| **v4.0** | 2026-12-05 | 問題優先重置與撤回事故 | 轉向 Problem-First 跨典範實證；建立四大自動化驗證先行閘門與嚴格科學中立準則；啟動 Phase 1 主流開源主動視覺稽核。 |
| **v4.1** | 2026-12-05 | 專用主動視覺結案審查 | 新增第 6 軸 `U6`（跨骨幹零重調可移轉性）、補齊 VLM `U2`–`U5` 細項（Blind 基線、雙目標完整性、過度縮放、Crop GT-BBox 推論後稽核）與繁體中文報告規範。 |
| **v5.0** | 2026-12-07 | Phase 1 結案與 `avbench` 基礎設施重構 | 正式標記 **Phase 1 為 `CLOSED`**；將驗證閘門正式產品化至 [src/avbench/core/invariants.py](../src/avbench/core/invariants.py)；新增**支柱六（永久倉庫治理、雙語分工、語意化命名、零個人路徑與 Gate 4 `make check` 技術債清零）**；建立 [REPO_STANDARDS.md](REPO_STANDARDS.md)、[EXPERIMENTS.md](EXPERIMENTS.md)、[PITFALLS.md](PITFALLS.md) 與 [ADR](decisions/README.md) 五大永久知識體系。 |
