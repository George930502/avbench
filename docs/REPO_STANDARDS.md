# 倉庫工程與協作規範（Repository Engineering Standards）

> **治理依據**：[CHARTER.md](CHARTER.md)｜**適用對象**：全體研究者與外部貢獻者  
> **架構決策**：[ADR-0003](decisions/0003-avbench-hybrid-plugin-architecture.md)｜[ADR-0006（倉庫架構、語意命名與個人／團隊邊界）](decisions/0006-repository-architecture-and-boundaries.md)

---

## 1. 倉庫目錄結構與模組職責（Refined Hybrid Architecture）

本倉庫採 **Refined Hybrid（Core-by-Capability + Plugin-by-Paradigm + Reusable Method Components）** 架構：核心科學不變量、指標、硬體量測、資料清單與評估協議按能力集中於 `src/avbench/`（零 GPU 頂層依賴），歷史與階段性重現腳本按階段與典範存放於 `benchmarks/`，新方法則以統一 `ActiveVisionAdapter` 外掛介面（支援 `pyproject.toml` `entry_points` 自動探索）接入。

```text
.
├── README.md                         # 專案總覽、快速上手與導覽（英文，<= 200 行）
├── CONTRIBUTING.md                   # 貢獻流程、Adapter 擴充、語意命名與 PR 檢核（英文）
├── CHANGELOG.md                      # 里程碑版本變更紀錄（Keep a Changelog，英文）
├── CITATION.cff                      # 標準學術引用中繼資料
├── LICENSE                           # MIT License
├── Makefile                          # 統一開發與驗證入口（make setup / lint / test / check）
├── pyproject.toml                    # avbench 套件設定、可選依賴（dev/viz/profiling/vlm/dedicated）
├── uv.lock                           # 鎖定可重現依賴圖（CI 以 uv sync --frozen 驗證）
├── .python-version                   # 預設開發 Python 版本（3.12）
├── .pre-commit-config.yaml           # 標準 pre-commit 掛鉤設定
├── .githooks/pre-commit              # 零額外依賴本地 pre-commit（make setup 自動掛載）
├── .github/                          # CI workflow（ci.yml）、Dependabot、Issue 與 PR 模板
├── src/avbench/                      # 可安裝、可測試之核心 Python 套件（頂層零 GPU 依賴）
│   ├── core/                         #   invariants.py, schema.py, metrics.py, profiling.py
│   ├── datasets/                     #   manifest.py（零洩漏載入器）, transforms.py（影像變換）
│   ├── benchmarks/                   #   向後相容 re-export shim（轉向 avbench.datasets）
│   ├── adapters/                     #   base.py（ActiveVisionAdapter ABC + Registry + entry_points）
│   ├── protocol/                     #   axes.py（U1–U6 評估器）, runner.py（防崩潰檢查點）
│   ├── methods/                      #   Phase 2 可重用純 CPU 元件（components/）與原創方法外掛
│   └── cli.py                        #   avbench info / check / leaderboard
├── benchmarks/                       # 端到端重現腳本（Phase 1 與 Phase 2）
│   ├── phase1/                       #   dedicated/, vlm_training_free/, vlm_trained/
│   └── phase2/                       #   build_balanced_vlm_manifest.py, eval_*.py
├── results/                          # 輕量已驗證且去個人路徑之 JSON 工件（單檔 <= 1.0 MB）
│   ├── README.md                     #   完整工件索引（英文，100% 與磁碟同步）
│   ├── manifests/                    #   vlm_phase1_frozen.json, vlm_balanced_canonical.json
│   ├── dedicated/                    #   專用主動視覺與序列稽核 JSON
│   ├── vlm_training_free/            #   零訓練 VLM 與被動對照組 JSON
│   ├── vlm_trained/                  #   訓練式 VLM JSON
│   └── phase2/                       #   causal_disentanglement, causal_closure, phase1_parity_verification
├── reports/                          # 繁體中文深度法醫報告（00 總結 + 01..04 分項）
├── docs/                             # 永久治理與知識體系（繁體中文）
│   ├── CHARTER.md                    #   穩定研究憲法（不含易變進度）
│   ├── REPO_STANDARDS.md             #   本文件：工程與協作規範
│   ├── EXPERIMENTS.md                #   唯一階段進度表與已完成實驗帳本
│   ├── PITFALLS.md                   #   原子化踩坑與自動化防呆紀錄
│   └── decisions/                    #   不可變架構決策紀錄（MADR 0001..0006）
├── scripts/                          # 倉庫自動化工具（check_repo_hygiene.py, plot_phase1_figures.py 等）
└── tests/                            # 零 GPU 單元測試套件（invariants/metrics/components/protocol/hygiene）
```

---

## 2. 語意化命名規範（100% 統一語意命名）

**核心原則**：Git 負責追蹤修訂版本，**檔名只編碼語意身分（模型／主題／用途）**，讓任何未參與歷史討論的協作者一眼讀懂。

- **永久禁止之不透明檔名片段**（由 [scripts/check_repo_hygiene.py](../scripts/check_repo_hygiene.py) 自動阻斷）：
  - 版本後綴：`_v2`, `_v3`, `_final`, `_fixed`, `_sprint`
  - 內部代號：`cycle1`, `cycle2`, `tranche1a`, `tranche1b`, `tranche1c`, `diag_`, `tmp_`, `wip_`, `backup_`

| 工件類別 | 強制命名規則 | 正確範例 | 禁止範例 |
| :--- | :--- | :--- | :--- |
| **研究報告** | `reports/NN_<semantic_topic>.md`（`00` 為總結） | `reports/04_causal_disentanglement_and_parity_audit.md` | `reports/04_p2_00_v3_final.md` |
| **評測腳本 ↔ 結果 JSON** | `eval_<subject>.py` ↔ `results/<group>/<subject>.json` | `eval_avit_ade20k.py` ↔ `results/dedicated/avit_ade20k.json`<br>`eval_causal_closure.py` ↔ `results/phase2/causal_closure.json` | `first_principles_closure_v3.py`<br>`avit_audit.py` |
| **基準清單** | `results/manifests/<domain>_<role>.json` | `results/manifests/vlm_phase1_frozen.json`<br>`results/manifests/vlm_balanced_canonical.json` | `vlm_benchmark_manifest_v2.json` |
| **決策紀錄 (ADR)** | `docs/decisions/NNNN-<kebab-case-slug>.md` | `docs/decisions/0006-repository-architecture-and-boundaries.md` | `docs/decision_v2.md` |
| **核心與方法模組** | `src/avbench/<layer>/<snake_case>.py` | `src/avbench/methods/components/carriers.py` | `src/avbench/utils_misc_v2.py` |

---

## 3. Git 追蹤與 `.gitignore` 個人／團隊邊界矩陣

本倉庫為**100% 工具無關（AI-tool-agnostic）**之團隊共享科學儲存庫，嚴格隔離個人 AI 協作設定、本機快取與大型二進位檔（詳見 [ADR-0006](decisions/0006-repository-architecture-and-boundaries.md)）：

| 類別 | Git 狀態 | 包含內容 | 治理規則 |
| :--- | :---: | :--- | :--- |
| **核心套件、腳本與測試** | **Tracked** | `src/avbench/**`, `tests/**`, `scripts/**`, `benchmarks/**` | 通過 `ruff check`、`ruff format --check`、全庫 `py_compile` 與 `pytest -v` |
| **驗證 JSON 與清單** | **Tracked** | `results/**/*.json`（單檔 **`<= 1.0 MB`**） | 零 `NaN`/`Inf`、零個人路徑、相對資料路徑、100% 登錄於 `results/README.md` |
| **文件、報告與基礎設定** | **Tracked** | `docs/**`, `reports/**`, `README.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `Makefile`, `pyproject.toml`, `uv.lock`, `.python-version`, `.pre-commit-config.yaml`, `.githooks/`, `.github/**` | 僅限倉庫相對連結；嚴守雙語分工與 7 層 SSOT |
| **個人 AI 工作流與規則** | **Gitignored** | `.agents/`, `.claude/`, `.cursor/`, `.windsurf/`, `AGENTS.md`, `**/AGENTS.md`, `CLAUDE.md`, `**/CLAUDE.md`, `.local/` | 永久留存於個人本機，絕不提交至團隊 GitHub 倉庫 |
| **高 DPI 圖檔與大型二進位** | **Gitignored** | `assets/`, `data/`, `datasets/`, `third_party/`, `checkpoints/`, `*.pt`, `*.safetensors`, `*.bin`, `*.h5`, `*.npz`, `*.parquet`, `*.ckpt.jsonl`, `.gpu.lock`, `*.log` | 圖檔由 `scripts/plot_phase1_figures.py` 從 JSON 重現；若未來需網頁嵌圖，嚴限 `<= 300 KB` SVG/WebP |

---

## 4. 7 層單一事實來源（7-Layer SSOT）與雙語分工

每項資訊僅存於唯一權威層級，避免多處重複維護與內容飄移：

| 層級 | 檔案位置 | 語言 | 唯一職責 |
| :---: | :--- | :---: | :--- |
| **1** | `results/**/*.json` + `results/README.md` | 英文 | 唯一數值事實來源與完整工件索引（不寫易過時之硬編碼總數） |
| **2** | [EXPERIMENTS.md](EXPERIMENTS.md) | 繁體中文 | 唯一階段里程碑狀態表 ＋ 每一已完成實驗單列帳本 |
| **3** | [PITFALLS.md](PITFALLS.md) | 繁體中文 | 原子化「一坑一閘門」歷史事故與防呆知識庫 |
| **4** | `docs/decisions/NNNN-*.md` | 繁體中文 | 不可變 MADR 架構決策紀錄（以新 ADR 取代，不改寫歷史） |
| **5** | [CHARTER.md](CHARTER.md) & [REPO_STANDARDS.md](REPO_STANDARDS.md) | 繁體中文 | 穩定方法論與倉庫工程規範（不放易變衝刺進度） |
| **6** | `reports/NN_*.md` | 繁體中文 | 深度法醫實證報告（數據 100% 逐字溯源至 `results/**/*.json`） |
| **7** | `README.md` (`<= 200` 行) & `CHANGELOG.md` | 英文 | 精簡對外入口、快速上手與版本里程碑摘要 |

---

## 5. 零個人路徑、零內部行話與自動化驗證閘門

1. **環境變數取代硬編碼路徑**：資料根目錄一律透過 `$AVBENCH_DATA_ROOT`（預設 `./data`），第三方倉庫一律透過 `$AVBENCH_THIRD_PARTY_ROOT`（預設 `./third_party`）注入。
2. **純倉庫相對連結**：受追蹤 Markdown 檔案永久禁止 `file://` URI、個人主目錄路徑，以及任何指向 `.agents/`、`.local/`、`AGENTS.md` 等本機目錄之連結。
3. **零內部行話**：`reports/` 與 `docs/` 嚴禁殘留內部開發批次代號、內部審核代理代號或臨時審查編號（由 `scripts/check_repo_hygiene.py` 自動攔截）。
4. **強制自動化驗證**：所有提交與 PR 皆須於本地與 GitHub Actions CI 通過 **`make check`**（含 `ruff check`、`ruff format --check`、全庫 `py_compile`、CPU-only import 隔離、`pytest -v`、`avbench check`、[scripts/check_repo_hygiene.py](../scripts/check_repo_hygiene.py) 與 `git ls-files -ci --exclude-standard` 驗證）。
