# 倉庫工程與協作規範（Repository Engineering Standards）

> **治理依據**：[CHARTER.md](CHARTER.md)（`v5.0` 支柱六）｜**適用對象**：全體研究者、外部貢獻者與 AI 協作代理  
> **架構決策**：[ADR-0003（Hybrid Core-by-Capability + Plugin-by-Paradigm）](decisions/0003-avbench-hybrid-plugin-architecture.md)

---

## 1. 倉庫目錄結構與模組職責（Hybrid Architecture）

本倉庫採 **Hybrid Core-by-Capability + Plugin-by-Paradigm** 架構：核心科學不變量、指標、硬體量測與評估協議按能力集中於 `src/avbench/`，歷史與階段性重現腳本按典範存放於 `benchmarks/`，新方法則以統一 `ActiveVisionAdapter` 外掛介面接入。

```text
.
├── AGENTS.md                         # AI 協作代理通用操作指南（英文）
├── README.md                         # 專案總覽、Phase 1 實測榜單與快速上手（英文）
├── CONTRIBUTING.md                   # 貢獻流程、Adapter 擴充與 PR 檢核（英文）
├── CHANGELOG.md                      # 里程碑版本變更紀錄（Keep a Changelog）
├── CITATION.cff                      # 標準學術引用中繼資料
├── LICENSE                           # MIT License
├── Makefile                          # 統一開發與驗證入口（make check / test / lint）
├── pyproject.toml                    # avbench 套件設定、可選依賴與 ruff/pytest 組態
├── .github/                          # CI workflow（ci.yml）、Issue 與 PR 模板
├── src/avbench/                      # 可安裝、可測試之核心 Python 套件（核心零 GPU 依賴）
│   ├── core/                         #   invariants.py, schema.py, metrics.py, profiling.py
│   ├── benchmarks/                   #   manifest.py（零洩漏載入器）, transforms.py（影像變換）
│   ├── adapters/                     #   base.py（ActiveVisionAdapter ABC + Registry）
│   ├── protocol/                     #   axes.py（U1–U6 評估器）, runner.py（防崩潰檢查點）
│   ├── methods/                      #   預留予 Phase 2 原創主動視覺方法外掛
│   └── cli.py                        #   avbench info / check / leaderboard
├── benchmarks/phase1/                # 14 支已驗證之 Phase 1 端到端重現腳本
│   ├── dedicated/                    #   專用主動視覺與被動解析度交叉點
│   ├── vlm_training_free/            #   零訓練主動 VLM 與被動／Blind／再分詞對照
│   └── vlm_trained/                  #   RL／蒸餾／訓練式 VLM 主動搜尋
├── results/                          # 輕量已驗證且去個人路徑之 JSON 工件（<= 1 MB）
│   ├── manifests/                    #   vlm_benchmark_manifest.json（相對路徑清單）
│   ├── dedicated/                    #   7 份專用主動視覺與序列稽核 JSON
│   ├── vlm_training_free/            #   3 份零訓練 VLM 與對照組 JSON
│   └── vlm_trained/                  #   3 份訓練式 VLM JSON
├── reports/                          # 繁體中文深度法醫報告（00 總結 + 01..03 分項）
├── docs/                             # 永久治理與知識體系（繁體中文）
│   ├── CHARTER.md                    #   活體研究憲法（v5.0）
│   ├── REPO_STANDARDS.md             #   本文件：工程與協作規範
│   ├── EXPERIMENTS.md                #   里程碑與實驗工件登錄簿
│   ├── PITFALLS.md                   #   歷史踩坑與自動化防呆紀錄
│   └── decisions/                    #   架構與方法學決策紀錄（ADR）
├── scripts/                          # 倉庫自動化工具（check_repo_hygiene.py）
└── tests/                            # 零 GPU 單元測試套件（invariants/metrics/protocol/hygiene）
```

---

## 2. 語意化命名規範（Semantic Naming Convention）

**核心原則**：檔名必須直接表達「典範／主題／模型／用途」，讓任何未參與歷史討論的協作者一眼讀懂。

- **永久禁止之不透明檔名前綴／後綴**（由 [scripts/check_repo_hygiene.py](../scripts/check_repo_hygiene.py) 自動阻斷）：
  - `cycle1_`, `cycle2_5_`, `cycle2_6_`（週期編號）
  - `tranche1a_`, `tranche1b_`, `tranche1c_`（批次編號）
  - `diag_2_5_a_`, `diag_d1_`（臨時診斷代號）
  - `tmp_`, `temp_`, `v2_final`, `v3_final_fixed`（草稿／疊代版本號）

| 工件類別 | 強制命名規則 | 正確範例 | 禁止範例 |
| :--- | :--- | :--- | :--- |
| **研究報告** | `reports/NN_<semantic_topic>.md`（`00` 為總結） | `reports/00_cross_paradigm_synthesis.md`<br>`reports/02_vlm_training_free_audit.md` | `reports/phase1_tranche1b_forensic_audit.md` |
| **驗證結果 JSON** | `results/<paradigm>/<model_or_study>.json` | `results/vlm_trained/zwz_7b.json`<br>`results/dedicated/dinov2_passive_crossover.json` | `results/phase1_tranche1c_zwz.json` |
| **基準清單** | `results/manifests/<domain>_manifest.json` | `results/manifests/vlm_benchmark_manifest.json` | `results/tranche1b_benchmark_manifest.json` |
| **基準執行腳本** | `benchmarks/<phase>/<paradigm>/<model>_audit.py` | `benchmarks/phase1/vlm_trained/deepeyes_7b_audit.py` | `experiments/scripts/audit_phase1_deepeyes.py` |
| **決策紀錄 (ADR)** | `docs/decisions/NNNN-<kebab-case-slug>.md` | `docs/decisions/0002-six-axis-forensic-protocol.md` | `docs/decision_v2.md` |
| **核心與外掛模組** | `src/avbench/<layer>/<snake_case>.py` | `src/avbench/core/invariants.py` | `src/avbench/utils_misc.py` |

---

## 3. Git 追蹤與 `.gitignore` 邊界矩陣

本倉庫嚴格區分「可公開重現之研究資產（Tracked）」與「本機個人流程／大型二進位檔（Gitignored）」，避免倉庫膨脹與個資／本機環境外洩：

| 類別 | Git 狀態 | 包含內容 | 治理規則 |
| :--- | :---: | :--- | :--- |
| **核心程式碼與測試** | **Tracked** | `src/avbench/**`, `tests/**`, `scripts/**`, `benchmarks/**` | 必須通過 `ruff check`、`ruff format --check` 與 `pytest -v` |
| **驗證 JSON 與清單** | **Tracked** | `results/**/*.json`（單檔 **`<= 1.0 MB`**） | 零 `NaN`/`Inf`、零個人路徑、相對資料路徑 |
| **文件、報告與設定** | **Tracked** | `docs/**`, `reports/**`, `README.md`, `AGENTS.md`, `**/AGENTS.md`, `Makefile`, `pyproject.toml`, `.github/**` | 僅限倉庫相對 Markdown 連結；嚴守雙語分工 |
| **團隊共用 Agent Harness** | **Tracked** | `.agents/hooks.json`, `.agents/skills/avbench-*/`, `scripts/hooks/**` | 經 `.gitignore` 白名單追蹤；零個人路徑且受 `check_repo_hygiene.py` 掃描 |
| **個人工作流與歷史封存** | **Gitignored** | `.local/`（含 `litpipe/` 文獻管線與 `archive/` 撤回封存）、`.agents/skills/s2-literature-pipeline/` | 永久留存於研究者本機磁碟，絕不提交至 Git |
| **大型資料、權重與產物** | **Gitignored** | `data/`, `datasets/`, `third_party/`, `checkpoints/`, `*.pt`, `*.safetensors`, `*.bin`, `*.zip`, `*.tar*` | 一律以 `$AVBENCH_DATA_ROOT` 外部掛載 |
| **暫存檢查點與日誌** | **Gitignored** | `*_ckpt.json`, `logs/`, `*.log`, `.venv*/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/` | 僅供中斷續跑與除錯，完成後轉寫為乾淨結果 JSON |

---

## 4. 永久知識登錄分工（Where Does Knowledge Live?）

每項新發現或決策僅寫入唯一對應文件，避免多處重複維護與內容分歧：

| 文件 | 職責定位 | 應寫入內容 | 不應寫入內容 |
| :--- | :--- | :--- | :--- |
| [CHARTER.md](CHARTER.md) | 最高研究憲法 | 跨階段不變的方法論原則、驗證閘門、診斷軸與治理規則 | 單次實驗數據明細或逐次操作日誌 |
| [EXPERIMENTS.md](EXPERIMENTS.md) | 里程碑與實驗帳本 | 階段狀態、驗證 JSON 與執行腳本索引、精簡 verbatim 關鍵指標 | 冗長過程流水帳或已撤回死路敘事 |
| [PITFALLS.md](PITFALLS.md) | 踩坑與防呆知識庫 | 曾發生的科學／工程陷阱、根因、影響範圍與對應自動化防呆閘門 | 未經驗證的猜測或一般性功能需求 |
| [decisions/](decisions/README.md) | 架構與方法學 ADR | 重大不可逆或長期影響之設計決策（含取捨與替代方案） | 日常程式碼重構或微調紀錄 |
| [CHANGELOG.md](../CHANGELOG.md) | 對外版本變更紀錄 | 里程碑與套件版本級的新增、變更與修復摘要（英文） | 內部實驗除錯細節 |
| `reports/00..03_*.md` | 深度科學法醫報告 | 完整跨模型數據表、統計檢定、案例解剖與科學中立判讀（繁體中文） | 倉庫開發流程或 Git 規範 |

---

## 5. 零個人路徑與相對連結紀律（Zero-Personal-Path & Relative-Link Discipline）

1. **環境變數取代硬編碼路徑**：
   - 所有評測腳本與資料載入器一律讀取環境變數 **`$AVBENCH_DATA_ROOT`**（預設值為 `./data`），嚴禁在程式碼、JSON 或文件內出現任何本機使用者主目錄絕對路徑（例如各作業系統個人 home 目錄路徑）。
2. **純倉庫相對 Markdown 連結**：
   - 受追蹤 Markdown 文件（`README.md`、`AGENTS.md`、`docs/**/*.md`、`reports/**/*.md`）之內部連結**一律使用倉庫相對路徑**（如 `../reports/00_cross_paradigm_synthesis.md`、`../results/vlm_trained/zwz_7b.json`）。
   - **永久禁止 `file://` URI scheme**，亦禁止對 `.local/` 或 `.agents/skills/s2-literature-pipeline/` 等 gitignored 本機目錄建立 Markdown 連結（如需提及僅以行內程式碼反引號標示）；受追蹤之 `.agents/hooks.json` 與 `.agents/skills/avbench-*/SKILL.md` 則允許使用相對路徑連結。
3. **自動化 CI 強制阻斷**：
   - [scripts/check_repo_hygiene.py](../scripts/check_repo_hygiene.py) 與 [.github/workflows/ci.yml](../.github/workflows/ci.yml) 於每次本地 `make check` 及 GitHub `push`/`pull_request` 自動掃描：個人絕對路徑、`file://` 連結、破損相對 Markdown 連結、JSON `NaN`/`Inf` 與大小超標（`> 1 MB`），以及不透明歷史檔名。

---

## 6. 強制里程碑結案技術債檢核表（Mandatory Gate 4 Closeout Checklist）

每個研究階段或重大里程碑於 HDRC **Gate 4** 結案前，必須逐項勾選並全數通過：

- [ ] **自動化全檢通過**：執行 `make check`（`ruff check` ＋ `ruff format --check` ＋ `pytest -v` ＋ `python scripts/check_repo_hygiene.py`）退出碼為 `0`。
- [ ] **執行腳本語法無誤**：所有活躍 `benchmarks/**/*.py` 通過 `python3 -m py_compile` 檢查。
- [ ] **CLI 與榜單煙霧測試**：`avbench info` 與 `avbench leaderboard` 正常執行且數據與 `results/**/*.json` 100% 逐字一致。
- [ ] **零過時檔案與零本機汙染**：確認無臨時草稿、`*_ckpt.json`、不透明檔名或 `.local/` 檔案被納入 `git status`。
- [ ] **永久知識同步更新**：已更新 [EXPERIMENTS.md](EXPERIMENTS.md)、將新發現陷阱登錄至 [PITFALLS.md](PITFALLS.md)、必要時新增 [ADR](decisions/README.md) 並更新 [CHANGELOG.md](../CHANGELOG.md)。
- [ ] **遠端 GPU 儲存衛生**：確認 `lab-pro6000:~/active-vision-exp/` 已清除不再需要的大型模型 HF 快取與暫存壓縮檔（維持 `< 45 GB / 250 GB`）。

---

## 7. Coding Agent Harness 四層架構（Antigravity / Gemini & Cross-Tool）

為確保所有 AI 協作代理與人類開發者遵循一致的科學與工程防線，本倉庫採四層 Coding Agent Harness（設計決策詳見 [ADR-0004](decisions/0004-coding-agent-harness-architecture.md)）：

1. **分層 `AGENTS.md`（單一常駐事實來源，零重複規則）**：
   - 根目錄 [AGENTS.md](../AGENTS.md)（`< 80` 行）定義不可違背紅線、驗證指令、微範例與索引；三份子目錄檔（各 `< 30` 行）[src/avbench/AGENTS.md](../src/avbench/AGENTS.md)、[benchmarks/AGENTS.md](../benchmarks/AGENTS.md) 與 [reports/AGENTS.md](../reports/AGENTS.md) 僅於進入對應目錄時補齊專屬規範。
2. **三套按需載入技能（Progressive-Disclosure Skills）**：
   - 團隊共用技能位於 `.agents/skills/avbench-*/SKILL.md`：[avbench-new-method](../.agents/skills/avbench-new-method/SKILL.md)、[avbench-gpu-experiment](../.agents/skills/avbench-gpu-experiment/SKILL.md)、[avbench-report-and-closeout](../.agents/skills/avbench-report-and-closeout/SKILL.md)。
3. **確定性 Hooks 與 Git `pre-commit`**：
   - [.agents/hooks.json](../.agents/hooks.json) 掛載 `PreToolUse` 安全防護（`scripts/hooks/pre_tool_guard.py`）與 `Stop` 自動驗證閘門（`scripts/hooks/stop_verify_gate.py`）。
   - 協作者初次複製倉庫後執行 `make install-hooks`，將 `scripts/hooks/git_pre_commit.sh` 安裝至 `.git/hooks/pre-commit`。
4. **追蹤白名單邊界**：
   - `.gitignore` 僅追蹤 `.agents/hooks.json` 與 `.agents/skills/avbench-*/`；個人工作流 `.local/` 與 `.agents/skills/s2-literature-pipeline/` 維持 gitignored。
