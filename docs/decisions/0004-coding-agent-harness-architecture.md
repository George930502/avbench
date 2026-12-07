# ADR-0004: 四層 Coding Agent Harness 架構（Antigravity / Gemini & Cross-Tool）

- **狀態**：`Accepted`
- **日期**：`2026-12-07`
- **關聯文件**：[CHARTER.md](../CHARTER.md)｜[REPO_STANDARDS.md](../REPO_STANDARDS.md)｜[AGENTS.md](../../AGENTS.md)｜[.agents/hooks.json](../../.agents/hooks.json)

---

## 背景（Context）

`avbench` 同時服務研究者、團隊協作者與 AI 編碼代理（Antigravity / Gemini 及其他跨工具代理）。先前倉庫中，根目錄 `AGENTS.md` 與本機 `.agents/rules/research-rigor.md` 同時常駐注入大量重複條文，既徒增每次對話的上下文成本，又缺乏「依目錄漸進揭露（progressive disclosure）」與「確定性自動驗證防線（deterministic hooks）」：僅靠文字提醒無法阻止代理跳過 `make check`、誤用 `--no-verify` 或將個人檔案誤納入 Git。

---

## 決策（Decision）

建立跨工具相容、針對 Antigravity / Gemini 最佳化之 **四層 Coding Agent Harness 架構**，並嚴格劃分「團隊共用（Tracked）」與「個人工作流（Gitignored）」邊界：

1. **第一層：精簡分層 `AGENTS.md`（Hierarchical Always-On Instructions，零重複常駐規則）**：
   - 根目錄 [AGENTS.md](../../AGENTS.md) 嚴格控制於 **`< 80` 行**，採四段式結構（不可違背紅線與反合理化條款、精確驗證指令、Preferred vs. Avoid 微範例、漸進揭露索引）。
   - 三份子目錄規則檔各自嚴格控制於 **`< 30` 行**：[src/avbench/AGENTS.md](../../src/avbench/AGENTS.md)（核心零 GPU 依賴、外掛契約與 TDD）、[benchmarks/AGENTS.md](../../benchmarks/AGENTS.md)（`$AVBENCH_DATA_ROOT`、10 圖煙霧檢查、防崩潰檢查點與 50 Hz NVML）、[reports/AGENTS.md](../../reports/AGENTS.md)（繁體中文、100% 逐字核對 JSON 與科學中立）。
   - **移除冗餘 `.agents/rules/research-rigor.md`（及空 `.agents/rules/` 目錄）**，以根目錄 `AGENTS.md` 作為唯一常駐事實來源，歸零重複上下文消耗。
2. **第二層：三套按需載入技能（Progressive-Disclosure Skills）**：
   - 將長篇操作手冊抽離常駐脈絡，改置於 `.agents/skills/avbench-*/SKILL.md`（具標準 YAML frontmatter `name` 與第三人稱 `description`）：
     - [avbench-new-method](../../.agents/skills/avbench-new-method/SKILL.md)：新增 `ActiveVisionAdapter` 或 Phase 2 原創方法之 Red-Green TDD 與四大不變量閘門手冊。
     - [avbench-gpu-experiment](../../.agents/skills/avbench-gpu-experiment/SKILL.md)：遠端 GPU 實驗手冊（Gate 1 核准、`HF_HOME` 防呆、`flock .gpu.lock`、10 圖煙霧檢查、防崩潰檢查點、序列清快取 `< 45 GB / 250 GB`、Gate 3 強制暫停）。
     - [avbench-report-and-closeout](../../.agents/skills/avbench-report-and-closeout/SKILL.md)：繁體中文法醫報告撰寫、JSON 逐行核對與 Gate 4 技術債結案手冊。
3. **第三層：確定性代理鉤子與 Git `pre-commit`（Deterministic Verification Loop）**：
   - [.agents/hooks.json](../../.agents/hooks.json) 綁定兩支純標準函式庫腳本（以 Antigravity camelCase JSON 協定運作）：
     - `PreToolUse`（`scripts/hooks/pre_tool_guard.py`，`< 20 ms`）：攔截高風險破壞性指令（`rm -rf /`、強制推送、`git commit --no-verify`、強制 `git add -f .local` 等）。
     - `Stop`（`scripts/hooks/stop_verify_gate.py`）：當代理修改受追蹤檔案並準備結束回應時，自動執行 `ruff check`、`pytest -q` 與 `check_repo_hygiene.py`；全過靜默放行（`{}`），失敗則回傳精簡錯誤驅動代理自動修復，並以 `continuationActive` 防止無窮迴圈。
   - `Makefile` 提供 `make install-hooks` 安裝 `scripts/hooks/git_pre_commit.sh` 至 `.git/hooks/pre-commit`，確保人類與任何 AI 工具提交前皆受同一套衛生與靜態檢查保護。
4. **第四層：團隊共用 vs. 個人 `.gitignore` 白名單邊界**：
   - `.gitignore` 僅白名單追蹤團隊共用 harness（`.agents/hooks.json` 與 `.agents/skills/avbench-*/`）；個人文獻管線（`.agents/skills/s2-literature-pipeline/`）與 `.local/` 維持嚴格 gitignored，且 `scripts/check_repo_hygiene.py` 同步掃描受追蹤之 `.agents/` 資產以杜絕個人路徑與破損連結。

---

## 後果與取捨（Consequences & Trade-offs）

- **正面效益**：
  - 常駐規則上下文大幅縮減且零重複，提升代理遵循硬性紅線（`make check`、Gate 1/3、零洩漏）的穩定度。
  - 團隊成員 `git clone` 後即可共用相同的 `AGENTS.md`、三套 `avbench-*` 技能與 `.agents/hooks.json` 確定性防護，無須手動複製本機設定。
  - 個人工具（`.local/`、`.agents/skills/s2-literature-pipeline/`）完全不汙染公開／團隊倉庫。
- **代價與風險**：
  - `.agents/hooks.json` 與 `scripts/hooks/*.py` 需隨 `avbench` 檢查項目同步維護，且需於 `tests/test_agent_hooks.py` 持續覆蓋單元測試。
- **被否決之替代方案**：
  - *方案 A（保留整個 `.agents/` 為 gitignored 並在 `.agents/rules/` 重複維護規則）*：遭否決，會導致團隊成員失去共用技能與確定性 hooks，且常駐重複條文浪費大量 context window。
  - *方案 B（將所有 GPU 操作與報告細節全部塞入根目錄 `AGENTS.md`）*：遭否決，過長常駐指令會稀釋關鍵紅線注意力，不利於長回合任務的嚴格遵循。
