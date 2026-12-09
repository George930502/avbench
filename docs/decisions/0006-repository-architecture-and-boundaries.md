# ADR-0006: 永久倉庫架構、100% 語意命名、7 層 SSOT 與個人／團隊邊界

- **狀態**：`Accepted`（取代 [ADR-0004](0004-coding-agent-harness-architecture.md) 中關於受追蹤個人 AI 代理組態之決策）
- **日期**：`2026-12-09`
- **關聯文件**：[CHARTER.md](../CHARTER.md)｜[REPO_STANDARDS.md](../REPO_STANDARDS.md)｜[EXPERIMENTS.md](../EXPERIMENTS.md)｜[PITFALLS.md](../PITFALLS.md)

---

## 背景（Context）

在完成 Phase 1 跨典範法醫稽核與 Phase 2 第一性原理因果閉環、準備進入原創方法實作前，專案全面盤點了技術債、知識管理與協作邊界，發現六項必須在長期發展前永久鎖定的架構問題：

1. 個人 AI 編碼代理工作流（`.agents/`、`AGENTS.md` 與工具專屬 hooks）混入團隊共享 Git 倉庫，對未使用相同 AI 工具的協作者造成雜訊。
2. 舊版高 DPI PNG 圖檔（`assets/`, `18.3 MB`）直接納入版本控制，使儲存庫膨脹且難以隨 JSON 更新保持同步。
3. 階段進度與數值紀錄分散在多個檔案，部分報告與文件出現版本號漂移或抄錄誤差。
4. Phase 1 與 Phase 2 存在不透明版本命名（如 `_v2`, `_v3`, `_sprint`, `_audit`），外部協作者無法從檔名直觀對應腳本與結果 JSON。
5. Phase 2 累積之純 CPU 幾何／校準／平衡演算法散落於 `benchmarks/phase2/*_helpers.py`，未收斂為可重用套件模組。
6. 缺乏鎖定依賴檔（`uv.lock`）、標準 `pre-commit`、跨 Python 版本 CI 與機械化語意命名／內部行話攔截器。

---

## 決策（Decision）

永久確立以下六項倉庫基礎架構規則，並透過 `scripts/check_repo_hygiene.py`、`.githooks/pre-commit`、`.pre-commit-config.yaml` 與 `.github/workflows/ci.yml` 機械化執行：

1. **個人工作流與團隊倉庫完全解耦**：
   - GitHub 倉庫維持 **100% AI-tool-agnostic**；所有個人 AI 工具目錄與指令檔（`.agents/`, `.claude/`, `.cursor/`, `.windsurf/`, `AGENTS.md`, `**/AGENTS.md`, `CLAUDE.md`, `.local/`）一律 `.gitignore`，絕不進入 commit history。
   - 團隊共用規範僅存於 `CONTRIBUTING.md`、`docs/CHARTER.md`、`docs/REPO_STANDARDS.md`、`Makefile`、`.pre-commit-config.yaml`、`.githooks/pre-commit` 與 CI。
2. **大型圖檔退場與 100% JSON 驅動視覺化**：
   - 移除 `assets/` 內 `18.3 MB` PNG 並將 `assets/` 加入 `.gitignore`；重構 `scripts/plot_phase1_figures.py`（支援 `--quantitative-only` 與 `pyproject.toml` `[viz]` extra）由 `results/**/*.json` 重現圖表。
   - 所有受追蹤檔案實施全域 `<= 1.0 MB` 上限；未來若需於 README 嵌入靜態圖，嚴格限制為 `<= 300 KB` SVG/WebP。
3. **7 層單一事實來源（7-Layer SSOT）與雙語分工**：
   - 嚴格劃分 7 層知識邊界：`results/**/*.json` + `results/README.md`（唯一數值與索引）→ `docs/EXPERIMENTS.md`（唯一階段狀態與完成帳本）→ `docs/PITFALLS.md`（原子化一坑一閘門）→ `docs/decisions/`（不可變 ADR）→ `docs/CHARTER.md` & `docs/REPO_STANDARDS.md`（穩定方法與規範）→ `reports/NN_*.md`（繁體中文深度報告）→ `README.md` (`<= 200` 行) & `CHANGELOG.md`（英文入口與里程碑）。
4. **全庫 100% 統一語意化命名**：
   - 橫跨 Phase 1 與 Phase 2 全面統一 `eval_<subject>.py` ↔ `results/<group>/<subject>.json`，清單命名為 `vlm_phase1_frozen.json` 與 `vlm_balanced_canonical.json`；永久由衛生閘門阻斷 `_v\d+`, `_sprint`, `_final`, `_fixed`, `cycle\d+`, `tranche*`, `diag_` 等不透明命名。
5. **Refined Hybrid `src/avbench/` 套件架構**：
   - `core/`（CPU-only 不變量／指標／硬體量測／Schema）、`datasets/`（搭配 `benchmarks/` 向後相容 shim）、`protocol/`、`adapters/`（支援 `importlib.metadata.entry_points(group="avbench.adapters")`）、`methods/components/`（收斂 Phase 2 純 CPU 可重用元件）。
6. **可重現依賴與自動化防線**：
   - 追蹤 `uv.lock` 與 `.python-version`（`3.12`），CI 於 Python `3.10 / 3.12 / 3.13` 執行 `uv sync --frozen --extra dev`、`uv lock --check`、`make check`、`avbench info/leaderboard` 與 `uv build`，並啟用 `.github/dependabot.yml`。

---

## 後果與取捨（Consequences & Trade-offs）

- **正面效益**：協作者克隆後僅需 `make setup && make check` 即可獲得乾淨、無個人汙染、100% 可驗證的研究基礎架構；所有命名、大小、連結與數值防線由程式機械化守護，不再依賴人工記憶。
- **代價與風險**：個人 AI 代理規則與技能須由各開發者於本機維護；Phase 1 外部引用舊檔名之紀錄需同步更新至語意化新路徑（已於本次重構一次性完成）。
- **被否決之替代方案**：
  - *僅在 Phase 2 採用語意化命名、保留 Phase 1 舊名*：遭否決，混合兩套命名規則會持續增加團隊認知負擔。
  - *繼續於 Git 追蹤 `.agents/` 與 `AGENTS.md`*：遭否決，與團隊工具中立目標衝突，且易混淆個人工作流與專案共享規範。
