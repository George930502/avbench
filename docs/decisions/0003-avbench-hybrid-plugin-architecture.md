# ADR-0003: `avbench` Hybrid Core-by-Capability + Plugin-by-Paradigm 架構

- **狀態**：`Accepted`
- **日期**：`2026-12-07`
- **關聯文件**：[REPO_STANDARDS.md](../REPO_STANDARDS.md)｜[pyproject.toml](../../pyproject.toml)｜[base.py](../../src/avbench/adapters/base.py)

---

## 背景（Context）

Phase 1 結案時，倉庫累積了 14 支獨立可執行的評測腳本、13 份驗證 JSON、4 份長篇法醫報告，以及原本散落於 `experiments/` 下的驗證工具與本機文獻檢索管線（`litpipe`）。若要讓研究團隊成員或開源社群順利接手、一鍵複現指標、並以最小摩擦將 Phase 2 原創方法或新的主動視覺模型接入 `U1`–`U6` 協議，必須將「一次性實驗腳本資料夾」升級為具備清晰分層、零 GPU 單元測試與自動化 CI 防呆的標準 Python 科學套件。

---

## 決策（Decision）

採用 **Hybrid Core-by-Capability + Plugin-by-Paradigm** 混合架構（套件名 `avbench`）：

1. **Core-by-Capability（`src/avbench/`）**：將所有跨典範共用的科學基礎設施按能力分層封裝，且**核心匯入與單元測試維持零 GPU 依賴**（僅需 `numpy`, `pillow`, `pyyaml`；重型深度學習依賴拆分為 `[vlm]`, `[dedicated]`, `[profiling]` optional extras）：
   - `core/`：科學不變量（`invariants.py`）、型別化資料結構（`schema.py`）、統一指標（`metrics.py`）、50 Hz NVML 與 `B=1` E2E 計時器（`profiling.py`）。
   - `benchmarks/`：可攜式零洩漏清單載入器（`manifest.py`）與標準影像變換（`transforms.py`：再分詞上採樣、反事實遮蔽、垂直平移）。
   - `adapters/`：統一外掛契約 `ActiveVisionAdapter` ABC 與 `ADAPTER_REGISTRY`（`@register_adapter`）。
   - `protocol/`：可重用 `SixAxisEvaluator`（`axes.py`）與強制執行四大閘門之防崩潰 `CheckpointRunner`（`runner.py`）。
   - `methods/`：專為 Phase 2 原創方法預留之獨立外掛目錄。
   - `cli.py`：零額外依賴 CLI（`avbench info` / `check` / `leaderboard`）。
2. **Preserved Reproducible Benchmarks（`benchmarks/phase1/{dedicated,vlm_training_free,vlm_trained}/`）**：完整保留全部 14 支已驗證之 Phase 1 端到端腳本，僅改為語意化檔名、讀取 `$AVBENCH_DATA_ROOT` 並匯入 `avbench.core.invariants`，**絕不強行重寫已驗證腳本之數值邏輯**，確保 Phase 1 數據 100% 可重現。
3. **Strict Tracked vs. `.local/` Isolation**：將個人文獻檢索管線（`litpipe`）與歷史撤回封存移入 gitignored `.local/`，使公開倉庫保持極致精煉與零個人路徑汙染。

---

## 後果與取捨（Consequences & Trade-offs）

- **正面效益**：
  - 團隊成員新增任何新模型或 Phase 2 方法時，只需在 `src/avbench/adapters/` 或 `src/avbench/methods/` 實作單一 ~100 行之 `ActiveVisionAdapter` 類別，即可自動接入完整 `U1`–`U6` 評估、四大不變量防線與防崩潰檢查點。
  - macOS 筆電與 GitHub Actions 純 CPU 環境即可在數秒內跑完 `make check`（`ruff` + `pytest` + `check_repo_hygiene.py`）。
  - Phase 1 歷史實證腳本零破壞性改寫，完整保真。
- **代價與風險**：
  - `benchmarks/phase1/` 之獨立腳本與新版 `src/avbench/protocol/` 並存（前者為 Phase 1 歷史忠實重現，後者為 Phase 2 及未來新模型之標準入口），需於 [REPO_STANDARDS.md](../REPO_STANDARDS.md) 清楚說明職責邊界。
- **被否決之替代方案**：
  - *方案 A（純 By-Layers 重寫全部 14 支 Phase 1 腳本）*：遭否決，因重寫已驗證 VLM/專用模型推論迴圈（含各自官方 `third_party` 依賴與隔離 `.venv_seal`）極易引入數值漂移且無科研邊際價值。
  - *方案 B（維持扁平 `experiments/scripts/` 不封裝套件）*：遭否決，會導致重複複製貼上指標／不變量程式碼、難以單元測試且不利多人協作。
