# ADR-0005: 共用 GPU 伺服器靜默認證與即刻禮讓讓卡協議（Shared-GPU Quiescence & Yield-on-Arrival）

- **狀態**：`Accepted`
- **日期**：2026-12-08
- **關聯文件**：[CHARTER.md](../CHARTER.md)｜[PITFALLS.md](../PITFALLS.md)（`P10`）｜[profiling.py](../../src/avbench/core/profiling.py)｜[invariants.py](../../src/avbench/core/invariants.py)｜[runner.py](../../src/avbench/protocol/runner.py)

---

## 背景（Context）

團隊共用單卡工作站配備單張 `NVIDIA RTX PRO 6000 Blackwell Max-Q`（`95.59 GiB` GDDR7、`300.00 W` TDP），無 MIG/MPS 隔離。2026-12-08 現場唯讀遙測與硬體物理分析證實：

1. **無硬體隔離**：工作站卡不支援 MIG（`MIG Mode: N/A`）且未啟用 MPS，無 SM/L2/HBM 硬體切分。
2. **共卡對 `U1` 科學證據造成不可逆失真**：
   - 當外部任務穩定佔用 `17.44 GiB` VRAM、`84–88%` SM 與 `218.4 W`（峰值 `258 W`）時，整卡距 `300 W` TDP 僅剩 `~82 W` 平均／`~42 W` 峰值餘裕（系統歷史 `SW Power Capping` 累計佔開機時間 ~30%）。
   - 非 MPS CUDA context 時分切換（`~1.8×–2.5×`）疊加 `300 W` 功耗牆降頻（`~1.15×–1.5×`）會將 `B=1` GPU 延遲拉長 **`~2.0×–3.8×`**（連 `cudaEvent` 亦不免疫）；ABBA 交錯配對亦無法抵消 ViT 與 LLM 之間的非對稱算力／頻寬降速。
   - `nvmlDeviceGetPowerUsage()` 回報**整板功耗**：在 `218 W + 280 W` 撞上 `300 W` TDP 非線性截頂下，不扣底噪會高估 `J/img` 達 `2×–3×`，扣底噪（`300 - 218 = 82 W`）反低估我方真實功耗達 `3.4×`，數學上不可辨識。
   - 舊版 [profiling.py](../../src/avbench/core/profiling.py) 以全卡 `nvmlDeviceGetMemoryInfo().used` 回報 `peak_vram_mb`（會被外部任務 VRAM 汙染），且 `flock .gpu.lock` 僅能序列化己方任務、無法協調夥伴。
3. **團隊禮儀約束**：即便剩餘 VRAM 足以容納 7B 推論，共卡執行 `250–291 W` 前向傳遞仍會拖慢夥伴滿載訓練吞吐約 **`1.8×–2.5×`**，且絕不可干擾或終止夥伴行程。

---

## 決策（Decision）

自 Phase 2 起，所有遠端 GPU 實驗永久遵守以下五條強制協議：

1. **純靜默獨佔窗啟動（Strict Quiescent Solo-Window）**：
   - 所有 GPU 實驗僅於 **四重連續 NVML 靜默守衛（`check_gpu_quiescence`）** 全數通過時方得啟動：
     1. `external_compute_pids == 0`（排除本行程 `os.getpid()`）；
     2. `external_graphics_pids == 0`（排除本行程與 `<= 64 MiB` 之 `Xorg`）；
     3. **VRAM 守恆檢核**：`device_vram_used_mb - our_pid_nvml_used_mb <= 1024 MiB`（即時捕捉 PID 隔離容器與 epoch 間歇停頓但佔著 VRAM 的外部任務）；
     4. 前置 `gpu_util_pct <= 2.0%` 且 `mem_util_pct <= 2.0%`。
   - 不採脆弱固定瓦數門檻（因本卡合法閒置功耗隨 P8 冷態 `7.4 W` 至 P0 餘溫 `54–84 W` 浮動）。
2. **即刻禮讓讓卡＋斷點續跑（Yield-on-Arrival, `exit 75`）**：
   - `NVMLPowerMonitor` 於 50 Hz 功耗採樣期間同步以連續輪詢監測上述前 3 項靜默條件。
   - 一旦中途偵測到夥伴新任務進場，立即於當前單題結束後丟棄該筆受擾 `U1` 切片、確保先前已完成樣本已刷寫至 JSONL 斷點（[runner.py](../../src/avbench/protocol/runner.py)）、呼叫 `release_cuda_memory()` 釋放全部 VRAM 並以 **`EXIT_CODE_CONTENTION_YIELD = 75`** 優雅退出把整張卡還給夥伴；待下個靜默窗直接無縫續跑。
3. **行程內 VRAM 隔離與 Gate 4 `U1Certification` 強制防線**：
   - [profiling.py](../../src/avbench/core/profiling.py) 之 `peak_vram_mb` 改採行程內 `torch.cuda.max_memory_allocated()`（無 torch 時退回本 PID NVML 用量），全卡用量另存於 `device_peak_vram_used_mb`。
   - [invariants.py](../../src/avbench/core/invariants.py) 新增 `U1Certification` 枚舉（`QUIESCENT_CERTIFIED`、`CONTENTION_DETECTED`、`TIER1_FUNCTIONAL_ONLY`、`UNVERIFIED_LEGACY`）：Gate 4 永久拒絕將 `CONTENTION_DETECTED` 作為有效 `U1` 報告，且 Phase 2+ 正式 `U1` 須通過 `require_quiescent_u1=True`。
   - [cli.py](../../src/avbench/cli.py) `avbench leaderboard` 對 `CONTENTION_DETECTED` 強制顯示 `UNVERIFIED-U1 | CONTAM | CONTAM`，杜絕汙染數據誤登排行榜。
4. **`flock -n` 明確重新界定**：
   - `flock -n .gpu.lock` 僅用於防止己方重複啟動，**絕不**代表整張 GPU 獨佔；靜默狀態一律以即時 NVML 為準。
5. **禮貌主機預設與低磁碟快取峰值**：
   - 統一啟用 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`、`OMP_NUM_THREADS=4`、`nice -n 10 ionice -c 2 -n 7`；多骨幹權重對調（如 `P2-00` `P1d`）優先透過主機閒置 RAM 暫存 `state_dict` 並於載入下一骨幹前清除磁碟快取，嚴守 `< 45 GB / 250 GB` 衛生上限。

---

## 後果與取捨（Consequences & Trade-offs）

- **正面效益**：對夥伴吞吐與 VRAM 零干擾；所有保留之 `U1` 延遲與 50 Hz NVML 能耗 100% 具備 `QUIESCENT_CERTIFIED` 科學可信度；搭配 JSONL 斷點續跑，即使中途讓卡也不浪費已完成進度。
- **代價與風險**：需等待團隊靜默空檔（單次 `P2-00` 全 3 骨幹約 `1.5–2 hr`，可由斷點拆成數段零散空檔完成），排程彈性略低於共卡硬跑。
- **被否決之替代方案**：
  - *兩階段共卡推進（Phase A 共卡＋Phase B 靜默微切片）*：雖可立刻產出 `U2`–`U6` 結果，但期間會拖慢夥伴滿載訓練 `1.8×–2.5×`，不符合團隊長期友善共用原則。
  - *整板 NVML 扣底噪估算己方功耗*：在 `300 W` TDP 截頂區間數學上完全不可辨識，予以永久否決。
  - *自建常駐排程守護程序（custom daemon）*：過度工程且增加維護風險，改採簡潔無狀態 `exit 75`＋斷點續跑。
