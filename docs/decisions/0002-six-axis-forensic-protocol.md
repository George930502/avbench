# ADR-0002: 六大統一法醫診斷軸（`U1`–`U6`）與零洩漏 1,091 圖標準協定

- **狀態**：`Accepted`
- **日期**：`2026-12-05`
- **關聯文件**：[CHARTER.md](../CHARTER.md)｜[vlm_benchmark_manifest.json](../../results/manifests/vlm_benchmark_manifest.json)｜[axes.py](../../src/avbench/protocol/axes.py)

---

## 背景（Context）

主流主動視覺文獻常各自為政：專用模型僅回報理論 FLOPs 或 GPU-only 批次吞吐而忽略 `B=1` CPU 裁切開銷；VLM 主動搜尋論文常僅回報 `V*Bench` 總分，卻忽略目標缺席幻覺、語言先驗、純已見像素再分詞效應（re-tokenization），或針對每個骨幹私下手調超參數（例如 `ZoomEye` 之 `upper` 閾值或 `DyFo` 之骨幹特例提示）。若缺乏統一、跨典範、零洩漏的診斷協議，不同家族的優劣將無法在公平尺度下比較。

---

## 決策（Decision）

1. **確立六大統一法醫診斷軸（`U1`–`U6`）**：
   - **`U1`（真實硬體現實）**：強制量測 `B=1` 端到端 wall-clock `ms/img`、50 Hz NVML `J/img` 與 VRAM 峰值，必須計入 CPU 裁切／縮放、I/O、搜尋與視覺專家開銷，並對照原生高解析被動基線。
   - **`U2`（真實新像素增益）**：拆解純已見像素上採樣再分詞占比，強制並列 **Blind language-prior baseline**、`Fixed-T` 與精確隨機下界。
   - **`U3`（缺席／OOD 停機、校準與雙目標完整性）**：於 `POPE`、`vstar_absent_stress` 與序列隔離 STSD 檢驗缺席誤報（FP）、浪費搜尋步數與獨立 `no-CoT` 校準（ECE/AUROC），並於 `V*Bench relative_position` 檢核雙目標同時命中率。
   - **`U4`（軌跡單調性、脈絡與冪等性）**：量測 `C1->W_final` 退步率、過度縮放全局脈絡損失（`crop_only` vs `full+crop`）與 Repeat-Crop 翻轉率。
   - **`U5`（因果忠實度與定位）**：推論後稽核 `Crop GT-BBox` 命中率（嚴禁洩漏至推論輸入）、反事實遮蔽（fixated vs area-matched random）與垂直平移追蹤（$\Delta y \in [-0.25, +0.25]$）。
   - **`U6`（跨骨幹零重調可移轉性）**：要求零訓練主動 VLM 以**完全相同之程式碼與超參數（zero per-backbone HP retuning）**，橫跨動態原生解析度家族（`Qwen/Qwen2.5-VL-7B-Instruct`）與 AnyRes 切片家族（`llava-hf/llava-onevision-qwen2-7b-ov-hf`）實測。
2. **鎖定 1,091 圖確定性零洩漏基準清單（Canonical Manifest）**：
   - 由 [prepare_vlm_benchmarks.py](../../benchmarks/phase1/prepare_vlm_benchmarks.py) 一次性生成 [results/manifests/vlm_benchmark_manifest.json](../../results/manifests/vlm_benchmark_manifest.json)，涵蓋 `V*Bench`（191）、`HR-Bench 4K`（400）、平衡 `POPE`（300，50/50）與平衡 `vstar_absent_stress`（200，100 存在＋100 跨類錯配缺席）。
   - 所有樣本採相對路徑（經 `$AVBENCH_DATA_ROOT` 解析），並嚴格分離推論載荷與 `gt_audit_only` 欄位，由 `assert_no_forbidden_metadata` 執行期強制把關。

---

## 後果與取捨（Consequences & Trade-offs）

- **正面效益**：
  - 同一套 1,091 圖清單貫穿所有 VLM 被動、零訓練、RL 與蒸餾模型，形成可直接橫向對照的同源 `Qwen2.5-VL-7B` 四典範受控對照表。
  - `U6` 零重調規範直接揭露零訓練 VLM 在跨骨幹移轉時高達 `5.8×`–`30.95×` 的延遲爆炸與 `-13.61 pp` 準確率崩跌，避免單骨幹過度擬合假象。
- **代價與風險**：
  - 單一模型完整走完 `U1`–`U6` 需執行主評估、再分詞、反事實遮蔽、垂直平移與 Repeat-Crop 多項子協定，運算時間高於傳統僅跑準確率的評測。
- **被否決之替代方案**：
  - *允許每個骨幹依官方 repo 各自手調超參數與提示詞*：遭否決，因這會掩蓋演算法本身對骨幹解析度與機率校準分佈的脆弱依賴。
