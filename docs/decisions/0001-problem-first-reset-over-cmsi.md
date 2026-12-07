# ADR-0001: 問題優先重置——凍結 `CMSI v3.0` 並轉向跨典範法醫發現

- **狀態**：`Accepted`
- **日期**：`2026-12-05`
- **關聯文件**：[CHARTER.md](../CHARTER.md)｜[PITFALLS.md](../PITFALLS.md)｜[00_cross_paradigm_synthesis.md](../../reports/00_cross_paradigm_synthesis.md)

---

## 背景（Context）

在專案早期探索階段（Cycles 1–2.5），研究圍繞 `CanViT-B` 與早期 STSD/ADE20K 診斷快速演化出多組件拼裝提案 `CMSI v3.0`（結合多尺度信念濾波、連續積分圖獲取與雙憑證 CRC/LTT 停機）。然而，在後續獨立唯讀對抗稽核與深度方法學審查中，暴露出兩項根本危機：

1. **過早鎖定與拼裝過度工程（Premature Solution Stitching）**：所有假設過度依賴單一架構（`CanViT-B`）與小型資料集（STSD），尚未實證檢驗這些痛點是否普遍存在於主流高引用頂會主動視覺家族（專用主動視覺、零訓練 VLM、RL／蒸餾訓練式 VLM）。
2. **程式碼與統計漏洞推翻結論（`Audit 2.6` 撤回事件）**：獨立審查一次揭露 6 項致命瑕疵（GT-BBox 監督誤標零框、`SCoRE-MDR/SDR` 未來 `argmin` 偷看、`DtACI` 反向二元 pinball loss、STSD `89.68%` 影片序列洩漏與 `D_cal` 汙染、`corridor_scan` 死尾假象與遺漏 `Fixed-T=4`，詳見 [PITFALLS.md](../PITFALLS.md) `P01`–`P05`）。

---

## 決策（Decision）

1. **永久凍結 `CMSI v3.0` 解法架構**：停止對多組件拼裝管線的調參與擴張，將過時草案與撤回工件全面移出活躍目錄（僅保留於本機 `.local/archive/` 備查）。
2. **全面轉向 Problem-First 跨典範實證（Phase 1）**：在設計任何新方法前，先以嚴格科學中立立場，橫跨 4 大主動／被動視覺典範（專用主動視覺、原生高解析被動 VLM、零訓練主動 VLM、RL／蒸餾訓練式 VLM）進行統一法醫稽核，釐清「普遍結構痛點」與「單一模型特例」。
3. **強制自動化驗證先行防線**：建立四大不變量閘門（現已產品化於 [src/avbench/core/invariants.py](../../src/avbench/core/invariants.py)），任何腳本在產出可引用 JSON 前皆須通過因果擾動、序列隔離與監督溯源、數學不變量及 `B=1` 端到端完整性檢查。
4. **設定 Phase 2 單一第一性原理門檻**：僅當 Phase 1 結案並經研究者審閱拍板後，方得針對單一普遍且承重的底層根因設計極簡原創解法。

---

## 後果與取捨（Consequences & Trade-offs）

- **正面效益**：
  - 徹底消除「為單一模型特例設計複雜解法」的科研風險；Phase 1 最終成功辨識出 4 項跨典範普遍結構痛點與 5 項單一模型假象（見 [00_cross_paradigm_synthesis.md](../../reports/00_cross_paradigm_synthesis.md)）。
  - 四大自動化防呆閘門在後續 Phase 1 實測中多次即時攔截真實工程漏洞（`P06`、`P07`、`P08`），使全部 13 份最終 JSON 達成零缺陷可重現水準。
- **代價與風險**：
  - 延後了原創方法論（Phase 2）的啟動時程，投入完整 GPU 週期於跨典範基線建置與稽核。
- **被否決之替代方案**：
  - *僅修補 `Audit 2.6` 漏洞後繼續推進 `CMSI v3.0`*：遭否決，因即便修補單點程式漏洞，仍無法證明多組件拼裝方案對應的是主流 VLM 與專用主動視覺的共同核心瓶頸。
