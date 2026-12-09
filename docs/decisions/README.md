# 架構與方法學決策紀錄（Architecture Decision Records, ADRs）

> **治理依據**：[CHARTER.md](../CHARTER.md)｜[REPO_STANDARDS.md](../REPO_STANDARDS.md)  
> **目的**：以簡潔、不可篡改的結構記錄本專案在研究方法論與軟體架構上的重大決策、背景脈絡、替代方案與取捨，避免團隊或未來的自己反覆重踩相同討論。

---

## 決策索引（ADR Index）

| 編號 | 決策標題 | 狀態 | 日期 | 核心摘要 |
| :---: | :--- | :---: | :---: | :--- |
| **0001** | [問題優先重置：凍結 `CMSI v3.0` 並轉向跨典範法醫發現](0001-problem-first-reset-over-cmsi.md) | `Accepted` | 2026-12-05 | 凍結過早拼裝之多組件解法，建立四大自動化不變量閘門並先跨 4 典範定位普遍痛點。 |
| **0002** | [六大統一法醫診斷軸（`U1`–`U6`）與零洩漏 1,091 圖標準協定](0002-six-axis-forensic-protocol.md) | `Accepted` | 2026-12-05 | 訂立 `U1`–`U6` 診斷軸、雙跨家族零重調可移轉性測試與 1,091 圖確定性零洩漏清單。 |
| **0003** | [`avbench` Hybrid Core-by-Capability + Plugin-by-Paradigm 架構](0003-avbench-hybrid-plugin-architecture.md) | `Accepted` | 2026-12-07 | 採核心按能力分層＋新方法按外掛註冊之混合架構，同時完整保留 Phase 1 驗證腳本。 |
| **0004** | [四層 Coding Agent Harness 架構（Antigravity / Gemini & Cross-Tool）](0004-coding-agent-harness-architecture.md) | `Superseded by ADR-0006` | 2026-12-07 | 歷史設計：曾將分層 `AGENTS.md` 與 `.agents/` 納入白名單追蹤，現已由 ADR-0006 改為本機完全隔離。 |
| **0005** | [共用 GPU 伺服器靜默認證與即刻禮讓讓卡協議（Quiescence & Yield-on-Arrival）](0005-shared-gpu-quiescence-and-yield-protocol.md) | `Accepted` | 2026-12-08 | 針對共用無 MIG/MPS 伺服器建立四重連續 NVML 靜默守衛、夥伴進場即刻讓卡（`exit 75`）＋斷點續跑、行程內 VRAM 隔離與 Gate 4 `U1Certification` 攔截。 |
| **0006** | [永久倉庫架構、100% 語意命名、7 層 SSOT 與個人／團隊邊界](0006-repository-architecture-and-boundaries.md) | `Accepted` | 2026-12-09 | 確立 100% AI 工具無關之團隊倉庫邊界、7 層 SSOT、全庫語意化命名、Refined Hybrid 套件架構、JSON 驅動視覺化與 `uv.lock`/CI 自動化防線。 |

---

## 標準 ADR 撰寫模板（Template）

新增決策時請建立 `docs/decisions/NNNN-<kebab-case-slug>.md` 並更新上表：

```markdown
# ADR-NNNN: <決策標題>

- **狀態**：`Proposed` | `Accepted` | `Superseded by ADR-XXXX`
- **日期**：`YYYY-MM-DD`
- **關聯文件**：<相關報告、憲法或模組連結>

## 背景（Context）
描述促使此決策的科學實證、工程瓶頸或約束條件。

## 決策（Decision）
以明確、可執行的條目陳述拍板方案。

## 後果與取捨（Consequences & Trade-offs）
- **正面效益**：...
- **代價與風險**：...
- **被否決之替代方案**：...
```
