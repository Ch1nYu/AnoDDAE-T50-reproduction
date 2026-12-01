# HANDOFF：AnoDDAE full 3080 run 彙整（2026-11-30）

給組員看的交接說明。這個資料夾是 lab RTX 3080 在 2026-11-30 跑完的 8 個 stage 原始結果與彙整表，已收進 repo（`raw_full_3080/`）。

## 1. 主線目標
- 把 lab RTX 3080 跑完的 8 個 stage 結果完整搬回 home，算出可重現的每 stage 平均表，決定哪些表進期末報告。

## 2. 不做的事
- 不改 lab 上任何檔案（lab 資料夾只讀）。
- 不重跑實驗、不呼叫付費模型、不用 antigravity。
- 期末書面報告文字不能由 AI 撰寫，這裡只整理數字。

## 3. 已定案
- 資料來源：lab `C:\active\tmp\anoddae-full-2026-11-30`，repo commit `7b12a90`。
- 產生方式：`run_full_3080.cmd` 14:15-17:00 跑 8 個 stage；15:00 網路斷線讓 uv 抓不到 pytorch index，stage 4、5 首輪 `EXIT=2`（0 筆結果）。`run_patch_4_5.cmd` 用 `uv run --offline` 在 20:09-21:26 重跑 stage 4、5，全部 `EXIT=0`、`0 failed`。其他 stage log 都是 `0 failed`。2026-12-01 16:34-17:03 在同一台 lab 3080、同一資料夾用 `run_pair_stage4.cmd` 補跑 stage 4 的原方法 `sweepT_50` 與 `impr_trim0.1_T50`（unsup、dte2、seed 0-5、full、`--workers 5 --tag _gpu2`），`1452 succeeded, 0 failed`、`EXIT=0`。
- 收進 git 的內容：`results/` 的 58 個 jsonl 與 `dataset_sizes.json`、三個 runner `.cmd` 和 `.log`、`paired_stage4.py` 與其輸出 `paired_stage4_{datasets,mean57,stats}.csv`、`MANIFEST.csv`、`summarize.py`、`verify_manifest.py`、`SUMMARY.md`、本檔。原名原結構保留（原本在 `results/full-3080-2026-11-30/`，2026-12-01 搬到這裡）。
- 沒收進 git 的內容：`results/scores/`（16,377 個逐樣本分數 npz）與 `results/trimlog/`（5,043 個剔除紀錄 npz），共約 1.2 GB，只存在 home 與 lab 兩台電腦（`.gitignore` 排除）。`MANIFEST.csv` 記錄 21,485 個檔（含 2026-11-30 的 npz；2026-12-01 補跑只加 jsonl、cmd、log 四個檔，新 npz 留在 lab 未列入）的 lab 路徑、size、sha256，要用 npz 時向組內要一份，放回 `results/scores/`、`results/trimlog/` 後跑 `python verify_manifest.py` 驗證。從 git clone 直接跑會把缺的 npz 列成 `MISSING`，這是預期結果。
- `SUMMARY.md`：由 `python summarize.py` 產生（只用標準函式庫，只讀 jsonl，不需要 npz）。主欄 mean57 與 `recompute.py`／`tables/mean57.csv` 同規則（先在 57 個 dataset 內平均，再平均 57 個）；另附 per-file 平均。
- 相同設定：`sweepT_100 == sched_linear_T100`、`sweepT_50 == trimq0.0_T50`、`abl1k_base == sweepT_1000`(unsup)，逐 (file, seed) 數值相同，腳本自動檢出。
- `ddae_semi_T50_smoke3080.jsonl` 是開跑前 smoke test，不屬任何 stage。

## 4. 驗證現況
- **已驗證**：home 上 `python verify_manifest.py` → `21481 files in manifest, 0 missing or mismatched, 0 unlisted`（2026-12-01，size 與 sha256 全對 lab）。
- **已驗證**：每個 stage 列數完整（full 121 檔 × seeds，lite 57 檔 × 3 seeds），`err=0`、`dup=0`，共 16,376 筆。
- **已驗證**：在 repo 內重跑 `python summarize.py`，產生的 `SUMMARY.md` 與 commit 版逐位元組相同。
- **已驗證**：與 repo 舊表一致性：randtrim 25.01（舊 25.22）、oracle 49.74（舊 49.67）、clean0 原方法 53.67（舊 53.64）。
- **已驗證**：stage 4 補跑的 `sweepT_50` / `impr_trim0.1_T50` 與 `raw_gpu/`（同一台 lab 3080，2026-11-25）逐 (file, seed) 的 official AP 完全相同（726/726 × 2），mean57 同為 24.67 / 33.12。複製回 home 的 4 個檔 sha256 與 lab 相同。
- **已驗證**：stage 4 同機配對檢定（`paired_stage4.py`，Wilcoxon signed-rank、Holm、57 組）。mean57 AP：原方法 24.67、依分數剔除 33.12、隨機剔除 25.01、依標籤剔除 49.74。剔除 vs 原方法 +8.45（37 勝 20 負，p_holm=0.0018）；隨機剔除 vs 原方法 +0.34（33/24，p_holm=0.32）；剔除 vs 隨機剔除 +8.11（35/22，p_holm=0.002）；標籤剔除 vs 剔除 +16.62（54/3，p_holm=2.1e-9）。ROC 方向相同（剔除 vs 原方法 +3.46，p_holm=0.0023；隨機 vs 原方法 +0.07，p_holm=0.32）。56 組（合併 satellite/satimage-2）結論不變。
- **未驗證**：未從 npz 重算 AP/ROC（`summarize.py` 讀 jsonl 內的 `metrics.official`）；要重算可仿 `recompute.py` 讀 `scores/`。

## 5. 下一步
- **主線下一步**：組內決定進報告的表。建議：
  - Table 1 重現（full, 57 datasets）：stage 1-3（semi DDAE T50 59.47 / DAE 58.89-59.28；unsup DDAE-C T1000 32.91 vs DAE 23.63 / 19.56）。
  - 改良驗證：stage 4 同機四方法配對表 `paired_stage4_mean57.csv` / `paired_stage4_stats.csv`（原方法 24.67、剔除 33.12、隨機剔除 25.01、標籤剔除 49.74）。
  - 精簡版補充圖：stage 5 T sweep、stage 7 trim 比例、stage 8 污染比例。stage 6 消融放備用頁。
- **已結案的支線**：stage 4 同機原方法與 `impr_trim0.1_T50` 已於 2026-12-01 補跑並完成配對檢定（見第 4 節）。
- **組內報告材料**（不在 repo 內）：期末簡報大綱、與組員對齊事項清單、進度紀錄。
