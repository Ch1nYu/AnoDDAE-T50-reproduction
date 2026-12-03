# RTX 3080 補實驗（2026-12-02）

在同一台實驗室 RTX 3080 上，針對 `raw_full_3080/` 補跑的五組對照與統計檢定（不改動 `raw_full_3080/` 原有檔案與 `MANIFEST.csv`）。

| 項目 | 原始結果與輸出 | 對應腳本 |
|---|---|---|
| 1. DDAE-C 損失尺度診斷與 `÷√512` 縮放（lite, semi, T=50, 3 seeds） | `ddaec_diag_lite.jsonl`、`ddaec_diag_summary.txt`、`ddaec_diag_scaled_lite.jsonl`、`ddaec_diag_scaled_summary.txt` | `scripts/ddaec_diag_lite.py`、`scripts/ddaec_diag_scaled_lite.py` |
| 2. 無監督 Table 1：DDAE T=1000（full, dte2, 5 seeds） | `ddae_unsup_T1000_gpu2.jsonl`、`ddae_unsup_T1000_summary.txt`、`ddae_unsup_T1000_datasets.csv`、`ddae_unsup_T1000_per_step_mean57.csv` | `scripts/summarize_t1000.py` |
| 3. Stage 4 T=50 剔除異常比例分析（full, 6 seeds） | `trimlog_3080_output.txt`（原始 NPZ 同 `raw_full_3080/` 僅留本機） | `scripts/trimlog_3080.py` |
| 4. Stage 8 固定測試集污染實驗 Holm 檢定（lite, clean0–0.2, 3 seeds） | `stage8_tests.txt` | `scripts/stage8_tests.py` |
| 5. T=1000 同機配對剔除對照與 T=50 跨步數比較（full, dte2, 5 seeds） | `impr_trim0.1_T1000_gpu2.jsonl`、`impr_randtrim0.1_T1000_gpu2.jsonl`、`paired_t1000_3080.txt`、`paired_t1000_trim_3080.txt` | `scripts/paired_t1000_3080.py`、`scripts/paired_t1000_trim_3080.py` |

## 重算彙總與統計檢定

以下四支腳本只讀取 repo 內 JSONL，不需重新訓練模型或下載 ADBench（需 `numpy`、`scipy`）：

~~~bash
python raw_full_3080_supp/scripts/summarize_t1000.py
python raw_full_3080_supp/scripts/paired_t1000_3080.py
python raw_full_3080_supp/scripts/paired_t1000_trim_3080.py
python raw_full_3080_supp/scripts/stage8_tests.py
~~~
