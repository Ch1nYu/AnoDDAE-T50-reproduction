@echo off
setlocal
cd /d C:\active\tmp\anoddae-full-2026-11-30
set PYTHONDONTWRITEBYTECODE=1
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set ADBENCH_ROOT=C:/active/tmp/anoddae-trimlog-2026-11/adbench
set ANODDAE_DEVICE=cuda
set UVRUN=uv run --no-project --python C:\Users\ISAI-lab\AppData\Local\Programs\Python\Python312\python.exe --with torch==2.6.0 --with numpy==2.4.6 --with scikit-learn==1.9.1 --with scipy==1.18.1 --index https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match python -m anoddae_repro.runner

echo ================================================== >> run_full_3080.log
echo START FULL 3080 RUN %DATE% %TIME% >> run_full_3080.log

echo === [1/8] Full Semi Table 1: ddae_semi_T50 (5 seeds) %TIME% >> run_full_3080.log
%UVRUN% --exp ddae_semi_T50 --setting semi --protocol dte --seeds 0 1 2 3 4 --workers 5 --tag _gpu2 >> run_full_3080.log 2>&1
echo EXIT [1/8]=%ERRORLEVEL% %TIME% >> run_full_3080.log

echo === [2/8] Full Semi Table 1: ddaec_semi_T50, dae_s0.1, dae_s0.5 (3 seeds) %TIME% >> run_full_3080.log
%UVRUN% --exp ddaec_semi_T50 dae_s0.1 dae_s0.5 --setting semi --protocol dte --seeds 0 1 2 --workers 5 --tag _gpu2 >> run_full_3080.log 2>&1
echo EXIT [2/8]=%ERRORLEVEL% %TIME% >> run_full_3080.log

echo === [3/8] Full Unsup Table 1: ddaec_unsup_T1000, dae_s0.1, dae_s0.5 (3 seeds) %TIME% >> run_full_3080.log
%UVRUN% --exp ddaec_unsup_T1000 dae_s0.1 dae_s0.5 --setting unsup --protocol dte2 --seeds 0 1 2 --workers 5 --tag _gpu2 >> run_full_3080.log 2>&1
echo EXIT [3/8]=%ERRORLEVEL% %TIME% >> run_full_3080.log

echo === [4/8] Full Unsup T50 Controls: randtrim + oracletrim (6 seeds) %TIME% >> run_full_3080.log
%UVRUN% --exp impr_randtrim0.1_T50 impr_oracletrim0.1_T50 --setting unsup --protocol dte2 --seeds 0 1 2 3 4 5 --workers 5 --tag _gpu2 >> run_full_3080.log 2>&1
echo EXIT [4/8]=%ERRORLEVEL% %TIME% >> run_full_3080.log

echo === [5/8] Lite Sweeps (T + Sched) Semi & Unsup (3 seeds) %TIME% >> run_full_3080.log
%UVRUN% --exp sweepT_5 sweepT_20 sweepT_50 sweepT_100 sweepT_300 sweepT_1000 sched_linear_T100 sched_quadratic_T100 sched_sigmoid_T100 sched_exponential_T100 sched_cosine-official_T100 sched_cosine-fixed_T100 --setting semi --protocol dte --seeds 0 1 2 --workers 5 --lite --tag _gpu2_lite >> run_full_3080.log 2>&1
%UVRUN% --exp sweepT_5 sweepT_20 sweepT_50 sweepT_100 sweepT_300 sweepT_1000 sched_linear_T100 sched_quadratic_T100 sched_sigmoid_T100 sched_exponential_T100 sched_cosine-official_T100 sched_cosine-fixed_T100 --setting unsup --protocol dte2 --seeds 0 1 2 --workers 5 --lite --tag _gpu2_lite >> run_full_3080.log 2>&1
echo EXIT [5/8]=%ERRORLEVEL% %TIME% >> run_full_3080.log

echo === [6/8] Lite Ablations T50 & T1000 (3 seeds) %TIME% >> run_full_3080.log
%UVRUN% --exp abl_temb0_T50 abl_temb32_T50 abl_cosfix_T50 abl_ddaec0.1_T50 abl_ddaec0.5_T50 dae_s0.1 dae_s0.5 --setting semi --protocol dte --seeds 0 1 2 --workers 5 --lite --tag _gpu2_lite >> run_full_3080.log 2>&1
%UVRUN% --exp abl_temb0_T50 abl_temb32_T50 abl_cosfix_T50 abl_ddaec0.1_T50 abl_ddaec0.5_T50 dae_s0.1 dae_s0.5 abl1k_base abl1k_temb0 abl1k_temb32 abl1k_cosfix abl1k_trim0.1 abl1k_ddaec0.1 abl1k_ddaec0.5 --setting unsup --protocol dte2 --seeds 0 1 2 --workers 5 --lite --tag _gpu2_lite >> run_full_3080.log 2>&1
echo EXIT [6/8]=%ERRORLEVEL% %TIME% >> run_full_3080.log

echo === [7/8] Lite Trim Sweep (3 seeds) %TIME% >> run_full_3080.log
%UVRUN% --exp trimq0.0_T50 trimq0.02_T50 trimq0.05_T50 trimq0.1_T50 trimq0.15_T50 trimq0.2_T50 trimq0.3_T50 trimq_oracle_T50 trimq0.1_every5_T50 trimq0.1_every20_T50 --setting unsup --protocol dte2 --seeds 0 1 2 --workers 5 --lite --tag _gpu2_lite >> run_full_3080.log 2>&1
%UVRUN% --exp trimq0.0_T50 trimq0.05_T50 trimq0.1_T50 trimq0.2_T50 --setting semi --protocol dte --seeds 0 1 2 --workers 5 --lite --tag _gpu2_lite >> run_full_3080.log 2>&1
echo EXIT [7/8]=%ERRORLEVEL% %TIME% >> run_full_3080.log

echo === [8/8] Lite Clean Contamination Sweep (3 seeds) %TIME% >> run_full_3080.log
for %%C in (0 0.05 0.1 0.2) do (
  %UVRUN% --exp sweepT_50 impr_trim0.1_T50 impr_oracletrim0.1_T50 --setting unsup --protocol clean%%C --seeds 0 1 2 --workers 5 --lite --tag _gpu2_clean%%C >> run_full_3080.log 2>&1
)
echo EXIT [8/8]=%ERRORLEVEL% %TIME% >> run_full_3080.log

echo ALL_DONE %DATE% %TIME% >> run_full_3080.log
