@echo off
setlocal
cd /d C:\active\tmp\anoddae-full-2026-11-30
set PYTHONDONTWRITEBYTECODE=1
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set ADBENCH_ROOT=C:/active/tmp/anoddae-trimlog-2026-11/adbench
set ANODDAE_DEVICE=cuda
set UVRUN=uv run --offline --no-project --python C:\Users\ISAI-lab\AppData\Local\Programs\Python\Python312\python.exe --with torch==2.6.0 --with numpy==2.4.6 --with scikit-learn==1.9.1 --with scipy==1.18.1 --index https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match python -m anoddae_repro.runner

echo ================================================== >> run_patch_4_5.log
echo WAIT FOR run_full_3080.log ALL_DONE %DATE% %TIME% >> run_patch_4_5.log

:waitloop
findstr /C:"ALL_DONE" run_full_3080.log >nul 2>&1
if errorlevel 1 (
  timeout /t 30 /nobreak >nul
  goto waitloop
)

echo DETECTED ALL_DONE, STARTING PATCH [4/8] AND [5/8] %DATE% %TIME% >> run_patch_4_5.log

echo === [4/8 PATCH] Full Unsup T50 Controls: randtrim + oracletrim (6 seeds) %TIME% >> run_patch_4_5.log
%UVRUN% --exp impr_randtrim0.1_T50 impr_oracletrim0.1_T50 --setting unsup --protocol dte2 --seeds 0 1 2 3 4 5 --workers 5 --tag _gpu2 >> run_patch_4_5.log 2>&1
echo EXIT [4/8 PATCH]=%ERRORLEVEL% %TIME% >> run_patch_4_5.log

echo === [5/8 PATCH A] Lite Sweeps Semi (3 seeds) %TIME% >> run_patch_4_5.log
%UVRUN% --exp sweepT_5 sweepT_20 sweepT_50 sweepT_100 sweepT_300 sweepT_1000 sched_linear_T100 sched_quadratic_T100 sched_sigmoid_T100 sched_exponential_T100 sched_cosine-official_T100 sched_cosine-fixed_T100 --setting semi --protocol dte --seeds 0 1 2 --workers 5 --lite --tag _gpu2_lite >> run_patch_4_5.log 2>&1
echo EXIT [5/8 PATCH A]=%ERRORLEVEL% %TIME% >> run_patch_4_5.log

echo === [5/8 PATCH B] Lite Sweeps Unsup (3 seeds) %TIME% >> run_patch_4_5.log
%UVRUN% --exp sweepT_5 sweepT_20 sweepT_50 sweepT_100 sweepT_300 sweepT_1000 sched_linear_T100 sched_quadratic_T100 sched_sigmoid_T100 sched_exponential_T100 sched_cosine-official_T100 sched_cosine-fixed_T100 --setting unsup --protocol dte2 --seeds 0 1 2 --workers 5 --lite --tag _gpu2_lite >> run_patch_4_5.log 2>&1
echo EXIT [5/8 PATCH B]=%ERRORLEVEL% %TIME% >> run_patch_4_5.log

echo PATCH_4_5_DONE %DATE% %TIME% >> run_patch_4_5.log
