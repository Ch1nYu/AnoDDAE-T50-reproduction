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


echo ================================================== >> run_pair_stage4.log
echo === [4/8 PAIR] Full Unsup T50 same-machine controls: original + scored trim (6 seeds) %DATE% %TIME% >> run_pair_stage4.log
%UVRUN% --exp sweepT_50 impr_trim0.1_T50 --setting unsup --protocol dte2 --seeds 0 1 2 3 4 5 --workers 5 --tag _gpu2 >> run_pair_stage4.log 2>&1
echo EXIT [4/8 PAIR]=%ERRORLEVEL% %TIME% >> run_pair_stage4.log
echo PAIR_STAGE4_DONE %DATE% %TIME% >> run_pair_stage4.log
