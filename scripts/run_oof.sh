#!/bin/bash
# двухчастный внеобучающий прогноз для маски неразмеченной пашни -> $S2FIELDS_DATA/oof
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$1; PY=${PYTHON:-python}; D=${S2FIELDS_DATA:-data}; mkdir -p $D/logs
for k in 0 1; do $PY -u scripts/03_train.py --name oof$k --years 2024 2025 2026 --frames 3 --iters 4500 --fold $k && $PY -u scripts/04_predict.py --name oof$k --splits train --fold $k --out oof; done > $D/logs/oof.log 2>&1
tail -n 3 $D/logs/oof.log; ls $D/oof | wc -l
