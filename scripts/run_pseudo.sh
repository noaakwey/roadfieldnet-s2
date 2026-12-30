#!/bin/bash
# снимки -> продукты пашни -> слабые метки для плиток ft.csv; $1 GPU, $2 модель-учитель
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONIOENCODING=utf8; PY=${PYTHON:-python}; L=${S2FIELDS_DATA:-data}/ft.csv
$PY scripts/02_fetch.py --list $L --years 2026 2025 2024 2023 2022 --threads 14 2>&1 | tail -n 1; $PY scripts/13_aux.py $L 2>&1 | tail -n 1; $PY scripts/14_pseudo.py $2 $L
