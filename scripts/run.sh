#!/bin/bash
# run.sh GPU "аргументы 03_train" ["аргументы" ...]: обучение -> прогноз -> оценка по очереди
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONIOENCODING=utf8 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2; shift
PY=${PYTHON:-python}; D=${S2FIELDS_DATA:-data}; mkdir -p $D/logs
for a in "$@"; do n=$(echo "$a" | sed -E 's/.*--name ([^ ]+).*/\1/'); L=$D/logs/$n.log
  { $PY -u scripts/03_train.py $a && $PY -u scripts/04_predict.py --name $n && $PY -u scripts/05_eval.py --name $n; } > $L 2>&1 || echo "FAILED $n"
  echo "== $n"; tail -14 $L; done
