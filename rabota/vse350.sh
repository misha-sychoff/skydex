#!/bin/bash
# №350: всё по очереди для одной машины. bash vse350.sh <папка с itog.pkl> <выход>
K="$(cd "$(dirname "$0")" && pwd)"; I="$1"; O="$2"; mkdir -p "$O"; cd "$I"; export OMP_NUM_THREADS=1
[ -s "$O/mesta.csv" ] || python3 "$K/mesta350.py" itog.pkl "$O/mesta.csv"
(python3 -u "$K/pokr350.py" "$O/mesta.csv" "$O/pokr" > "$O/pokr.log" 2>&1; python3 -W ignore -u "$K/decam350.py" "$O/pokr/zad_decam.csv" "$O/decam" 6 > "$O/decam.log" 2>&1) &
python3 -u "$K/vtoroj343.py" "$O/mesta.csv" "$O/vtoroj" ptf,ptfk,sdss,ztf > "$O/vtoroj.log" 2>&1 &
python3 -u "$K/viking350.py" "$O/mesta.csv" "$O/chuzhie" viking,atlas,kids,vhs,las > "$O/chuzhie.log" 2>&1 &
wait; echo KONEC > "$O/konec.txt"
