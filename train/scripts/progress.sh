#!/usr/bin/env bash
# Summarise a train log: one line every N iterations (default 50).
# Usage: scripts/progress.sh train_v5.log [N]
log=${1:?usage: scripts/progress.sh <train.log> [every]}
every=${2:-50}
awk -v every="$every" '
  /Learning iteration/ {for (i = 1; i <= NF; i++) if ($i ~ /\//) {split($i, a, "/"); it = a[1] + 0}}
  /track_linear_velocity:/ {tl = $2}  /track_angular_velocity:/ {ta = $2}
  /Episode_Reward\/progress:/ {pg = $2}  /yaw_progress:/ {yp = $2}
  /gait_contact:/ {gc = $2}  /peak_height_mean:/ {ph = $2}
  /fell_over:/ {fo = $2}  /Mean action std:/ {sd = $4}  /Steps per second:/ {sps = $4}
  /track_lean_fine:/ {lf = $2}  /error_tilt_deg:/ {le = $2}  /max_tilt_deg:/ {lm = $2}
  /ETA:/ {if (it % every == 0) {
    printf "it %5d  lin %s  ang %s  prog %s  yawp %s  gait %s  peak %s  fell %s  std %s  sps %s", it, tl, ta, pg, yp, gc, ph, fo, sd, sps
    if (lm != "") printf "  lean %s  tilt_err %s  max_tilt %s", lf, le, lm
    printf "\n"}}
' "$log"
