#!/usr/bin/env bash
# Build the robot_localization oracle image and record every golden into the dataset folder.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
fixtures="$(cd "$here/../../tests/fixtures" && pwd)"
data="${RL_DATA:-$HOME/Developer/datasets/robot-localization-test-bags}"
mkdir -p "$data/goldens"
docker build -q -t jaithon-e5-oracle:rl "$here" >/dev/null
docker run --rm -v "$data:/data" -v "$fixtures:/fx" jaithon-e5-oracle:rl bash -c '
set -e
. /opt/ros/jazzy/setup.sh
exact() { LD_LIBRARY_PATH=/opt/tf2_exact:$LD_LIBRARY_PATH /opt/rl_oracle/build/rl_oracle_exact "$@"; }
/opt/rl_oracle/build/musl_ref /data/goldens/musl_trig.bin 120000
/opt/rl_oracle/build/eigen_ref /data/goldens/eigen_ops.bin
for k in ekf ukf; do
  for i in 1 2 3; do
    ev=""
    [ -f /fx/bag${i}_events.txt ] && ev=/fx/bag${i}_events.txt
    /opt/rl_oracle/build/rl_oracle $k /fx/${k}_bag$i.yaml /data/processed/test$i /data/goldens/${k}_bag$i.apt.bin $ev
    exact $k /fx/${k}_bag$i.yaml /data/processed/test$i /data/goldens/${k}_bag$i.exact.bin $ev
  done
done
for f in /fx/case_*.yaml; do
  [ -f "$f" ] || continue
  name=$(basename "$f" .yaml)
  kind=$(head -1 "$f" | sed "s/^# *//" | cut -d" " -f1)
  bag=$(head -1 "$f" | sed "s/^# *//" | cut -d" " -f2)
  ev=""
  [ -f /fx/$name.events ] && ev=/fx/$name.events
  exact $kind "$f" /data/processed/$bag /data/goldens/$name.exact.bin $ev
  /opt/rl_oracle/build/rl_oracle $kind "$f" /data/processed/$bag /data/goldens/$name.apt.bin $ev
done
'
