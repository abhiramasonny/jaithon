#!/usr/bin/env bash
# Builds ekfref (PX4's EKF2 library, its sensor simulator and the tape driver) from a read-only PX4
# checkout (PX4_ROOT) into OUT: strict (IEEE, no FMA), crlibm (strict, correctly rounded float libm:
# what JaiPX4 matches), px4 (SITL float flags), bench (-O3) and cov (strict with line coverage).
set -euo pipefail

PX4_ROOT="${PX4_ROOT:-$HOME/Developer/forks/PX4-Autopilot}"
OUT="${1:?usage: build.sh <out-dir> [flavor...]}"
shift
FLAVORS=("$@")
[ ${#FLAVORS[@]} -eq 0 ] && FLAVORS=(strict crlibm px4 bench)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S="$PX4_ROOT/src"
M="$S/modules/ekf2"
B="$PX4_ROOT/build/px4_sitl_default"
mkdir -p "$OUT"

INC=(
  -I"$PX4_ROOT/boards/px4/sitl/src" -I"$PX4_ROOT/platforms/posix/src/px4/common/include" -I"$B" -I"$B/src/lib"
  -I"$PX4_ROOT/platforms/posix/src/px4/generic/generic/include" -I"$PX4_ROOT/platforms/common"
  -I"$PX4_ROOT/platforms/common/include" -I"$S" -I"$S/include" -I"$S/lib" -I"$S/lib/matrix" -I"$S/modules"
  -I"$PX4_ROOT/platforms/posix/include" -I"$B/external/Install/include" -I"$M" -I"$M/EKF" -I"$M/EKF/aid_sources"
  -I"$M/EKF/python" -I"$S/lib/lat_lon_alt" -I"$M/test" -I"$HERE"
)
DEFS=(-DCONFIG_ARCH_BOARD_PX4_SITL -D__PX4_DARWIN -D__PX4_POSIX -D__STDC_FORMAT_MACROS -include visibility.h)

EKF_SRCS=(
  control.cpp covariance.cpp ekf.cpp ekf_helper.cpp estimator_interface.cpp height_control.cpp velocity_fusion.cpp
  position_fusion.cpp yaw_fusion.cpp terrain_control.cpp wind.cpp imu_down_sampler/imu_down_sampler.cpp
  aid_sources/fake_height_control.cpp aid_sources/fake_pos_control.cpp aid_sources/ZeroGyroUpdate.cpp
  aid_sources/ZeroVelocityUpdate.cpp aid_sources/airspeed/airspeed_fusion.cpp aid_sources/auxvel/auxvel_fusion.cpp
  aid_sources/aux_global_position/aux_global_position.cpp aid_sources/aux_global_position/aux_global_position_control.cpp
  aid_sources/barometer/baro_height_control.cpp aid_sources/drag/drag_fusion.cpp aid_sources/external_vision/ev_control.cpp
  aid_sources/external_vision/ev_height_control.cpp aid_sources/external_vision/ev_pos_control.cpp
  aid_sources/external_vision/ev_vel_control.cpp aid_sources/external_vision/ev_yaw_control.cpp
  aid_sources/gnss/gnss_height_control.cpp aid_sources/gnss/gps_control.cpp aid_sources/gnss/gnss_yaw_control.cpp
  aid_sources/gravity/gravity_fusion.cpp aid_sources/magnetometer/mag_control.cpp aid_sources/magnetometer/mag_fusion.cpp
  aid_sources/optical_flow/optical_flow.cpp aid_sources/optical_flow/optical_flow_control.cpp
  aid_sources/optical_flow/optical_flow_fusion.cpp aid_sources/range_finder/range_finder_consistency_check.cpp
  aid_sources/range_finder/range_height_control.cpp aid_sources/range_finder/range_height_fusion.cpp
  aid_sources/range_finder/sensor_range_finder.cpp aid_sources/ranging_beacon/ranging_beacon_control.cpp
  aid_sources/sideslip/sideslip_fusion.cpp bias_estimator/bias_estimator.cpp output_predictor/output_predictor.cpp
  yaw_estimator/EKFGSF_yaw.cpp
)
LIB_SRCS=(
  "$S/lib/lat_lon_alt/lat_lon_alt.cpp" "$S/lib/geo/geo.cpp" "$S/lib/world_magnetic_model/geo_mag_declination.cpp"
  "$S/lib/gnss/gnss_checks.cpp" "$S/lib/motion_planning/VelocitySmoothing.cpp"
)
SIM_SRCS=(sensor_simulator.cpp sensor.cpp imu.cpp mag.cpp baro.cpp gps.cpp gnss_yaw.cpp flow.cpp range_finder.cpp vio.cpp airspeed.cpp)

build() {
  local name="$1"; shift
  local obj="$OUT/obj_$name"
  mkdir -p "$obj"
  local objs=()
  local jobs=0
  for f in "${EKF_SRCS[@]}"; do
    local o="$obj/ekf_$(echo "$f" | tr / _).o"
    clang++ -std=gnu++17 "$@" "${INC[@]}" "${DEFS[@]}" -w -c "$M/EKF/$f" -o "$o" &
    objs+=("$o")
  done
  for f in "${LIB_SRCS[@]}"; do
    local o="$obj/lib_$(basename "$f").o"
    clang++ -std=gnu++17 "$@" "${INC[@]}" "${DEFS[@]}" -w -c "$f" -o "$o" &
    objs+=("$o")
  done
  for f in "${SIM_SRCS[@]}"; do
    local o="$obj/sim_$f.o"
    clang++ -std=gnu++17 "$@" "${INC[@]}" "${DEFS[@]}" -DTAP_RENAME -include tap.h -w -c "$M/test/sensor_simulator/$f" -o "$o" &
    objs+=("$o")
  done
  clang++ -std=gnu++17 "$@" "${INC[@]}" "${DEFS[@]}" -w -c "$HERE/ekfref.cpp" -o "$obj/ekfref.o" &
  objs+=("$obj/ekfref.o")
  wait
  local extra=()
  if [ "$name" = crlibm ] || [ "$name" = cov ]; then
    clang++ -std=gnu++17 -O2 -c "$HERE/crlibm.cpp" -o "$obj/crlibm.o"
    extra+=("$obj/crlibm.o")
  fi
  clang++ "$@" "${objs[@]}" "${extra[@]}" -Wl,-dead_strip -o "$OUT/ekfref_$name"
}

for f in "${FLAVORS[@]}"; do
  case "$f" in
    strict) build strict -O3 -ffp-contract=off ;;
    crlibm) build crlibm -O3 -ffp-contract=off -fno-builtin ;;
    px4) build px4 -O2 -fno-signed-zeros -fno-trapping-math -freciprocal-math -fno-math-errno -fno-associative-math ;;
    bench) build bench -O3 ;;
    cov) build cov -O1 -ffp-contract=off -fno-builtin -fprofile-instr-generate -fcoverage-mapping ;;
    *) echo "unknown flavor $f" >&2; exit 2 ;;
  esac
done
