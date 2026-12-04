#!/usr/bin/env bash
# Builds sensref (simulator_mavlink's HIL handling, PX4's sensor drivers and the sensors module over the harness
# uORB in shim/) from a read-only PX4 checkout (PX4_ROOT) into OUT: crlibm (IEEE, no FMA, correctly rounded float
# libm: what JaiPX4 matches) and px4 (SITL float flags).
set -euo pipefail

PX4_ROOT="${PX4_ROOT:-$HOME/Developer/forks/PX4-Autopilot}"
OUT="${1:?usage: build.sh <out-dir> [flavor...]}"
shift
FLAVORS=("$@")
[ ${#FLAVORS[@]} -eq 0 ] && FLAVORS=(crlibm px4)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S="$PX4_ROOT/src"
M="$S/modules/sensors"
B="$PX4_ROOT/build/px4_sitl_default"
mkdir -p "$OUT"

INC=(
  -I"$HERE/shim" -I"$PX4_ROOT/boards/px4/sitl/src" -I"$PX4_ROOT/platforms/posix/src/px4/common/include" -I"$B"
  -I"$B/src/lib" -I"$B/src/lib/parameters" -I"$PX4_ROOT/platforms/posix/src/px4/generic/generic/include"
  -I"$PX4_ROOT/platforms/common" -I"$PX4_ROOT/platforms/common/include" -I"$S" -I"$S/include" -I"$S/lib"
  -I"$S/lib/matrix" -I"$S/modules" -I"$PX4_ROOT/platforms/posix/include" -I"$B/external/Install/include" -I"$M"
)
DEFS=(-DCONFIG_ARCH_BOARD_PX4_SITL -DENABLE_LOCKSTEP_SCHEDULER -D__PX4_DARWIN -D__PX4_POSIX -D__STDC_FORMAT_MACROS
  -DMODULE_NAME='"sensors"' -include visibility.h)
SRCS=(
  "$M/sensors.cpp" "$M/voted_sensors_update.cpp" "$M/data_validator/DataValidator.cpp"
  "$M/data_validator/DataValidatorGroup.cpp" "$M/vehicle_acceleration/VehicleAcceleration.cpp"
  "$M/vehicle_imu/VehicleIMU.cpp" "$M/vehicle_air_data/VehicleAirData.cpp" "$M/vehicle_airspeed/VehicleAirspeed.cpp"
  "$M/vehicle_angular_velocity/VehicleAngularVelocity.cpp" "$M/vehicle_gps_position/VehicleGPSPosition.cpp"
  "$M/vehicle_gps_position/GnssSelector.cpp" "$M/vehicle_gps_position/PpsTimeSync.cpp"
  "$M/vehicle_magnetometer/VehicleMagnetometer.cpp" "$M/vehicle_optical_flow/VehicleOpticalFlow.cpp"
  "$S/lib/drivers/accelerometer/PX4Accelerometer.cpp" "$S/lib/drivers/gyroscope/PX4Gyroscope.cpp"
  "$S/lib/drivers/magnetometer/PX4Magnetometer.cpp" "$S/lib/drivers/barometer/PX4Barometer.cpp"
  "$S/lib/sensor_calibration/Accelerometer.cpp" "$S/lib/sensor_calibration/Gyroscope.cpp"
  "$S/lib/sensor_calibration/Magnetometer.cpp" "$S/lib/sensor_calibration/Barometer.cpp"
  "$S/lib/sensor_calibration/DifferentialPressure.cpp" "$S/lib/sensor_calibration/Utilities.cpp"
  "$S/lib/atmosphere/atmosphere.cpp" "$S/lib/gnss/gnss_checks.cpp" "$S/lib/failure_injection/FailureInjection.cpp"
  "$S/lib/conversion/rotation.cpp" "$S/lib/geo/geo.cpp" "$S/lib/airspeed/airspeed.cpp"
  "$PX4_ROOT/platforms/common/module_params.cpp" "$PX4_ROOT/platforms/common/module_base.cpp" "$HERE/sensref.cpp"
)

build() {
  local name="$1"; shift
  local obj="$OUT/obj_$name"
  mkdir -p "$obj"
  local objs=()
  for f in "${SRCS[@]}"; do
    local o="$obj/$(basename "$f").o"
    clang++ -std=gnu++17 "$@" "${INC[@]}" "${DEFS[@]}" -w -c "$f" -o "$o" &
    objs+=("$o")
  done
  wait
  local extra=()
  if [ "$name" = crlibm ]; then
    clang++ -std=gnu++17 -O2 -c "$HERE/../ekf/crlibm.cpp" -o "$obj/crlibm.o"
    extra+=("$obj/crlibm.o")
  fi
  clang++ "$@" "${objs[@]}" "${extra[@]}" "$B/msg/libuorb_msgs.a" -Wl,-dead_strip -o "$OUT/sensref_$name"
}

for f in "${FLAVORS[@]}"; do
  case "$f" in
    crlibm) build crlibm -O2 -ffp-contract=off ;;
    px4) build px4 -O2 -fno-signed-zeros -fno-trapping-math -freciprocal-math -fno-math-errno ;;
    *) echo "unknown flavor $f" >&2; exit 1 ;;
  esac
done
