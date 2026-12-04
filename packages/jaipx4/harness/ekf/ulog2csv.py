# ULog to the replay CSV of PX4's EKF sensor simulator (the topics and columns of
# src/modules/ekf2/test/sensor_simulator/convertULogToSensorData.py). Run: uv run --with pyulog python ulog2csv.py in.ulg out.csv
import sys

from pyulog import ULog


def rows(ulog, topic, sensor, fields, scale=None):
    d = ulog.get_dataset(topic).data
    scale = scale or {}
    for i, t in enumerate(d["timestamp"]):
        yield int(t), sensor, [float(d[f][i]) * scale.get(f, 1.0) for f in fields]


def main():
    ulog = ULog(sys.argv[1])
    names = {d.name for d in ulog.data_list}
    out = []
    out += rows(
        ulog,
        "sensor_combined",
        "imu",
        [f"accelerometer_m_s2[{i}]" for i in range(3)]
        + [f"gyro_rad[{i}]" for i in range(3)],
    )
    out += rows(
        ulog, "vehicle_magnetometer", "mag", [f"magnetometer_ga[{i}]" for i in range(3)]
    )
    out += rows(ulog, "vehicle_air_data", "baro", ["baro_alt_meter"])
    if "vehicle_gnss" in names:
        f = [
            "receiver.altitude_msl",
            "receiver.latitude",
            "receiver.longitude",
            "receiver.vel_north",
            "receiver.vel_east",
            "receiver.vel_down",
        ]
    else:
        f = [
            "altitude_msl_m",
            "latitude_deg",
            "longitude_deg",
            "vel_n_m_s",
            "vel_e_m_s",
            "vel_d_m_s",
        ]
    out += rows(
        ulog,
        "vehicle_gnss" if "vehicle_gnss" in names else "vehicle_gps_position",
        "gps",
        f,
        {f[1]: 1e7, f[2]: 1e7},
    )
    out += rows(ulog, "vehicle_land_detected", "landed", ["landed"])
    order = {"mag": 0, "airspeed": 1, "imu": 2, "baro": 3, "gps": 4, "landed": 5}
    out.sort(key=lambda r: (r[0], order[r[1]]))
    t0 = out[0][0]
    with open(sys.argv[2], "w") as fh:
        for t, s, v in out:
            fh.write(f"{t - t0 + 4000},{s}," + ",".join(repr(x) for x in v) + "\n")


main()
