// EkfTap: an Ekf that records every input call to a tape. The sensor simulator is compiled with
// TAP_RENAME so its `Ekf` is this class; ekfref.cpp replays tapes through a plain Ekf.
#pragma once

#include "EKF/ekf.h"
#include <cstdio>

void tape_imu(const imuSample &s);
void tape_mag(const magSample &s);
void tape_baro(const baroSample &s);
void tape_gps(const gnssSample &s, bool armed, bool in_air, bool at_rest);
void tape_airspeed(const airspeedSample &s);
void tape_range(const estimator::sensor::rangeSample &s);
void tape_range_limits(float min_distance, float max_distance);
void tape_flow(const flowSample &s, uint8_t instance);
void tape_flow_config(uint8_t instance, float max_rate, float min_distance, float max_distance, const matrix::Vector3f &pos);
void tape_flag(const char *name, bool value);
void tape_unsupported(const char *what);
void tape_update(Ekf &e, bool ok);
void tape_after_imu(Ekf &e);
// external vision, GNSS yaw, auxiliary velocity, air density and external resets
void tape_vision(const extVisionSample &s);
void tape_gnss_yaw(const gnssYawSample &s);
void tape_auxvel(const auxVelSample &s);
void tape_air_density(float rho);
void tape_ext_gpos(double lat, double lon, float alt, float eph, float epv, uint64_t t);
void tape_ext_heading(float heading, float acc);

class EkfTap
{
public:
	Ekf e;

	void setIMUData(const imuSample &s) { tape_imu(s); e.setIMUData(s); tape_after_imu(e); }
	void setMagData(const magSample &s) { tape_mag(s); e.setMagData(s); }
	void setBaroData(const baroSample &s) { tape_baro(s); e.setBaroData(s); }
	void setGpsData(const gnssSample &s)
	{
		const auto &f = e.control_status_flags();
		tape_gps(s, f.armed, f.in_air, f.vehicle_at_rest);
		e.setGpsData(s);
	}
	void setAirspeedData(const airspeedSample &s) { tape_airspeed(s); e.setAirspeedData(s); }
	float rng_limits[2] {NAN, NAN};
	float flow_config[2][6] {{1.f, 0.f, 10.f, 0.f, 0.f, 0.f}, {1.f, 0.f, 10.f, 0.f, 0.f, 0.f}};

	void setRangeData(const estimator::sensor::rangeSample &s) { tape_range(s); e.setRangeData(s); }
	void set_rangefinder_limits(float a, float b)
	{
		if (a != rng_limits[0] || b != rng_limits[1]) {
			rng_limits[0] = a;
			rng_limits[1] = b;
			tape_range_limits(a, b);
		}
		e.set_rangefinder_limits(a, b);
	}
	void setOpticalFlowData(const flowSample &s, uint8_t i = 0) { tape_flow(s, i); e.setOpticalFlowData(s, i); }
	void set_flow_limits(uint8_t i, float max_rate, float min_distance, float max_distance)
	{
		float *c = flow_config[i];
		c[0] = max_rate;
		c[1] = min_distance;
		c[2] = max_distance;
		tape_flow_config(i, c[0], c[1], c[2], matrix::Vector3f(c[3], c[4], c[5]));
		e.flowSource(i).setLimits(max_rate, min_distance, max_distance);
	}
	void set_flow_position(uint8_t i, const matrix::Vector3f &pos)
	{
		float *c = flow_config[i];
		c[3] = pos(0);
		c[4] = pos(1);
		c[5] = pos(2);
		tape_flow_config(i, c[0], c[1], c[2], pos);
		e.flowSource(i).setPositionBody(pos);
	}
	void setExtVisionData(const extVisionSample &s) { tape_vision(s); e.setExtVisionData(s); }
	void setGnssYawData(const gnssYawSample &s) { tape_gnss_yaw(s); e.setGnssYawData(s); }
	void setAuxVelData(const auxVelSample &s) { tape_auxvel(s); e.setAuxVelData(s); }
	void set_air_density(float rho) { tape_air_density(rho); e.set_air_density(rho); }
	bool resetGlobalPosToExternalObservation(double lat, double lon, float alt, float eph, float epv, uint64_t t)
	{
		tape_ext_gpos(lat, lon, alt, eph, epv, t);
		return e.resetGlobalPosToExternalObservation(lat, lon, alt, eph, epv, t);
	}
	void resetHeadingToExternalObservation(float heading, float acc)
	{
		tape_ext_heading(heading, acc);
		e.resetHeadingToExternalObservation(heading, acc);
	}
	void set_in_air_status(bool v) { tape_flag("in_air", v); e.set_in_air_status(v); }
	void set_vehicle_at_rest(bool v) { tape_flag("at_rest", v); e.set_vehicle_at_rest(v); }
	void set_is_fixed_wing(bool v) { tape_flag("fixed_wing", v); e.set_is_fixed_wing(v); }
	void set_in_transition(bool v) { tape_flag("in_transition", v); e.set_in_transition(v); }
	void set_gnss_yaw_reset_wait(uint32_t us) { e.set_gnss_yaw_reset_wait(us); }
	bool update() { bool ok = e.update(); tape_update(e, ok); return ok; }

	const decltype(filter_control_status_u::flags) &control_status_flags() const { return e.control_status_flags(); }
	const MapProjection &global_origin() const { return e.global_origin(); }
	parameters *getParamHandle() { return e.getParamHandle(); }
	FusionControl *getFusionControlHandle() { return e.getFusionControlHandle(); }
	const matrix::Quatf &getQuaternion() const { return e.getQuaternion(); }
	const uint64_t &time_delayed_us() const { return e.time_delayed_us(); }
	OpticalFlowSource &flowSource(uint8_t i) { return e.flowSource(i); }
	auto state() const { return e.state(); }
	auto covariances_diagonal() const { return e.covariances_diagonal(); }
	void get_quat_reset(float *dq, uint8_t *counter) const { e.get_quat_reset(dq, counter); }
};

#if defined(TAP_RENAME)
#define Ekf EkfTap
#endif
