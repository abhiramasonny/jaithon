// Harness PublicationMulti: advertises the first free instance, as uORB's DeviceMaster does.
#pragma once

#include "Publication.hpp"

namespace uORB
{

class PublicationMultiBase : public PublicationBase
{
public:
	bool advertise()
	{
		if (!_node) {
			for (uint8_t i = 0; i < ORB_MULTI_MAX_INSTANCES; i++) {
				HarnessNode *n = harness_find(_orb_id, i);

				if (!n || !n->advertised) {
					_node = harness_create(_orb_id, i);
					_node->advertised = true;
					break;
				}
			}
		}

		return _node != nullptr;
	}

	int get_instance() { return _node ? _node->instance : -1; }

protected:
	PublicationMultiBase(ORB_ID id) : PublicationBase(id) {}

	bool publish(const void *data)
	{
		if (!advertise()) {
			return false;
		}

		_node->write(data);
		return true;
	}
};

template<typename T>
class PublicationMulti : public PublicationMultiBase
{
public:
	PublicationMulti(ORB_ID id) : PublicationMultiBase(id) {}
	PublicationMulti(const orb_metadata *meta) : PublicationMultiBase(static_cast<ORB_ID>(meta->o_id)) {}
	bool publish(const T &data) { return PublicationMultiBase::publish(&data); }
};

template<typename T>
class PublicationMultiData : public PublicationMulti<T>
{
public:
	PublicationMultiData(ORB_ID id) : PublicationMulti<T>(id) {}
	PublicationMultiData(const orb_metadata *meta) : PublicationMulti<T>(meta) {}
	T &get() { return _data; }
	void set(const T &data) { _data = data; }
	bool update() { return PublicationMulti<T>::publish(_data); }
	bool update(const T &data)
	{
		_data = data;
		return PublicationMulti<T>::publish(_data);
	}

private:
	T _data{};
};

} // namespace uORB
