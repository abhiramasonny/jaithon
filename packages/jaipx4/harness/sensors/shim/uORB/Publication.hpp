// Harness Publication: advertises instance 0 of the topic on the harness nodes.
#pragma once

#include "SubscriptionCallback.hpp"

namespace uORB
{

class PublicationBase
{
public:
	bool advertised() const { return _node != nullptr; }

	bool advertise()
	{
		if (!_node) {
			_node = harness_create(_orb_id, 0);
			_node->advertised = true;
		}

		return true;
	}

	bool unadvertise() { return true; }
	orb_id_t get_topic() const { return get_orb_meta(_orb_id); }

protected:
	PublicationBase(ORB_ID id) : _orb_id(id) {}

	bool publish(const void *data)
	{
		advertise();
		_node->write(data);
		return true;
	}

	HarnessNode *_node{nullptr};
	const ORB_ID _orb_id;
};

template<typename T>
class Publication : public PublicationBase
{
public:
	Publication(ORB_ID id) : PublicationBase(id) {}
	Publication(const orb_metadata *meta) : PublicationBase(static_cast<ORB_ID>(meta->o_id)) {}
	bool publish(const T &data) { return PublicationBase::publish(&data); }
};

template<class T>
class PublicationData : public Publication<T>
{
public:
	PublicationData(ORB_ID id) : Publication<T>(id) {}
	PublicationData(const orb_metadata *meta) : Publication<T>(meta) {}
	T &get() { return _data; }
	void set(const T &data) { _data = data; }
	bool update() { return Publication<T>::publish(_data); }
	bool update(const T &data)
	{
		_data = data;
		return Publication<T>::publish(_data);
	}

private:
	T _data{};
};

} // namespace uORB
