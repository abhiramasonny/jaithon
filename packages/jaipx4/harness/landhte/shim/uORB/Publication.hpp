// Harness Publication: publish() writes the harness store (instance 0) and calls its hook.
#pragma once

#include "Subscription.hpp"

namespace uORB
{

template<typename T>
class Publication
{
public:
	Publication(const orb_metadata *meta) : _meta(meta) {}

	bool advertise() { return true; }
	bool advertised() const { return true; }

	bool publish(const T &data)
	{
		harness_publish(_meta, 0, &data, sizeof(T));
		return true;
	}

private:
	const orb_metadata *_meta;
};

template<class T>
class PublicationData : public Publication<T>
{
public:
	PublicationData(const orb_metadata *meta) : Publication<T>(meta) {}
	T &get() { return _data; }
	bool update() { return Publication<T>::publish(_data); }

private:
	T _data{};
};

} // namespace uORB
