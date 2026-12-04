// Link stubs for the uORB publication that GainCompression3d's constructor and update reference: fwctl never uses
// GainCompression3d (the driver composes three GainCompression objects as PX4 does), these only satisfy the linker.
#include <cstdint>
#include <uORB/Publication.hpp>
#include <uORB/topics/gain_compression.h>

namespace uORB
{
bool PublicationBase::advertise() { return true; }
}

