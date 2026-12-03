# Reaches `qual_ros` by a different spelling than the tests do.
import qual_ros

pub fn relayed_time(sec: int) -> any { return qual_ros.Time(sec) }
