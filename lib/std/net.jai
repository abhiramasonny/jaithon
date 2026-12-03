#: Sockets for robots: UDP, TCP, multicast, address resolution and a poller.
#:
#: Everything is IPv4 or IPv6, payloads are `bytes`, and timeouts are seconds
#: as a `float` (`null` waits forever, `0.0` polls). Failures raise a subclass
#: of `OSError` carrying the C `errno`: `WouldBlockError`, `TimeoutError`,
#: `ConnectionError`, `AddressError`, else `NetError`. The `try_` variants
#: return `null` instead when there is simply nothing yet.
#:
#: A blocking call blocks the whole isolate, so a node that must stay
#: responsive waits through a `Poller` with a timeout instead.
#:
#: ```
#: let sock = UdpSocket()
#: sock.bind("127.0.0.1", 0)
#: sock.send_to(bytes("ping"), "127.0.0.1", sock.local_addr()[1])
#: sock.recv(16, 1.0).len()         # 4
#: sock.close()
#: ```
from std.net.errors import AddressError, ConnectionError, NetError, TimeoutError, WouldBlockError
from std.net.poller import FAULT, HUP, READABLE, WRITABLE, Poller
from std.net.socket import DATAGRAM, STREAM, Socket, resolve
from std.net.tcp import TcpListener, TcpStream
from std.net.udp import UdpSocket

export { AddressError, ConnectionError, NetError, TimeoutError, WouldBlockError }
export { FAULT, HUP, READABLE, WRITABLE, Poller }
export { DATAGRAM, STREAM, Socket, resolve }
export { TcpListener, TcpStream }
export { UdpSocket }
