"""Identify OS-assigned test server ports within one observation."""

import re
import socket
from weakref import ref


_URL = re.compile(r"(?<![\w+.-])https?://(127\.0\.0\.1|\[::1\]):([1-9][0-9]{0,4})(?=/)")
_HOSTS = ("127.0.0.1", "::1")


class LoopbackPorts:
    """A bind audit event precedes the syscall. Confirm the assigned endpoint at connect time."""

    def __init__(self):
        self.binds = []
        self.listeners = {}

    def observe(self, event, args):
        if event not in ("socket.bind", "socket.connect") or len(args) != 2:
            return
        sock, address = args
        if not (type(address) is tuple and len(address) >= 2 and type(address[0]) is str
                and address[0] in _HOSTS and type(address[1]) is int):
            return
        host, port = address[:2]
        if event == "socket.bind":
            if port == 0 and len(self.binds) < 128 and type(sock) is socket.socket:
                try:
                    if sock.getsockname()[1] == 0:
                        self.binds.append(ref(sock))
                except (OSError, IndexError):
                    pass
            return
        if not port:
            return
        for index, bound in enumerate(self.binds):
            server = bound()
            if server is None:
                continue
            try:
                if server.type == socket.SOCK_STREAM and server.getsockname()[:2] == (host, port):
                    key = (host, port)
                    if self.listeners.setdefault(key, index) != index:
                        self.listeners[key] = None  # port reused by another listener
            except OSError:
                continue

    def diagnostic(self, message):
        """Preserve every byte outside confirmed URL ports, including host and path."""
        parts = []
        start = 0
        for match in _URL.finditer(message):
            key = (match[1].strip("[]"), int(match[2]))
            index = self.listeners.get(key)
            if index is not None:
                parts.extend((message[start:match.start(2)], index))
                start = match.end(2)
        if parts:
            return (*parts, message[start:])
        return None


ports = LoopbackPorts()
