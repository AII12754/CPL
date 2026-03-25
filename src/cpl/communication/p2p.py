"""Peer-to-peer discovery and announcement.

Workers announce themselves via UDP broadcast or to known bootstrap peers.
The master discovers available workers without manual configuration.

Protocol:

1. Each worker periodically sends an ``ANNOUNCE`` datagram containing its
   gRPC address, stage ID, and device info.
2. The master (or any node) listens for announcements and maintains a live
   peer table.
3. Bootstrap peers are used for initial discovery in environments where
   broadcast is unavailable (e.g., across subnets).
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from cpl.config import P2PConfig

logger = logging.getLogger(__name__)

_MAGIC = b"CPL-P2P-V1"
_MAX_DGRAM = 1024


@dataclass
class PeerInfo:
    """Describes a discovered peer."""

    address: str          # host:port for gRPC
    stage_id: int
    device: str = "cpu"
    last_seen: float = field(default_factory=time.monotonic)

    @property
    def is_stale(self) -> bool:
        return (time.monotonic() - self.last_seen) > 30.0


class PeerAnnouncer:
    """Periodically announces this node's presence via UDP."""

    def __init__(
        self,
        config: P2PConfig,
        grpc_address: str,
        stage_id: int,
        device: str = "cpu",
    ) -> None:
        self._config = config
        self._grpc_address = grpc_address
        self._stage_id = stage_id
        self._device = device
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True, name="p2p-announcer")
        self._thread.start()
        logger.info("P2P announcer started on port %d", self._config.discovery_port)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    def _loop(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.settimeout(1.0)

        payload = self._build_payload()

        while not self._stop.is_set():
            try:
                # Broadcast on LAN
                sock.sendto(payload, ("<broadcast>", self._config.discovery_port))

                # Also send to bootstrap peers
                for peer in self._config.bootstrap_peers:
                    host, port = _parse_host_port(peer, self._config.discovery_port)
                    sock.sendto(payload, (host, port))
            except OSError as e:
                logger.debug("Announce send error: %s", e)

            self._stop.wait(self._config.announce_interval)

        sock.close()

    def _build_payload(self) -> bytes:
        data = json.dumps({
            "addr": self._grpc_address,
            "stage": self._stage_id,
            "device": self._device,
        }).encode("utf-8")
        return _MAGIC + data


class PeerDiscoveryListener:
    """Listens for peer announcements and maintains a live peer table."""

    def __init__(self, config: P2PConfig) -> None:
        self._config = config
        self._peers: Dict[str, PeerInfo] = {}  # addr -> PeerInfo
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True, name="p2p-listener")
        self._thread.start()
        logger.info("P2P discovery listener started on port %d", self._config.discovery_port)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    def get_peers(self) -> List[PeerInfo]:
        """Return a list of currently known (non-stale) peers."""
        with self._lock:
            now = time.monotonic()
            alive = []
            stale_keys = []
            for key, peer in self._peers.items():
                if (now - peer.last_seen) > 30.0:
                    stale_keys.append(key)
                else:
                    alive.append(peer)
            for k in stale_keys:
                del self._peers[k]
            return alive

    def get_peers_by_stage(self) -> Dict[int, List[PeerInfo]]:
        """Return peers grouped by stage ID."""
        result: Dict[int, List[PeerInfo]] = {}
        for peer in self.get_peers():
            result.setdefault(peer.stage_id, []).append(peer)
        return result

    def _loop(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        except AttributeError:
            pass
        sock.bind(("0.0.0.0", self._config.discovery_port))
        sock.settimeout(1.0)

        while not self._stop.is_set():
            try:
                data, _addr = sock.recvfrom(_MAX_DGRAM)
                self._handle_announce(data)
            except socket.timeout:
                continue
            except OSError:
                if not self._stop.is_set():
                    logger.debug("P2P listener socket error", exc_info=True)

        sock.close()

    def _handle_announce(self, data: bytes) -> None:
        if not data.startswith(_MAGIC):
            return
        try:
            payload = json.loads(data[len(_MAGIC):].decode("utf-8"))
            addr = payload["addr"]
            stage_id = payload.get("stage", 0)
            device = payload.get("device", "cpu")

            peer = PeerInfo(address=addr, stage_id=stage_id, device=device)
            with self._lock:
                self._peers[addr] = peer
        except (json.JSONDecodeError, KeyError) as e:
            logger.debug("Invalid P2P announce: %s", e)

    @property
    def peer_count(self) -> int:
        with self._lock:
            return len(self._peers)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _parse_host_port(addr: str, default_port: int) -> tuple:
    if ":" in addr:
        host, port_str = addr.rsplit(":", 1)
        return host, int(port_str)
    return addr, default_port
