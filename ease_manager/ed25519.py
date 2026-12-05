"""Pure-Python Ed25519 signatures (RFC 8032 §5.1), standard library only.

Follows the RFC 8032 §6 reference algorithm: Python integers for field arithmetic, SHA-512 from
hashlib, points in extended homogeneous coordinates. It signs and verifies release manifests
(a few kilobytes, once per install or update), so speed is not a concern. It is not constant-time:
signing runs only on Kerun's Mac with the release key, and verifying uses only public data.

    seed, public = generate_keypair()
    signature = sign(seed, message)          # 64 bytes
    verify(public, message, signature)       # True / False, never raises
"""

import hashlib
import os

__all__ = ["generate_keypair", "public_key", "sign", "verify"]

_P = 2**255 - 19                                                    # field prime
_L = 2**252 + 27742317777372353535851937790883648493               # group order
_D = -121665 * pow(121666, _P - 2, _P) % _P                        # curve constant d
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)                               # sqrt(-1) mod p


def _inv(x: int) -> int:
    return pow(x, _P - 2, _P)


def _sha512_int(data: bytes) -> int:
    return int.from_bytes(hashlib.sha512(data).digest(), "little")


def _add(P: tuple, Q: tuple) -> tuple:
    """Point addition in extended coordinates (X, Y, Z, T), x = X/Z, y = Y/Z, x*y = T/Z."""
    A = (P[1] - P[0]) * (Q[1] - Q[0]) % _P
    B = (P[1] + P[0]) * (Q[1] + Q[0]) % _P
    C = 2 * P[3] * Q[3] * _D % _P
    D = 2 * P[2] * Q[2] % _P
    E, F, G, H = B - A, D - C, D + C, B + A
    return (E * F % _P, G * H % _P, F * G % _P, E * H % _P)


def _mul(s: int, P: tuple) -> tuple:
    Q = (0, 1, 1, 0)                                                # neutral element
    while s > 0:
        if s & 1:
            Q = _add(Q, P)
        P = _add(P, P)
        s >>= 1
    return Q


def _equal(P: tuple, Q: tuple) -> bool:
    return ((P[0] * Q[2] - Q[0] * P[2]) % _P == 0
            and (P[1] * Q[2] - Q[1] * P[2]) % _P == 0)


def _small_order(P: tuple) -> bool:
    """True for the 8 low-order points (weak keys / forgeable R), as libsodium rejects them."""
    Q = _mul(8, P)
    return Q[0] % _P == 0 and (Q[1] - Q[2]) % _P == 0


def _recover_x(y: int, sign: int) -> int | None:
    if y >= _P:
        return None
    x2 = (y * y - 1) * _inv(_D * y * y + 1) % _P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = x * _SQRT_M1 % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


_GY = 4 * _inv(5) % _P
_GX = _recover_x(_GY, 0)
_G = (_GX, _GY, 1, _GX * _GY % _P)                                  # base point


def _compress(P: tuple) -> bytes:
    zinv = _inv(P[2])
    x, y = P[0] * zinv % _P, P[1] * zinv % _P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def _decompress(data: bytes) -> tuple | None:
    y = int.from_bytes(data, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, x * y % _P)


def _expand(seed: bytes) -> tuple[int, bytes]:
    if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
        raise ValueError("an Ed25519 private key (seed) is exactly 32 bytes")
    h = hashlib.sha512(bytes(seed)).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8                                             # clamp
    a |= 1 << 254
    return a, h[32:]


def public_key(seed: bytes) -> bytes:
    """32-byte public key for a 32-byte seed (private key)."""
    a, _ = _expand(seed)
    return _compress(_mul(a, _G))


def generate_keypair() -> tuple[bytes, bytes]:
    """(32-byte seed, 32-byte public key) from the operating system's random source."""
    seed = os.urandom(32)
    return seed, public_key(seed)


def sign(seed: bytes, message: bytes) -> bytes:
    """64-byte Ed25519 signature of `message` (deterministic, RFC 8032 §5.1.6)."""
    a, prefix = _expand(seed)
    message = bytes(message)
    A = _compress(_mul(a, _G))
    r = _sha512_int(prefix + message) % _L
    R = _compress(_mul(r, _G))
    h = _sha512_int(R + A + message) % _L
    s = (r + h * a) % _L
    return R + s.to_bytes(32, "little")


def verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """True only for a valid signature; any malformed input gives False (never raises)."""
    try:
        if not all(isinstance(v, (bytes, bytearray)) for v in (public_key, message, signature)):
            return False
        if len(public_key) != 32 or len(signature) != 64:
            return False
        public_key, message, signature = bytes(public_key), bytes(message), bytes(signature)
        A = _decompress(public_key)
        if A is None or _small_order(A):
            return False
        R = _decompress(signature[:32])
        if R is None or _small_order(R):
            return False
        s = int.from_bytes(signature[32:], "little")
        if s >= _L:                                                 # non-canonical S
            return False
        h = _sha512_int(signature[:32] + public_key + message) % _L
        return _equal(_mul(s, _G), _add(R, _mul(h, A)))
    except Exception:                                               # noqa: BLE001 — contract: never raise
        return False
