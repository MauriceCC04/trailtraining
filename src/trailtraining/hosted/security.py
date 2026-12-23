"""Passwords, random tokens and encryption of the Intervals.icu credentials."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import os
import secrets

from argon2 import PasswordHasher
from argon2.exceptions import Argon2Error, InvalidHashError
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from trailtraining.util.errors import ConfigError

_HASHER = PasswordHasher()  # argon2id
_NONCE_BYTES = 12


def hash_password(password: str) -> str:
    return _HASHER.hash(password)


# Checked when an email is unknown, so the answer takes as long as for a real account.
_NOBODY = hash_password(secrets.token_urlsafe(24))


def password_matches(stored: str | None, password: str) -> bool:
    try:
        return _HASHER.verify(stored or _NOBODY, password) and stored is not None
    except (Argon2Error, InvalidHashError):
        return False


def new_token() -> str:
    return secrets.token_urlsafe(32)


def token_hash(token: str) -> bytes:
    """Tokens are random and long, so a plain hash is enough to store them safely."""
    return hashlib.sha256(token.encode()).digest()


def new_encryption_key(name: str) -> str:
    return f"{name}:{base64.b64encode(AESGCM.generate_key(256)).decode()}"


class KeyRing:
    """AES-256-GCM. ENCRYPTION_KEYS is "name:base64,name:base64"; the first one encrypts.

    To change keys, put a new one in front, run `admin reencrypt`, then remove the old one.
    Each value is bound to its owner (``context``), so it can't be moved to another account.
    """

    def __init__(self, spec: str) -> None:
        self._keys: dict[str, bytes] = {}
        for part in filter(None, (p.strip() for p in spec.split(","))):
            name, _, encoded = part.partition(":")
            try:
                key = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError):
                key = b""
            if not 1 <= len(name.encode()) <= 32 or len(key) != 32 or name in self._keys:
                raise ConfigError(
                    message="ENCRYPTION_KEYS isn't valid.",
                    hint="Make a key with `python -m trailtraining.hosted.admin new-key`.",
                )
            self._keys[name] = key
        if not self._keys:
            raise ConfigError(message="ENCRYPTION_KEYS is empty.")
        self._primary = next(iter(self._keys))

    def encrypt(self, text: str, *, context: str) -> bytes:
        name = self._primary.encode()
        nonce = os.urandom(_NONCE_BYTES)
        sealed = AESGCM(self._keys[self._primary]).encrypt(nonce, text.encode(), context.encode())
        return bytes([len(name)]) + name + nonce + sealed

    def decrypt(self, blob: bytes, *, context: str) -> str:
        size = blob[0] if blob else 0
        key = self._keys.get(blob[1 : 1 + size].decode(errors="replace"))
        nonce, sealed = blob[1 + size : 13 + size], blob[13 + size :]
        if key is None:
            raise ConfigError(message="A stored credential uses a key missing in ENCRYPTION_KEYS.")
        try:
            return AESGCM(key).decrypt(nonce, sealed, context.encode()).decode()
        except (InvalidTag, ValueError) as err:
            raise ConfigError(message="A stored credential couldn't be decrypted.") from err

    def fingerprint(self, text: str) -> bytes:
        """A keyed hash, for counting attempts without storing the email or IP address."""
        return hmac.new(self._keys[self._primary], b"attempt:" + text.encode(), "sha256").digest()
