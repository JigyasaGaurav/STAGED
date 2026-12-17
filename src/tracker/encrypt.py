"""Password-protected copy of the tracker page for public static hosting (e.g. GitHub Pages).

The whole page is encrypted with AES-256-GCM under a key derived from the password with
PBKDF2-SHA256. The output HTML holds only salt, iv, iteration count and ciphertext, plus a small
unlock form that decrypts in the browser (Web Crypto) and replaces the document. Without the
password the content is unreadable; the file's existence and size are visible.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

TEMPLATE = (Path(__file__).parent / "assets" / "unlock.html").read_text()


def encrypt_page(html: str, password: str, iterations: int = 600_000) -> str:
    """Return a standalone HTML page that decrypts `html` in the browser given `password`."""
    if len(password) < 12:
        raise ValueError("use a password of at least 12 characters")
    salt, iv = os.urandom(16), os.urandom(12)
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=iterations)
    key = kdf.derive(password.encode())
    ct = AESGCM(key).encrypt(iv, html.encode(), None)
    enc = lambda x: base64.b64encode(x).decode()  # noqa: E731
    return (
        TEMPLATE.replace("__SALT__", enc(salt))
        .replace("__IV__", enc(iv))
        .replace("__ITER__", str(iterations))
        .replace("__CT__", enc(ct))
    )


def decrypt_page(page: str, password: str) -> str:
    """Inverse of encrypt_page (used by tests to check round trips)."""
    import re

    def field(name: str) -> str:
        m = re.search(name + r':"([^"]*)"', page)
        if m is None:
            raise ValueError(f"missing {name}")
        return m.group(1)

    m = re.search(r"iter:(\d+)", page)
    if m is None:
        raise ValueError("missing iter")
    salt, iv, ct = (base64.b64decode(field(k)) for k in ("salt", "iv", "ct"))
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=int(m.group(1)))
    return AESGCM(kdf.derive(password.encode())).decrypt(iv, ct, None).decode()


def write_encrypted(src: Path, dst: Path, password: str, iterations: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(encrypt_page(src.read_text(), password, iterations))
