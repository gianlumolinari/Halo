"""Downloads over https with every Python.

The list of trusted certificates that a Python finds depends on where it was installed from. With some of them, for example
the one that macOS supplies as a file, the servers of JPL are refused. The list of the package certifi, which comes with
requests, is therefore used in addition to the one of the system.
"""
from __future__ import annotations

import ssl
import urllib.request


def certificates() -> ssl.SSLContext:
    """The certificates of the system together with those of certifi."""
    c = ssl.create_default_context()
    try:
        import certifi
        c.load_verify_locations(certifi.where())
    except (ImportError, OSError):
        pass
    return c


def open_url(request, timeout: float = 60):
    """urllib.request.urlopen with these certificates."""
    return urllib.request.urlopen(request, timeout=timeout, context=certificates())
