"""Protect imported API keys for the signed-in Windows user."""

import base64
import ctypes
import os
from ctypes import wintypes


class _Blob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.c_void_p)]


def _windows_data(data: bytes, endpoint: str, *, decrypt: bool) -> bytes:
    if os.name != "nt":
        raise ValueError("此密钥由 Windows 用户账户保护，请在原账户下使用，或配置 api_key_env。")
    entropy = endpoint.rstrip("/").encode("utf-8")
    source = _Blob(len(data), ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p))
    salt = _Blob(len(entropy), ctypes.cast(ctypes.c_char_p(entropy), ctypes.c_void_p))
    result = _Blob()
    library = ctypes.WinDLL("crypt32")
    convert = library.CryptUnprotectData if decrypt else library.CryptProtectData
    convert.argtypes = [ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.POINTER(_Blob), ctypes.c_void_p,
                        ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_Blob)]
    convert.restype = wintypes.BOOL
    # CRYPTPROTECT_UI_FORBIDDEN, current user scope. Bind the key to the configured endpoint.
    if not convert(ctypes.byref(source), None, ctypes.byref(salt), None, None, 1, ctypes.byref(result)):
        raise ValueError("Windows 无法处理此密钥，请检查当前用户与接口地址。")
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(result.data))


def protect_key(key: str, endpoint: str) -> str:
    return base64.b64encode(_windows_data(key.encode(), endpoint, decrypt=False)).decode("ascii")


def unprotect_key(value: str, endpoint: str) -> str:
    try:
        data = base64.b64decode(value, validate=True)
    except ValueError:
        raise ValueError("Windows 密钥数据无效。") from None
    return _windows_data(data, endpoint, decrypt=True).decode("utf-8")
