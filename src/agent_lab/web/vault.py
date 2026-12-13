"""Windows 用户级 DPAPI。其他平台只提供环境变量与进程内凭据。"""

import base64
import ctypes
import sys
from ctypes import wintypes

from pydantic import SecretStr

AVAILABLE = sys.platform == "win32"


class _Blob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.c_void_p)]


def _transform(value: bytes, binding: bytes, *, encrypt: bool) -> bytes:
    if not AVAILABLE:
        raise OSError("系统凭据保护不可用")
    api = ctypes.windll.crypt32
    fn = api.CryptProtectData if encrypt else api.CryptUnprotectData
    data = ctypes.create_string_buffer(value)
    salt = ctypes.create_string_buffer(binding)
    source = _Blob(len(value), ctypes.addressof(data))
    entropy = _Blob(len(binding), ctypes.addressof(salt))
    output = _Blob()
    if not fn(ctypes.byref(source), None, ctypes.byref(entropy), None, None, 1, ctypes.byref(output)):
        raise OSError("系统凭据保护失败")
    try:
        return ctypes.string_at(output.data, output.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(output.data))


def protect(key: SecretStr, binding: str) -> str:
    raw = _transform(key.get_secret_value().encode(), binding.encode(), encrypt=True)
    return base64.b64encode(raw).decode()


def recover(ciphertext: str, binding: str) -> SecretStr:
    raw = _transform(base64.b64decode(ciphertext), binding.encode(), encrypt=False)
    return SecretStr(raw.decode())
