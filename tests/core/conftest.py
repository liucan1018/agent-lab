import pytest


@pytest.fixture
def anyio_backend():
    # 项目内核基于 asyncio，避免 anyio 自动尝试其他后端。
    return "asyncio"
