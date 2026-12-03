"""允许通过 `python -m agent_lab` 启动编码助手。"""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
