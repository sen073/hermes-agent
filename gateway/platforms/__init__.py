"""
Platform adapters for messaging integrations.

Each adapter handles:
- Receiving messages from a platform
- Sending messages/responses back
- Platform-specific authentication
- Message formatting and media handling
"""

from .base import BasePlatformAdapter, MessageEvent, SendResult
from .qqbot import QQAdapter

try:
    from .yuanbao import YuanbaoAdapter
except Exception:  # pragma: no cover - optional adapter may depend on newer Platform enums during tests
    YuanbaoAdapter = None

__all__ = [
    "BasePlatformAdapter",
    "MessageEvent",
    "SendResult",
    "QQAdapter",
]
if YuanbaoAdapter is not None:
    __all__.append("YuanbaoAdapter")
