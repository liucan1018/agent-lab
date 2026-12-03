from ..provider import Provider
from .deepseek import DeepSeekProvider
from .openai import OpenAIProvider

PROVIDER_REGISTRY: dict[str, type[Provider]] = {
    "openai": OpenAIProvider,
    "deepseek": DeepSeekProvider,
}
