from typing import Optional, Any, List
from langchain_openai import ChatOpenAI
import os
from context_engineering.config import (
    PROVIDER,
    CHAT_MODEL,
    OPENROUTER_BASE_URL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    LLM_STREAMING,
    get_api_key,
    get_chat_model
)




def get_chat_llm(
    model: Optional[str]=None,
    provider: Optional[str] = None,
    tier: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    streaming: Optional[bool] = None,
    **kwargs: Any
)-> ChatOpenAI:
    use_provider = provider or PROVIDER

    if model:
        use_model = model
    elif tier:
        use_model = get_chat_model(provider=use_provider, tier=tier)
    else:
        use_model = CHAT_MODEL
    
    api_key = get_api_key(use_provider)

    if not api_key:
        api_key = os.getenv("GOOGLE_API_KEY")

    use_temperature = temperature if temperature is not None else LLM_TEMPERATURE
    use_max_tokens = max_tokens if max_tokens is not None else LLM_MAX_TOKENS
    use_streaming = streaming if streaming is not None else LLM_STREAMING


    if use_provider == "openrouter":
        return ChatOpenAI(
            model=use_model,
            openai_api_base=OPENROUTER_BASE_URL,
            openai_api_key=api_key,
            temperature=use_temperature,
            max_tokens=use_max_tokens,
            streaming=use_streaming,
            **kwargs
        )

def get_reasoning_llm(**kwargs: Any)-> ChatOpenAI:
    """ Get a reasoning-optimized LLM """
    return get_chat_llm(tier="reason", **kwargs)

def get_strong_llm(**kwargs: Any)-> ChatOpenAI:
    """ Get a strong-optimized LLM """
    return get_chat_llm(tier="strong", **kwargs)

def list_available_models()-> List[str]:
    """ List available models from config """
    from context_engineering.config import get_all_models
    return get_all_models()


