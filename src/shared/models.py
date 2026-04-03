from typing import Any
from langchain_core.language_models.chat_models import BaseChatModel


from .config import settings, ModelProvider, validate_config


def get_llm(
        model_name: str | None = None,
        temperature: float | None = None,
        **kwargs: Any
) -> BaseChatModel:
    """
    Get an LLM instance based on configuration.

    Args:
        model_name: Override the default model name
        temperature: Override the default temperature
        **kwargs: Additional provider-specific arguments

    Returns:
        Initialized LLM instance

    Raises:
        ValueError: If provider is not configured correctly
        ImportError: If required provider package is not installed
    """

    # Use provided values or fall back to settings
    model_name = model_name or settings.model_name
    temperature = temperature if temperature is not None else settings.temperature

    # Validate Configuration
    validate_config()

    provider = settings.model_provider

    if provider == ModelProvider.OLLAMA:
        return _get_ollama_llm(model_name, temperature, **kwargs)
    elif provider == ModelProvider.OPENAI:
        return __get_openai_llm(model_name, temperature, **kwargs)
    elif provider == ModelProvider.ANTHROPIC:
        return __get_anthropic_llm(model_name, temperature, **kwargs)
    elif provider == ModelProvider.GOOGLE:
        return _get_google_llm(model_name, temperature, **kwargs)
    else:
        raise ValueError(f"Unsupported provider: {provider}")



def _get_ollama_llm(model_name: str, temperature: float, **kwargs) -> BaseChatModel:
    """ Initialize Ollama LLM."""

    try:
        from langchain_ollama import ChatOllama
    except ImportError:
        raise ImportError(
            "langchain-ollama not installed.",
            "Run: poetry add langchain-ollama"
        )

    return ChatOllama(
        model = model_name,
        temperature = temperature,
        **kwargs
    )


def _get_openai_llm(model_name: str, temperature: float, **kwargs) -> BaseChatModel:
    """ Initialize OpenAI LLM."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        raise ImportError(
            "langchain-openai not installed.",
            "Run: poetry add langchain-openai"
        )
    return ChatOpenAI(
        model = model_name,
        temperature = temperature,
        api_key=settings.openai_api_key,
        **kwargs
    )

def _get_anthropic_llm(model_name: str, temperature: float, **kwargs) -> BaseChatModel:
    """ Initialize Anthropic LLM."""
    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError:
        raise ImportError(
            "langchain-anthropic not installed.",
            "Run: poetry add langchain-anthropic"
        )
    return ChatAnthropic(
        model = model_name,
        temperature = temperature,
        api_key=settings.anthropic_api_key,
        **kwargs
    )


def _get_google_llm(model_name: str, temperature: float, **kwargs) -> BaseChatModel:
    """ Initialize Google LLM."""
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

    except ImportError:
        raise ImportError(
            "langchain-google-genai not installed.",
            "Run: poetry add langchain-google-genai"
        )

    return ChatGoogleGenerativeAI(
        model = model_name,
        temperature = temperature,
        google_api_key=settings.google_api_key,
        **kwargs
    )


def print_model_info() -> None:
    """Print information about the currently configured model."""
    print("🤖 LLM Configuration")
    print("=" * 60)
    print(f"Provider: {settings.model_provider.value}")
    print(f"Model: {settings.model_name}")
    print(f"Temperature: {settings.temperature}")

    if settings.model_provider == ModelProvider.OLLAMA:
        print("\n💡 Using local Ollama - free and private!")
        print("   Make sure Ollama is running: ollama serve")
    else:
        print(f"\n💡 Using cloud API: {settings.model_provider.value}")
        print("   API calls will be charged to your account")

    print("=" * 60)


if __name__ == "__main__":
    print_model_info()

    try:
        llm = get_llm()
        print("\n✅ LLM initialized successfully!")
        print(f"   Type: {type(llm).__name__}")

        # Test a simple call
        print("\n🧪 Testing LLM...")
        from langchain_core.messages import HumanMessage

        response = llm.invoke([HumanMessage(content="Say 'Hello from LangGraph!'")])
        print(f"   Response: {response.content}")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nTroubleshooting:")
        print("1. Check your .env file has the correct API keys")
        print("2. If using Ollama, run: ollama serve")
        print("3. If using APIs, verify your API key is valid")