import os
from enum import Enum
from typing import Optional

from dotenv import load_dotenv
from pydantic_settings import BaseSettings




load_dotenv()


class ModelProvider(str, Enum):
    OLLAMA = 'ollama'
    OPENAI = 'openai'
    ANTHROPIC = 'anthropic'
    GOOGLE = 'google'

class Settings(BaseSettings):
    model_provider: ModelProvider = ModelProvider.OLLAMA
    model_name: str = 'llama3.2'
    temperature: float = 0.7


    anthropic_api_key: Optional[str] = None
    google_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None

    tavily_api_key: Optional[str] = None
    langsmith_api_key: Optional[str] = None

    verbose:bool = True
    max_iterations: int = 10

    class Config:
        env_file = '.env'
        case_sensitive = False


settings = Settings()


def get_settings() -> Settings:
    return settings


def validate_config() -> None:

    provider = settings.model_provider

    if provider == ModelProvider.OPENAI and not settings.openai_api_key:
        raise ValueError(
            "OPENAI_API_KEY not found in environment",
            "Please add it to your .env file or switch to a different provider"
        )
    if provider == ModelProvider.ANTHROPIC and not settings.anthropic_api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY not found in environment",
            "Please add it to your .env file or switch to a different provider"
        )
    if provider == ModelProvider.GOOGLE and not settings.google_api_key:
        raise ValueError(
            "GOOGLE_API_KEY not found in environment",
            "Please add it to your .env file or switch to a different provider"
        )

    if __name__ == "__main__":
        print("🔧 Configuration Test")
        print("=" * 60)
        print(f"Model Provider: {settings.model_provider}")
        print(f"Model Name: {settings.model_name}")
        print(f"Temperature: {settings.temperature}")
        print(f"Verbose: {settings.verbose}")
        print("=" * 60)

        try:
            validate_config()
            print("✅ Configuration is valid")
        except ValueError as e:
            print(f"❌ Configuration error: {e}")