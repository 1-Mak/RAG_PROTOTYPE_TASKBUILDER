from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    anthropic_api_key: str
    chroma_persist_dir: str = "./chroma_db"
    embedding_model: str = "BAAI/bge-m3"
    llm_model: str = "claude-sonnet-4-20250514"
    top_k: int = 5
    max_example_tokens: int = 6000

    class Config:
        env_file = ".env"


settings = Settings()
