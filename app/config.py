"""App settings, read from environment variables or a .env file (see .env.example)."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass
class Settings:
    data_dir: Path
    embedder: str
    st_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    seed_samples: bool
    max_upload_mb: int


def load_settings(**overrides) -> Settings:
    load_dotenv()  # reads .env if it exists; real environment variables win
    env = os.getenv
    values = dict(
        data_dir=Path(env("DATA_DIR", "data")),
        embedder=env("EMBEDDER", "hashing"),
        st_model=env("ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        chunk_size=int(env("CHUNK_SIZE", "800")),
        chunk_overlap=int(env("CHUNK_OVERLAP", "150")),
        top_k=int(env("TOP_K", "4")),
        llm_base_url=env("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
        llm_api_key=env("LLM_API_KEY", ""),
        llm_model=env("LLM_MODEL", "openai/gpt-oss-20b"),
        seed_samples=env("SEED_SAMPLE_DOCS", "true").lower() == "true",
        max_upload_mb=int(env("MAX_UPLOAD_MB", "20")),
    )
    values.update(overrides)
    return Settings(**values)
