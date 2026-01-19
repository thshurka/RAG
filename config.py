import os
from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from sentence_transformers import SentenceTransformer
from llama_index.core.embeddings import BaseEmbedding
from typing import List


load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "knowledge_base")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
PHI3_MODEL = os.getenv("PHI3_MODEL", "phi:latest") 
GPT_MODEL = os.getenv("GPT_MODEL", "oss:latest")  
EMBED_MODEL = os.getenv("EMBED_MODEL", "ai-forever/FRIDA")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "768"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "192"))
TOP_K = int(os.getenv("TOP_K", "5"))


class SentenceTransformerEmbedding(BaseEmbedding):
    
    def __init__(self, model_name: str, **kwargs):
        super().__init__(**kwargs)
        object.__setattr__(self, '_model', SentenceTransformer(model_name, trust_remote_code=True))
    
    def _get_query_embedding(self, query: str) -> List[float]:
        return self._model.encode(query).tolist()
    
    def _get_text_embedding(self, text: str) -> List[float]:
        return self._model.encode(text).tolist()
    
    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return [emb.tolist() for emb in self._model.encode(texts)]
    
    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)
    
    async def _aget_text_embedding(self, text: str) -> List[float]:
        return self._get_text_embedding(text)
    
    async def _aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._get_text_embeddings(texts)


def configure_settings() -> None:
    try:
        Settings.embed_model = SentenceTransformerEmbedding(model_name=EMBED_MODEL)
    except Exception as e:
        print(f"Warning: Failed to load {EMBED_MODEL}: {e}")
        print("Using fallback embedding model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        Settings.embed_model = SentenceTransformerEmbedding(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
    
    Settings.llm = Ollama(
        model=GPT_MODEL,
        base_url=OLLAMA_BASE_URL,
        request_timeout=120,
        additional_kwargs={
            "system": "Ты помощник, который отвечает на вопросы. ВАЖНО: Отвечай ТОЛЬКО на русском языке. Всегда форматируй ответы структурированно используя Markdown: списки (- или 1.), подзаголовки (##), выделения (**жирный**)."
        },
    )


def get_phi3_llm() -> Ollama:
    """Return Phi-3 LLM for query transformation."""
    return Ollama(
        model=PHI3_MODEL,
        base_url=OLLAMA_BASE_URL,
        request_timeout=60,
        temperature=0.1,
        additional_kwargs={
            "system": "Ты помощник для улучшения поисковых запросов. Работай с русским языком."
        },
    )
