import logging
import os
import warnings
import time
from pathlib import Path
from typing import List

from tqdm import tqdm

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    QDRANT_COLLECTION,
    QDRANT_URL,
    configure_settings,
)
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
warnings.filterwarnings("ignore", category=UserWarning)

logging.getLogger("pypdf").setLevel(logging.ERROR)
logging.getLogger("pdfplumber").setLevel(logging.ERROR)
logging.getLogger("llama_index").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("urllib3").setLevel(logging.ERROR)

LOG_PATH = Path("logs") / "indexer.log"
DOCUMENTS_DIR = Path("documents")

def setup_logging() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(LOG_PATH, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    logger = logging.getLogger(__name__)
    return logger


def load_documents(logger: logging.Logger) -> List:
    if not DOCUMENTS_DIR.exists():
        raise FileNotFoundError(f"Documents directory not found: {DOCUMENTS_DIR}")
    
    # Сначала получим список файлов
    file_paths = (
        list(Path(DOCUMENTS_DIR).rglob("*.pdf"))
        + list(Path(DOCUMENTS_DIR).rglob("*.txt"))
        + list(Path(DOCUMENTS_DIR).rglob("*.md"))
        + list(Path(DOCUMENTS_DIR).rglob("*.docx"))
    )
    
    if not file_paths:
        raise FileNotFoundError(f"No supported files found in {DOCUMENTS_DIR}")
    
    logger.info("🔍 Found %d files to process", len(file_paths))
    
    # Показываем список файлов
    for fp in file_paths[:5]:
        logger.debug("  - %s", fp.name)
    if len(file_paths) > 5:
        logger.debug("  ... and %d more", len(file_paths) - 5)
    
    logger.info("Reading files from %s", DOCUMENTS_DIR)
    
    reader = SimpleDirectoryReader(
        input_dir=str(DOCUMENTS_DIR),
        recursive=True,
        required_exts=[".pdf", ".txt", ".md", ".docx"],
    )
    
    documents = []
    with tqdm(
        total=len(file_paths),
        desc="Reading files",
        unit="file",
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
    ) as pbar:
        try:
            # SimpleDirectoryReader читает все файлы сразу
            all_docs = reader.load_data()
            documents = all_docs
            # Обновляем прогресс-бар (примерно)
            pbar.update(len(file_paths))
            
        except Exception as e:
            logger.error("Failed to read documents: %s", str(e))
            raise
    
    logger.info("Loaded %d documents from %d files", len(documents), len(file_paths))
    
    if not documents:
        logger.warning("no documents were loaded!")
    
    return documents


def parse_nodes(documents: List, logger: logging.Logger) -> List:
    parser = SimpleNodeParser.from_defaults(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    
    logger.info(
        "Parsing documents into nodes (chunk_size=%d, overlap=%d)",
        CHUNK_SIZE,
        CHUNK_OVERLAP,
    )
    
    nodes = []
    failed_docs = []
    
    with tqdm(
        total=len(documents),
        desc="Parsing chunks",
        unit="doc",
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
    ) as pbar:
        for doc in documents:
            try:
                doc_nodes = parser.get_nodes_from_documents([doc])
                nodes.extend(doc_nodes)
                pbar.update(1)
                pbar.set_postfix({"nodes": len(nodes)})
            except Exception as e:
                doc_name = doc.metadata.get("file_name", "unknown")
                logger.warning("Failed to parse document %s: %s", doc_name, str(e))
                failed_docs.append(doc_name)
                pbar.update(1)
    
    logger.info("Created %d nodes from %d documents", len(nodes), len(documents))
    
    if failed_docs:
        logger.warning(
            "Failed to parse %d documents: %s",
            len(failed_docs),
            ", ".join(failed_docs[:3]) + ("..." if len(failed_docs) > 3 else ""),
        )
    
    if len(nodes) == 0:
        logger.error("No nodes were created from documents!")
        raise ValueError("Document parsing resulted in 0 nodes")
    
    return nodes

def build_index(nodes: List, logger: logging.Logger) -> None:
    logger.info(
        "Connecting to Qdrant at %s (collection=%s)",
        QDRANT_URL,
        QDRANT_COLLECTION,
    )
    
    try:
        client = QdrantClient(url=QDRANT_URL, prefer_grpc=False, timeout=30.0)
        # Проверяем соединение
        health = client.get_collections()
        logger.info("Connected to Qdrant successfully")
    except Exception as e:
        logger.error("Failed to connect to Qdrant: %s", str(e))
        raise
    
    vector_store = QdrantVectorStore(client=client, collection_name=QDRANT_COLLECTION)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    logger.info("Building vectors and uploading to Qdrant")

    
    try:
        start_time = time.time()
        _ = VectorStoreIndex(
            nodes,
            storage_context=storage_context,
            show_progress=True, 
        )
        elapsed = time.time() - start_time
        
        logger.info("Index build complete in %.2f seconds", elapsed)
        logger.info("Total nodes indexed: %d", len(nodes))
    except Exception as e:
        logger.error("Failed to build index: %s", str(e))
        raise


def main() -> None:
    logger = setup_logging()
    
    logger.info("=" * 70)
    logger.info("Starting Document Indexing Pipeline")
    logger.info("=" * 70)
    
    try:
        logger.info("\nConfiguring settings...")
        configure_settings()
        logger.info("Configuration loaded")
        
        # Этап 1: Загрузка документов
        logger.info("\n[1/3] Loading documents...")
        documents = load_documents(logger)
        
        if not documents:
            logger.warning(
                "No documents found",
                DOCUMENTS_DIR,
            )
            return
        
        # Этап 2: Парсинг документов
        logger.info("\n[2/3] Parsing documents into nodes...")
        nodes = parse_nodes(documents, logger)
        
        if not nodes:
            logger.warning("No nodes produced from documents.")
            return
        
        # Этап 3: Индексирование
        logger.info("\n[3/3] Building and uploading index...")
        build_index(nodes, logger)
        
        logger.info("\n" + "=" * 70)
        logger.info("Pipeline completed successfully!")
        logger.info(f"  Documents: {len(documents)} | Nodes: {len(nodes)}")
        logger.info("=" * 70)
        
    except KeyboardInterrupt:
        logger.warning("\nPipeline interrupted by user")
        raise
    except Exception as e:
        logger.error("\nPipeline failed with error: %s", str(e), exc_info=True)
        raise


if __name__ == "__main__":
    main()