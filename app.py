import logging
import subprocess
from pathlib import Path
from typing import Tuple

import streamlit as st

from config import (
    GPT_MODEL,
    OLLAMA_BASE_URL,
    QDRANT_COLLECTION,
    QDRANT_URL,
    configure_settings,
    get_phi3_llm,
)

from llama_index.core import VectorStoreIndex, PromptTemplate
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from llama_index.llms.ollama import Ollama

st.set_page_config(page_title="RAG-ассистент для студентов")


def setup_logging() -> None:
    Path("logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler("logs/app.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def check_collection_empty() -> bool:
    """Проверяет, пуста ли коллекция в Qdrant."""
    try:
        client = QdrantClient(url=QDRANT_URL, prefer_grpc=False)
        collection_info = client.get_collection(QDRANT_COLLECTION)
        return collection_info.points_count == 0
    except Exception:
        return True


def classify_query_relevance(query: str) -> bool:
    """
    Определяет, относится ли вопрос к тематике документов в базе знаний.
    """
    # Используем Phi-3 для быстрой классификации
    phi_llm = get_phi3_llm()
    
    classification_prompt = f"""Определи, относится ли вопрос пользователя к следующим темам:
- Управление проектами (project management)
- Agile методологии (Scrum, Kanban, XP, Lean)
- Разработка программного обеспечения
- Управление командами разработки
- Методологии разработки

Вопрос пользователя: "{query}"

Ответь ТОЛЬКО "ДА" если вопрос относится к этим темам, или "НЕТ" если вопрос на другую тему.
Не добавляй никаких объяснений, только "ДА" или "НЕТ".

Ответ:"""
    
    try:
        response = phi_llm.complete(classification_prompt)
        answer = str(response).strip().upper()
        
        # Проверяем ответ
        if "ДА" in answer or "YES" in answer:
            logging.info(f"Query classified as RELEVANT: {query[:50]}")
            return True
        else:
            logging.info(f"Query classified as NOT RELEVANT: {query[:50]}")
            return False
    except Exception as e:
        logging.error(f"Error classifying query: {e}")
        # По умолчанию считаем вопрос релевантным, чтобы не потерять запросы
        return True


@st.cache_resource(show_spinner=False)
def load_index() -> VectorStoreIndex:
    configure_settings()
    client = QdrantClient(url=QDRANT_URL, prefer_grpc=False)
    vector_store = QdrantVectorStore(client=client, collection_name=QDRANT_COLLECTION)
    return VectorStoreIndex.from_vector_store(vector_store=vector_store)


def build_query_engine(top_k: int, temperature: float) -> Tuple[RetrieverQueryEngine, Ollama]:
    
    index = load_index()
    answer_llm = Ollama(
        model=GPT_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        request_timeout=120,
        additional_kwargs={
            "system": "Ты помощник, который отвечает на вопросы на основе предоставленного контекста. КРИТИЧЕСКИ ВАЖНО: Отвечай ТОЛЬКО на русском языке, даже если контекст на английском. Давай ПОДРОБНЫЕ и ПОЛНЫЕ ответы, покрывающие все аспекты вопроса. Структурируй ответы используя Markdown: списки (- или 1.), подзаголовки (##), выделения (**жирный**).",
            "num_predict": 2048,
        },
    )

    retriever = index.as_retriever(similarity_top_k=top_k)
    
    # Кастомный промпт для ответа на русском языке
    qa_prompt_template = PromptTemplate(
        """Контекст из документов:
{context_str}

Вопрос: {query_str}

КРИТИЧЕСКИ ВАЖНЫЕ ТРЕБОВАНИЯ:
1. ЯЗЫК: Отвечай ТОЛЬКО на РУССКОМ языке, даже если контекст на английском
2. ПОДРОБНОСТЬ: Дай ПОДРОБНЫЙ и ПОЛНЫЙ ответ, покрывающий ВСЕ аспекты вопроса
   - Не ограничивайся кратким описанием
   - Раскрой тему детально
   - Включай примеры, детали, процессы, роли, методы
3. СТРУКТУРА (используй Markdown):
   - Используй подзаголовки (##) для разных аспектов
   - Используй списки (- или 1., 2., 3.)
   - Выделяй важное **жирным**
   - Структурируй логично: введение → основные разделы → заключение
4. РЕЛЕВАНТНОСТЬ: Используй ТОЛЬКО информацию из контекста, которая НАПРЯМУЮ относится к вопросу

Ответ (на русском, подробно, структурированно):"""
    )
    
    response_synthesizer = get_response_synthesizer(
        llm=answer_llm,
        streaming=False,  
        use_async=False,
        text_qa_template=qa_prompt_template,
    )

    engine = RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=response_synthesizer,
    )

    return engine, answer_llm


def clean_text(text: str) -> str:
    if not text:
        return ""
    
    # Убираем служебные токены
    text = text.replace("[PAD", "[REMOVED]")
    text = text.replace("Response(", "")
    text = text.replace("response=", "")
    
    # Убираем повторяющиеся символы (признак поломанного кодирования)
    import re
    # Если больше 3х повторений одного символа подряд - это мусор
    text = re.sub(r'([^\w\s])\1{3,}', r'\1', text)
    
    # Убираем повторяющиеся последовательности 
    text = re.sub(r'([а-я]{2,})\1{2,}', r'\1', text)
    
    return text.strip()


def extract_text_from_response(response) -> str:
 
    try:
        if hasattr(response, "response"):
            text = str(response.response).strip()
            if text and not text.startswith(("[PAD", "Response")):
                return clean_text(text)

        if hasattr(response, "response_gen") and response.response_gen is not None:
            text = ""
            try:
                for token in response.response_gen:
                    if token and not str(token).startswith("[PAD"):
                        text += str(token)
                if text.strip():
                    return clean_text(text)
            except Exception:
                pass

        text = str(response).strip()
        if text and not text.startswith(("[PAD", "Response", "message")):
            return clean_text(text)

        return None

    except Exception as e:
        logging.error(f"Error extracting text from response: {e}")
        return None


def render_sources(source_nodes):
    """Отображает найденные источники."""
    with st.expander("Источники"):
        for idx, node in enumerate(source_nodes, start=1):
            meta = node.metadata or {}
            source = meta.get('file_path') or meta.get('source') or 'unknown'
            st.markdown(f"**{idx}.** {source}")
            
            score = getattr(node, 'score', None)
            if score:
                st.caption(f"релевантность: {score:.4f}")
            
            content = node.get_content()[:500]
            st.write(content + ("..." if len(node.get_content()) > 500 else ""))


def main():
    setup_logging()
    st.title("RAG-ассистент для студентов")
    st.caption("Введите вопрос по документам и получите ответ")

    with st.sidebar:
        st.header("⚙️ Настройки")
        top_k = st.slider("Top-K", min_value=1, max_value=10, value=5, step=1)
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.3, step=0.05)
        st.divider()
        
        # 📁 Загрузка документов
        st.subheader("📁 Добавить документы")
        uploaded_files = st.file_uploader(
            "Загрузите PDF, TXT, DOCX файлы",
            type=["pdf", "txt", "docx", "doc"],
            accept_multiple_files=True,
            help="Загруженные файлы будут сохранены в папку documents/"
        )
        
        if uploaded_files:
            auto_index = st.checkbox(
                "🔄 Автоматически индексировать после загрузки",
                value=False,
                help="Запустит индексацию в фоне (может занять время)"
            )
            
            if st.button("💾 Сохранить файлы", type="primary"):
                docs_dir = Path("documents")
                docs_dir.mkdir(exist_ok=True)
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                saved_files = []
                for idx, uploaded_file in enumerate(uploaded_files):
                    status_text.text(f"Сохранение {idx+1}/{len(uploaded_files)}: {uploaded_file.name}")
                    file_path = docs_dir / uploaded_file.name
                    
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    saved_files.append(uploaded_file.name)
                    logging.info(f"Saved file: {file_path}")
                    progress_bar.progress((idx + 1) / len(uploaded_files))
                
                status_text.empty()
                progress_bar.empty()
                st.success(f"✅ Сохранено файлов: {len(saved_files)}")
                
                # Показываем список сохраненных файлов
                with st.expander("📄 Сохраненные файлы"):
                    for fname in saved_files:
                        st.write(f"- {fname}")
                
                # Автоматическая индексация
                if auto_index:
                    st.info("🔄 Запускаю индексацию...")
                    try:
                        import subprocess
                        result = subprocess.run(
                            ["python", "indexer.py"],
                            capture_output=True,
                            text=True,
                            timeout=300  # 5 минут таймаут
                        )
                        if result.returncode == 0:
                            st.success("✅ Индексация завершена успешно!")
                            st.info("💡 Обновите страницу для применения изменений")
                        else:
                            st.error(f"❌ Ошибка индексации: {result.stderr[:200]}")
                    except subprocess.TimeoutExpired:
                        st.warning("⏱️ Индексация занимает много времени. Запустите вручную: `python indexer.py`")
                    except Exception as e:
                        st.error(f"❌ Ошибка при запуске индексации: {str(e)}")
                        st.info("💡 Запустите вручную: `python indexer.py`")
                else:
                    st.info("💡 Для индексации запустите: `python indexer.py`")
        
        st.divider()
        st.write(f"Qdrant: {QDRANT_URL}")
        st.write(f"Коллекция: {QDRANT_COLLECTION}")

        try:
            is_empty = check_collection_empty()
            if is_empty:
                st.warning("База знаний пуста")
                st.caption("Добавьте документы выше или запустите `python indexer.py`")
            else:
                client = QdrantClient(url=QDRANT_URL, prefer_grpc=False)
                collection_info = client.get_collection(QDRANT_COLLECTION)
                st.success(f"Документов в базе: {collection_info.points_count}")
        except Exception as e:
            st.error(f"❌ Ошибка подключения к Qdrant: {e}")

    # Инициализируем сессию
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Показываем историю сообщений
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Ввод пользователя
    user_input = st.chat_input("Задайте вопрос по документам...")

    if user_input:
        # Добавляем вопрос в историю
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.chat_message("user"):
            st.markdown(user_input)

        # Обработка ответа
        with st.chat_message("assistant"):
            placeholder = st.empty()
            placeholder.markdown("⏳ _Обрабатываю запрос..._")

            try:
                # Проверяем, относится ли вопрос к тематике документов
                is_relevant = classify_query_relevance(user_input)
                
                if not is_relevant:
                    # Вопрос не относится к тематике - отвечаем напрямую без RAG
                    placeholder.info("ℹ️ Ваш вопрос не относится к тематике документов в базе знаний. Отвечаю на основе общих знаний.")
                    
                    answer_llm = Ollama(
                        model=GPT_MODEL,
                        base_url=OLLAMA_BASE_URL,
                        temperature=0.7,
                        request_timeout=120,
                        additional_kwargs={
                            "system": "Ты помощник, который отвечает на вопросы. ВАЖНО: Отвечай ТОЛЬКО на русском языке. Всегда давай ПОДРОБНЫЕ и ПОЛНЫЕ ответы, покрывающие все аспекты вопроса. Структурируй ответы используя Markdown: списки (- или 1.), подзаголовки (##), выделения (**жирный**).",
                            "num_predict": 2048,
                        },
                    )

                    prompt = f"""Ты помощник, который отвечает на вопросы. ВАЖНО: Отвечай ТОЛЬКО на русском языке.

КРИТИЧЕСКИ ВАЖНО - ПОДРОБНОСТЬ И ПОЛНОТА ОТВЕТА:
- Дай ПОДРОБНЫЙ и ПОЛНЫЙ ответ, покрывающий ВСЕ аспекты вопроса
- Не ограничивайся кратким описанием - раскрой тему детально
- Структурируй ответ так, чтобы пользователь получил исчерпывающую информацию с первого раза
- Используй подзаголовки для разделения разных аспектов темы
- Включай примеры, детали, процессы, роли, методы - всё, что относится к вопросу

ФОРМАТИРОВАНИЕ ОТВЕТА (обязательно используй Markdown):
- Используй маркированные списки (-) или нумерованные (1., 2., 3.) для перечислений
- Используй подзаголовки (##) для разделения разделов ответа и разных аспектов темы
- Выделяй важные моменты **жирным текстом**
- Если информация содержит несколько аспектов, оформляй их как отдельные разделы с подзаголовками
- Структурируй ответ логично: введение, основные разделы (каждый с подзаголовком), заключение

Вопрос: {user_input}

Ответь ПОДРОБНО и ПОЛНО на русском языке, ОБЯЗАТЕЛЬНО используя Markdown форматирование:"""

                    response_stream = answer_llm.stream_complete(prompt)
                    response_text = ""
                    text_container = placeholder.empty()
                    for token in response_stream:
                        token_text = ""
                        if hasattr(token, "delta") and token.delta:
                            token_text = str(token.delta)
                        elif hasattr(token, "text"):
                            token_text = str(token.text)
                        elif hasattr(token, "raw") and token.raw:
                            if isinstance(token.raw, dict) and "content" in token.raw:
                                token_text = str(token.raw["content"])
                            else:
                                token_text = str(token.raw)
                        else:
                            token_text = str(token)
                        
                        if token_text:
                            response_text += token_text
                            text_container.markdown(response_text + "▌")
                    
                    text_container.markdown(response_text)
                    response_text = clean_text(response_text)
                    text_container.markdown(response_text)

                    if not response_text or len(response_text.strip()) < 10:
                        response_text = "Извините, не удалось получить ответ."

                    st.session_state.messages.append({"role": "assistant", "content": response_text})
                    st.caption("💡 Для вопросов по управлению проектами и Agile RAG будет использовать базу знаний.")
                    
                else:
                    # Вопрос релевантен - используем RAG
                    is_empty = check_collection_empty()

                    if is_empty:
                        # ✅ База пуста - отвечаем напрямую
                        placeholder.info("ℹ️ База знаний пуста. Отвечаю на основе своих знаний.")
                        answer_llm = Ollama(
                            model=GPT_MODEL,
                            base_url=OLLAMA_BASE_URL,
                            temperature=0.7,
                            request_timeout=120,
                            additional_kwargs={
                                "system": "Ты помощник, который отвечает на вопросы. ВАЖНО: Отвечай ТОЛЬКО на русском языке. Всегда давай ПОДРОБНЫЕ и ПОЛНЫЕ ответы, покрывающие все аспекты вопроса. Структурируй ответы используя Markdown: списки (- или 1.), подзаголовки (##), выделения (**жирный**).",
                                "num_predict": 2048,
                            },
                        )

                        # Промпт на русском
                        prompt = f"""Ты помощник, который отвечает на вопросы. ВАЖНО: Отвечай ТОЛЬКО на русском языке.

КРИТИЧЕСКИ ВАЖНО - ПОДРОБНОСТЬ И ПОЛНОТА ОТВЕТА:
- Дай ПОДРОБНЫЙ и ПОЛНЫЙ ответ, покрывающий ВСЕ аспекты вопроса
- Не ограничивайся кратким описанием - раскрой тему детально
- Структурируй ответ так, чтобы пользователь получил исчерпывающую информацию с первого раза
- Используй подзаголовки для разделения разных аспектов темы
- Включай примеры, детали, процессы, роли, методы - всё, что относится к вопросу

ФОРМАТИРОВАНИЕ ОТВЕТА (обязательно используй Markdown):
- Используй маркированные списки (-) или нумерованные (1., 2., 3.) для перечислений
- Используй подзаголовки (##) для разделения разделов ответа и разных аспектов темы
- Выделяй важные моменты **жирным текстом**
- Если информация содержит несколько аспектов, оформляй их как отдельные разделы с подзаголовками
- Структурируй ответ логично: введение, основные разделы (каждый с подзаголовком), заключение

Вопрос: {user_input}

Ответь ПОДРОБНО и ПОЛНО на русском языке, ОБЯЗАТЕЛЬНО используя Markdown форматирование:"""

                        response = answer_llm.complete(prompt)
                        response_text = extract_text_from_response(response)

                        if not response_text:
                            response_text = "Извините, не удалось получить ответ. Попробуйте переформулировать вопрос."

                        placeholder.markdown(response_text)
                        st.session_state.messages.append({"role": "assistant", "content": response_text})
                        st.info("💡 Для использования RAG добавьте документы")

                    else:
                        # RAG-запрос
                        query_engine, answer_llm = build_query_engine(top_k=top_k, temperature=temperature)
                        response = query_engine.query(user_input)

                        # Извлекаем текст правильно
                        full_text = extract_text_from_response(response)

                        # Проверяем источники
                        has_sources = hasattr(response, "source_nodes") and response.source_nodes

                        if full_text:
                            # Показываем ответ
                            placeholder.markdown(full_text)
                            st.session_state.messages.append({"role": "assistant", "content": full_text})
                        elif has_sources:
                            # Есть источники но нет ответа
                            err_text = "Документы найдены, но не удалось сгенерировать ответ."
                            placeholder.warning(err_text)
                            st.session_state.messages.append({"role": "assistant", "content": err_text})
                        else:
                            # Нет ни источников ни ответа - отвечаем напрямую
                            placeholder.info("Релевантных документов не найдено. Отвечаю на основе своих знаний...")

                            prompt = f"""Ты помощник, который отвечает на вопросы. ВАЖНО: Отвечай ТОЛЬКО на русском языке.

КРИТИЧЕСКИ ВАЖНО - ПОДРОБНОСТЬ И ПОЛНОТА ОТВЕТА:
- Дай ПОДРОБНЫЙ и ПОЛНЫЙ ответ, покрывающий ВСЕ аспекты вопроса
- Не ограничивайся кратким описанием - раскрой тему детально
- Структурируй ответ так, чтобы пользователь получил исчерпывающую информацию с первого раза
- Используй подзаголовки для разделения разных аспектов темы
- Включай примеры, детали, процессы, роли, методы - всё, что относится к вопросу

ФОРМАТИРОВАНИЕ ОТВЕТА (обязательно используй Markdown):
- Используй маркированные списки (-) или нумерованные (1., 2., 3.) для перечислений
- Используй подзаголовки (##) для разделения разделов ответа и разных аспектов темы
- Выделяй важные моменты **жирным текстом**
- Если информация содержит несколько аспектов, оформляй их как отдельные разделы с подзаголовками
- Структурируй ответ логично: введение, основные разделы (каждый с подзаголовком), заключение

Вопрос: {user_input}

Ответь ПОДРОБНО и ПОЛНО на русском языке, ОБЯЗАТЕЛЬНО используя Markdown форматирование:"""

                            response_obj = answer_llm.complete(prompt)
                            response_text = extract_text_from_response(response_obj)

                            if not response_text:
                                response_text = "Извините, не удалось получить ответ."

                            placeholder.markdown(response_text)
                            st.session_state.messages.append({"role": "assistant", "content": response_text})

                        # Показываем источники если они есть
                        if has_sources:
                            render_sources(response.source_nodes)
                        else:
                            st.caption("ℹ️ Источники не найдены")

            except Exception as exc:
                logging.exception("Query failed")
                err_msg = f"❌ Ошибка: {str(exc)[:200]}"
                placeholder.error(err_msg)
                st.session_state.messages.append({"role": "assistant", "content": err_msg})


if __name__ == "__main__":
    main()