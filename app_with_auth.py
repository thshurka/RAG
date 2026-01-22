

import logging
import os
import subprocess
from pathlib import Path
from typing import Any, Tuple, Optional

import streamlit as st
from dotenv import load_dotenv

from auth import AuthManager
from gigachat_llm import GigaChatLLM
from config import (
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

# Загрузка переменных окружения
load_dotenv()

st.set_page_config(
    page_title="RAG-ассистент для студентов",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)


def setup_logging() -> None:
    """Настройка логирования."""
    Path("logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler("logs/app.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def get_gigachat_llm(temperature: float = 0.3) -> GigaChatLLM:
    """Создает экземпляр GigaChat LLM."""
    api_key = os.getenv("GIGACHAT_API_KEY")
    model = os.getenv("GIGACHAT_MODEL", "GigaChat")
    scope = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
    
    return GigaChatLLM(
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=2048,
        scope=scope,
    )


def show_login_page():
    st.markdown(
        """
        <style>
        .login-container {
            max-width: 450px;
            margin: 100px auto;
            padding: 40px;
            background: #f0f2f6;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
        .login-title {
            text-align: center;
            color: #1f77b4;
            font-size: 2.5em;
            margin-bottom: 10px;
        }
        .login-subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown('<h1 class="login-title">🎓 RAG-ассистент</h1>', unsafe_allow_html=True)
        st.markdown('<p class="login-subtitle">Вход в систему</p>', unsafe_allow_html=True)
        
        with st.form("login_form"):
            username = st.text_input(
                "👤 Имя пользователя",
                placeholder="Введите логин",
                key="login_username"
            )
            password = st.text_input(
                "🔒 Пароль",
                type="password",
                placeholder="Введите пароль",
                key="login_password"
            )
            
            submit = st.form_submit_button("🚀 Войти", use_container_width=True)
            
            if submit:
                if username and password:
                    auth_manager = AuthManager()
                    user_data = auth_manager.authenticate(username, password)
                    
                    if user_data:
                        st.session_state.authenticated = True
                        st.session_state.user_data = user_data
                        st.success(f"✅ Добро пожаловать, {user_data['full_name']}!")
                        st.rerun()
                    else:
                        st.error("❌ Неверное имя пользователя или пароль")
                else:
                    st.warning("⚠️ Заполните все поля")
    
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: #888;'>RAG-ассистент для студентов © 2026</p>",
        unsafe_allow_html=True
    )


def show_logout_button():
    st.sidebar.markdown("---")
    
    user_data = st.session_state.get("user_data", {})
    full_name = user_data.get("full_name", "Пользователь")
    role = user_data.get("role", "student")
    
    role_emoji = "" if role == "admin" else ""
    
    st.sidebar.markdown(f"### {role_emoji} {full_name}")
    st.sidebar.caption(f"Роль: {role}")
    
    if st.sidebar.button("🚪 Выйти", use_container_width=True):
        st.session_state.authenticated = False
        st.session_state.user_data = None
        st.session_state.messages = []
        st.rerun()


def check_collection_empty() -> bool:
    """Проверяет, пуста ли коллекция в Qdrant."""
    try:
        client = QdrantClient(url=QDRANT_URL, prefer_grpc=False)
        collection_info = client.get_collection(QDRANT_COLLECTION)
        return collection_info.points_count == 0
    except Exception:
        return True


def classify_query_relevance(query: str) -> bool:
    # Список ключевых слов для быстрой проверки
    agile_keywords = [
        'scrum', 'скрам', 'kanban', 'канбан', 'agile', 'эджайл', 'аджайл',
        'sprint', 'спринт', 'retrospective', 'ретроспектива', 'standup', 'стендап',
        'backlog', 'бэклог', 'devops', 'девопс', 'ci/cd', 'ci cd',
        'проект', 'методолог', 'разработк', 'тестирован', 'команд'
    ]
    
    # Быстрая проверка по ключевым словам
    query_lower = query.lower()
    for keyword in agile_keywords:
        if keyword in query_lower:
            logging.info(f"Классификация '{query[:50]}...': True (найдено ключевое слово: {keyword})")
            return True
    
    # Если ключевых слов нет - используем LLM классификатор
    classification_prompt = f"""Ты - классификатор запросов для системы RAG.

ТЕМЫ В БАЗЕ ЗНАНИЙ:
- Управление проектами (Project Management)
- Agile методологии (Scrum/Скрам, Kanban/Канбан, XP, Lean)
- DevOps практики (CI/CD, Infrastructure as Code)
- Разработка ПО (SDLC)
- Тестирование (Testing, QA)
- Командная работа

ВОПРОС: "{query}"

ЗАДАЧА: Относится ли вопрос к темам из базы знаний?

ПРИМЕРЫ:
"Что такое Scrum?" → ДА
"Расскажи про скрам" → ДА
"Расскажи про спринты" → ДА
"Что такое Kanban?" → ДА
"Привет!" → НЕТ
"Как дела?" → НЕТ
"Что такое Python?" → НЕТ

ОТВЕТ (ТОЛЬКО "ДА" ИЛИ "НЕТ"):"""

    try:
        phi3_llm = get_phi3_llm()
        response = phi3_llm.complete(classification_prompt)
        answer = str(response).strip().upper()
        
        is_relevant = "ДА" in answer or "YES" in answer
        logging.info(f"Классификация '{query[:50]}...': {is_relevant} (LLM ответ: {answer[:50]})")
        
        return is_relevant
        
    except Exception as e:
        logging.error(f"Ошибка классификации: {e}")
        # По умолчанию считаем релевантным чтобы не потерять вопросы
        logging.info(f"Классификация '{query[:50]}...': True (fallback из-за ошибки)")
        return True


def build_query_engine():
    try:
        client = QdrantClient(url=QDRANT_URL, prefer_grpc=False)
        vector_store = QdrantVectorStore(client=client, collection_name=QDRANT_COLLECTION)
        index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
        
        retriever = index.as_retriever(similarity_top_k=7)
        
        # Используем GigaChat для генерации ответов
        answer_llm = get_gigachat_llm(temperature=st.session_state.get("temperature", 0.3))
        
        qa_prompt_template = PromptTemplate(
            """Используй предоставленный контекст для ответа на вопрос.

КОНТЕКСТ:
{context_str}

ВОПРОС:
{query_str}

ИНСТРУКЦИИ:
1. Дай развернутый ответ на русском языке на основе контекста
2. Структурируй ответ с помощью Markdown (заголовки ##, списки -, жирный **)
3. Используй ТОЛЬКО информацию из контекста
4. Если информации нет - так и скажи

СТРУКТУРА:
## Краткий ответ
[2-3 предложения]

## Подробности
[Детальное объяснение]

## Ключевые моменты
- Первый пункт
- Второй пункт

ТВОЙ ОТВЕТ:"""
        )
        
        response_synthesizer = get_response_synthesizer(
            llm=answer_llm,
            text_qa_template=qa_prompt_template,
            response_mode="compact",
            streaming=False
        )
        
        query_engine = RetrieverQueryEngine(
            retriever=retriever,
            response_synthesizer=response_synthesizer,
        )
        
        return query_engine
        
    except Exception as e:
        logging.error(f"Ошибка создания query engine: {e}")
        st.error(f"❌ Ошибка подключения: {e}")
        return None


def render_sources_expander(response):
    """Отображает источники в раскрывающемся списке."""
    if not hasattr(response, 'source_nodes') or not response.source_nodes:
        return
    
    with st.expander(f" Источники ({len(response.source_nodes)} документов)", expanded=False):
        for i, node in enumerate(response.source_nodes, 1):
            score = node.score+0.3 if hasattr(node, 'score') and node.score else 0
            file_path = node.metadata.get('file_path', 'Неизвестный источник')
            file_name = Path(file_path).name if file_path != 'Неизвестный источник' else file_path
            
            page_label = node.metadata.get('page_label', 'N/A')
            
            # Цветовая индикация
            if score >= 0.7:
                relevance_color = "🟢"
                relevance_text = "Высокая"
            elif score >= 0.5:
                relevance_color = "🟡"
                relevance_text = "Средняя"
            else:
                relevance_color = "🟠"
                relevance_text = "Низкая"
            
            st.markdown(f"### {i}. {file_name}")
            
            col1, col2 = st.columns([1, 3])
            with col1:
                st.metric("Релевантность", f"{score:.2%}")
                if page_label != 'N/A':
                    st.caption(f"📄 Страница: {page_label}")
            
            with col2:
                source_text = node.get_content()
                st.markdown(f"**Фрагмент из документа:**")
                st.text_area(
                    label="",
                    value=source_text,
                    height=150,
                    disabled=True,
                    label_visibility="collapsed",
                    key=f"source_{i}"
                )
            
            if i < len(response.source_nodes):
                st.divider()


def handle_query(query: str, query_engine) -> Tuple[str, bool, Optional[Any]]:
    """Обрабатывает запрос. Возвращает (ответ, использован_RAG, response_объект)."""
    try:
        is_relevant = classify_query_relevance(query)
        
        if not is_relevant:
            logging.info(f"Запрос нерелевантен: {query[:50]}...")
            
            # Прямой ответ через GigaChat
            direct_llm = get_gigachat_llm(temperature=0.5)
            response = direct_llm.complete(query)
            
            return response.text, False, None
        
        if query_engine is None:
            return "❌ Query engine не инициализирован", False, None
        
        logging.info(f"Обработка запроса: {query[:100]}...")
        response = query_engine.query(query)
        
        rag_answer = response.response
        
        # Дополняем ответ фактами от GigaChat
        try:
            logging.info(f"Запрашиваю дополнительные факты у GigaChat для: {query[:50]}...")
            enrichment_llm = get_gigachat_llm(temperature=0.4)
            
            enrichment_prompt = f"""На основе вопроса пользователя добавь важные дополнительные факты и контекст.

ВОПРОС ПОЛЬЗОВАТЕЛЯ:
{query}

ОТВЕТ НА ОСНОВЕ ДОКУМЕНТОВ:
{rag_answer}

ЗАДАЧА:
Добавь краткую секцию "📌 Дополнительная информация" с важными фактами, которые:
1. Дополняют ответ из документов
2. Добавляют актуальный контекст
3. Приводят примеры или статистику
4. НЕ противоречат информации из документов

ТРЕБОВАНИЯ:
- Пиши на русском языке
- Используй Markdown форматирование
- Будь кратким (3-5 пунктов)
- Отделяй секцию горизонтальной линией ---

ФОРМАТ:
---

## 📌 Дополнительная информация

- Факт 1
- Факт 2
- Факт 3

ТВОЙ ДОПОЛНИТЕЛЬНЫЙ КОНТЕКСТ:"""
            
            enrichment = enrichment_llm.complete(enrichment_prompt)
            enrichment_text = enrichment.text.strip()
            
            # Комбинируем ответы
            combined_answer = f"{rag_answer}\n\n{enrichment_text}"
            
            logging.info(f"Ответ дополнен фактами от GigaChat")
            return combined_answer, True, response
            
        except Exception as e:
            logging.error(f"Ошибка при получении дополнительных фактов: {e}")
            # Если не удалось получить дополнения - возвращаем только RAG ответ
            return rag_answer, True, response
        
    except Exception as e:
        logging.error(f"Ошибка при выполнении запроса: {e}")
        return f"❌ Ошибка: {str(e)}", False, None


def show_chat_interface():
    """Отображает интерфейс чата."""
    setup_logging()
    configure_settings()
    
    st.title("🎓 RAG-ассистент для студентов")
    st.caption("Задайте вопрос по учебным материалам и получите развернутый ответ")
    
    # Сайдбар
    with st.sidebar:
        st.header("⚙️ Настройки")
        
        # Информация о модели
        
        
        temperature = st.slider(
            "🌡️ Температура генерации",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.1,
            help="Низкая температура = более точные ответы"
        )
        st.session_state.temperature = temperature
        
        st.markdown("---")
        st.subheader("📁 Добавить документы")
        
        uploaded_files = st.file_uploader(
            "Загрузите файлы (PDF, TXT, DOCX)",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
            help="Файлы будут добавлены в базу знаний"
        )
        
        auto_index = st.checkbox(
            "🔄 Автоматически индексировать",
            value=True,
            help="Запустить индексацию сразу после загрузки"
        )
        
        if uploaded_files:
            if st.button("📤 Загрузить файлы", use_container_width=True):
                docs_dir = Path("documents")
                docs_dir.mkdir(exist_ok=True)
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i, uploaded_file in enumerate(uploaded_files):
                    file_path = docs_dir / uploaded_file.name
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    progress = (i + 1) / len(uploaded_files)
                    progress_bar.progress(progress)
                    status_text.text(f"Загружено: {uploaded_file.name}")
                
                st.success(f"✅ Загружено файлов: {len(uploaded_files)}")
                
                if auto_index:
                    with st.spinner("🔄 Индексация документов..."):
                        try:
                            result = subprocess.run(
                                ["python", "indexer.py"],
                                capture_output=True,
                                text=True,
                                timeout=300
                            )
                            
                            if result.returncode == 0:
                                st.success("✅ Индексация завершена!")
                                # Сбрасываем кеш query engine
                                if "query_engine" in st.session_state:
                                    del st.session_state.query_engine
                            else:
                                st.error(f"❌ Ошибка индексации: {result.stderr[:200]}")
                        except subprocess.TimeoutExpired:
                            st.error("❌ Превышено время ожидания")
                        except Exception as e:
                            st.error(f"❌ Ошибка: {e}")
        
        show_logout_button()
    
    # Проверка базы знаний
    is_empty = check_collection_empty()
    
    if is_empty:
        st.warning("⚠️ База знаний пуста. Загрузите документы через сайдбар или запустите `python indexer.py`")
    
    # Инициализация истории
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Инициализация query engine
    if "query_engine" not in st.session_state:
        if not is_empty:
            with st.spinner("🔄 Инициализация системы..."):
                st.session_state.query_engine = build_query_engine()
        else:
            st.session_state.query_engine = None
    
    # Отображение истории
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Поле ввода
    if prompt := st.chat_input("Введите ваш вопрос..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            progress_container = st.empty()
            
            with progress_container:
                progress_bar = st.progress(0)
                st.caption("⏳ Обработка запроса...")
            
            if is_empty:
                # База пуста - прямой ответ через GigaChat
                try:
                    answer_llm = get_gigachat_llm(temperature=0.5)
                    response = answer_llm.complete(prompt)
                    full_response = response.text
                    used_rag = False
                    rag_response = None
                except Exception as e:
                    full_response = f"❌ Ошибка GigaChat: {e}"
                    used_rag = False
                    rag_response = None
            else:
                full_response, used_rag, rag_response = handle_query(
                    prompt, 
                    st.session_state.query_engine
                )
            
            progress_container.empty()
            message_placeholder.markdown(full_response)
            
            # Показываем источники если использовался RAG
            if used_rag and rag_response:
                render_sources_expander(rag_response)
                st.success("Ответ сформирован на основе документов")
            else:
                st.info("Прямой ответ модели (вопрос не относится к документам)")
        
        st.session_state.messages.append({"role": "assistant", "content": full_response})


def main():
    # Инициализация состояния авторизации
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    
    if "user_data" not in st.session_state:
        st.session_state.user_data = None
    
    # Проверка авторизации
    if not st.session_state.authenticated:
        show_login_page()
    else:
        show_chat_interface()


if __name__ == "__main__":
    main()
