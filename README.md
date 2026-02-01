# RAG System with FAISS and Sentence-Transformers

Полноценная система Retrieval-Augmented Generation (RAG) для работы с корпоративными документами. Реализован hybrid подход: rule-based routing через Knowledge Base + векторный поиск через FAISS.

## Описание проекта

Система предназначена для автоматизации ответов на вопросы по HR-политике компании. Использует комбинацию точного поиска по ключевым словам и семантического поиска через embeddings для максимальной точности ответов.

## Технологический стек

- **LangChain** - chunking и preprocessing текста
- **Sentence-Transformers** - многоязычные embeddings (paraphrase-multilingual-mpnet-base-v2)
- **FAISS** - векторная база данных для быстрого поиска
- **NumPy** - операции с векторами

## Архитектура

```
User Query
    ↓
Knowledge Base Check (rule-based)
    ↓ (if no match)
Query Embedding (768-dim vector)
    ↓
FAISS Vector Search (L2 distance)
    ↓
Top-K Retrieval
    ↓
Response with source chunks
```

## Основные компоненты

### 1. Document Chunking
- RecursiveCharacterTextSplitter с chunk_size=220, overlap=40
- Сохранение контекста между чанками

### 2. Embeddings
- Модель: sentence-transformers/paraphrase-multilingual-mpnet-base-v2
- Размерность: 768
- Нормализация векторов для косинусной близости

### 3. Vector Search
- FAISS IndexFlatL2 (Euclidean distance)
- Offline inference без API
- Поддержка Top-K retrieval

### 4. Hybrid Retrieval
- Rule-based маршрутизация через Knowledge Base (17 ключевых тем)
- Fallback на векторный поиск при отсутствии точного совпадения
- Метрики релевантности (L2 distance)

## Установка

```bash
pip install langchain-text-splitters sentence-transformers faiss-cpu numpy
```

## Использование

### Запуск в Google Colab

```python
# Скопируйте код из rag_system_clean.py
# Выполните все ячейки последовательно
```

### Автоматическое тестирование

Система включает 7 предустановленных тестовых вопросов для проверки качества retrieval.

### Интерактивный режим

```python
# После запуска кода введите вопрос в консоли
Вопрос: Сколько дней отпуска?
Ответ: 28 календарных дней в год. Отпуск можно делить на части (минимум 7 дней).
Метод: KNOWLEDGE_BASE | L2 distance: 0.45
```

## Примеры запросов

- "Когда выплачивается зарплата?"
- "Какой формат работы у Data Scientist?"
- "Что входит в ДМС?"
- "Сколько длится испытательный срок?"
- "Как часто оценивают сотрудников?"

## Метрики и оценка

- **Метод поиска**: KNOWLEDGE_BASE (точное совпадение) или FAISS (семантический поиск)
- **L2 distance**: чем меньше значение, тем выше релевантность (0.0-1.0 для нормализованных векторов)
- **Source chunk**: исходный фрагмент документа для проверки качества

## Особенности реализации

### Преимущества
- ✅ Полностью offline (не требует OpenAI/HuggingFace API)
- ✅ Hybrid approach для высокой точности
- ✅ Поддержка русского языка
- ✅ Быстрый inference (векторы кэшируются)
- ✅ Прозрачность: возврат исходных чанков

### Ограничения
- Размер базы знаний: ~1200 символов (расширяется добавлением текста в document_text)
- Нет generation части (только retrieval)
- FAISS IndexFlatL2 — для прототипа, для production требуется IndexIVFFlat

## Roadmap

- [ ] Добавить LLM для generation (ruT5/Llama)
- [ ] Интеграция с ChromaDB/Weaviate
- [ ] Evaluation метрики (hit-rate, MRR)
- [ ] REST API через FastAPI
- [ ] Streamlit UI
- [ ] Поддержка PDF/DOCX загрузки

## Структура файлов

```
.
├── rag_system_clean.py    # Основной код
└── README.md              # Документация
```

## Применение

Идеально подходит для:
- HR-боты и FAQ системы
- Корпоративные knowledge base
- Customer support automation
- Внутренние справочные системы

## Автор

Проект разработан для демонстрации навыков работы с RAG, embeddings и vector databases в контексте ML/DS задач.

## Лицензия

MIT License
