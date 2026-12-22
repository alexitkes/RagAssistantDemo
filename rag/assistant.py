"""
Точка входа RAG-пакета: класс RagAssistant.

Инкапсулирует весь цикл ответа на вопрос пользователя:
  1. поиск ответа в кэше (SQLite) по SHA1 нормализованного вопроса;
  2. при промахе — поиск релевантных чанков в векторном хранилище;
  3. передача вопроса, найденных чанков и истории диалога в LLM;
  4. сохранение ответа в кэш и в историю диалога (SQLite).

ask_question возвращает только текст ответа; факт обращения к кэшу
выводится через logging. Дополнительно каждый запрос записывается в
отдельную базу данных SQLite (см. query_log.QueryLogStore): момент времени,
пользователь, вопрос, ответ, время генерации, статус операции и, при
возникновении ошибки, её подробности.
"""
from __future__ import annotations

import logging
import time

from config import Config

from .cache import Cache, question_key
from .embeddings import Embedder
from .llm import ask
from .query_log import QueryLogStore, RequestStatus
from .rate_limit import RateLimitError, RateLimiter
from .storage import VectorStorage, create_storage

logger = logging.getLogger(__name__)


class RagAssistant:
    """Точка входа: выполняет всю работу по формированию ответа на вопрос."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._embedder = Embedder(
            base_url=config.proxyapi_url,
            api_key=config.proxyapi_key,
            model=config.proxyapi_embedding_model,
        )
        self._storage: VectorStorage = create_storage(config)
        self._cache = Cache(config.cache_db_path)
        self._rate_limiter = RateLimiter(
            config.cache_db_path,
            per_minute=config.max_questions_per_minute,
            per_day=config.max_questions_per_day,
        )
        # Журнал запросов: отдельная база SQLite (id, момент времени, пользователь,
        # вопрос, ответ, время генерации, статус операции, подробности ошибки)
        self._query_log = QueryLogStore(config.log_db_path)
        # История диалога восстанавливается из SQLite (последние history_size пар)
        self._history: list[tuple[str, str]] = self._cache.get_history(config.history_size)

    def ask_question(self, question: str, uid: str = "") -> str:
        """Возвращает текст ответа на вопрос, используя кэш, векторную БД и LLM.

        uid — идентификатор пользователя; для каждого пользователя используется
        отдельный кэш ответов. Пустая строка означает «общий» кэш.

        Момент каждого вопроса фиксируется в SQLite: один пользователь может
        задать не более max_questions_per_minute вопросов в минуту и не более
        max_questions_per_day в сутки (иначе — RateLimitError).

        Каждый запрос (успешный, отклонённый по лимиту или завершившийся
        ошибкой) дополнительно записывается в журнал запросов (QueryLogStore):
        момент времени, пользователь, вопрос, ответ, время генерации, статус
        операции и, при ошибке, её подробности.
        """
        started = time.monotonic()

        # 0. Проверяем лимит частоты и фиксируем момент задавания вопроса
        if not self._rate_limiter.allow(uid):
            message = (
                "Слишком много вопросов: не более "
                f"{self.config.max_questions_per_minute} в минуту и "
                f"{self.config.max_questions_per_day} в сутки. Попробуйте позже."
            )
            self._log_query(uid, question, RequestStatus.REJECTED, started, error=message)
            raise RateLimitError(message)

        try:
            key = question_key(question, uid)

            # 1. Сначала ищем ответ в кэше
            cached = self._cache.get(key)
            if cached is not None:
                self._push_history(question, cached)
                logger.info("Ответ взят из кэша")
                self._log_query(uid, question, RequestStatus.CACHE, started, answer=cached)
                return cached

            # 2. Ищем релевантные чанки в векторном хранилище
            query_embedding = self._embedder.embed_query(question)
            chunks = self._storage.search(query_embedding, top_k=self.config.top_k)
            if not chunks:
                logger.warning("По вопросу не найдено релевантных фрагментов в базе знаний")
                answer = "По вашему вопросу не найдено релевантных фрагментов в базе знаний."
                self._log_query(
                    uid,
                    question,
                    RequestStatus.ERROR,
                    started,
                    answer=answer,
                    error="По вопросу не найдено релевантных фрагментов в базе знаний",
                )
                return answer

            print(f"Найдено фрагментов: {len(chunks)}")
            for i, chunk in enumerate(chunks, 1):
                preview = " ".join(chunk.text.split())[:130]
                print(
                    f"  {i}. [{chunk.source}#{chunk.index}] "
                    f"(сходство ~{1 - chunk.distance:.3f}): {preview}..."
                )

            # 3. Передаём вопрос, найденные чанки и историю диалога в LLM
            answer = ask(self.config, question, chunks, self._history)
            logger.info("Ответ сформирован через LLM")

            # 4. Сохраняем ответ в кэш и в историю диалога
            self._cache.set(key, question, answer)
            self._push_history(question, answer)
            self._log_query(uid, question, RequestStatus.LLM, started, answer=answer)
            return answer
        except Exception as exc:  # noqa: BLE001
            # Любая ошибка на любом шаге попадёт в журнал с подробностями
            self._log_query(
                uid,
                question,
                RequestStatus.ERROR,
                started,
                error=str(exc) or exc.__class__.__name__,
            )
            raise

    def answer_with_contexts(self, question: str) -> tuple[str, list[str]]:
        """
        Возвращает (ответ, тексты найденных чанков) без использования кэша.

        Нужен для оценки качества RAG (например, метриками Ragas): позволяет
        получить и сам ответ, и контекст, на основе которого он сформирован.
        """
        query_embedding = self._embedder.embed_query(question)
        chunks = self._storage.search(query_embedding, top_k=self.config.top_k)
        contexts = [chunk.text for chunk in chunks]
        if not chunks:
            return "По вашему вопросу не найдено релевантных фрагментов в базе знаний.", contexts
        answer = ask(self.config, question, chunks, [])
        return answer, contexts

    def _push_history(self, question: str, answer: str) -> None:
        """Добавляет пару «вопрос-ответ» в историю (в память и в SQLite)."""
        self._history.append((question, answer))
        self._history = self._history[-self.config.history_size :]
        self._cache.add_history(question, answer)

    def _log_query(
        self,
        uid: str,
        question: str,
        status: RequestStatus,
        started: float,
        answer: str | None = None,
        error: str | None = None,
    ) -> None:
        """Записывает запрос в журнал (отдельная БД SQLite).

        Ошибка записи в журнал не должна мешать формированию ответа, поэтому
        исключения здесь только логируются через logging.
        """
        generation_time_ms = int((time.monotonic() - started) * 1000)
        try:
            self._query_log.log(
                uid=uid,
                question=question,
                status=status,
                answer=answer,
                generation_time_ms=generation_time_ms,
                error=error,
            )
        except Exception:  # noqa: BLE001
            logger.exception("Не удалось записать запрос в журнал")

    def close(self) -> None:
        """Закрывает соединения с хранилищем, кэшем, журналом лимитов и журналом запросов."""
        self._storage.close()
        self._cache.close()
        self._rate_limiter.close()
        self._query_log.close()
