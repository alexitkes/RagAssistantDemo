"""
Журнал запросов к RAG-ассистенту в отдельной базе данных SQLite.

Модуль предназначен для аудита работы ассистента: каждая запись описывает
один запрос пользователя и содержит:
    * идентификатор записи (id);
    * момент времени (created_at — ISO 8601 в UTC);
    * идентификатор пользователя, задавшего вопрос (uid);
    * текст вопроса (question);
    * текст ответа (answer; может отсутствовать при отклонении запроса
      или ошибке);
    * время генерации ответа в миллисекундах (generation_time_ms);
    * статус операции (status) — одно из значений RequestStatus;
    * подробности ошибки (error) — заполняется только для записей
      со статусом «произошла ошибка при попытке дать ответ».

Журнал хранится в отдельном SQLite-файле (настройка LOG_DB_PATH) и не
заменяет вывод через logging: сообщения по-прежнему пишутся в лог, а в
базу добавляется структурированная запись о каждом запросе.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

logger = logging.getLogger(__name__)


class RequestStatus(str, Enum):
    """Статус операции обработки запроса пользователя.

    Наследуется от str, поэтому значение статуса хранится в SQLite как
    обычная строка и совпадает с человекочитаемым описанием результата.
    """

    LLM = "ответ получен от нейросети"
    CACHE = "ответ получен из кэша"
    REJECTED = "запрос отклонен"
    ERROR = "произошла ошибка при попытке дать ответ"


class QueryLogStore:
    """SQLite-журнал запросов: по одной записи на каждый запрос пользователя."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_log (
                    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at         TEXT NOT NULL,
                    uid                TEXT NOT NULL,
                    question           TEXT NOT NULL,
                    answer             TEXT,
                    generation_time_ms INTEGER,
                    status             TEXT NOT NULL,
                    error              TEXT
                )
                """
            )
            self._conn.commit()

    def log(
        self,
        *,
        uid: str,
        question: str,
        status: RequestStatus,
        answer: str | None = None,
        generation_time_ms: int | None = None,
        error: str | None = None,
    ) -> int:
        """Записывает в журнал информацию об одном запросе и возвращает id записи.

        uid — идентификатор пользователя, задавшего вопрос; question — текст
        вопроса; status — результат обработки (см. RequestStatus); answer —
        текст ответа (если он был сформирован); generation_time_ms — время
        генерации ответа в миллисекундах; error — подробности ошибки (только
        для записей со статусом «произошла ошибка при попытке дать ответ»).
        """
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT INTO query_log
                    (created_at, uid, question, answer, generation_time_ms, status, error)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    uid,
                    question,
                    answer,
                    generation_time_ms,
                    status.value,
                    error,
                ),
            )
            self._conn.commit()
        return int(cursor.lastrowid)

    def close(self) -> None:
        """Закрывает соединение с базой журнала."""
        with self._lock:
            self._conn.close()
