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
from dataclasses import dataclass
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


# Короткие CSS-суффиксы для оформления статуса на странице журнала
_STATUS_CLASSES = {
    RequestStatus.LLM.value: "llm",
    RequestStatus.CACHE.value: "cache",
    RequestStatus.REJECTED.value: "rejected",
    RequestStatus.ERROR.value: "error",
}


@dataclass(frozen=True)
class QueryLogEntry:
    """Одна запись журнала запросов (строка таблицы query_log)."""

    id: int
    created_at: str
    uid: str
    question: str
    answer: str | None
    generation_time_ms: int | None
    status: str
    error: str | None

    @property
    def created_at_display(self) -> str:
        """Момент времени в формате ГГГГ-ММ-ДД ЧЧ:ММ:СС (UTC)."""
        try:
            moment = datetime.fromisoformat(self.created_at)
        except ValueError:
            return self.created_at
        return moment.strftime("%Y-%m-%d %H:%M:%S")

    @property
    def status_class(self) -> str:
        """CSS-класс статуса: llm / cache / rejected / error (или пустая строка)."""
        return _STATUS_CLASSES.get(self.status, "")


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

    def search(
        self,
        *,
        date_from: str | None = None,
        date_to: str | None = None,
        uid: str | None = None,
        status: str | None = None,
        limit: int = 500,
    ) -> list[QueryLogEntry]:
        """Возвращает записи журнала по заданным фильтрам (свежие — первыми).

        date_from / date_to — границы диапазона по дате записи (ГГГГ-ММ-ДД,
        включительно); если задана только одна граница, фильтр работает как
        поиск по конкретной дате. uid — подстрока идентификатора пользователя;
        status — точное значение статуса операции (см. RequestStatus); limit —
        максимальное число возвращаемых записей. Пустые (None) параметры
        фильтрацию по соответствующему полю отключают.
        """
        clauses: list[str] = []
        params: list[object] = []
        if date_from:
            clauses.append("substr(created_at, 1, 10) >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("substr(created_at, 1, 10) <= ?")
            params.append(date_to)
        if uid:
            clauses.append("uid LIKE ?")
            params.append(f"%{uid}%")
        if status:
            clauses.append("status = ?")
            params.append(status)

        query = (
            "SELECT id, created_at, uid, question, answer, "
            "generation_time_ms, status, error FROM query_log"
        )
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [
            QueryLogEntry(
                id=int(row[0]),
                created_at=str(row[1]),
                uid=str(row[2]),
                question=str(row[3]),
                answer=row[4],
                generation_time_ms=row[5],
                status=str(row[6]),
                error=row[7],
            )
            for row in rows
        ]

    def close(self) -> None:
        """Закрывает соединение с базой журнала."""
        with self._lock:
            self._conn.close()
