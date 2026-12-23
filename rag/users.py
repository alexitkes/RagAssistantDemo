"""
Хранилище пользователей веб-ассистента в SQLite.

Класс UserStore отвечает за:
  1. создание таблицы users (если её нет) в указанном SQLite-файле;
  2. регистрацию пользователя: уникальный e-mail, отображаемое имя и пароль;
  3. вход по e-mail и паролю (проверка хэша пароля);
  4. каждому пользователю присваивается числовой id (AUTOINCREMENT);
  5. роль пользователя (UserRole): Customer (обычный клиент) или Admin
     (администратор); по умолчанию — Customer. Роль хранится в колонке role
     и меняется методом set_role().

Пароли хранятся только в виде хэшей (werkzeug.security, scrypt по умолчанию).
"""
from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from werkzeug.security import check_password_hash, generate_password_hash

# Простая проверка формата e-mail: "что-то@домен.зона" без пробелов
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

MIN_PASSWORD_LENGTH = 8
MAX_DISPLAY_NAME_LENGTH = 64


class UserError(Exception):
    """Базовая ошибка работы с пользователями (некорректные данные и т.п.)."""


class EmailAlreadyUsedError(UserError):
    """E-mail уже зарегистрирован другим пользователем."""


class UserRole(str, Enum):
    """Роль пользователя: обычный клиент или администратор."""

    CUSTOMER = "Customer"
    ADMIN = "Admin"

    @classmethod
    def parse(cls, value: "UserRole | str") -> "UserRole":
        """Приводит значение (строку или UserRole) к роли; иначе UserError."""
        if isinstance(value, cls):
            return value
        normalized = str(value or "").strip().lower()
        for role in cls:
            if normalized in {role.value.lower(), role.name.lower()}:
                return role
        allowed = ", ".join(role.value for role in cls)
        raise UserError(
            f"Недопустимая роль: {value!r}. Допустимые значения: {allowed}."
        )


def _role_from_db(value: object) -> UserRole:
    """Безопасно преобразует значение роли из БД; неизвестное — Customer."""
    try:
        return UserRole.parse(str(value))
    except UserError:
        return UserRole.CUSTOMER


@dataclass(frozen=True)
class User:
    """Зарегистрированный пользователь (без хэша пароля)."""

    id: int
    email: str
    display_name: str
    role: UserRole = UserRole.CUSTOMER

    @property
    def is_admin(self) -> bool:
        """True, если пользователь — администратор."""
        return self.role is UserRole.ADMIN


def validate_email(email: str) -> str:
    """Проверяет и нормализует e-mail (приводит к нижнему регистру)."""
    email = (email or "").strip().lower()
    if not email:
        raise UserError("Укажите адрес электронной почты.")
    if len(email) > 254 or not _EMAIL_RE.match(email):
        raise UserError("Некорректный адрес электронной почты.")
    return email


def validate_display_name(name: str) -> str:
    """Проверяет и нормализует отображаемое имя."""
    name = " ".join((name or "").split())
    if not name:
        raise UserError("Укажите отображаемое имя.")
    if len(name) > MAX_DISPLAY_NAME_LENGTH:
        raise UserError(
            f"Отображаемое имя не должно превышать {MAX_DISPLAY_NAME_LENGTH} символов."
        )
    return name


def validate_password(password: str, confirmation: str) -> None:
    """Проверяет пароль: минимальная длина и совпадение с подтверждением."""
    if not password:
        raise UserError("Укажите пароль.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise UserError(f"Пароль должен содержать не менее {MIN_PASSWORD_LENGTH} символов.")
    if password != confirmation:
        raise UserError("Пароль и подтверждение не совпадают.")


class UserStore:
    """SQLite-хранилище зарегистрированных пользователей."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    email         TEXT NOT NULL UNIQUE,
                    display_name  TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role          TEXT NOT NULL DEFAULT 'Customer',
                    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )
            # Миграция существующих баз: добавляем колонку role, если её ещё нет
            columns = {
                str(row[1]) for row in self._conn.execute("PRAGMA table_info(users)")
            }
            if "role" not in columns:
                self._conn.execute(
                    "ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'Customer'"
                )
            self._conn.commit()

    def create_user(
        self,
        email: str,
        display_name: str,
        password: str,
        role: UserRole | str = UserRole.CUSTOMER,
    ) -> User:
        """Регистрирует пользователя и возвращает его с присвоенным id.

        E-mail проверяется на корректность и уникальность, пароль — на длину.
        По умолчанию создаётся пользователь с ролью Customer.
        При попытке повторно занять e-mail возникает EmailAlreadyUsedError.
        """
        email = validate_email(email)
        display_name = validate_display_name(display_name)
        role = UserRole.parse(role)
        password_hash = generate_password_hash(password)

        with self._lock:
            try:
                cursor = self._conn.execute(
                    "INSERT INTO users (email, display_name, password_hash, role) "
                    "VALUES (?, ?, ?, ?)",
                    (email, display_name, password_hash, role.value),
                )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                raise EmailAlreadyUsedError(
                    "Пользователь с таким адресом электронной почты уже зарегистрирован."
                ) from exc
            user_id = int(cursor.lastrowid)
        return User(
            id=user_id, email=email, display_name=display_name, role=role
        )

    def get_by_email(self, email: str) -> User | None:
        """Возвращает пользователя по e-mail или None, если его нет."""
        email = validate_email(email)
        with self._lock:
            row = self._conn.execute(
                "SELECT id, email, display_name, role FROM users WHERE email = ?",
                (email,),
            ).fetchone()
        if row is None:
            return None
        return User(
            id=int(row[0]),
            email=str(row[1]),
            display_name=str(row[2]),
            role=_role_from_db(row[3]),
        )

    def verify_login(self, email: str, password: str) -> User | None:
        """Проверяет пару «e-mail + пароль»; возвращает User при успехе, иначе None."""
        email = validate_email(email)
        if not password:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT id, email, display_name, password_hash, role "
                "FROM users WHERE email = ?",
                (email,),
            ).fetchone()
        if row is None:
            # Фиктивная проверка хэша, чтобы время ответа не выдавало,
            # существует ли пользователь с таким e-mail
            check_password_hash("scrypt:32768:8:1$salt$hash", password)
            return None
        if not check_password_hash(str(row[3]), password):
            return None
        return User(
            id=int(row[0]),
            email=str(row[1]),
            display_name=str(row[2]),
            role=_role_from_db(row[4]),
        )

    def set_role(self, email: str, role: UserRole | str) -> User:
        """Меняет роль пользователя по e-mail; возвращает обновлённого пользователя.

        Если пользователь с таким e-mail не найден, возникает UserError.
        """
        email = validate_email(email)
        role = UserRole.parse(role)
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE users SET role = ? WHERE email = ?",
                (role.value, email),
            )
            self._conn.commit()
            updated = cursor.rowcount
        if updated == 0:
            raise UserError(
                "Пользователь с таким адресом электронной почты не найден."
            )
        user = self.get_by_email(email)
        assert user is not None  # сразу после успешного UPDATE
        return user

    def count_users(self) -> int:
        """Возвращает количество зарегистрированных пользователей."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM users").fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        """Закрывает соединение с базой пользователей."""
        with self._lock:
            self._conn.close()
