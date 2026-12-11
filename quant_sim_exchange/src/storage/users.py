"""Local profiles and revocable, single-active-profile login sessions."""

from contextlib import closing
import hashlib
import hmac
from pathlib import Path
import secrets
import sqlite3
import time
from uuid import uuid4

COOKIE_NAME = "simex_session"
SESSION_SECONDS = 7 * 86400


class UserStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as con, con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE,
                    salt BLOB NOT NULL, password_hash BLOB NOT NULL, created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS login_sessions (
                    token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, expires_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS profile_settings (key TEXT PRIMARY KEY, value TEXT);
            """)

    def connect(self):
        con = sqlite3.connect(self.path, timeout=20)
        con.row_factory = sqlite3.Row
        return con

    def register(self, username: str, password: str) -> dict:
        salt = secrets.token_bytes(16)
        password_hash = _password_hash(password, salt)
        user_id = uuid4().hex
        try:
            with closing(self.connect()) as con, con:
                con.execute("INSERT INTO users VALUES (?,?,?,?,?)",
                            (user_id, username.casefold(), salt, password_hash, time.time()))
        except sqlite3.IntegrityError as exc:
            raise ValueError("用户名已存在") from exc
        return {"user_id": user_id, "username": username.casefold()}

    def authenticate(self, username: str, password: str) -> dict:
        with closing(self.connect()) as con:
            user = con.execute("SELECT * FROM users WHERE username=?", (username.casefold(),)).fetchone()
        if user is None or not hmac.compare_digest(_password_hash(password, user["salt"]), user["password_hash"]):
            raise ValueError("用户名或密码错误")
        return {"user_id": user["user_id"], "username": user["username"]}

    def login(self, user: dict) -> str:
        token = secrets.token_urlsafe(32)
        with closing(self.connect()) as con, con:
            con.execute("DELETE FROM login_sessions")
            con.execute("INSERT INTO login_sessions VALUES (?,?,?)", (_token_hash(token), user["user_id"], time.time() + SESSION_SECONDS))
            con.execute("INSERT OR REPLACE INTO profile_settings VALUES ('active_user',?)", (user["user_id"],))
        return token

    def session(self, token: str | None) -> dict | None:
        if not token:
            return None
        with closing(self.connect()) as con:
            row = con.execute("""SELECT u.user_id,u.username FROM users u JOIN login_sessions s USING(user_id)
                WHERE s.token_hash=? AND s.expires_at>? AND u.user_id=(SELECT value FROM profile_settings WHERE key='active_user')""",
                (_token_hash(token), time.time())).fetchone()
        return dict(row) if row else None

    def active_user(self) -> dict | None:
        with closing(self.connect()) as con:
            row = con.execute("""SELECT user_id,username FROM users WHERE user_id=
                (SELECT value FROM profile_settings WHERE key='active_user')""").fetchone()
        return dict(row) if row else None

    def logout(self) -> None:
        with closing(self.connect()) as con, con:
            con.execute("DELETE FROM login_sessions")
            con.execute("DELETE FROM profile_settings WHERE key='active_user'")


def _password_hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()
