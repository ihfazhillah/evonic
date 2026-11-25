"""Storage for login_automation: targets (credentials encrypted with Fernet) and run history."""
from __future__ import annotations
import base64, hashlib, os, sqlite3, time
from contextlib import contextmanager
from cryptography.fernet import Fernet, InvalidToken

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_shared = os.path.join(BASE_DIR, "shared", "data")
DATA_ROOT = _shared if os.path.isdir(_shared) else os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_ROOT, "db", "plugins", "login_automation.db")
PROFILES_DIR = os.path.join(DATA_ROOT, "login_automation", "profiles")

SCHEMA = """
CREATE TABLE IF NOT EXISTS targets (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
  login_url TEXT NOT NULL, user_selector TEXT NOT NULL, pass_selector TEXT NOT NULL,
  submit_selector TEXT NOT NULL, success_url TEXT, success_check TEXT NOT NULL,
  username_enc TEXT NOT NULL, password_enc TEXT NOT NULL, created_at REAL NOT NULL,
  updated_at REAL NOT NULL, last_run REAL, last_status TEXT);
CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT,
  target_id INTEGER NOT NULL REFERENCES targets(id) ON DELETE CASCADE, started_at REAL NOT NULL,
  finished_at REAL, status TEXT NOT NULL, output TEXT);
"""
FIELDS = ("engine", "name", "login_url", "user_selector", "pass_selector", "submit_selector", "success_url", "success_check")


def _fernet() -> Fernet:
    import config
    # Domain-separated key so it differs from the TOTP key derived from the same secret.
    raw = hashlib.sha256(b"evonic:login_automation:v1:" + config.SECRET_KEY.encode()).digest()
    return Fernet(base64.urlsafe_b64encode(raw))


def encrypt(v: str) -> str:
    return _fernet().encrypt(v.encode()).decode()


def decrypt(v: str) -> str | None:
    try:
        return _fernet().decrypt(v.encode()).decode()
    except (InvalidToken, ValueError):
        return None


def profile_dir(tid: int) -> str:
    d = os.path.join(PROFILES_DIR, str(int(tid)))
    os.makedirs(d, mode=0o700, exist_ok=True)
    os.chmod(d, 0o700)
    return d


class LoginDB:
    def __init__(self, path: str = DB_PATH):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with self._c() as c:
            c.executescript(SCHEMA)
            if "engine" not in [r[1] for r in c.execute("PRAGMA table_info(targets)")]:
                c.execute("ALTER TABLE targets ADD COLUMN engine TEXT NOT NULL DEFAULT 'obscura'")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    @contextmanager
    def _c(self):
        c = sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        try:
            yield c
            c.commit()
        finally:
            c.close()

    @staticmethod
    def public(r) -> dict:
        """Row without secrets: credentials are never returned, only a masked marker."""
        d = {k: r[k] for k in r.keys() if not k.endswith("_enc")}
        u = decrypt(r["username_enc"]) or ""
        d["username_masked"] = (u[:2] + "\u2022" * max(len(u) - 2, 3)) if u else ""
        d["password_masked"] = "\u2022" * 8
        d["credentials_encrypted"] = r["password_enc"].startswith("gAAAA")
        return d

    def list(self):
        with self._c() as c:
            return [self.public(r) for r in c.execute("SELECT * FROM targets ORDER BY id")]

    def raw(self, tid):
        with self._c() as c:
            return c.execute("SELECT * FROM targets WHERE id=?", (tid,)).fetchone()

    def save(self, data: dict, tid: int | None = None) -> int:
        now = time.time()
        vals = {k: (data.get(k) or "").strip() for k in FIELDS}
        vals["engine"] = vals["engine"] or "lightpanda"
        if vals["engine"] not in ("lightpanda", "obscura"):
            raise ValueError("engine must be lightpanda or obscura")
        for k in ("name", "login_url", "user_selector", "pass_selector", "submit_selector", "success_check"):
            if not vals[k]:
                raise ValueError(f"{k} is required")
        if not vals["login_url"].startswith(("https://", "http://")):
            raise ValueError("login_url must be http(s)")
        with self._c() as c:
            if tid is None:
                if not data.get("username") or not data.get("password"):
                    raise ValueError("username and password are required")
                cur = c.execute(
                    f"INSERT INTO targets ({','.join(FIELDS)},username_enc,password_enc,created_at,updated_at)"
                    f" VALUES ({','.join('?' * (len(FIELDS) + 4))})",
                    (*vals.values(), encrypt(data["username"]), encrypt(data["password"]), now, now))
                return cur.lastrowid
            sets = [f"{k}=?" for k in FIELDS] + ["updated_at=?"]
            args = [*vals.values(), now]
            # Blank credential fields on edit mean "keep the stored value".
            for k in ("username", "password"):
                if data.get(k):
                    sets.append(f"{k}_enc=?"); args.append(encrypt(data[k]))
            c.execute(f"UPDATE targets SET {','.join(sets)} WHERE id=?", (*args, tid))
            return tid

    def delete(self, tid):
        with self._c() as c:
            c.execute("DELETE FROM targets WHERE id=?", (tid,))

    def start_run(self, tid) -> int:
        with self._c() as c:
            return c.execute("INSERT INTO runs (target_id,started_at,status) VALUES (?,?,'running')",
                             (tid, time.time())).lastrowid

    def finish_run(self, rid, tid, status, output):
        now = time.time()
        with self._c() as c:
            c.execute("UPDATE runs SET finished_at=?,status=?,output=? WHERE id=?", (now, status, output, rid))
            c.execute("UPDATE targets SET last_run=?,last_status=? WHERE id=?", (now, status, tid))

    def runs(self, tid, limit=10):
        with self._c() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM runs WHERE target_id=? ORDER BY id DESC LIMIT ?", (tid, limit))]


_db = None


def get_db() -> LoginDB:
    global _db
    if _db is None:
        _db = LoginDB()
    return _db
