"""Robust outbound delivery for channels (at-least-once).

Invariants (locked by unit_tests/test_channel_outbox.py):
1. No silent loss: every message ends sent, queued in the outbox, or failed-final with a web alert.
2. A chunk that was confirmed sent is never sent again.
3. Per-chat order is kept: nothing for a chat is sent while an earlier outbox entry for it is pending.
4. Permanent errors (BadRequest, Forbidden, ...) are not retried.
5. The outbox lives in SQLite and survives a restart.
6. After MAX_AGE seconds an entry becomes failed-final.

A send that timed out may already have arrived; it is retried anyway (a rare duplicate is accepted over loss).
"""

import json
import logging
import sqlite3
import threading
import time
from typing import Callable, List, Optional

_logger = logging.getLogger(__name__)

RETRY_DELAYS = (2, 5, 15, 30)
MAX_AGE = 24 * 3600
WORKER_INTERVAL = 60
_MAX_RETRY_AFTER = 120

RETRY, PERMANENT = 'retry', 'permanent'


def classify(exc: BaseException) -> str:
    """'retry' for transient network trouble, 'permanent' for anything retrying cannot fix."""
    names = {k.__name__ for k in type(exc).__mro__}
    if names & {'BadRequest', 'Forbidden', 'InvalidToken', 'ChatMigrated', 'Conflict', 'EndPointNotFound'}:
        return PERMANENT
    if names & {'RetryAfter', 'NetworkError', 'TimedOut', 'TimeoutError', 'ConnectionError', 'OSError',
                'TransportError', 'ConnectError', 'ReadError', 'WriteError', 'RemoteProtocolError'}:
        return RETRY
    return PERMANENT


def retry_after_seconds(exc: BaseException) -> Optional[float]:
    ra = getattr(exc, 'retry_after', None)
    if ra is None:
        return None
    try:
        return float(ra.total_seconds()) if hasattr(ra, 'total_seconds') else float(ra)
    except (TypeError, ValueError):
        return None


def send_with_retry(fn: Callable, delays=RETRY_DELAYS, sleep: Callable = time.sleep, label: str = 'send'):
    """Call fn() and retry transient failures after each delay. Permanent errors raise at once."""
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as e:
            if classify(e) == PERMANENT or attempt >= len(delays):
                raise
            wait = retry_after_seconds(e)
            wait = min(wait, _MAX_RETRY_AFTER) if wait is not None else delays[attempt]
            _logger.warning("%s failed (%s: %s), retry %d/%d in %.0fs",
                            label, type(e).__name__, e, attempt + 1, len(delays), wait)
            attempt += 1
            sleep(wait)


class OutboxStore:
    """SQLite-backed queue of chunks that still have to go out."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute("""
                CREATE TABLE IF NOT EXISTS channel_outbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel_id TEXT NOT NULL,
                    external_user_id TEXT NOT NULL,
                    chunks TEXT NOT NULL,
                    next_chunk INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    created_at REAL NOT NULL,
                    next_attempt_at REAL NOT NULL,
                    finished_at REAL
                )""")
            c.execute("CREATE INDEX IF NOT EXISTS idx_channel_outbox_pending "
                      "ON channel_outbox(status, channel_id, external_user_id, id)")

    def _conn(self):
        c = sqlite3.connect(self.db_path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def _run(self, sql, args=()):
        with self._lock:
            c = self._conn()
            try:
                with c:
                    cur = c.execute(sql, args)
                    return cur.lastrowid, cur.fetchall()
            finally:
                c.close()

    def enqueue(self, channel_id: str, user_id: str, chunks: List[str], error: str = None,
                now: float = None) -> int:
        now = time.time() if now is None else now
        rid, _ = self._run(
            "INSERT INTO channel_outbox (channel_id, external_user_id, chunks, last_error, created_at, "
            "next_attempt_at) VALUES (?,?,?,?,?,?)",
            (channel_id, str(user_id), json.dumps(chunks), error, now, now + WORKER_INTERVAL))
        return rid

    def has_pending(self, channel_id: str, user_id: str) -> bool:
        _, rows = self._run("SELECT 1 FROM channel_outbox WHERE status='pending' AND channel_id=? "
                            "AND external_user_id=? LIMIT 1", (channel_id, str(user_id)))
        return bool(rows)

    def pending(self) -> list:
        _, rows = self._run("SELECT * FROM channel_outbox WHERE status='pending' ORDER BY id")
        return [dict(r) for r in rows]

    def get(self, rid: int) -> Optional[dict]:
        _, rows = self._run("SELECT * FROM channel_outbox WHERE id=?", (rid,))
        return dict(rows[0]) if rows else None

    def advance(self, rid: int, next_chunk: int):
        self._run("UPDATE channel_outbox SET next_chunk=? WHERE id=?", (next_chunk, rid))

    def finish(self, rid: int, status: str, error: str = None, now: float = None):
        self._run("UPDATE channel_outbox SET status=?, last_error=COALESCE(?, last_error), finished_at=? "
                  "WHERE id=?", (status, error, time.time() if now is None else now, rid))

    def postpone(self, rid: int, error: str, attempts: int, now: float = None):
        now = time.time() if now is None else now
        delay = min(WORKER_INTERVAL * (2 ** min(attempts, 5)), 3600)
        self._run("UPDATE channel_outbox SET attempts=?, last_error=?, next_attempt_at=? WHERE id=?",
                  (attempts, error, now + delay, rid))


def process_outbox(store: OutboxStore, get_sender: Callable, now: float = None,
                   notify: Callable = None) -> dict:
    """One worker pass. get_sender(channel_id) returns fn(user_id, chunk) or None when the channel is down.

    Only the oldest pending entry of each chat is tried; a chat whose head fails waits (invariant 3).
    """
    now = time.time() if now is None else now
    notify = notify or (lambda *a, **k: None)
    stats = {'sent': 0, 'failed': 0, 'waiting': 0}
    blocked = set()
    for row in store.pending():
        key = (row['channel_id'], row['external_user_id'])
        if key in blocked:
            continue
        if now - row['created_at'] > MAX_AGE:
            store.finish(row['id'], 'failed', 'gave up after 24 hours', now=now)
            notify('failed', row, 'gave up after 24 hours')
            stats['failed'] += 1
            continue  # the next entry of this chat may go now
        if row['next_attempt_at'] > now:
            blocked.add(key)
            stats['waiting'] += 1
            continue
        sender = get_sender(row['channel_id'])
        if sender is None:
            store.postpone(row['id'], 'channel not running', row['attempts'] + 1, now=now)
            blocked.add(key)
            stats['waiting'] += 1
            continue
        chunks = json.loads(row['chunks'])
        i = row['next_chunk']
        try:
            while i < len(chunks):
                sender(row['external_user_id'], chunks[i])
                i += 1
                store.advance(row['id'], i)  # invariant 2: confirmed chunks are never resent
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            if classify(e) == PERMANENT:
                store.finish(row['id'], 'failed', err, now=now)
                notify('failed', row, err)
                stats['failed'] += 1
                continue
            store.postpone(row['id'], err, row['attempts'] + 1, now=now)
            blocked.add(key)
            stats['waiting'] += 1
            continue
        store.finish(row['id'], 'sent', now=now)
        notify('recovered', row, None)
        stats['sent'] += 1
    return stats


# ---------------------------------------------------------------- process-wide singleton + worker

_store: Optional[OutboxStore] = None
_store_lock = threading.Lock()
_worker: Optional[threading.Thread] = None


def get_store() -> OutboxStore:
    global _store
    with _store_lock:
        if _store is None:
            import config
            _store = OutboxStore(config.DB_PATH)
        return _store


def _live_sender(channel_id: str):
    from backend.channels.registry import channel_manager
    inst = channel_manager.get_channel_instance(channel_id)
    if not inst or not inst.is_running or not hasattr(inst, 'send_outbox_chunk'):
        return None
    return inst.send_outbox_chunk


def _notify(kind: str, row: dict, error: Optional[str]):
    try:
        from backend.event_stream import event_stream
        event_stream.emit('channel_delivery_failed' if kind == 'failed' else 'channel_delivery_recovered', {
            'channel_id': row['channel_id'], 'external_user_id': row['external_user_id'],
            'outbox_id': row['id'], 'error': error, 'final': kind == 'failed'})
    except Exception:
        pass
    if kind == 'failed':
        _logger.error("Channel outbox #%s to %s/%s FAILED for good: %s",
                      row['id'], row['channel_id'], row['external_user_id'], error)
    else:
        _logger.info("Channel outbox #%s to %s/%s delivered late",
                     row['id'], row['channel_id'], row['external_user_id'])
    refresh_alert(final_error=error if kind == 'failed' else None, row=row)


def refresh_alert(final_error: str = None, row: dict = None):
    """Web banner: pending count, or a final failure. Dismissed once the outbox is empty."""
    try:
        from models.db import db
        if final_error:
            preview = json.loads(row['chunks'])[0][:80] if row else ''
            db.emit_system_alert('channel_delivery_failed',
                                 f"Pesan ke {row['channel_id']} gagal terkirim permanen ({final_error}): "
                                 f"\"{preview}...\"", level='error')
        n = len(get_store().pending())
        if n:
            db.emit_system_alert('channel_outbox_pending',
                                 f"{n} pesan belum terkirim ke Telegram, dicoba ulang otomatis.", level='warning')
        else:
            db.dismiss_system_alert('channel_outbox_pending')
    except Exception as e:
        _logger.debug("outbox alert refresh failed: %s", e)


def enqueue(channel_id: str, user_id: str, chunks: List[str], error: str = None) -> int:
    rid = get_store().enqueue(channel_id, user_id, chunks, error)
    _logger.warning("Queued %d chunk(s) for %s/%s in outbox #%s (%s)",
                    len(chunks), channel_id, user_id, rid, error)
    try:
        from backend.event_stream import event_stream
        event_stream.emit('channel_delivery_failed', {
            'channel_id': channel_id, 'external_user_id': str(user_id), 'outbox_id': rid,
            'error': error, 'final': False})
    except Exception:
        pass
    refresh_alert()
    ensure_worker()
    return rid


def ensure_worker():
    global _worker
    with _store_lock:
        if _worker and _worker.is_alive():
            return
        def loop():
            while True:
                time.sleep(WORKER_INTERVAL)
                try:
                    store = get_store()
                    if store.pending():
                        process_outbox(store, _live_sender, notify=_notify)
                        refresh_alert()
                except Exception as e:
                    _logger.error("channel outbox worker error: %s", e, exc_info=True)
        _worker = threading.Thread(target=loop, name='channel-outbox', daemon=True)
        _worker.start()
