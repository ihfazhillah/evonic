"""Invariants of backend/channels/outbox.py (see module docstring)."""

import json
import os
import random
import tempfile
import unittest

from backend.channels import outbox as ob


class NetworkError(Exception):
    pass


class TimedOut(NetworkError):
    pass


class BadRequest(Exception):
    pass


class RetryAfter(Exception):
    def __init__(self, s):
        super().__init__(f"retry after {s}")
        self.retry_after = s


class FakeApi:
    """Records delivered chunks; fails according to a script or a random generator."""

    def __init__(self, rng=None, p_fail=0.0, p_perm=0.0, script=None):
        self.rng, self.p_fail, self.p_perm = rng, p_fail, p_perm
        self.script = list(script or [])
        self.delivered = []  # (user, chunk)

    def send(self, user, chunk):
        if self.script:
            exc = self.script.pop(0)
            if exc:
                raise exc
        elif self.rng:
            r = self.rng.random()
            if r < self.p_perm:
                raise BadRequest("chat not found")
            if r < self.p_perm + self.p_fail:
                if self.rng.random() < 0.3:
                    # timed out after the server got it: delivered, but we do not know
                    self.delivered.append((user, chunk))
                    raise TimedOut("timed out")
                raise NetworkError("connect error")
        self.delivered.append((user, chunk))


class Base(unittest.TestCase):
    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix='.db')
        os.close(fd)
        self.store = ob.OutboxStore(self.path)

    def tearDown(self):
        os.unlink(self.path)


class TestRetry(Base):
    def test_transient_then_success(self):
        api, sleeps = FakeApi(script=[NetworkError('x'), TimedOut('y'), None]), []
        ob.send_with_retry(lambda: api.send('u', 'a'), sleep=sleeps.append)
        self.assertEqual(api.delivered, [('u', 'a')])
        self.assertEqual(sleeps, [2, 5])

    def test_retry_after_is_honoured(self):
        api, sleeps = FakeApi(script=[RetryAfter(7), None]), []
        ob.send_with_retry(lambda: api.send('u', 'a'), sleep=sleeps.append)
        self.assertEqual(sleeps, [7])

    def test_permanent_not_retried(self):  # invariant 4
        api, sleeps = FakeApi(script=[BadRequest('bad'), None]), []
        with self.assertRaises(BadRequest):
            ob.send_with_retry(lambda: api.send('u', 'a'), sleep=sleeps.append)
        self.assertEqual(sleeps, [])
        self.assertEqual(api.delivered, [])

    def test_gives_up_after_all_delays(self):
        api, sleeps = FakeApi(script=[NetworkError('x')] * 10), []
        with self.assertRaises(NetworkError):
            ob.send_with_retry(lambda: api.send('u', 'a'), sleep=sleeps.append)
        self.assertEqual(sleeps, list(ob.RETRY_DELAYS))


class TestOutbox(Base):
    def run_worker(self, api, now):
        return ob.process_outbox(self.store, lambda cid: api.send, now=now)

    def test_queued_then_delivered(self):  # invariant 1
        rid = self.store.enqueue('c', 'u', ['a', 'b'], now=0)
        api = FakeApi()
        self.run_worker(api, now=ob.WORKER_INTERVAL + 1)
        self.assertEqual(api.delivered, [('u', 'a'), ('u', 'b')])
        self.assertEqual(self.store.get(rid)['status'], 'sent')

    def test_confirmed_chunk_not_resent(self):  # invariant 2
        rid = self.store.enqueue('c', 'u', ['a', 'b', 'c'], now=0)
        api = FakeApi(script=[None, NetworkError('x')])
        self.run_worker(api, now=100)
        self.assertEqual(self.store.get(rid)['next_chunk'], 1)
        api.script = []
        self.run_worker(api, now=10_000)
        self.assertEqual([c for _, c in api.delivered], ['a', 'b', 'c'])

    def test_order_per_chat(self):  # invariant 3
        self.store.enqueue('c', 'u', ['1'], now=0)
        self.store.enqueue('c', 'u', ['2'], now=0)
        api = FakeApi(script=[NetworkError('x')])
        self.run_worker(api, now=100)
        self.assertEqual(api.delivered, [])  # '2' waited behind failed '1'
        self.run_worker(api, now=10_000)
        self.assertEqual([c for _, c in api.delivered], ['1', '2'])

    def test_other_chat_not_blocked(self):
        self.store.enqueue('c', 'u1', ['1'], now=0)
        self.store.enqueue('c', 'u2', ['2'], now=0)
        api = FakeApi(script=[NetworkError('x')])
        self.run_worker(api, now=100)
        self.assertEqual(api.delivered, [('u2', '2')])

    def test_permanent_fails_final(self):  # invariant 4 + 1
        rid = self.store.enqueue('c', 'u', ['a'], now=0)
        seen = []
        ob.process_outbox(self.store, lambda cid: FakeApi(script=[BadRequest('x')]).send, now=100,
                          notify=lambda k, r, e: seen.append(k))
        self.assertEqual(self.store.get(rid)['status'], 'failed')
        self.assertEqual(seen, ['failed'])

    def test_survives_restart(self):  # invariant 5
        rid = self.store.enqueue('c', 'u', ['a', 'b'], now=0)
        self.store.advance(rid, 1)
        store2 = ob.OutboxStore(self.path)  # new process, same db
        api = FakeApi()
        ob.process_outbox(store2, lambda cid: api.send, now=100)
        self.assertEqual(api.delivered, [('u', 'b')])

    def test_gives_up_after_24h(self):  # invariant 6
        rid = self.store.enqueue('c', 'u', ['a'], now=0)
        seen = []
        ob.process_outbox(self.store, lambda cid: None, now=ob.MAX_AGE + 1,
                          notify=lambda k, r, e: seen.append(k))
        self.assertEqual(self.store.get(rid)['status'], 'failed')
        self.assertEqual(seen, ['failed'])

    def test_channel_down_waits(self):
        rid = self.store.enqueue('c', 'u', ['a'], now=0)
        ob.process_outbox(self.store, lambda cid: None, now=100)
        self.assertEqual(self.store.get(rid)['status'], 'pending')


class TestRandomFaults(Base):
    """Property test: random faults over many seeds; all invariants must hold."""

    def test_invariants_random(self):
        for seed in range(300):
            os.unlink(self.path)
            self.store = ob.OutboxStore(self.path)
            rng = random.Random(seed)
            api = FakeApi(rng=rng, p_fail=rng.uniform(0, 0.8), p_perm=rng.uniform(0, 0.05))
            users = ['u1', 'u2', 'u3']
            msgs = {}
            for n in range(rng.randint(1, 8)):
                u = rng.choice(users)
                chunks = [f"{u}-{n}-{k}" for k in range(rng.randint(1, 3))]
                rid = self.store.enqueue('c', u, chunks, now=0)
                msgs[rid] = (u, chunks)
            now = 0
            while self.store.pending() and now <= ob.MAX_AGE + 10_000:
                now += rng.choice([60, 600, 3600])
                if rng.random() < 0.2:
                    self.store = ob.OutboxStore(self.path)  # restart
                ob.process_outbox(self.store, lambda cid: api.send, now=now)

            # 1 + 6: nothing left pending, everything has a final state
            self.assertEqual(self.store.pending(), [], seed)
            for rid, (u, chunks) in msgs.items():
                row = self.store.get(rid)
                self.assertIn(row['status'], ('sent', 'failed'), seed)
                got = [c for uu, c in api.delivered if uu == u and c in chunks]
                if row['status'] == 'sent':
                    # every chunk arrived; duplicates only come from timeouts
                    self.assertEqual(sorted(set(got)), sorted(chunks), seed)
            # 3: per chat, first arrival of each message chunk follows enqueue order
            for u in users:
                firsts = []
                for _, c in api.delivered:
                    if c.startswith(u + '-') and c not in firsts:
                        firsts.append(c)
                order = [c for rid in sorted(msgs) if msgs[rid][0] == u for c in msgs[rid][1]]
                self.assertEqual(firsts, [c for c in order if c in firsts], seed)


class TestClassify(unittest.TestCase):
    def test_classes(self):
        self.assertEqual(ob.classify(NetworkError()), ob.RETRY)
        self.assertEqual(ob.classify(TimedOut()), ob.RETRY)
        self.assertEqual(ob.classify(ConnectionError()), ob.RETRY)
        self.assertEqual(ob.classify(BadRequest()), ob.PERMANENT)

    def test_real_telegram_errors(self):
        try:
            import telegram.error as te
            import httpx
        except ImportError:
            self.skipTest('telegram not installed')
        self.assertEqual(ob.classify(te.NetworkError('x')), ob.RETRY)
        self.assertEqual(ob.classify(te.TimedOut()), ob.RETRY)
        self.assertEqual(ob.classify(te.RetryAfter(3)), ob.RETRY)
        self.assertEqual(ob.classify(te.Forbidden('blocked')), ob.PERMANENT)
        self.assertEqual(ob.classify(te.BadRequest('x')), ob.PERMANENT)
        self.assertEqual(ob.classify(httpx.ConnectError('x')), ob.RETRY)


if __name__ == '__main__':
    unittest.main()
