"""Durable serving only. No evaluation annotations or question split loaders."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

from filelock import FileLock
from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag_data.agentic import bounded_call
from rag_data.classic import LLMTimeout


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def assign(user_id, experiment_id, salt):
    value = hashlib.sha256(f'{experiment_id}|{salt}|{user_id}'.encode('utf-8')).digest()
    return 'A' if int.from_bytes(value[:8], 'big') < 2 ** 63 else 'B'


class Question(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)
    request_id: str = Field(min_length=1, max_length=200)
    user_id: str = Field(min_length=1, max_length=200)
    question_id: str = Field(min_length=1, max_length=200)
    question: str = Field(min_length=1, max_length=10000)

    @field_validator('*')
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError('blank fields are not allowed')
        return value


class Answer(BaseModel):
    model_config = ConfigDict(extra='forbid')
    request_id: str
    user_id: str
    question_id: str
    variant: str
    experiment_id: str
    answer: str
    citations: list[str]
    status: str
    error: str | None
    end_to_end_latency_ms: float
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    retrieval_calls: int | None
    llm_calls: int | None
    cache_hit: bool
    duplicate_delivery: bool
    primary: bool
    pipeline_fingerprint: str
    serving_fingerprint: str
    cache_key: str
    termination_reason: str
    assigned_at: str
    completed_at: str
    original: dict


class Original(BaseModel):
    model_config = ConfigDict(extra='allow', strict=True)
    status: str
    answer: str
    citations: list[str]
    input_tokens: int | None = Field(ge=0)
    output_tokens: int | None = Field(ge=0)
    total_tokens: int | None = Field(ge=0)
    retrieval_calls: int | None = Field(ge=0)
    llm_calls: int | None = Field(ge=0)
    end_to_end_latency_ms: float = Field(ge=0, allow_inf_nan=False)


class Conflict(ValueError):
    pass


class IntegrityError(RuntimeError):
    pass


def failure(question, status, error, elapsed_ms=0):
    # Unknown consumption is deliberately null, never invented as zero.
    return dict(question=question, status=status, error=error, answer='', citations=[],
                cited_document_ids=[], retrieved_document_ids=[], supplied_documents=[],
                input_tokens=None, output_tokens=None, total_tokens=None, retrieval_calls=None,
                llm_calls=None, end_to_end_latency_ms=elapsed_ms, retrieval_latency_ms=None,
                generation_latency_ms=None, termination_reason=status, trajectory=[])


class Store:
    """One owning process; FULL transactions, immutable cache, append-only deliveries.

    A process lease makes restart recovery safe: it cannot fail active requests owned
    by another process. Connections are short lived and thread local.
    """
    def __init__(self, path, provenance):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lease = FileLock(str(self.path) + '.lock')
        self.lease.acquire(timeout=0)
        self.provenance = provenance
        self.identity = fingerprint(provenance)
        try:
            with self.db() as db:
                db.executescript('''
                    CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS requests(
                      request_id TEXT PRIMARY KEY, body TEXT NOT NULL, variant TEXT NOT NULL,
                      cache_key TEXT NOT NULL, identity TEXT NOT NULL, primary_unit INTEGER NOT NULL,
                      assigned_at TEXT NOT NULL, completed_at TEXT, response TEXT, checksum TEXT);
                    CREATE TABLE IF NOT EXISTS cache(
                      key TEXT PRIMARY KEY, owner TEXT NOT NULL, identity TEXT NOT NULL,
                      result TEXT, checksum TEXT);
                    CREATE TABLE IF NOT EXISTS deliveries(
                      sequence INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL,
                      at TEXT NOT NULL, response TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS manifest(
                      request_id TEXT PRIMARY KEY,user_id TEXT UNIQUE NOT NULL,
                      question_id TEXT UNIQUE NOT NULL,body TEXT NOT NULL,variant TEXT NOT NULL);
                ''')
                if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                    raise IntegrityError('SQLite integrity failure')
                # Cache spaces may coexist, but request IDs never change identity.
                pending = db.execute('SELECT request_id,body,cache_key,identity FROM requests WHERE response IS NULL').fetchall()
                for request_id, body, key, identity in pending:
                    if identity != self.identity:
                        raise IntegrityError('Interrupted request has incompatible provenance')
                    original = failure(json.loads(body)['question'], 'interrupted', 'owner process exited before durable completion')
                    self._finish(db, request_id, key, original)
        except BaseException:
            self.lease.release()
            raise

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('PRAGMA synchronous=FULL')
            db.execute('BEGIN IMMEDIATE')
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def close(self):
        self.lease.release()

    def cache_key(self, q, variant):
        return fingerprint(dict(schema_version=1, variant=variant, question_id=q.question_id,
                                question_content_hash=hashlib.sha256(q.question.encode()).hexdigest(),
                                provenance=self.provenance))

    @staticmethod
    def checked(raw, checksum):
        if raw is None or hashlib.sha256(raw.encode()).hexdigest() != checksum:
            raise IntegrityError('Missing or corrupted durable result')
        value = json.loads(raw)
        if not isinstance(value, dict) or not {'status', 'answer', 'citations', 'total_tokens', 'llm_calls'} <= value.keys():
            raise IntegrityError('Malformed durable result')
        try:
            Original.model_validate(value)
        except ValueError as error:
            raise IntegrityError('Durable result violates response schema') from error
        return value

    def register_manifest(self, manifest):
        """Called out of band before final traffic. Contains only inference fields."""
        rows = manifest['requests']
        if manifest['provenance'] != self.provenance or len(rows) != 4000:
            raise IntegrityError('Manifest size or provenance mismatch')
        expected = fingerprint({k: v for k, v in manifest.items() if k != 'manifest_hash'})
        if manifest['manifest_hash'] != expected:
            raise IntegrityError('Manifest hash mismatch')
        for field in ('request_id', 'user_id', 'question_id'):
            if len({r[field] for r in rows}) != len(rows):
                raise IntegrityError('Duplicate manifest ' + field)
        for row in rows:
            q = Question.model_validate({k: row[k] for k in Question.model_fields})
            if row['variant'] != assign(q.user_id, self.provenance['experiment_id'], self.provenance['salt']):
                raise IntegrityError('Manifest assignment mismatch')
        with self.db() as db:
            prior = db.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()
            if prior:
                if prior[0] != manifest['manifest_hash'] or db.execute('SELECT COUNT(*) FROM manifest').fetchone()[0] != 4000:
                    raise IntegrityError('Incompatible manifest resume')
                return
            if db.execute('SELECT COUNT(*) FROM requests WHERE primary_unit=1').fetchone()[0]:
                raise IntegrityError('Primary exposures precede manifest')
            db.execute("INSERT INTO metadata VALUES('manifest',?)", (manifest['manifest_hash'],))
            for row in rows:
                q = Question.model_validate({k: row[k] for k in Question.model_fields})
                db.execute('INSERT INTO manifest VALUES(?,?,?,?,?)',
                           (q.request_id, q.user_id, q.question_id, canonical(q.model_dump()), row['variant']))

    def begin(self, q, variant):
        body, key = canonical(q.model_dump()), self.cache_key(q, variant)
        with self.db() as db:
            old = db.execute('SELECT body,identity,response,checksum FROM requests WHERE request_id=?', (q.request_id,)).fetchone()
            if old:
                if old[:2] != (body, self.identity):
                    raise Conflict('request_id already belongs to another body or configuration')
                if old[2] is None:
                    raise Conflict('request is already in flight; do not retry inference')
                return 'duplicate', key, self.checked(old[2], old[3])
            registered = db.execute('SELECT body,variant FROM manifest WHERE request_id=?', (q.request_id,)).fetchone()
            if registered and registered != (body, variant):
                raise IntegrityError('Primary request differs from frozen manifest')
            primary = bool(registered)
            cached = db.execute('SELECT identity,result,checksum FROM cache WHERE key=?', (key,)).fetchone()
            original = None
            if cached:
                if primary:
                    raise IntegrityError('Primary observation would reuse a previously exposed cache entry')
                if cached[0] != self.identity:
                    raise IntegrityError('Cache identity mismatch')
                if cached[1] is None:
                    raise Conflict('cache identity already in flight')
                original = self.checked(cached[1], cached[2])
            db.execute('INSERT INTO requests VALUES(?,?,?,?,?,?,?,NULL,NULL,NULL)',
                       (q.request_id, body, variant, key, self.identity, int(primary), utc()))
            if cached:
                # Record the new delivery, preserving the original cached measurement.
                self._complete_request(db, q.request_id, original)
                return 'cached', key, original
            db.execute('INSERT INTO cache VALUES(?,?,?,NULL,NULL)', (key, q.request_id, self.identity))
            return 'new', key, None

    @staticmethod
    def _complete_request(db, request_id, original):
        raw = canonical(original)
        db.execute('UPDATE requests SET response=?,checksum=?,completed_at=? WHERE request_id=? AND response IS NULL',
                   (raw, hashlib.sha256(raw.encode()).hexdigest(), utc(), request_id))

    def _finish(self, db, request_id, key, original):
        self._complete_request(db, request_id, original)
        raw = canonical(original)
        db.execute('UPDATE cache SET result=?,checksum=? WHERE key=? AND owner=? AND result IS NULL',
                   (raw, hashlib.sha256(raw.encode()).hexdigest(), key, request_id))

    def finish(self, q, key, original):
        with self.db() as db:
            self._finish(db, q.request_id, key, original)

    def delivery(self, q, variant, key, mode, original, elapsed):
        with self.db() as db:
            primary, assigned, completed = db.execute('SELECT primary_unit,assigned_at,completed_at FROM requests WHERE request_id=?', (q.request_id,)).fetchone()
            answer = dict(request_id=q.request_id, user_id=q.user_id, question_id=q.question_id,
                variant=variant, experiment_id=self.provenance['experiment_id'], answer=original['answer'],
                citations=original['citations'], status=original['status'], error=original.get('error'),
                end_to_end_latency_ms=elapsed, cache_hit=mode != 'new', duplicate_delivery=mode == 'duplicate',
                primary=bool(primary), pipeline_fingerprint=self.provenance['pipeline_fingerprint'],
                serving_fingerprint=self.identity, cache_key=key,
                termination_reason=original.get('termination_reason') or original['status'],
                assigned_at=assigned, completed_at=completed, original=original,
                **{k: original.get(k) if mode == 'new' else 0 for k in
                   ('input_tokens', 'output_tokens', 'total_tokens', 'retrieval_calls', 'llm_calls')})
            answer = Answer.model_validate(answer).model_dump()
            db.execute('INSERT INTO deliveries(request_id,at,response) VALUES(?,?,?)', (q.request_id, utc(), canonical(answer)))
            return answer

    def snapshot(self, destination):
        with sqlite3.connect(self.path) as source, sqlite3.connect(destination) as target:
            source.backup(target)


class Service:
    def __init__(self, store, execute, ready=lambda: True, deadline_seconds=300):
        self.store, self.execute, self.ready = store, execute, ready
        self.deadline_seconds = deadline_seconds
        self.gate = threading.Lock()
        self.quarantined = threading.Event()

    def answer(self, q):
        started = time.perf_counter()
        variant = assign(q.user_id, self.store.provenance['experiment_id'], self.store.provenance['salt'])
        mode, key, original = self.store.begin(q, variant)  # FULL commit precedes model execution.
        if mode == 'new':
            if self.quarantined.is_set():
                original = failure(q.question, 'service_error', 'service quarantined after overdue backend; restart after backend is idle')
            elif not self.gate.acquire(blocking=False):
                original = failure(q.question, 'service_error', 'sequential inference capacity is occupied')
            else:
                try:
                    remaining = self.deadline_seconds - (time.perf_counter() - started)
                    original = bounded_call(lambda: self.execute(variant, q.question, q.question_id), remaining)
                    if time.perf_counter() - started > self.deadline_seconds:
                        raise LLMTimeout('late result rejected')
                    # Serialization and schema failures become durable unresolved outcomes.
                    Store.checked(canonical(original), hashlib.sha256(canonical(original).encode()).hexdigest())
                except LLMTimeout as error:
                    self.quarantined.set()  # Do not overlap a subsequent call with an abandoned worker.
                    original = failure(q.question, 'timeout', str(error), (time.perf_counter() - started) * 1000)
                except Exception as error:
                    original = failure(q.question, 'service_error', f'{type(error).__name__}: {error}', (time.perf_counter() - started) * 1000)
                finally:
                    self.gate.release()
            original = {**original, 'inference_timestamp': utc(), 'provenance': self.store.provenance}
            self.store.finish(q, key, original)
        return self.store.delivery(q, variant, key, mode, original, (time.perf_counter() - started) * 1000)


def create_app(service):
    from fastapi import FastAPI, HTTPException
    app = FastAPI(title='O2 frozen RAG serving', version='1')

    @app.get('/health')
    def health():
        return {'status': 'alive'}

    @app.get('/ready')
    def ready():
        try:
            if service.quarantined.is_set() or not service.ready():
                raise RuntimeError('dependencies unavailable or service quarantined')
            with service.store.db() as db:
                if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                    raise IntegrityError('SQLite quick check failed')
            return {'status': 'ready'}
        except Exception as error:
            raise HTTPException(503, str(error)) from error

    @app.get('/experiment')
    def experiment():
        return {**service.store.provenance, 'serving_fingerprint': service.store.identity,
                'assignment_version': 'sha256_u64_v1', 'deadline_seconds': service.deadline_seconds}

    @app.post('/questions', response_model=Answer)
    def questions(q: Question):
        try:
            return service.answer(q)
        except Conflict as error:
            raise HTTPException(409, str(error)) from error
        except IntegrityError as error:
            raise HTTPException(503, str(error)) from error

    return app
