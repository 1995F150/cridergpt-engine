"""Durable scheduled job ledger. No shell execution or implicit dataset approval."""
import argparse
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

KINDS = {"download", "train", "evaluate"}
BACKENDS = {"cpu", "cuda", "rocm", "xpu", "vulkan"}

@contextmanager
def database(path):
    db = sqlite3.connect(path, timeout=15)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
        CREATE TABLE IF NOT EXISTS schedules(
          id TEXT PRIMARY KEY, spec TEXT NOT NULL, interval_s INTEGER NOT NULL,
          next_at INTEGER NOT NULL, enabled INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS jobs(
          id TEXT PRIMARY KEY, schedule_id TEXT NOT NULL REFERENCES schedules(id),
          due INTEGER NOT NULL, spec TEXT NOT NULL, state TEXT NOT NULL,
          worker TEXT, lease TEXT, expires INTEGER, result TEXT,
          UNIQUE(schedule_id,due));
        CREATE TABLE IF NOT EXISTS workers(
          id TEXT PRIMARY KEY, backends TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 0);
        """)
        db.execute("BEGIN IMMEDIATE")
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()

def validate(spec):
    if not isinstance(spec, dict) or set(spec) != {"kind","backend","manifest_sha256"}:
        raise ValueError("Unexpected job fields")
    if (not isinstance(spec["kind"], str) or spec["kind"] not in KINDS
            or not isinstance(spec["backend"], str) or spec["backend"] not in BACKENDS):
        raise ValueError("Unsupported job")
    digest = spec["manifest_sha256"]
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Approved manifest digest required")
    return json.dumps(spec,sort_keys=True)

def schedule(path, ident, spec, interval, first):
    if type(interval) is not int or interval < 60 or type(first) is not int:
        raise ValueError("Invalid schedule")
    with database(path) as db:
        db.execute("INSERT INTO schedules(id,spec,interval_s,next_at) VALUES(?,?,?,?)",
                   (ident,validate(spec),interval,first))

def enable(path, ident, enabled):
    with database(path) as db:
        if db.execute("UPDATE schedules SET enabled=? WHERE id=?",(int(enabled),ident)).rowcount != 1:
            raise ValueError("Unknown schedule")

def quarantine_expired(db, now):
    # A disconnected worker may still be executing. Preserve its ownership.
    db.execute("UPDATE jobs SET state='interrupted' WHERE state='running' AND expires<=?", (now,))

def tick(path, now=None):
    now = int(time.time()) if now is None else now
    with database(path) as db:
        quarantine_expired(db, now)
        count=0
        for row in db.execute("SELECT * FROM schedules WHERE enabled=1 AND next_at<=?",(now,)).fetchall():
            if db.execute("SELECT 1 FROM jobs WHERE schedule_id=? AND state IN ('queued','running','interrupted')",(row["id"],)).fetchone():
                continue
            due=row["next_at"]
            db.execute("INSERT INTO jobs(id,schedule_id,due,spec,state) VALUES(?,?,?,?,'queued')",
                       (uuid.uuid4().hex,row["id"],due,row["spec"]))
            next_at=due+((now-due)//row["interval_s"]+1)*row["interval_s"]
            db.execute("UPDATE schedules SET next_at=? WHERE id=?",(next_at,row["id"]))
            count+=1
        return count

def register(path, worker, backends):
    if not worker or not backends or not set(backends)<=BACKENDS:
        raise ValueError("Invalid worker")
    with database(path) as db:
        db.execute("INSERT INTO workers(id,backends) VALUES(?,?)",(worker,json.dumps(sorted(set(backends)))))

def authorize(path, worker, enabled):
    with database(path) as db:
        if db.execute("UPDATE workers SET enabled=? WHERE id=?",(int(enabled),worker)).rowcount!=1:
            raise ValueError("Unknown worker")
        if not enabled:
            db.execute("UPDATE jobs SET state='interrupted' WHERE worker=? AND state='running'",(worker,))

def claim(path, worker, now=None):
    # Trusted local controller only: worker identity must be authenticated by transport.
    now=int(time.time()) if now is None else now
    with database(path) as db:
        w=db.execute("SELECT * FROM workers WHERE id=? AND enabled=1",(worker,)).fetchone()
        if not w:
            raise PermissionError("Worker not authorized")
        quarantine_expired(db, now)
        if db.execute("SELECT 1 FROM jobs WHERE worker=? AND state IN ('running', 'interrupted')",
                      (worker,)).fetchone():
            return None
        for row in db.execute("SELECT jobs.* FROM jobs JOIN schedules ON schedules.id=jobs.schedule_id WHERE jobs.state='queued' AND schedules.enabled=1 ORDER BY due,id"):
            if json.loads(row["spec"])["backend"] not in json.loads(w["backends"]):
                continue
            lease=uuid.uuid4().hex
            db.execute("UPDATE jobs SET state='running',worker=?,lease=?,expires=? WHERE id=?",(worker,lease,now+300,row["id"]))
            return {"id":row["id"],"spec":json.loads(row["spec"]),"lease":lease,"expires":now+300}
        return None

def heartbeat(path, worker, job, lease, now=None):
    now=int(time.time()) if now is None else now
    with database(path) as db:
        if db.execute("UPDATE jobs SET expires=? WHERE id=? AND worker=? AND lease=? AND state='running' AND expires>? AND EXISTS(SELECT 1 FROM workers WHERE id=? AND enabled=1)",(now+300,job,worker,lease,now,worker)).rowcount!=1:
            raise PermissionError("Invalid or expired lease")

def finish(path, worker, job, lease, success, result, now=None):
    now=int(time.time()) if now is None else now
    payload=json.dumps(result,allow_nan=False)
    if len(payload)>65536:
        raise ValueError("Result too large")
    with database(path) as db:
        if db.execute("UPDATE jobs SET state=?,result=?,lease=NULL WHERE id=? AND worker=? AND lease=? AND state='running' AND expires>? AND EXISTS(SELECT 1 FROM workers WHERE id=? AND enabled=1)",
                      ("reported" if success else "failed",payload,job,worker,lease,now,worker)).rowcount!=1:
            raise PermissionError("Invalid or expired lease")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db",type=Path,required=True)
    p.add_argument("action",choices=["tick","status"])
    a=p.parse_args()
    if a.action=="tick":
        print(json.dumps({"queued":tick(a.db)}))
    else:
        with database(a.db) as db:
            print(json.dumps([dict(x) for x in db.execute("SELECT id,schedule_id,due,state,worker,expires FROM jobs ORDER BY due DESC LIMIT 100")]))
if __name__=="__main__":
    main()
