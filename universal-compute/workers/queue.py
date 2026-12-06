"""Local SQLite queue for fixed numerical diagnostics."""
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

KINDS = frozenset({"cpu","vulkan","cuda","rocm","intel_xpu"})


def open_queue(root):
    root=Path(root)
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    db=sqlite3.connect(root/"jobs.sqlite3",timeout=3)
    db.row_factory=sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS jobs(
        id INTEGER PRIMARY KEY, backend TEXT NOT NULL, device INTEGER NOT NULL,
        state TEXT NOT NULL, created TEXT NOT NULL, updated TEXT NOT NULL, report TEXT
    )""")
    return db


def now():
    return datetime.now(timezone.utc).isoformat()


def submit(root,backend,device):
    if backend not in KINDS or device<0 or device>63:
        raise ValueError("Unsupported benchmark job")
    with closing(open_queue(root)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT count(*) FROM jobs WHERE state IN ('queued','running')").fetchone()[0] >= 32:
            raise ValueError("Benchmark queue is full")
        stamp=now()
        result=db.execute("INSERT INTO jobs(backend,device,state,created,updated) VALUES(?,?,'queued',?,?)",
                          (backend,device,stamp,stamp))
        return result.lastrowid


def list_jobs(root):
    with closing(open_queue(root)) as db:
        return [dict(row) for row in db.execute("SELECT id,backend,device,state,created,updated FROM jobs ORDER BY id DESC LIMIT 100")]


def claim(root):
    with closing(open_queue(root)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        # The operator holds the worker lock. Any prior running row lost its worker.
        db.execute("UPDATE jobs SET state='interrupted',updated=? WHERE state='running'",(now(),))
        row=db.execute("SELECT id,backend,device FROM jobs WHERE state='queued' ORDER BY id LIMIT 1").fetchone()
        if row:
            db.execute("UPDATE jobs SET state='running',updated=? WHERE id=?",(now(),row["id"]))
        return dict(row) if row else None


def complete(root,ident,state,payload):
    if state not in {"passed","failed"}:
        raise ValueError("Invalid terminal state")
    with closing(open_queue(root)) as db, db:
        changed=db.execute("UPDATE jobs SET state=?,updated=?,report=? WHERE id=? AND state='running'",
                           (state,now(),json.dumps(payload,allow_nan=False),ident)).rowcount
        if changed != 1:
            raise ValueError("Job has no running claim")


def capabilities(root):
    with closing(open_queue(root)) as db:
        last={}
        for row in db.execute("SELECT backend,device,state,report FROM jobs WHERE report IS NOT NULL ORDER BY id DESC LIMIT 100"):
            identifier=f"{row['backend']}:{row['device']}"
            if identifier not in last:
                last[identifier]={"state":row["state"],"report":json.loads(row["report"])}
        return last
