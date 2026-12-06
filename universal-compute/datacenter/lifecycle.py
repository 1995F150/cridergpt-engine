"""Local release registry; never changes a live inference process directly."""
import hashlib
import json
import sqlite3
import re
from pathlib import Path

def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

class Registry:
    def __init__(self, db, artifacts):
        self.db=Path(db)
        self.artifacts=Path(artifacts).resolve()
        with sqlite3.connect(self.db) as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS candidates(id TEXT PRIMARY KEY, manifest TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS evaluations(id TEXT PRIMARY KEY REFERENCES candidates(id), evidence TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS releases(generation INTEGER PRIMARY KEY AUTOINCREMENT, candidate TEXT NOT NULL, previous TEXT);
            """)
    def verify(self,m):
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}",m["id"]):
            raise ValueError("Invalid candidate ID")
        if not m["files"] or not m["architecture"] or not m["tokenizer"]:
            raise ValueError("Incomplete manifest")
        for name, expected in m["files"].items():
            p=(self.artifacts/name).resolve()
            if not p.is_relative_to(self.artifacts) or not p.is_file() or digest(p)!=expected:
                raise ValueError("Artifact verification failed")
    def register(self,m):
        self.verify(m)
        with sqlite3.connect(self.db) as c:
            c.execute("INSERT INTO candidates VALUES(?,?)",(m["id"],json.dumps(m,sort_keys=True)))
    def evaluate(self,ident,evidence):
        # Trusted evaluator only; this method does not run evaluations itself.
        required={"text","identity","api","regression","checkpoint"}
        if not required<=set(evidence) or any(evidence[k] is not True for k in required):
            raise ValueError("Evaluation gates failed")
        with sqlite3.connect(self.db) as c:
            c.execute("PRAGMA foreign_keys=ON")
            c.execute("INSERT INTO evaluations VALUES(?,?)",(ident,json.dumps(evidence)))
    def desired(self):
        with sqlite3.connect(self.db) as c:
            row=c.execute("SELECT generation,candidate FROM releases ORDER BY generation DESC LIMIT 1").fetchone()
            return dict(zip(("generation","candidate"),row)) if row else None
    def promote(self,ident,expected_generation,approved=False):
        if approved is not True:
            raise PermissionError("Explicit release approval required")
        with sqlite3.connect(self.db) as c:
            c.execute("BEGIN IMMEDIATE")
            current=c.execute("SELECT generation,candidate FROM releases ORDER BY generation DESC LIMIT 1").fetchone()
            if (current[0] if current else 0)!=expected_generation:
                raise RuntimeError("Concurrent release change")
            row=c.execute("SELECT manifest,evidence FROM candidates JOIN evaluations USING(id) WHERE id=?",(ident,)).fetchone()
            if not row:
                raise ValueError("Candidate not evaluated")
            m,e=map(json.loads,row)
            for cap in m.get("capabilities",[]):
                if e.get(cap) is not True:
                    raise ValueError("Capability gate failed: "+cap)
            self.verify(m)
            c.execute("INSERT INTO releases(candidate,previous) VALUES(?,?)",(ident,current[1] if current else None))
        return self.desired()
