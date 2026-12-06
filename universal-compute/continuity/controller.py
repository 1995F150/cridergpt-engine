"""Single-authority checkpoint and lease controller for the continuity pilot."""
from contextlib import closing,contextmanager
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time

from continuity.protocol import (
    WORKLOAD, assignment, canonical, checksum, identity, packet, sign, validate_public, validate_state, verify,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS devices(
    id TEXT PRIMARY KEY, public_key BLOB NOT NULL, priority INTEGER NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0, seq INTEGER NOT NULL DEFAULT 0,
    last_seen INTEGER, telemetry TEXT
);
CREATE TABLE IF NOT EXISTS jobs(
    id TEXT PRIMARY KEY, device TEXT, epoch INTEGER NOT NULL DEFAULT 0,
    lease_until INTEGER NOT NULL DEFAULT 0, step INTEGER NOT NULL DEFAULT -1
);
CREATE TABLE IF NOT EXISTS checkpoints(
    job TEXT NOT NULL, step INTEGER NOT NULL, digest TEXT NOT NULL, envelope TEXT NOT NULL,
    PRIMARY KEY(job,step)
);
CREATE TABLE IF NOT EXISTS history(
    event INTEGER PRIMARY KEY, stamp INTEGER NOT NULL, job TEXT NOT NULL, device TEXT NOT NULL, epoch INTEGER NOT NULL
);
"""


class Controller:
    def __init__(self,root,clock=time.time, heartbeat_age=60, lease_seconds=15):
        self.root=Path(root)
        self.root.mkdir(mode=0o700,parents=True,exist_ok=True)
        self.clock=clock
        self.heartbeat_age=heartbeat_age
        self.lease_seconds=lease_seconds
        with self.database() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def database(self):
        with closing(sqlite3.connect(self.root/"controller.sqlite3",timeout=5)) as db, db:
            db.row_factory=sqlite3.Row
            yield db

    def enroll(self,device,public_key,priority):
        device=identity(device)
        validate_public(public_key)
        if type(priority) is not int or not 0<=priority<=100:
            raise ValueError("Invalid standby priority")
        with self.database() as db:
            db.execute("INSERT INTO devices(id,public_key,priority) VALUES(?,?,?)",(device,public_key,priority))

    def revoke(self,device):
        with self.database() as db:
            if db.execute("UPDATE devices SET revoked=1 WHERE id=?",(identity(device),)).rowcount!=1:
                raise ValueError("Unknown device")

    def register_job(self,job):
        with self.database() as db:
            db.execute("INSERT INTO jobs(id) VALUES(?)",(identity(job),))

    def accept(self,envelope):
        if not isinstance(envelope,dict) or not isinstance(envelope.get("payload"),dict):
            raise ValueError("Malformed signed envelope")
        device=identity(envelope["payload"].get("device"))
        stamp=int(self.clock())
        with self.database() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT * FROM devices WHERE id=? AND revoked=0",(device,)).fetchone()
            if row is None:
                raise ValueError("Device is unauthorized or revoked")
            value=verify(row["public_key"],envelope)
            if value!=packet(device,value["sequence"],value["operation"],value["body"]):
                raise ValueError("Invalid message shape")
            if value["sequence"]<=row["seq"]:
                raise ValueError("Stale or replayed sequence")
            body=value["body"]
            if not isinstance(body,dict):
                raise ValueError("Invalid message body")
            if value["operation"]=="heartbeat":
                fields={"os","architecture","available_ram","available_disk","healthy","workload"}
                if (set(body)!=fields or type(body["healthy"]) is not bool or body["workload"]!=WORKLOAD
                        or any(type(body[key]) is not int or body[key]<0 for key in ("available_ram","available_disk"))
                        or any(type(body[key]) is not str or not 1<=len(body[key])<=64 for key in ("os","architecture"))):
                    raise ValueError("Invalid heartbeat")
                db.execute("UPDATE devices SET last_seen=?,telemetry=? WHERE id=?",(stamp,canonical(body).decode(),device))
            else:
                self.commit(db,device,body,envelope,stamp)
            db.execute("UPDATE devices SET seq=? WHERE id=?",(value["sequence"],device))
        return {"accepted": True, "operation":value["operation"],"device":device}

    def assign(self,job,exclude=None,*,signing_key=None,steps=None):
        if (signing_key is None) != (steps is None):
            raise ValueError("Signed assignments require both a key and a step limit")
        job=identity(job)
        stamp=int(self.clock())
        if exclude is not None:
            exclude=identity(exclude)
        with self.database() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT * FROM jobs WHERE id=?",(job,)).fetchone()
            if row is None:
                raise ValueError("Job is unregistered")
            if row["lease_until"]>stamp:
                raise ValueError("An active fenced lease already exists")
            options=db.execute("SELECT id,telemetry FROM devices WHERE revoked=0 AND last_seen>? AND id IS NOT ? ORDER BY priority DESC,id",
                               (stamp-self.heartbeat_age,exclude)).fetchall()
            eligible=[r["id"] for r in options if self.eligible(json.loads(r["telemetry"]))]
            if not eligible:
                raise ValueError("No fresh compatible authorized device")
            dest=eligible[0]
            epoch=row["epoch"]+1
            until=stamp+self.lease_seconds
            db.execute("UPDATE jobs SET device=?,epoch=?,lease_until=? WHERE id=?",(dest,epoch,until,job))
            db.execute("INSERT INTO history(stamp,job,device,epoch) VALUES(?,?,?,?)",(stamp,job,dest,epoch))
            lease={"job":job,"device":dest,"epoch":epoch,"lease_until":until,"restore_step":row["step"]}
            if signing_key is not None:
                return sign(signing_key, assignment(lease, steps))
            return lease

    @staticmethod
    def eligible(heartbeat):
        return (heartbeat["healthy"] and heartbeat["workload"]==WORKLOAD and
                heartbeat["available_ram"]>=64*1024*1024 and heartbeat["available_disk"]>=1024*1024)

    def commit(self,db,device,body,envelope,stamp):
        if set(body)!={"epoch","state","sha256"} or type(body["epoch"]) is not int:
            raise ValueError("Invalid checkpoint envelope")
        state=validate_state(body["state"])
        job=db.execute("SELECT * FROM jobs WHERE id=?",(state["job"],)).fetchone()
        if (job is None or job["device"]!=device or job["epoch"]!=body["epoch"] or job["lease_until"]<=stamp):
            raise ValueError("Checkpoint rejects stale or foreign lease")
        if state["step"]<=job["step"] or checksum(state)!=body["sha256"]:
            raise ValueError("Checkpoint fails monotonic step or checksum validation")
        db.execute("INSERT INTO checkpoints VALUES(?,?,?,?)",
                   (state["job"],state["step"],body["sha256"],canonical(envelope).decode()))
        db.execute("UPDATE jobs SET step=? WHERE id=?",(state["step"],state["job"]))

    def restore_bundle(self,job):
        with self.database() as db:
            row=db.execute("SELECT envelope,digest FROM checkpoints WHERE job=? ORDER BY step DESC LIMIT 1",
                           (identity(job),)).fetchone()
            if row is None:
                raise ValueError("No accepted checkpoint")
            envelope=json.loads(row["envelope"])
            device=envelope["payload"]["device"]
            key=db.execute("SELECT public_key FROM devices WHERE id=?",(device,)).fetchone()["public_key"]
        value=verify(key,envelope)
        state=validate_state(value["body"]["state"])
        if checksum(state)!=row["digest"] or row["digest"]!=value["body"]["sha256"]:
            raise ValueError("Stored checkpoint is corrupted")
        return {"envelope":envelope,"public_key":key.decode()}

    def backup(self,target):
        target=Path(target)
        with tempfile.TemporaryDirectory(dir=target.parent,prefix=".continuity-backup-") as temporary:
            copy=Path(temporary)/"controller.sqlite3"
            with self.database() as source, closing(sqlite3.connect(copy)) as destination:
                source.backup(destination)
                if destination.execute("PRAGMA integrity_check").fetchone()[0]!="ok":
                    raise ValueError("Controller backup integrity check failed")
            copy.chmod(0o600)
            with copy.open("rb") as stream:
                os.fsync(stream.fileno())
            os.link(copy,target)
            descriptor=os.open(target.parent,os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        return {"backup":str(target),"integrity":"ok"}

    def status(self):
        stamp=int(self.clock())
        with self.database() as db:
            devices=[]
            for row in db.execute("SELECT id,priority,revoked,last_seen,telemetry FROM devices ORDER BY id"):
                device=dict(row)
                device["online"]=not row["revoked"] and row["last_seen"] is not None and row["last_seen"]>stamp-self.heartbeat_age
                device["telemetry"]=json.loads(row["telemetry"]) if row["telemetry"] else None
                devices.append(device)
            return {"mode":"isolated-pilot","devices":devices,
                    "jobs":[dict(row) for row in db.execute("SELECT * FROM jobs ORDER BY id")],
                    "migrations":[dict(row) for row in db.execute("SELECT * FROM history ORDER BY event DESC LIMIT 100")]}
