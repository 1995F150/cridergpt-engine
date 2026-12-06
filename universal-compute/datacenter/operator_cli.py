"""Local operator CLI and shared service functions for trusted callers."""
import argparse
import json
import time
import uuid
from pathlib import Path
from control import database,validate

def submit(db_path,spec):
    payload=validate(spec)
    ident=uuid.uuid4().hex
    now=int(time.time())
    with database(db_path) as db:
        # Disabled schedule prevents recurring execution; claim requires enabled.
        # One-shot jobs use a far-future next_at and are not periodic.
        db.execute("INSERT INTO schedules(id,spec,interval_s,next_at,enabled) VALUES(?,?,60,?,1)",
                   (ident,payload,253402300799))
        db.execute("INSERT INTO jobs(id,schedule_id,due,spec,state) VALUES(?,?,?,?,'queued')",
                   (ident,ident,now,payload))
    return {"id":ident,"state":"queued"}

def status(db_path,ident=None):
    with database(db_path) as db:
        sql="SELECT id,due,spec,state,worker,expires,result FROM jobs"
        rows=db.execute(sql+" WHERE id=?" if ident else sql+" ORDER BY due DESC LIMIT 100",(ident,) if ident else ()).fetchall()
        return [dict(row) for row in rows]

def cancel_queued(db_path,ident):
    with database(db_path) as db:
        if db.execute("UPDATE jobs SET state='cancelled' WHERE id=? AND state='queued'",(ident,)).rowcount!=1:
            raise ValueError("Only queued jobs can be cancelled; running jobs require checkpoint-aware worker support")
    return {"id":ident,"state":"cancelled"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db",type=Path,required=True)
    sub=p.add_subparsers(dest="action",required=True)
    s=sub.add_parser("submit")
    s.add_argument("manifest",type=Path)
    s=sub.add_parser("status")
    s.add_argument("--id")
    s=sub.add_parser("cancel")
    s.add_argument("id")
    a=p.parse_args()
    if a.action=="submit":
        result=submit(a.db,json.loads(a.manifest.read_text()))
    elif a.action=="status":
        result=status(a.db,a.id)
    else:
        result=cancel_queued(a.db,a.id)
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
