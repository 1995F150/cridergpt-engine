"""Portable CPU training fixture used to verify checkpoint recovery."""
from pathlib import Path
import platform
import shutil
import time

from continuity.protocol import WORKLOAD, checksum, packet, sign, validate_state, verify, verify_assignment

SAMPLES=((-1.0,-1.0),(0.0,1.0),(1.0,3.0),(2.0,5.0))


def heartbeat(private,device,sequence,healthy=True):
    available=0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available=int(line.split()[1])*1024
                break
    except OSError:
        pass
    return sign(private,packet(device,sequence,"heartbeat",{
        "os":platform.system(),"architecture":platform.machine(),"available_ram":available,
        "available_disk":shutil.disk_usage(Path(private).parent).free,"healthy":healthy,"workload":WORKLOAD,
    }))


def initial(job):
    return {"schema":1,"workload":WORKLOAD,"job":job,"step":0,"weights":[0.,0.],
            "learning_rate":0.125,"optimizer":"sgd","dataset":"four-fixed-points-v1"}


def advance(state,steps):
    validate_state(state)
    if type(steps) is not int or not 1<=steps<=100 or state["step"]+steps>10000:
        raise ValueError("Invalid number of fixture steps")
    slope,bias=state["weights"]
    rate=state["learning_rate"]
    for _ in range(steps):
        residuals=[x*slope+bias-target for x,target in SAMPLES]
        slope-=rate*sum(x*err for (x,_),err in zip(SAMPLES,residuals))/len(SAMPLES)
        bias-=rate*sum(residuals)/len(SAMPLES)
    return {**state,"step":state["step"]+steps,"weights":[slope,bias]}


def run(private,device,sequence,lease,steps,bundle=None,trusted_source=None,clock=time.time):
    if (lease["device"]!=device or int(clock())>=lease["lease_until"]
            or type(lease["epoch"]) is not int or lease["epoch"]<1):
        raise ValueError("No active lease for this device")
    if bundle is None:
        if lease["restore_step"]!=-1:
            raise ValueError("Recovery requires the latest committed checkpoint")
        state=initial(lease["job"])
    else:
        if not trusted_source or trusted_source.strip()!=bundle["public_key"].encode().strip():
            raise ValueError("Checkpoint source key has not been pinned")
        source=verify(trusted_source,bundle["envelope"])
        body=source["body"]
        state=validate_state(body["state"])
        if (source["operation"]!="checkpoint" or state["job"]!=lease["job"]
                or checksum(state)!=body["sha256"] or state["step"]!=lease["restore_step"]):
            raise ValueError("Recovery checkpoint failed validation")
    updated=advance(state,steps)
    if int(clock())>=lease["lease_until"]:
        raise ValueError("Lease expired during computation")
    return sign(private,packet(device,sequence,"checkpoint",{
        "epoch":lease["epoch"],"state":updated,"sha256":checksum(updated),
    }))


def run_signed(private, device, sequence, envelope, controller_public_key,
               bundle=None, trusted_source=None, clock=time.time):
    payload = verify_assignment(controller_public_key, envelope)
    return run(private, device, sequence, payload["lease"], payload["steps"],
               bundle, trusted_source, clock=clock)
