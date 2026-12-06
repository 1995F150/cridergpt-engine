"""Fail-closed policy for continuous training and hybrid release approval."""
from dataclasses import dataclass
import re

@dataclass(frozen=True)
class ResourceState:
    maintenance: bool
    authorized: bool
    telemetry_fresh: bool
    disk_free_bytes: int
    disk_reserve_bytes: int
    temperature_ok: bool
    memory_ok: bool

def may_dispatch(state):
    return (state.authorized is True and state.maintenance is False
            and state.telemetry_fresh is True and state.temperature_ok is True
            and state.memory_ok is True and state.disk_reserve_bytes > 0
            and state.disk_free_bytes > state.disk_reserve_bytes)

def version(value):
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+",value):
        raise ValueError("Expected numeric major.minor.patch")
    return tuple(map(int,value.split(".")))

def release_allowed(current, candidate, *, evaluated, compatible,
                    public_smoke, rollback_ready, automation_enabled=False,
                    operator_approved=False):
    if not all(x is True for x in (evaluated,compatible,public_smoke,rollback_ready)):
        return False
    old,new=version(current),version(candidate)
    if new<=old:
        return False
    if new[0]!=old[0]:
        return operator_approved is True
    return operator_approved is True or automation_enabled is True
