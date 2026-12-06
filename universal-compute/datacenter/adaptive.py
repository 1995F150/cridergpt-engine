"""Bounded adaptive cycle planning from trusted held-out evaluation scores."""
import math
from dataclasses import dataclass

MODES={
 "intelligence":("reasoning","coding","knowledge","language","vision","agents"),
 "reasoning":("reasoning",), "coding":("coding",), "knowledge":("knowledge",),
 "multimodal":("vision",), "language":("language",), "agents":("agents",),
 "self_correction":("reasoning","coding","language"), "refresh":("knowledge",),
 "comprehensive":("reasoning","coding","knowledge","language","vision","agents")
}
METHOD={"reasoning":"sft","coding":"lora","knowledge":"rag_index",
        "language":"continued_pretraining","vision":"multimodal","agents":"sft"}

@dataclass(frozen=True)
class Budget:
    max_cycles: int
    max_steps: int
    target: float = .85
    min_gain: float = .01
    max_regression: float = .01

def scores(values):
    if not values or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in values.values()):
        raise ValueError("Invalid evaluation scores")

def plan(mode, baseline, budget, cycles_done, steps_done, installed):
    scores(baseline)
    if not (1<=budget.max_cycles<=100 and 1<=budget.max_steps<=100000 and 0<budget.target<=1):
        raise ValueError("Invalid cycle budget")
    if min(cycles_done,steps_done)<0:
        raise ValueError("Invalid usage")
    if cycles_done>=budget.max_cycles or steps_done>=budget.max_steps:
        return None
    domains=MODES[mode]
    if any(d not in baseline for d in domains):
        raise ValueError("Missing baseline evaluation")
    weak=[d for d in domains if baseline[d]<budget.target and METHOD[d] in installed]
    if not weak:
        return None
    domain=min(weak,key=lambda d:(baseline[d],d))
    return {"domain":domain,"method":METHOD[domain],"max_steps":min(1000,budget.max_steps-steps_done)}

def accept(domain, baseline, candidate, budget):
    scores(baseline); scores(candidate)
    if set(baseline)!=set(candidate) or domain not in baseline:
        raise ValueError("Evaluation suite mismatch")
    if not (0<budget.min_gain<=1 and 0<=budget.max_regression<=1):
        raise ValueError("Invalid acceptance thresholds")
    return (candidate[domain]-baseline[domain]>=budget.min_gain
            and all(candidate[d]>=baseline[d]-budget.max_regression for d in baseline))
