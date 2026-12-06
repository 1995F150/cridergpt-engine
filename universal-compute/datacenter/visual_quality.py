"""Independent visual evaluation gates; scores must come from trusted evaluators."""
import math
METRICS=("anatomy","photorealism","environment","color","lighting","prompt","composition","retention")
def assess(baseline,candidate,target="anatomy",min_gain=.01,max_regression=.02):
    if target not in METRICS or not 0<min_gain<=1 or not 0<=max_regression<=1:
        raise ValueError("Invalid evaluation policy")
    for report in (baseline,candidate):
        if set(report)!=set(METRICS) or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in report.values()):
            raise ValueError("Complete normalized visual scores required")
    delta={k:candidate[k]-baseline[k] for k in METRICS}
    regressions=[k for k in METRICS if delta[k]<-max_regression]
    return {"accepted":delta[target]>=min_gain and not regressions,
            "regressions":regressions,"delta":delta,
            "next_experiment":"reduce_learning_rate_or_add_reviewed_replay" if regressions else "evaluate_next_candidate"}
