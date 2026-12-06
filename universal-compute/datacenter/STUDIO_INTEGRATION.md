# Approved Studio architecture

The operator selected hybrid deployment, hybrid promotion, continuous training and both desktop and private web interfaces. The profile is declarative; it is not a running service. Both interfaces must use the same authenticated controller, with role-based authorization and no direct database access from clients.

Continuous scheduling must respect maintenance, fresh telemetry, storage reserve, thermal and memory limits. policy.py supplies pure policy predicates, not hardware sensors or scheduler integration. The independent watchdog must enforce limits even if Studio fails. Dataset approval and actual training execution remain required.

Hybrid releases use numeric major.minor.patch versions. Major changes require explicit operator approval. Minor/patch automation is disabled until standby inference, independent evaluation, authenticated public-route smoke tests and rollback are validated. The public smoke test must exercise the candidate through an isolated canary route before promotion; verify actual live local/public versions after promotion. A rollback is a separate privileged operation, not a version downgrade through normal promotion. Policy predicates do not authenticate callers or verify evidence.

Desktop worker: installable Windows/Linux agent with CPU-only fallback only when explicitly selected, hardware capability certification, per-device credentials, bounded job manifests, checkpoint transfer and revocation. Private web and desktop clients share controller API. Do not expose administrative endpoints on public inference routes.

Update detection every 20 seconds is a target, not enabled deployment. Stage approved signed releases and drain jobs before restarting affected services. Preserve current production API and model weights. No private data or credentials in this public repository.
