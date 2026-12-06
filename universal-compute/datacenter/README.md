# Data Center Edition — control-plane foundation

This isolated module does not replace the existing diagnostic queue, training scripts, or production services. It provides a durable SQLite schedule and job ledger with disabled-by-default schedules and workers, explicit backend selection, manifest digest references, lease renewal, revocation, and interrupted-job quarantine. Missed intervals coalesce rather than creating an unbounded backlog. A worker report is not a validated checkpoint.

Run local tests with Python 3.11+: `cd universal-compute/datacenter && python -m unittest -v`. Inspect a private database with `python control.py --db /private/path/jobs.db status`. The tick command only queues jobs. An operator must provision the private directory and call the Python administrative functions; there is no network API or executor yet.

## Release gates
- Connect existing approved dataset intake and training scripts through typed, pinned manifests. Verify licenses, hashes, storage reserve and explicit approval; digest syntax alone is not approval.
- Implement authenticated worker transport (per-device credentials, Tailscale ACLs, revocation, no arbitrary shell), Windows and Linux installers, hardware inventory and CPU/GPU execution. The local ledger trusts its caller and must not be exposed directly.
- Add verified checkpoint transfer, independent evaluation, manual reconciliation of interrupted jobs, and production promotion approval.
- Wire Training Studio to authenticated administrative API and real telemetry.
- Audit existing deployment updater. Poll approved revisions every 20 seconds, stage and test, drain at safe checkpoints, restart only affected services and roll back on failure. Do not enable unattended deployment until verified.
- Keep source and artifacts private where required; use per-host read-only credentials, signed releases and short-lived authorization. Local administrators can bypass software-only execution checks; do not claim absolute copy protection.
- Validate actual CPU and accelerator runs, restart recovery, network partition, storage exhaustion, resource limits, and sustained throughput before any production-grade claim.

No production deployment or performance claim is made by this change.
