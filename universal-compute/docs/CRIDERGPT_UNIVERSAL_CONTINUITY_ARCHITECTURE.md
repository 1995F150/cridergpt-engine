# CriderGPT Universal Continuity Architecture 1.0

## Status

Implemented and tested an isolated Linux-to-Linux recovery pilot. It moved a real synthetic CPU training workload between two authorized physical machines. It did not move a production model, redirect the public website, install a daemon or interrupt a server.

## Runtime and protocol

`crider-continuity` is a Python CLI. The modules in `continuity/` provide a versioned JSON protocol, owner-operated Ed25519 key enrollment and revocation, signed heartbeats, finite resource admission, signed checkpoint state, a SQLite controller, and a deterministic portable CPU training agent. The authorized hosts exchanged state via existing authenticated SSH/SCP. Device private keys were generated on their respective hosts and stayed local.

The pilot advertises Linux platform and architecture, available RAM and free disk, and explicit maintenance status. It only admits the fixed synthetic workload and excludes stale, revoked or unhealthy devices. GPU, network and thermal failure monitoring have not been integrated. Available CPU or GPU capability in the Compute Engine registry does not grant production migration eligibility.

State carries a workload ID, job ID, step, model parameters, optimizer type, learning rate and fixed dataset identity. The controller verifies the signature and canonical SHA-256 before advancing the committed checkpoint. The recovering agent verifies the source key against a separately pinned public key and uses the exact checkpoint step named by the lease. This fixed SGD fixture has no optimizer slots, RNG or tokenizer. State encryption at rest and production model serialization are pending. Only synthetic model data was transferred.

## Coordination and backup

One SQLite authority on `pve` issues expiring leases with a monotonically increasing epoch. Checkpoint commits require the current device, epoch, lease and a strictly newer step. An immediate transaction arbitrates competing assignments. Agents check lease expiry before and after their bounded computation. This fences accepted writes under one controller. It does not fence arbitrary external processes or coordinate competing controller databases. A controller backup must remain offline until deliberately restored under a single authority. There is no automatic standby-controller promotion.

The backup command uses SQLite's consistent backup API, verifies integrity, and refuses to overwrite an existing snapshot. The staged operator API exposes status at `GET /v1/training/continuity` when configured with a known snapshot. It rejects unauthenticated clients. There is no live dashboard widget, inbound device endpoint, or automatic migration loop.

## Evidence

- **Source:** Ubuntu primary `cridegptrserver`, x86-64.
- **Destination:** Proxmox `pve`, x86-64.
- The Ubuntu agent computed and committed step 4. The test stopped sending the source agent's heartbeat while keeping the physical server running.
- After the test lease expired, the controller selected the authorized standby. The standby verified the predecessor's Ed25519 signature and checksum, restored step 4, and committed step 7.
- The recovered state matched an uninterrupted seven-step reference exactly. One uncommitted step was replayed. Zero previously committed steps were lost. The elapsed time from the simulated fault to the new commit was **10.934 seconds** with a 12-second test lease.
- A concurrent lease request and a validly signed late checkpoint from the old epoch were rejected. Unit tests also rejected an unauthorized device, revoked identity, replayed sequence, tampered signature and signed checkpoint with bad checksum.
- A controller snapshot was restored to a separate SQLite directory and recovered the exact signed step-7 checkpoint. This was an isolated backup restore, not tested controller failover.
- Four Compute/Continuity unit tests and three Training Control API tests passed. Actual cross-host results are in `/opt/cridergpt-private/continuity-smoke.nfPysg/result.json`.

## Operation and rollback

Use `crider-continuity keygen` locally on each explicitly approved device. Copy only public keys and use `enroll` on the controller. Have each agent sign a heartbeat with a monotonically increasing sequence. Feed it to `accept` over the authorized channel. For the synthetic pilot, `register-job`, `assign`, `run`, `accept`, and `restore` implement a supervised handoff. Never copy private keys between machines. A manual reassignment can exclude a device after the current lease expires. A source that is unavailable or in maintenance cannot qualify for a new assignment.

No services were enabled, so rollback is to stop using the pilot and archive its isolated databases and keys under restricted access. Any test-device identity may be revoked locally. Keep a backup copy offline.

## Remaining work

Linux x86-64 is the only verified platform. Windows, macOS, Android, iOS, ARM64 and Raspberry Pi OS are untested. Real workload adapters for Andromeda, image training and inference, encrypted sensitive state, independent checkpoint replication, continuous health supervision, production request routing, administrator notifications, quorum coordination, network-partition recovery, Wake-on-LAN, cross-GPU and cross-architecture training handoff, and mobile runtimes remain pending. Do not promote the pilot into production or interpret the synthetic result as proof that GPU state can migrate.
