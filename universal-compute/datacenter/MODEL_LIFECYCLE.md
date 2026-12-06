# Model lifecycle integration contract

The registry records desired releases, not actual live model versions. Keep its database and artifacts private. Only a trusted local evaluator and release operator may call its mutation methods. Evaluation evidence must come from independent tests; booleans alone do not establish quality. Artifacts must be immutable and verified again at load time.

Engine adapter: stage candidate in standby, verify tokenizer and architecture, run text and declared modality smoke tests, then switch the shared inference router atomically. Preserve old instance for rollback. Both local chat and public Supabase chat-with-ai must report actual loaded model ID and release generation, not merely desired version. Verify authenticated public and local requests before declaring deployment successful. Never expose registry mutation endpoints publicly.

Vision regression: test approved image upload, MIME and size validation, encoder compatibility, routing to image analysis rather than generation, response serialization, and explicit unsupported-capability errors. Do not claim a text-only checkpoint understands images.

Plugin contracts distinguish RAG indexing from weight updates. Register only installed, tested implementations. Reuse existing engine retrieval with tenant isolation, provenance and deletion propagation. No private chat training by default. Training methods require approved pinned datasets and hardware capability checks. Automatic promotion remains disabled until evaluation, rollback and public route parity are independently verified.

Next: connect scheduler, actual training executors, signed manifests, authenticated worker transport, Windows/Linux installers, engine standby loader, Studio controls and public API tests. This branch does not deploy anything.
