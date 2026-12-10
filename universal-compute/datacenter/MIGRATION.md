# Integration validation and migration gates

Use a separate checkout and a new SQLite database for evaluation. The Data Center ledger, existing Windows staging queue and production training schedules each own their current jobs. Do not import active jobs or allow two controllers to own them.

Run the compute and controller tests from the root with the engine test dependencies installed.

```sh
PYTHONPATH="$PWD/universal-compute" python -m pytest -q universal-compute
```

Build Vulkan fixtures in an isolated directory using existing compiler and Vulkan development tools. Pass the physical Vulkan device index shown by local hardware inventory. The CPU fixture and Vulkan fixture use the same input data.

```sh
work=$(mktemp -d)
bash universal-compute/backends/vulkan/build.sh / "$work/vulkan"
universal-compute/crider-compute benchmark --backend cpu
universal-compute/crider-compute benchmark --backend vulkan --artifacts "$work/vulkan" --device 0
"$work/vulkan/benchmark" "$work/vulkan/attention_backward.spv" 0 > "$work/attention.json"
python universal-compute/benchmarks/attention_backward.py "$work/attention.json" --expected-pci 1002 67df
```

Use the detected PCI vendor and device IDs in the final command. The attention reference requires PyTorch. These are fixture checks. Enable model-specific dispatch only after confirming forward, backward, optimizer and checkpoint behavior for that model.

An expired job retains ownership and enters the interrupted state. An interrupted worker is ineligible for new claims. Reconcile the actual worker process and checkpoint before designing or authorizing a requeue. The experimental ledger currently has no automated reconciliation or checkpoint resume operation.

Keep the current Windows worker on its existing smoke-job contract. A shared authenticated controller transport, connected Windows acceptance tests, signed update staging, workload drain and rollback verification are release gates. Existing engine update scripts must not be used to activate this candidate.
