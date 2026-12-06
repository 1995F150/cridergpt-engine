# Release safety and implementation status

The existing deployment/update.sh pulls the checked-out branch's upstream using --ff-only, preserves the environment and venv, installs systemd units and restarts inference/video services. It does not stage tests before pulling, rebuild compute shaders, verify a model release or automatically roll back. The live upstream and timer must be checked on each host before merging. Keep this draft branch separate from production. Do not assume branch commits are isolated if a server tracks this branch.

Reference compute contains real bounded CPU matrix multiplication, linear regression gradients/SGD and a timed benchmark. It is not general autograd, a GPU compiler, a memory allocator, distributed training, a model builder or a vision model. No unsupported backend is advertised. Existing Vulkan kernels and XPU trainer remain unchanged. Do not enable production dispatch until hardware tests, signed artifact validation, checkpoint recovery and public inference parity are verified.

Run local tests from universal-compute/datacenter: python -m unittest discover -v. Tests must pass in isolated staging before any deployment. No live server changes performed.
