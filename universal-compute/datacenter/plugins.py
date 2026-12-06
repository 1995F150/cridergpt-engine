"""Typed plugin contracts for trusted, locally installed development methods."""
from dataclasses import dataclass
from typing import Protocol, Mapping, Any

METHODS=frozenset({"sft","lora","qlora","continued_pretraining","dpo","distillation","multimodal","rag_index","evaluate"})
@dataclass(frozen=True)
class Request:
    method: str
    model_id: str
    manifest_sha256: str
    backend: str

class Plugin(Protocol):
    def run(self, request: Request) -> Mapping[str,Any]: ...

class Plugins:
    def __init__(self):
        self._plugins={}
    def register(self,method,plugin):
        if method not in METHODS or method in self._plugins:
            raise ValueError("Unknown or duplicate method")
        self._plugins[method]=plugin
    def available(self):
        return sorted(self._plugins)
    def run(self,request):
        if request.method not in self._plugins:
            raise NotImplementedError("No verified implementation installed")
        if len(request.manifest_sha256)!=64 or any(c not in "0123456789abcdef" for c in request.manifest_sha256):
            raise ValueError("Invalid manifest digest")
        return self._plugins[request.method].run(request)
