"""LLM backend abstraction.

One interface over (a) OpenAI-style chat APIs reached through an HTTP proxy
and (b) local open-weight models served by vLLM. The evaluator
and repeat-driver only see ``generate(prompt, temperature, seed)`` so the
reproducibility study is backend-agnostic.

Determinism note: API models are not bit-deterministic even at temperature 0,
which is exactly the point: we measure *distributional* reproducibility
(N repeats -> distribution of answers), not identical outputs. Every call records
the model id + a call timestamp passed in by the caller (no wall-clock here).
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class LLMResponse:
    text: str
    model: str
    temperature: float
    seed: Optional[int] = None
    raw: dict = field(default_factory=dict)


class LLMBackend:
    """Base interface. Subclasses implement ``_complete``."""

    def __init__(self, model: str):
        self.model = model

    def generate(self, prompt: str, temperature: float = 0.0,
                 seed: Optional[int] = None, max_tokens: int = 512,
                 system: Optional[str] = None) -> LLMResponse:
        text, raw = self._complete(prompt, temperature, seed, max_tokens, system)
        return LLMResponse(text=text, model=self.model, temperature=temperature,
                           seed=seed, raw=raw)

    def _complete(self, prompt, temperature, seed, max_tokens, system):
        raise NotImplementedError


class OpenAIBackend(LLMBackend):
    """OpenAI-compatible chat completions via an HTTP proxy.

    Reads OPENAI_API_KEY / OPENAI_BASE_URL from env. Honours https_proxy
    if set. Lazy-imports openai so the
    module loads without the dep for offline development.
    """

    def __init__(self, model: str = "gpt-4o-mini", base_url: Optional[str] = None):
        super().__init__(model)
        self._base_url = base_url
        self._client = None

    def _ensure(self):
        if self._client is None:
            import os
            from openai import OpenAI
            # Per-request timeout + retries guard against occasional relay stalls
            # (some third-party OpenAI-compatible relays hang a request for minutes);
            # a stalled call then counts as unparseable rather than blocking the pool.
            self._client = OpenAI(
                api_key=os.environ.get("OPENAI_API_KEY"),
                base_url=self._base_url or os.environ.get("OPENAI_BASE_URL"),
                timeout=float(os.environ.get("OPENAI_TIMEOUT", "90")),
                max_retries=int(os.environ.get("OPENAI_MAX_RETRIES", "2")),
            )

    def _complete(self, prompt, temperature, seed, max_tokens, system):
        self._ensure()
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        # gpt-5 family quirks (behind some OpenAI-compatible gateways): only default temperature (=1) is
        # accepted, and the token cap uses max_completion_tokens, not max_tokens.
        is_gpt5 = self.model.startswith("gpt-5")
        kwargs = dict(model=self.model, messages=msgs)
        if is_gpt5:
            kwargs["max_completion_tokens"] = max_tokens
            # do NOT send temperature/seed — they raise bad_response_status_code
        else:
            kwargs["max_tokens"] = max_tokens
            kwargs["temperature"] = temperature
            if seed is not None:
                kwargs["seed"] = seed
            # ollama sizes its KV cache to the model's declared context length,
            # which for some models (deepseek-coder-v2: 163840) overflows a single
            # GPU and silently offloads to CPU, making inference unusably slow.
            # OLLAMA_NUM_CTX caps it via ollama's OpenAI-compatible options passthrough.
            import os
            num_ctx = os.environ.get("OLLAMA_NUM_CTX")
            if num_ctx:
                kwargs["extra_body"] = {"options": {"num_ctx": int(num_ctx)}}
        resp = self._client.chat.completions.create(**kwargs)
        usage = getattr(resp, "usage", None)
        meta = {"id": getattr(resp, "id", None),
                "tokens": getattr(usage, "total_tokens", None) if usage else None}
        return resp.choices[0].message.content, meta


class AzureOpenAIBackend(LLMBackend):
    """Azure OpenAI / Azure AI Foundry deployment with a PINNED model version.

    Unlike a public API alias, an Azure deployment is bound to one model version
    (e.g. gpt-5.5 2026-04-24), so repeated calls hit the same weights; any
    remaining run-to-run variation is serving nondeterminism, not version drift.
    The served model string and system_fingerprint are recorded per call.

    Env:
      AZURE_OPENAI_ENDPOINT     https://<resource>.cognitiveservices.azure.com
      AZURE_OPENAI_API_VERSION  default 2025-04-01-preview
      auth (first found): AZURE_OPENAI_API_KEY, AZURE_OPENAI_KEY_FILE, else an
                          Entra ID token from `az account get-access-token`
      AZURE_SEND_SAMPLING       "1" (default) sends temperature/seed; "0" omits them
      AZURE_REASONING_EFFORT    optional (minimal/low/medium/high) for reasoning models
    """

    def __init__(self, deployment: str):
        super().__init__(deployment)
        self._client = None

    @staticmethod
    def _token_provider():
        import json as _json
        import subprocess
        import time as _time
        cache = {"tok": None, "exp": 0.0}

        def get():
            if cache["tok"] is None or _time.time() > cache["exp"] - 300:
                out = subprocess.run(
                    ["az", "account", "get-access-token", "--resource",
                     "https://cognitiveservices.azure.com", "-o", "json"],
                    capture_output=True, text=True, check=True).stdout
                d = _json.loads(out)
                cache["tok"] = d["accessToken"]
                cache["exp"] = float(d.get("expires_on") or (_time.time() + 3000))
            return cache["tok"]
        return get

    def _ensure(self):
        if self._client is None:
            import os
            from openai import AzureOpenAI
            kw = dict(azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                      api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2025-04-01-preview"),
                      timeout=float(os.environ.get("OPENAI_TIMEOUT", "180")),
                      max_retries=int(os.environ.get("OPENAI_MAX_RETRIES", "4")))
            key = os.environ.get("AZURE_OPENAI_API_KEY")
            kf = os.environ.get("AZURE_OPENAI_KEY_FILE")
            if not key and kf and os.path.exists(os.path.expanduser(kf)):
                key = open(os.path.expanduser(kf)).read().strip()
            if key:
                kw["api_key"] = key
            else:
                kw["azure_ad_token_provider"] = self._token_provider()
            self._client = AzureOpenAI(**kw)

    def _complete(self, prompt, temperature, seed, max_tokens, system):
        import os
        self._ensure()
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        kwargs = dict(model=self.model, messages=msgs, max_completion_tokens=max_tokens)
        if os.environ.get("AZURE_SEND_SAMPLING", "1") == "1":
            kwargs["temperature"] = temperature
            if seed is not None:
                kwargs["seed"] = seed
        effort = os.environ.get("AZURE_REASONING_EFFORT")
        if effort:
            kwargs["reasoning_effort"] = effort
        resp = self._client.chat.completions.create(**kwargs)
        usage = getattr(resp, "usage", None)
        details = getattr(usage, "completion_tokens_details", None) if usage else None
        meta = {"id": getattr(resp, "id", None),
                "served_model": getattr(resp, "model", None),
                "system_fingerprint": getattr(resp, "system_fingerprint", None),
                "finish_reason": resp.choices[0].finish_reason,
                "tokens": getattr(usage, "total_tokens", None) if usage else None,
                "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
                "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
                "created": getattr(resp, "created", None)}
        return resp.choices[0].message.content, meta


class VLLMBackend(LLMBackend):
    """Local open-weight model via vLLM (Llama / DeepSeek) on the GPUs.

    Lazy-imports vllm; one engine per model, reused across calls.
    """

    def __init__(self, model: str, dtype: str = "auto", gpu_mem_frac: float = 0.9,
                 tensor_parallel: int = 1):
        super().__init__(model)
        self._dtype = dtype
        self._gpu_mem_frac = gpu_mem_frac
        self._tp = tensor_parallel
        self._engine = None

    def _ensure(self):
        if self._engine is None:
            from vllm import LLM
            self._engine = LLM(model=self.model, dtype=self._dtype,
                               gpu_memory_utilization=self._gpu_mem_frac,
                               tensor_parallel_size=self._tp)

    def _complete(self, prompt, temperature, seed, max_tokens, system):
        self._ensure()
        from vllm import SamplingParams
        full = (system + "\n\n" + prompt) if system else prompt
        sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=seed)
        out = self._engine.generate([full], sp)
        return out[0].outputs[0].text, {}


def get_backend(spec: str, **kw) -> LLMBackend:
    """Factory: 'openai:gpt-4o' / 'ollama:qwen2.5-coder:32b' / 'vllm:<model>'.

    'ollama:<model>' is served through ollama's OpenAI-compatible /v1 endpoint,
    so it maps to OpenAIBackend (base_url/api_key come from OPENAI_BASE_URL/
    OPENAI_API_KEY env, which the ollama runs set to localhost:11434). This lets
    native and the agent adapters share one --backend spec for the same model.
    """
    kind, _, model = spec.partition(":")
    if kind == "openai":
        return OpenAIBackend(model or "gpt-4o-mini", **kw)
    if kind == "ollama":
        # OpenAI-compatible; the model keeps its own colon (qwen2.5-coder:32b).
        return OpenAIBackend(model or "llama3.1", **kw)
    if kind == "vllm":
        return VLLMBackend(model, **kw)
    if kind == "azure":
        # azure:<deployment-name>; endpoint/auth from AZURE_OPENAI_* env
        return AzureOpenAIBackend(model, **kw)
    raise ValueError(f"unknown backend spec {spec!r}; use "
                     f"'openai:<model>' / 'ollama:<model>' / 'vllm:<model>' / 'azure:<deployment>'")
