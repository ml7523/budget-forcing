"""Single-sequence Transformers backend that preserves exact token IDs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from importlib.metadata import version
import time


@dataclass
class Chunk:
    ids: list[int]
    reason: str
    seconds: float


class HFBackend:
    def __init__(self, model_name: str, revision: str | None = None,
                 prompt_template: str = "{question}",
                 quantization: str = "none", bnb_quant_type: str = "nf4",
                 bnb_double_quant: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for model inference")
        self.torch = torch
        self.model_name = model_name
        self.requested_revision = revision
        self.quantization = quantization
        self.enable_thinking = True
        if prompt_template.count("{question}") != 1:
            raise ValueError("Prompt template must contain {question} exactly once")
        self.prompt_template = prompt_template
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        load_kwargs = {"revision": revision, "dtype": torch.bfloat16,
                       "device_map": "auto"}
        if quantization == "bnb4":
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=bnb_quant_type,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=bnb_double_quant,
            )
        elif quantization != "none":
            raise ValueError(f"Unknown quantization mode: {quantization}")
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs).eval()
        device_map = getattr(self.model, "hf_device_map", {})
        if any(str(device) in {"cpu", "disk"} for device in device_map.values()):
            raise RuntimeError(f"Model offloaded outside GPU: {device_map}; use a larger GPU")
        end_ids = self.tokenizer.encode("</think>", add_special_tokens=False)
        start_ids = self.tokenizer.encode("<think>", add_special_tokens=False)
        if len(end_ids) != 1 or len(start_ids) != 1:
            raise ValueError("Expected Qwen3 thinking delimiters to be single tokens")
        self.think_start_id = start_ids[0]
        self.think_end_id = end_ids[0]
        self.eos_ids = set(self.model.generation_config.eos_token_id if isinstance(
            self.model.generation_config.eos_token_id, list
        ) else [self.model.generation_config.eos_token_id])

    @classmethod
    def from_backend(cls, backend):
        """Adapt an already loaded SC TransformersBackend without loading weights.

        Keep the source model/tokenizer and its provenance checks. The adapter
        adds BF's single-sequence generate/encode/decode contract; Branch can
        continue using the original backend's continue_from_state method.
        """
        if isinstance(backend, cls):
            return backend
        for name in ("model", "tokenizer", "model_name", "enable_thinking",
                     "model_revision", "tokenizer_fingerprint", "generation_signature"):
            if not hasattr(backend, name):
                raise TypeError(f"Loaded backend is missing {name}")
        adapter = cls.__new__(cls)
        adapter._source_backend = backend
        adapter.model = backend.model
        adapter.tokenizer = backend.tokenizer
        adapter.model_name = backend.model_name
        adapter.enable_thinking = backend.enable_thinking
        adapter.requested_revision = getattr(backend, "requested_revision", None)
        quantization = getattr(backend, "quantization", None)
        if quantization is None and (
                getattr(adapter.model, "is_quantized", False) or
                getattr(adapter.model.config, "quantization_config", None)):
            raise ValueError("Quantized backend must declare its quantization mode")
        adapter.quantization = quantization or "none"
        start, end = adapter.encode("<think>"), adapter.encode("</think>")
        if len(start) != 1 or len(end) != 1:
            raise ValueError("Expected single-token Qwen3 thinking delimiters")
        adapter.think_start_id, adapter.think_end_id = start[0], end[0]
        eos = adapter.model.generation_config.eos_token_id
        if eos is None:
            eos = adapter.tokenizer.eos_token_id
        adapter.eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        return adapter

    def prompt_info(self, question: str) -> dict:
        # Match the teammate's historical _problem_inputs() construction.
        user_prompt = self.prompt_template.format(question=question).strip()
        chat_prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        ids = self.tokenizer(
            chat_prompt, add_special_tokens=False, return_tensors="pt"
        ).input_ids[0].tolist()
        return {"user_prompt": user_prompt, "chat_prompt": chat_prompt, "ids": ids}

    def prompt_ids(self, question: str) -> list[int]:
        return self.prompt_info(question)["ids"]

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def decode_clean(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def model_revision(self) -> str | None:
        if hasattr(self, "_source_backend"):
            return self._source_backend.model_revision()
        resolved = getattr(self.model.config, "_commit_hash", None)
        if resolved:
            return resolved
        requested = getattr(self, "requested_revision", None)
        if (isinstance(requested, str) and len(requested) == 40 and
                all(c in "0123456789abcdefABCDEF" for c in requested)):
            return requested
        return None

    def tokenizer_fingerprint(self) -> str:
        if hasattr(self, "_source_backend"):
            return self._source_backend.tokenizer_fingerprint()
        if not hasattr(self, "_tokenizer_fingerprint"):
            data = {"vocab": self.tokenizer.get_vocab(),
                    "chat_template": self.tokenizer.chat_template,
                    "special_tokens": self.tokenizer.special_tokens_map}
            self._tokenizer_fingerprint = hashlib.sha256(
                json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return self._tokenizer_fingerprint

    def generation_signature(self) -> str:
        if hasattr(self, "_source_backend"):
            return self._source_backend.generation_signature()
        data = {"generation_config": self.model.generation_config.to_dict(),
                "transformers": version("transformers"), "torch": version("torch"),
                "dtype": str(self.model.dtype)}
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    def generate(self, prefix: list[int], limit: int, seed: int, stop_on_think_end: bool = False,
                 *, temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20,
                 suppress_tokens: tuple[int, ...] = ()) -> Chunk:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, set_seed

        if limit < 1:
            return Chunk([], "length", 0.0)
        context_limit = getattr(self.model.config, "max_position_embeddings", None)
        if isinstance(context_limit, int) and len(prefix) + limit > context_limit:
            raise ValueError("Requested continuation exceeds model context length")
        think_end_id = self.think_end_id

        class StopThinking(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return input_ids[:, -1].eq(think_end_id)

        set_seed(seed)
        inputs = torch.tensor([prefix], device=self.model.device)
        options = dict(
            max_new_tokens=limit,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            pad_token_id=(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None
                          else self.tokenizer.eos_token_id),
        )
        if stop_on_think_end:
            options["stopping_criteria"] = StoppingCriteriaList([StopThinking()])
        if suppress_tokens:
            configured = self.model.generation_config.suppress_tokens or []
            options["suppress_tokens"] = sorted(set(configured).union(suppress_tokens))
        torch.cuda.synchronize(self.model.device)
        start = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(inputs, **options)
        torch.cuda.synchronize(self.model.device)
        seconds = time.perf_counter() - start
        ids = output[0, len(prefix):].tolist()
        if ids and ids[-1] == self.think_end_id and stop_on_think_end:
            reason = "think_end"
        elif ids and ids[-1] in self.eos_ids:
            reason = "eos"
        else:
            reason = "length"
        return Chunk(ids, reason, seconds)
