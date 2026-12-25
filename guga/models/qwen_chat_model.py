from __future__ import annotations

from collections.abc import Iterator
from threading import Event

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList
from transformers.generation.streamers import TextIteratorStreamer

from guga.types import GenerationConfig


class _CancelStoppingCriteria(StoppingCriteria):
    def __init__(self, cancel_event: Event) -> None:
        super().__init__()
        self._cancel_event = cancel_event

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:  # type: ignore[override]
        return self._cancel_event.is_set()


class QwenChatModel:
    """Text-only Qwen causal LM adapter (e.g. ``Qwen/Qwen2.5-0.5B-Instruct``).

    Complements :class:`QwenVLChatModel`, which targets the vision-language
    checkpoints (``Qwen2_5_VLForConditionalGeneration``). Small text-only Qwen
    models load through ``AutoModelForCausalLM`` and the standard chat template.
    """

    def __init__(self, model_id: str, cache_dir: str | None = None) -> None:
        self.model_id = model_id
        self.cache_dir = cache_dir

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=False,
            cache_dir=cache_dir,
        )

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=dtype,
                device_map="auto" if torch.cuda.is_available() else None,
                cache_dir=cache_dir,
                trust_remote_code=False,
            )
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map="auto" if torch.cuda.is_available() else None,
                cache_dir=cache_dir,
                trust_remote_code=False,
            )
        self.model.eval()

    def _build_prompt(self, messages: list[dict[str, str]]) -> str:
        chat_template = getattr(self.tokenizer, "chat_template", None)
        if chat_template and hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass

        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        parts.append("assistant:")
        return "\n".join(parts)

    def _tokenize(self, text: str) -> dict[str, torch.Tensor]:
        inputs = self.tokenizer(text, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        return inputs

    def generate_reply(self, messages: list[dict[str, str]], gen: GenerationConfig) -> str:
        text = self._build_prompt(messages)
        inputs = self._tokenize(text)
        in_len = int(inputs["input_ids"].shape[-1])

        with torch.inference_mode():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=gen.max_new_tokens,
                do_sample=True,
                temperature=gen.temperature,
                top_p=gen.top_p,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        gen_ids = out_ids[:, in_len:]
        return self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()

    def generate_reply_stream(
        self,
        messages: list[dict[str, str]],
        gen: GenerationConfig,
        cancel_event: Event | None = None,
    ) -> Iterator[str]:
        import threading

        text = self._build_prompt(messages)
        inputs = self._tokenize(text)

        if cancel_event is None:
            cancel_event = Event()

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        stopping = StoppingCriteriaList([_CancelStoppingCriteria(cancel_event)])

        def _run_generate() -> None:
            with torch.inference_mode():
                self.model.generate(
                    **inputs,
                    max_new_tokens=gen.max_new_tokens,
                    do_sample=True,
                    temperature=gen.temperature,
                    top_p=gen.top_p,
                    pad_token_id=self.tokenizer.eos_token_id,
                    streamer=streamer,
                    stopping_criteria=stopping,
                )

        thread = threading.Thread(target=_run_generate, daemon=True)
        thread.start()

        for piece in streamer:
            if piece:
                yield piece

        thread.join(timeout=5)
