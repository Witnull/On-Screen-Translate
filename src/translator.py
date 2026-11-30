import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Dict, Iterator, List, Tuple
import httpx

_BATCH_LINE_RE = re.compile(r"^(\d+)[\.:\)\-]\s*(.*)$")

LANG_NAMES = {
    "vi": "Vietnamese",
    "en": "English",
}

_VI_CHARS = frozenset(
    "ăâđêôơưĂÂĐÊÔƠƯ"
    "áàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"
    "ÁÀẢÃẠẤẦẨẪẬẮẰẲẴẶÉÈẺẼẸẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌỐỒỔỖỘỚỜỞỠỢÚÙỦŨỤỨỪỬỮỰÝỲỶỸỴ"
)


class LLMTranslator:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        target_lang: str = "vi",
        cache_size: int = 2000,
        max_batch_size: int = 12,
        max_workers: int = 4,
        provider: str = "local",
        model: str = "",
        api_key: str = "",
    ):
        self.provider = (provider or "local").lower()
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/chat/completions"):
            self.completions_url = self.base_url
        elif self.provider == "local" and not self.base_url.endswith("/v1"):
            self.completions_url = f"{self.base_url}/v1/chat/completions"
        else:
            self.completions_url = f"{self.base_url}/chat/completions"

        self.target_lang = target_lang
        self.cache_size = cache_size
        self.max_batch_size = max(1, max_batch_size)
        self.max_workers = max(1, max_workers)
        self.cache: OrderedDict[Tuple[str, str, str], str] = OrderedDict()
        self._cache_lock = threading.Lock()

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://screenhelper.local"
            headers["X-Title"] = "ScreenHelper"

        is_local_host = (
            "127.0.0.1" in self.base_url
            or "localhost" in self.base_url
            or self.provider == "local"
        )
        self.client = httpx.Client(
            headers=headers,
            timeout=httpx.Timeout(connect=10.0 if not is_local_host else 5.0, read=60.0, write=10.0, pool=60.0),
            limits=httpx.Limits(
                max_keepalive_connections=self.max_workers * 2,
                max_connections=self.max_workers * 4,
            ),
            trust_env=not is_local_host,  # Bypass proxy for local/ollama; allow proxy for remote APIs
        )
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_workers, thread_name_prefix="trans"
        )

    def switch_backend(
        self,
        base_url: str,
        provider: str = "local",
        model: str = "",
        api_key: str = "",
    ):
        """Hot-swaps the active translation backend (local <-> MegaLLM / Gemini / OpenRouter / Ollama / OpenAI)."""
        self.provider = (provider or "local").lower()
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/chat/completions"):
            self.completions_url = self.base_url
        elif self.provider == "local" and not self.base_url.endswith("/v1"):
            self.completions_url = f"{self.base_url}/v1/chat/completions"
        else:
            self.completions_url = f"{self.base_url}/chat/completions"

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://screenhelper.local"
            headers["X-Title"] = "ScreenHelper"

        is_local_host = (
            "127.0.0.1" in self.base_url
            or "localhost" in self.base_url
            or self.provider == "local"
        )
        old_client = self.client
        self.client = httpx.Client(
            headers=headers,
            timeout=httpx.Timeout(connect=10.0 if not is_local_host else 5.0, read=60.0, write=10.0, pool=60.0),
            limits=httpx.Limits(
                max_keepalive_connections=self.max_workers * 2,
                max_connections=self.max_workers * 4,
            ),
            trust_env=not is_local_host,
        )
        try:
            old_client.close()
        except Exception:
            pass

    def _make_payload(self, target: str, user_content: str, max_tokens: int, stream: bool) -> dict:
        payload: dict = {
            "messages": [
                {"role": "system", "content": self._system_prompt(target)},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.15,
            "top_p": 0.9,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if self.model:
            if self.provider == "openrouter" and "," in self.model:
                # OpenRouter native fallback routing on 429/upstream errors
                models = [m.strip() for m in self.model.split(",") if m.strip()]
                payload["models"] = models
            else:
                payload["model"] = self.model
        if self.provider == "local":
            payload["cache_prompt"] = True
        return payload

    def _post_with_retry(
        self, payload: dict, cancel_check: Callable[[], bool] | None = None
    ) -> httpx.Response | None:
        """Posts to completions_url with polite backoff retry on HTTP 429 / 503."""
        delays = (0.0, 1.2, 2.5) if self.provider != "local" else (0.0,)
        last_resp = None
        for attempt, delay in enumerate(delays):
            if delay > 0:
                if cancel_check and cancel_check():
                    return None
                time.sleep(delay)
            try:
                resp = self.client.post(self.completions_url, json=payload)
                last_resp = resp
                if resp.status_code == 200:
                    return resp
                if resp.status_code in (429, 502, 503) and attempt < len(delays) - 1:
                    print(f"[Translator] ({self.provider}) HTTP {resp.status_code}, retrying in {delays[attempt + 1]}s...")
                    continue
                print(f"[Translator Warning] ({self.provider}) HTTP {resp.status_code}: {resp.text[:160]}")
                return resp
            except Exception as e:
                print(f"[Translator Error] ({self.provider}) {e}")
                return None
        return last_resp

    @staticmethod
    def _batch_system_prompt(target: str) -> str:
        target_name = LANG_NAMES.get(target, "Vietnamese")
        return (
            f"You are an expert manga, literary, and software localizer translating into natural, idiomatic {target_name}.\n"
            f"Rules:\n"
            f"- Translate each numbered line by full semantic meaning using the other lines as context, NEVER word-for-word.\n"
            f"- Never output slash alternatives (like 'anh/cô'); pick the single best phrasing.\n"
            f"- Output ONLY the numbered translations in exact format '<id>: <translation>', one per line, no extra text."
        )

    def _translate_api_batch(
        self,
        pending: List[Tuple[int, str]],
        target: str,
        cancel_check: Callable[[], bool] | None = None,
    ) -> Dict[int, str]:
        """Translates all uncached items in ONE single API call to avoid cloud 429 rate limits."""
        lines = [f"{i + 1}: {text.replace(chr(10), ' ').strip()}" for i, (_, text) in enumerate(pending)]
        body = "\n".join(lines)
        payload = self._make_payload(
            target,
            body,
            max_tokens=self._estimate_max_tokens(body, cap=2048),
            stream=False,
        )
        payload["messages"][0]["content"] = self._batch_system_prompt(target)

        resp = self._post_with_retry(payload, cancel_check=cancel_check)
        if resp is None or resp.status_code != 200:
            return {}
        try:
            raw_out = resp.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            return {}

        parsed: Dict[int, str] = {}
        for line in raw_out.splitlines():
            m = _BATCH_LINE_RE.match(line.strip())
            if m:
                parsed[int(m.group(1))] = m.group(2).strip()

        out: Dict[int, str] = {}
        for local_i, (global_i, orig_text) in enumerate(pending):
            tr = parsed.get(local_i + 1)
            if tr:
                out[global_i] = self._clean_output(tr, orig_text.strip())
        return out

    def set_target_language(self, lang: str):
        if lang in LANG_NAMES:
            self.target_lang = lang

    @staticmethod
    def _cache_key(text: str, lang: str, context: str = "") -> Tuple[str, str, str]:
        norm = text.strip().lower()
        # For very short/ambiguous tokens (e.g. "开"), scope cache by panel context
        ctx_tag = ""
        if context and len(norm) <= 8:
            ctx_tag = hashlib.md5(context.encode("utf-8", errors="ignore")).hexdigest()[:8]
        return (norm, lang, ctx_tag)

    def _get_from_cache(self, text: str, lang: str, context: str = "") -> str | None:
        key = self._cache_key(text, lang, context)
        with self._cache_lock:
            val = self.cache.get(key)
            if val is not None:
                self.cache.move_to_end(key)
            return val

    def _add_to_cache(self, text: str, lang: str, translation: str, context: str = ""):
        key = self._cache_key(text, lang, context)
        with self._cache_lock:
            self.cache[key] = translation
            self.cache.move_to_end(key)
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)

    @staticmethod
    def _is_already_target(text: str, target: str) -> bool:
        if target == "vi":
            letters = sum(1 for c in text if c.isalpha())
            if letters >= 6:
                vi_count = sum(1 for c in text if c in _VI_CHARS)
                if vi_count / letters >= 0.12:
                    return True
        return False

    @staticmethod
    def _system_prompt(target: str) -> str:
        target_name = LANG_NAMES.get(target, "Vietnamese")
        if target == "vi":
            return (
                "You are an expert literary, manga, and software localizer translating into natural, idiomatic Vietnamese.\n"
                "Rules:\n"
                "- Translate by full semantic meaning and intent, NEVER word-for-word or stiff literal calques.\n"
                "- Use natural everyday Vietnamese vocabulary and fitting tone (expressive colloquial Vietnamese for manga/dialogue, concise standard Vietnamese for UI/menus).\n"
                "- Never output slash alternatives like 'anh/cô' or 'từ A/từ B'; always pick the single most natural wording.\n"
                "- If screen/panel context is provided, use it to disambiguate meaning, pronouns, and domain terms, but translate ONLY the target text.\n"
                "- Output ONLY the final Vietnamese translation with no notes, labels, or explanations."
            )
        return (
            f"You are an expert literary, manga, and software localizer translating into natural, idiomatic {target_name}.\n"
            f"Rules:\n"
            f"- Translate by full semantic meaning and intent, NEVER word-for-word.\n"
            f"- Use natural phrasing and fitting tone (expressive for manga/dialogue, concise for UI/menus).\n"
            f"- Never output slash alternatives; pick the single best wording.\n"
            f"- If screen/panel context is provided, use it to disambiguate meaning and tone, but translate ONLY the target text.\n"
            f"- Output ONLY the final {target_name} translation with no notes, labels, or explanations."
        )

    @staticmethod
    def _build_user_message(text: str, context: str = "") -> str:
        clean = text.strip()
        if context and context.strip() != clean:
            return f"Context from same screen:\n{context}\n\nTranslate ONLY this item:\n{clean}"
        return clean

    @staticmethod
    def _clean_output(raw: str, original: str) -> str:
        out = raw.strip()
        # Strip accidental wrapping quotes if original wasn't quoted
        if len(out) >= 2 and out[0] == out[-1] and out[0] in ('"', "'", "“", "”"):
            if not (original.startswith(out[0]) and original.endswith(out[-1])):
                out = out[1:-1].strip()
        return out

    @staticmethod
    def _estimate_max_tokens(text: str, cap: int = 1024) -> int:
        cjk_chars = sum(
            1 for c in text
            if (0x4E00 <= ord(c) <= 0x9FFF)
            or (0x3400 <= ord(c) <= 0x4DBF)
            or (0x3040 <= ord(c) <= 0x30FF)
            or (0xAC00 <= ord(c) <= 0xD7AF)
        )
        non_cjk = len(text) - cjk_chars
        est = max(96, int(cjk_chars * 4.5 + non_cjk * 0.9) + 64)
        return min(cap, est)

    def warmup(self):
        """Primes local llama-server KV cache (skipped for remote paid APIs)."""
        if self.provider != "local":
            return
        try:
            self.client.post(
                self.completions_url,
                json=self._make_payload(self.target_lang, "OK", max_tokens=8, stream=False),
            )
        except Exception:
            pass

    def translate_single(
        self,
        text: str,
        target_lang: str | None = None,
        context: str = "",
    ) -> str:
        """Translates a single bubble/item semantically using optional panel context."""
        if not text or not text.strip():
            return ""

        target = target_lang or self.target_lang
        if self._is_already_target(text, target):
            return text

        cached = self._get_from_cache(text, target, context)
        if cached is not None:
            return cached

        clean = text.strip()
        payload = self._make_payload(
            target,
            self._build_user_message(clean, context),
            max_tokens=self._estimate_max_tokens(clean, cap=1024),
            stream=False,
        )

        resp = self._post_with_retry(payload)
        if resp is not None and resp.status_code == 200:
            try:
                raw_out = resp.json()["choices"][0]["message"]["content"]
                translated = self._clean_output(raw_out, clean)
                if translated:
                    self._add_to_cache(text, target, translated, context)
                    return translated
            except Exception as e:
                print(f"[Translator Error] ({self.provider}) {e}")

        return text

    def translate_parallel(
        self,
        texts: List[str],
        target_lang: str | None = None,
        on_item_done: Callable[[int, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> List[str]:
        """
        Translates multiple bubbles/list items concurrently using llama-server's
        continuous batching slots (-np 4) while sharing the snipped panel's context
        for accurate semantic disambiguation (KV-cached via --cache-reuse).
        """
        if not texts:
            return []

        target = target_lang or self.target_lang
        # Build compact shared context from all items on the snipped panel (capped to keep TTFT fast)
        shared_ctx = ""
        if len(texts) > 1:
            joined = "\n".join(t.strip() for t in texts if t.strip())
            shared_ctx = joined[:600]

        results: List[str] = list(texts)
        pending: List[Tuple[int, str]] = []

        for idx, text in enumerate(texts):
            if cancel_check and cancel_check():
                return results
            if self._is_already_target(text, target):
                results[idx] = text
                if on_item_done:
                    on_item_done(idx, text)
                continue
            cached = self._get_from_cache(text, target, shared_ctx)
            if cached is not None:
                results[idx] = cached
                if on_item_done:
                    on_item_done(idx, cached)
            else:
                pending.append((idx, text))

        if not pending:
            return results

        if len(pending) == 1:
            idx, text = pending[0]
            if not (cancel_check and cancel_check()):
                tr = self.translate_single(text, target, context=shared_ctx)
                results[idx] = tr
                if on_item_done and not (cancel_check and cancel_check()):
                    on_item_done(idx, tr)
            return results

        # Remote cloud APIs (OpenRouter, MegaLLM, Gemini, Ollama Cloud, OpenAI):
        # Send ONE single batch request instead of N parallel calls to avoid HTTP 429 rate limits!
        if self.provider != "local":
            batch_out = self._translate_api_batch(pending, target, cancel_check=cancel_check)
            for idx, orig_text in pending:
                tr = batch_out.get(idx, orig_text)
                if idx in batch_out:
                    self._add_to_cache(orig_text, target, tr, shared_ctx)
                results[idx] = tr
                if on_item_done and not (cancel_check and cancel_check()):
                    on_item_done(idx, tr)
            return results

        future_map = {
            self._executor.submit(self.translate_single, text, target, shared_ctx): idx
            for idx, text in pending
        }
        for fut in as_completed(future_map):
            if cancel_check and cancel_check():
                for pending_fut in future_map:
                    pending_fut.cancel()
                break
            idx = future_map[fut]
            try:
                tr = fut.result()
            except Exception:
                tr = texts[idx]
            results[idx] = tr
            if on_item_done and not (cancel_check and cancel_check()):
                on_item_done(idx, tr)

        return results

    def translate_batch(self, texts: List[str], target_lang: str | None = None) -> List[str]:
        return self.translate_parallel(texts, target_lang=target_lang)

    def translate_single_stream(
        self,
        text: str,
        target_lang: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> Iterator[str]:
        """Streams a single semantic translation in real-time via SSE."""
        if not text or not text.strip():
            return

        target = target_lang or self.target_lang
        if self._is_already_target(text, target):
            yield text
            return

        cached = self._get_from_cache(text, target)
        if cached is not None:
            yield cached
            return

        clean = text.strip()
        payload = self._make_payload(
            target,
            clean,
            max_tokens=self._estimate_max_tokens(clean, cap=1024),
            stream=True,
        )

        parts: List[str] = []
        try:
            with self.client.stream("POST", self.completions_url, json=payload) as resp:
                if resp.status_code != 200:
                    yield text
                    return
                for line in resp.iter_lines():
                    if cancel_check and cancel_check():
                        return
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        delta = chunk["choices"][0].get("delta", {}).get("content")
                        if delta:
                            parts.append(delta)
                            yield "".join(parts)
                    except Exception:
                        continue
        except Exception:
            if not parts:
                yield text
                return

        final_text = self._clean_output("".join(parts), clean)
        if final_text and not (cancel_check and cancel_check()):
            self._add_to_cache(text, target, final_text)

    def close(self):
        self._executor.shutdown(wait=False)
        self.client.close()
