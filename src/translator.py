from contextlib import contextmanager
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
import hashlib
import json
import random
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Dict, Iterator, List, Optional, Set, Tuple
import httpx

from languages import (
    LANG_NAMES,
    LANG_NAMES_ZH,
    detect_source_lang,
    get_language_name,
    get_language_name_zh,
    is_already_target,
    normalize_lang_code,
)
from logger import get_logger

log = get_logger("translator")

_BATCH_LINE_RE = re.compile(r"^(?:\[)?(\d+)(?:\])?[\.:\)\-\s]\s*(.*)$")
_JSON_PAIR_RE = re.compile(r'"(\d+)"\s*:\s*"((?:\\.|[^"\\])*)"')
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json|text)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_PROMPT_LEAK_LINE_RE = re.compile(
    r"^(?:"
    r"translate the following.*|"
    r"please translate the following.*|"
    r"you are a (?:professional|skilled|native).*translator.*|"
    r"dịch đoạn(?: văn)? sau.*|"
    r"vui lòng dịch đoạn(?: văn)? sau.*|"
    r"bạn là một (?:dịch giả|biên dịch).*|"
    r"将以下文本翻译.*|"
    r"参考上面的信息.*"
    r")$",
    re.IGNORECASE,
)


@dataclass
class TranslationError:
    code: str           # e.g. "429", "401", "402", "404", "5xx", "Timeout", "Network", "Parse"
    short_label: str    # Concise HUD label, e.g. "429 5s", "401 Key", "Timeout"
    detail: str         # Full human-readable message for logs & HUD tooltip
    retry_after: float = 0.0


@dataclass
class BatchResult:
    translations: List[str]
    succeeded_indices: Set[int] = field(default_factory=set)
    error: Optional[TranslationError] = None


class _ClientSlot:
    """Ref-counted wrapper so hot-swapping httpx.Client never closes an in-use client."""

    def __init__(self, client: httpx.Client):
        self.client = client
        self._lock = threading.Lock()
        self._refs = 0
        self._retired = False

    def acquire(self) -> httpx.Client:
        with self._lock:
            self._refs += 1
            return self.client

    def release(self):
        should_close = False
        with self._lock:
            self._refs = max(0, self._refs - 1)
            if self._retired and self._refs == 0:
                should_close = True
        if should_close:
            try:
                self.client.close()
            except Exception:
                pass

    def retire(self):
        should_close = False
        with self._lock:
            self._retired = True
            if self._refs == 0:
                should_close = True
        if should_close:
            try:
                self.client.close()
            except Exception:
                pass


def _parse_retry_after(resp: httpx.Response) -> float:
    raw = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
    if not raw:
        return 0.0
    raw = raw.strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        return max(0.0, dt.timestamp() - time.time())
    except Exception:
        return 0.0


def _cancellable_sleep(seconds: float, cancel_check: Optional[Callable[[], bool]]) -> bool:
    """Sleeps up to `seconds`, returning True if cancelled early."""
    if seconds <= 0:
        return bool(cancel_check and cancel_check())
    end = time.monotonic() + seconds
    while True:
        if cancel_check and cancel_check():
            return True
        rem = end - time.monotonic()
        if rem <= 0:
            return False
        time.sleep(min(0.05, rem))


def _strip_reasoning(text: str) -> str:
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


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
        temperature: float = 0.4,
        style: str = "natural",
    ):
        self.target_lang = target_lang
        self.cache_size = cache_size
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_workers = max(1, int(max_workers))
        self.temperature = max(0.0, min(1.5, float(temperature)))
        self.style = (style or "natural").strip().lower()
        self.cache: OrderedDict[Tuple[str, str, str], str] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._client_lock = threading.Lock()
        self._client_slot: Optional[_ClientSlot] = None

        # Rate-limit / circuit-breaker state (for remote APIs)
        self._rate_lock = threading.Lock()
        self._cooldown_until: float = 0.0
        self._consecutive_429: int = 0
        self.last_error: Optional[TranslationError] = None
        # Per-(provider, model) capability fallback cache (if a model rejects json_schema or reasoning param)
        self._no_json_schema: Set[Tuple[str, str]] = set()
        self._no_reasoning_param: Set[Tuple[str, str]] = set()

        self.provider = "local"
        self.model = ""
        self.api_key = ""
        self.base_url = ""
        self.completions_url = ""

        self._configure_backend(base_url, provider, model, api_key)
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_workers, thread_name_prefix="trans"
        )

    @property
    def is_remote_api(self) -> bool:
        return self.provider != "local" and not (
            "127.0.0.1" in self.base_url or "localhost" in self.base_url
        )

    @property
    def is_translategemma(self) -> bool:
        return "translategemma" in (self.model or "").lower()

    @property
    def is_hymt(self) -> bool:
        m = (self.model or "").lower()
        return "hy-mt" in m or "hymt" in m or "hunyuan-mt" in m

    @property
    def is_specialized_mt(self) -> bool:
        return self.is_translategemma or self.is_hymt

    @staticmethod
    def _detect_source_lang(text: str, target: str) -> Tuple[str, str]:
        return detect_source_lang(text, target)

    def _build_translategemma_prompt(self, text: str, target: str) -> str:
        src_name, src_code = self._detect_source_lang(text, target)
        tgt_code = normalize_lang_code(target)
        tgt_name = get_language_name(tgt_code)
        return (
            f"You are a professional {src_name} ({src_code}) to {tgt_name} ({tgt_code}) translator. "
            f"Your goal is to accurately convey the meaning and nuances of the original {src_name} text "
            f"while adhering to {tgt_name} grammar, vocabulary, and cultural sensitivities. "
            f"Produce only the {tgt_name} translation, without any additional explanations or commentary. "
            f"Please translate the following {src_name} text into {tgt_name}:\n\n"
            f"{text.strip()}"
        )

    def _build_client(self, base_url: str, provider: str, api_key: str) -> httpx.Client:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if provider == "openrouter":
            headers["HTTP-Referer"] = "https://screenhelper.local"
            headers["X-Title"] = "ScreenHelper"

        is_local_host = (
            "127.0.0.1" in base_url
            or "localhost" in base_url
            or provider == "local"
        )
        return httpx.Client(
            headers=headers,
            timeout=httpx.Timeout(
                connect=10.0 if not is_local_host else 5.0,
                read=60.0,
                write=10.0,
                pool=60.0,
            ),
            limits=httpx.Limits(
                max_keepalive_connections=self.max_workers * 2,
                max_connections=self.max_workers * 4,
            ),
            trust_env=not is_local_host,
        )

    def _configure_backend(self, base_url: str, provider: str, model: str, api_key: str):
        prov = (provider or "local").lower()
        clean_url = base_url.rstrip("/")
        if clean_url.endswith("/chat/completions"):
            comp_url = clean_url
        elif prov == "local" and not clean_url.endswith("/v1"):
            comp_url = f"{clean_url}/v1/chat/completions"
        else:
            comp_url = f"{clean_url}/chat/completions"

        new_slot = _ClientSlot(self._build_client(clean_url, prov, api_key))
        with self._client_lock:
            old_slot = self._client_slot
            self.provider = prov
            self.model = model
            self.api_key = api_key
            self.base_url = clean_url
            self.completions_url = comp_url
            self._client_slot = new_slot
        if old_slot is not None:
            old_slot.retire()

        with self._rate_lock:
            self._cooldown_until = 0.0
            self._consecutive_429 = 0
            self.last_error = None

    def switch_backend(
        self,
        base_url: str,
        provider: str = "local",
        model: str = "",
        api_key: str = "",
    ):
        """Thread-safely hot-swaps the active translation backend."""
        self._configure_backend(base_url, provider, model, api_key)

    @contextmanager
    def _use_client(self):
        with self._client_lock:
            slot = self._client_slot
            url = self.completions_url
            prov = self.provider
        if slot is None:
            raise RuntimeError("Translator client is closed")
        client = slot.acquire()
        try:
            yield client, url, prov
        finally:
            slot.release()

    def get_cooldown_remaining(self) -> float:
        with self._rate_lock:
            return max(0.0, self._cooldown_until - time.monotonic())

    def _record_success(self):
        with self._rate_lock:
            self._consecutive_429 = 0
            self._cooldown_until = 0.0
            self.last_error = None

    def _record_rate_limit(self, retry_after_header: float) -> float:
        with self._rate_lock:
            self._consecutive_429 += 1
            if retry_after_header > 0:
                cooldown = min(60.0, max(2.0, retry_after_header))
            else:
                # Progressive backoff: 4s, 8s, 15s, 30s
                steps = (4.0, 8.0, 15.0, 30.0)
                idx = min(self._consecutive_429 - 1, len(steps) - 1)
                cooldown = steps[idx] + random.uniform(0.0, 0.75)
            self._cooldown_until = max(self._cooldown_until, time.monotonic() + cooldown)
            return cooldown

    def _classify_http_error(self, provider: str, resp: httpx.Response) -> TranslationError:
        status = resp.status_code
        snippet = ""
        try:
            body = resp.json()
            if isinstance(body, dict):
                err = body.get("error")
                if isinstance(err, dict):
                    snippet = str(err.get("message") or err.get("code") or "")
                elif err:
                    snippet = str(err)
        except Exception:
            pass
        if not snippet:
            snippet = (resp.text or "")[:180].strip()

        if status == 429:
            retry_after = _parse_retry_after(resp)
            cooldown = self._record_rate_limit(retry_after)
            return TranslationError(
                code="429",
                short_label=f"429 {int(round(cooldown))}s",
                detail=f"({provider}) HTTP 429 Rate Limited (cooldown {cooldown:.1f}s): {snippet}",
                retry_after=cooldown,
            )
        if status in (401, 403):
            return TranslationError(
                code=str(status),
                short_label=f"{status} Key",
                detail=f"({provider}) HTTP {status} Authentication failed: {snippet}",
            )
        if status == 402:
            return TranslationError(
                code="402",
                short_label="402 Quota",
                detail=f"({provider}) HTTP 402 Insufficient credits/quota: {snippet}",
            )
        if status == 404:
            return TranslationError(
                code="404",
                short_label="404 Model",
                detail=f"({provider}) HTTP 404 Endpoint or model not found: {snippet}",
            )
        if status >= 500:
            return TranslationError(
                code=str(status),
                short_label=f"{status} Srv",
                detail=f"({provider}) HTTP {status} Upstream server error: {snippet}",
            )
        return TranslationError(
            code=str(status),
            short_label=f"HTTP {status}",
            detail=f"({provider}) HTTP {status}: {snippet}",
        )

    def _build_hymt_prompt(self, text: str, target: str, context: str = "") -> str:
        """
        Official Tencent HY-MT1.5 prompt template:
        - Uses Chinese instruction framing when source is Chinese (ZH).
        - Uses English instruction framing for non-Chinese text (prevents 1.8B model
          from accidentally translating English context blocks).
        - Only attaches context for genuinely ambiguous short segments or Chinese context,
          capped cleanly so the 1.8B model never echoes surrounding bubbles.
        """
        clean = text.strip()
        tgt_en = get_language_name(target)
        tgt_zh = get_language_name_zh(target)
        _, src_code = self._detect_source_lang(clean, target)

        ctx = context.strip() if context else ""
        # HY-MT1.5's native contextual template is trained on Chinese framing and works
        # reliably for Chinese source text (e.g. 开 -> Mở vs Bật), whereas 1.8B tends to
        # echo English context blocks on 1-word English inputs.
        if ctx and ctx != clean and src_code == "zh":
            return (
                f"{ctx[:240]}\n"
                f"参考上面的信息，把下面的文本翻译成{tgt_zh}，注意不需要翻译上文，也不要额外解释：\n\n"
                f"{clean}"
            )

        if src_code == "zh":
            return (
                f"将以下文本翻译为{tgt_zh}，注意只需要输出翻译后的结果，不要额外解释：\n\n"
                f"{clean}"
            )
        return (
            f"Translate the following segment into {tgt_en}, without additional explanation.\n\n"
            f"{clean}"
        )

    def _make_payload(
        self,
        target: str,
        user_content: str,
        max_tokens: int,
        stream: bool,
        context: str = "",
    ) -> dict:
        if self.is_translategemma:
            payload: dict = {
                "messages": [
                    {"role": "user", "content": self._build_translategemma_prompt(user_content, target)},
                ],
                "temperature": min(self.temperature, 0.35),
                "top_p": 0.9,
                "max_tokens": max_tokens,
                "stream": stream,
            }
            if self.provider == "local":
                payload["cache_prompt"] = True
                payload["top_k"] = 40
            elif self.model:
                payload["model"] = self.model
            return payload

        if self.is_hymt:
            payload = {
                "messages": [
                    {"role": "user", "content": self._build_hymt_prompt(user_content, target, context)},
                ],
                # Cap HY-MT1.5 at 0.7 (above 0.7, 1.8B models start echoing/leaking instructions)
                "temperature": min(self.temperature, 0.7),
                "top_p": 0.65,
                "top_k": 20,
                "repeat_penalty": 1.05,
                "max_tokens": max_tokens,
                "stream": stream,
            }
            if self.provider == "local":
                payload["cache_prompt"] = True
            elif self.model:
                payload["model"] = self.model
            return payload

        payload = {
            "messages": [
                {"role": "system", "content": self._system_prompt(target)},
                {"role": "user", "content": user_content},
            ],
            "temperature": self.temperature,
            "top_p": 0.9,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if self.model:
            if self.provider == "openrouter" and "," in self.model:
                models = [m.strip() for m in self.model.split(",") if m.strip()]
                payload["models"] = models
            else:
                payload["model"] = self.model
        if self.provider == "local":
            payload["cache_prompt"] = True
            payload["top_k"] = 40
        elif self.provider == "openrouter" and (self.provider, self.model) not in self._no_reasoning_param:
            # Prevent reasoning models (e.g. Nemotron/DeepSeek/ERNIE) from burning tokens
            # in hidden reasoning fields and returning empty `content: ""`
            payload["reasoning"] = {"enabled": False}
        return payload

    @staticmethod
    def _build_batch_json_schema(count: int) -> dict:
        keys = [str(i + 1) for i in range(count)]
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "batch_translations",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {k: {"type": "string"} for k in keys},
                    "required": keys,
                    "additionalProperties": False,
                },
            },
        }

    def _post_with_retry(
        self,
        payload: dict,
        cancel_check: Optional[Callable[[], bool]] = None,
        timeout_s: Optional[float] = None,
        is_live: bool = False,
    ) -> Tuple[Optional[httpx.Response], Optional[TranslationError]]:
        """
        Posts to completions_url with polite, cancellable retry on transient errors.
        In live mode on remote APIs, fails fast on HTTP 429 after recording cooldown
        so the live watcher can display a countdown and stay responsive.
        """
        if is_live and self.provider != "local":
            delays = (0.0,)
        elif self.provider != "local":
            delays = (0.0, 1.2, 2.5)
        else:
            delays = (0.0,)

        last_err: Optional[TranslationError] = None
        for attempt, delay in enumerate(delays):
            if delay > 0 and _cancellable_sleep(delay, cancel_check):
                return None, None
            if cancel_check and cancel_check():
                return None, None

            try:
                with self._use_client() as (client, url, prov):
                    kwargs = {"json": payload}
                    if timeout_s is not None:
                        kwargs["timeout"] = httpx.Timeout(
                            connect=min(10.0, timeout_s),
                            read=timeout_s,
                            write=10.0,
                            pool=timeout_s,
                        )
                    resp = client.post(url, **kwargs)
            except httpx.TimeoutException as e:
                last_err = TranslationError(
                    code="Timeout",
                    short_label="Timeout",
                    detail=f"({self.provider}) Request timed out: {e}",
                )
                log.warning(last_err.detail)
                if attempt < len(delays) - 1:
                    continue
                self.last_error = last_err
                return None, last_err
            except Exception as e:
                last_err = TranslationError(
                    code="Network",
                    short_label="Net Err",
                    detail=f"({self.provider}) Request failed: {e}",
                )
                log.warning(last_err.detail)
                self.last_error = last_err
                return None, last_err

            if resp.status_code == 200:
                self._record_success()
                return resp, None

            err = self._classify_http_error(prov, resp)
            last_err = err
            log.warning(err.detail)

            if resp.status_code in (429, 502, 503) and attempt < len(delays) - 1:
                extra_wait = err.retry_after if resp.status_code == 429 else 0.0
                wait_s = max(delays[attempt + 1], min(extra_wait, 6.0))
                if _cancellable_sleep(wait_s, cancel_check):
                    return None, None
                continue

            self.last_error = err
            return resp, err

        self.last_error = last_err
        return None, last_err

    def _style_instruction(self, target: str) -> str:
        is_vi = normalize_lang_code(target) == "vi"
        if self.style == "concise":
            return (
                "Keep translations ultra-concise and punchy for UI labels, menus, and compact game boxes."
            )
        if self.style == "literal":
            return (
                "Prioritize precision and faithful terminology for technical docs, code, and UI."
            )
        if is_vi:
            return (
                "Use smooth, expressive everyday Vietnamese for dialogue/manga, natural Hán-Việt for Chinese fantasy/cultivation titles & terms (e.g. Yêu Thần Ký, Võ Luyện Đỉnh Phong), "
                "and concise standard Vietnamese for UI/menus. Avoid stiff word-for-word calques and do NOT copy English Title Case."
            )
        return (
            "Use smooth, idiomatic, native-sounding phrasing that matches the tone (expressive for manga/dialogue, concise for UI/menus); avoid stiff literal calques."
        )

    def _batch_system_prompt(self, target: str) -> str:
        target_name = get_language_name(target)
        style_rule = self._style_instruction(target)
        return (
            f"You are a skilled native {target_name} localizer (manga, games, apps, web).\n"
            f"Translate each numbered item in the JSON object into fluent, natural {target_name} by full meaning using the other items as context.\n"
            f"- {style_rule}\n"
            f"- Keep brand names, proper nouns, and code terms natural. Never output slash alternatives (like 'anh/cô').\n"
            f"- Return ONLY a valid JSON object mapping each string ID (\"1\", \"2\", ...) to its {target_name} translation, with no extra text."
        )

    @staticmethod
    def _parse_batch_response(raw_out: str, expected_count: int) -> Dict[int, str]:
        """
        Robustly parses batch LLM output:
        1. Strips <think>...</think> reasoning blocks and markdown fences.
        2. Tries JSON object {"1": "..."} or JSON array ["..."].
        3. Falls back to numbered-line parsing ("1: ...", "1. ...", "[1] ...").
        """
        cleaned = _strip_reasoning(raw_out)
        if not cleaned:
            return {}

        fence_match = _CODE_FENCE_RE.search(cleaned)
        candidate = fence_match.group(1).strip() if fence_match else cleaned

        # Attempt 1: JSON object or array
        parsed_json = None
        for blob in (candidate,):
            try:
                parsed_json = json.loads(blob)
                break
            except Exception:
                # Try extracting the outermost {...} or [...]
                obj_start = blob.find("{")
                obj_end = blob.rfind("}")
                if obj_start != -1 and obj_end > obj_start:
                    try:
                        parsed_json = json.loads(blob[obj_start : obj_end + 1])
                        break
                    except Exception:
                        pass
                arr_start = blob.find("[")
                arr_end = blob.rfind("]")
                if arr_start != -1 and arr_end > arr_start:
                    try:
                        parsed_json = json.loads(blob[arr_start : arr_end + 1])
                        break
                    except Exception:
                        pass

        parsed: Dict[int, str] = {}
        if isinstance(parsed_json, dict):
            for k, v in parsed_json.items():
                try:
                    num = int(str(k).strip())
                except ValueError:
                    continue
                if isinstance(v, str) and v.strip():
                    parsed[num] = v.strip()
            if parsed:
                return parsed
        elif isinstance(parsed_json, list):
            for i, v in enumerate(parsed_json, start=1):
                if isinstance(v, str) and v.strip():
                    parsed[i] = v.strip()
            if parsed:
                return parsed

        # Attempt 1b: Partial/truncated JSON recovery (e.g. model hit max_tokens mid-object)
        for m in _JSON_PAIR_RE.finditer(candidate):
            try:
                num = int(m.group(1))
                val = json.loads(f'"{m.group(2)}"').strip()
                if 1 <= num <= expected_count and val:
                    parsed[num] = val
            except Exception:
                continue
        if parsed:
            return parsed

        # Attempt 2: Numbered lines fallback
        current_id: Optional[int] = None
        buf: Dict[int, List[str]] = {}
        for raw_line in candidate.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            m = _BATCH_LINE_RE.match(line)
            if m:
                num = int(m.group(1))
                if 1 <= num <= expected_count:
                    current_id = num
                    buf.setdefault(num, []).append(m.group(2).strip())
                    continue
            if current_id is not None:
                buf[current_id].append(line)

        for num, parts in buf.items():
            joined = " ".join(p for p in parts if p).strip()
            if joined:
                parsed[num] = joined

        return parsed

    @staticmethod
    def _extract_message_content(resp: httpx.Response) -> Tuple[str, str]:
        """Returns (content_text, diagnostic_note)."""
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return "", "no choices"
        choice = choices[0]
        msg = choice.get("message") or {}
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        text = str(content or "").strip()
        if text:
            return text, ""
        finish = choice.get("finish_reason") or "unknown"
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
        diag = f"empty content (finish_reason={finish}, reasoning_len={len(str(reasoning))})"
        return "", diag

    def _translate_api_batch_chunk(
        self,
        pending: List[Tuple[int, str]],
        target: str,
        on_item_done: Optional[Callable[[int, str, bool], None]] = None,
        shared_ctx: str = "",
        cancel_check: Optional[Callable[[], bool]] = None,
        timeout_s: Optional[float] = None,
        is_live: bool = False,
    ) -> Tuple[Dict[int, str], Optional[TranslationError]]:
        """
        Translates one chunk of uncached items via SSE streaming + strict JSON Schema.
        Emits each completed `"id": "translation"` item via `on_item_done` the instant
        its JSON value finishes streaming so bubbles appear progressively in real time!
        """
        input_obj = {
            str(i + 1): text.replace("\r\n", " ").replace("\n", " ").strip()
            for i, (_, text) in enumerate(pending)
        }
        body = json.dumps(input_obj, ensure_ascii=False)
        is_remote = self.provider != "local"
        payload = self._make_payload(
            target,
            body,
            max_tokens=self._estimate_max_tokens(
                body,
                cap=4096 if is_remote else 2048,
                is_batch=True,
                is_remote=is_remote,
            ),
            stream=True,
        )
        payload["messages"][0]["content"] = self._batch_system_prompt(target)

        model_key = (self.provider, self.model)
        if model_key not in self._no_json_schema:
            payload["response_format"] = self._build_batch_json_schema(len(pending))

        out: Dict[int, str] = {}
        emitted: Set[int] = set()
        local_to_global = {i + 1: (g_idx, orig) for i, (g_idx, orig) in enumerate(pending)}

        def _emit_if_new(local_num: int, raw_val: str):
            if local_num in emitted or local_num not in local_to_global:
                return
            g_idx, orig_text = local_to_global[local_num]
            tr = self._clean_output(raw_val, orig_text.strip())
            if not tr:
                return
            emitted.add(local_num)
            out[g_idx] = tr
            self._add_to_cache(orig_text, target, tr, shared_ctx)
            if on_item_done and not (cancel_check and cancel_check()):
                on_item_done(g_idx, tr, True)

        def _run_stream(req_payload: dict) -> Tuple[str, str, Optional[TranslationError]]:
            raw_parts: List[str] = []
            finish_reason = ""
            reasoning_len = 0
            try:
                with self._use_client() as (client, url, prov):
                    kwargs: dict = {"json": req_payload}
                    if timeout_s is not None:
                        kwargs["timeout"] = httpx.Timeout(
                            connect=min(10.0, timeout_s),
                            read=timeout_s,
                            write=10.0,
                            pool=timeout_s,
                        )
                    with client.stream("POST", url, **kwargs) as resp:
                        if resp.status_code != 200:
                            resp.read()
                            err = self._classify_http_error(prov, resp)
                            log.warning(err.detail)
                            return "", "", err

                        for line in resp.iter_lines():
                            if cancel_check and cancel_check():
                                return "".join(raw_parts), "cancelled", None
                            if not line or not line.startswith("data: "):
                                continue
                            data = line[6:].strip()
                            if data == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data)
                                choice = (chunk.get("choices") or [{}])[0]
                                if choice.get("finish_reason"):
                                    finish_reason = str(choice["finish_reason"])
                                delta_obj = choice.get("delta") or {}
                                r_delta = delta_obj.get("reasoning") or delta_obj.get("reasoning_content")
                                if r_delta:
                                    reasoning_len += len(str(r_delta))
                                delta = delta_obj.get("content")
                                if delta:
                                    raw_parts.append(delta)
                                    # Incrementally emit any newly completed JSON key/value pairs
                                    if len(emitted) < len(pending):
                                        visible = _strip_reasoning("".join(raw_parts))
                                        for m in _JSON_PAIR_RE.finditer(visible):
                                            num = int(m.group(1))
                                            if num not in emitted and num in local_to_global:
                                                try:
                                                    val = json.loads(f'"{m.group(2)}"').strip()
                                                    if val:
                                                        _emit_if_new(num, val)
                                                except Exception:
                                                    continue
                            except Exception:
                                continue
            except httpx.TimeoutException as e:
                err = TranslationError(
                    code="Timeout",
                    short_label="Timeout",
                    detail=f"({self.provider}) Batch stream timed out: {e}",
                )
                log.warning(err.detail)
                return "".join(raw_parts), "", err
            except Exception as e:
                err = TranslationError(
                    code="Network",
                    short_label="Net Err",
                    detail=f"({self.provider}) Batch stream failed: {e}",
                )
                log.warning(err.detail)
                return "".join(raw_parts), "", err

            full_text = "".join(raw_parts).strip()
            diag = (
                ""
                if full_text
                else f"empty content (finish_reason={finish_reason or 'unknown'}, reasoning_len={reasoning_len})"
            )
            return full_text, diag, None

        raw_out, diag, err = _run_stream(payload)

        # Auto-fallback if a provider/model rejects json_schema or reasoning param (HTTP 400/422)
        if err is not None and err.code in ("400", "422") and (
            "response_format" in payload or "reasoning" in payload
        ):
            retry_payload = dict(payload)
            if "response_format" in retry_payload:
                self._no_json_schema.add(model_key)
                retry_payload.pop("response_format", None)
            if "reasoning" in retry_payload and "reasoning" in err.detail.lower():
                self._no_reasoning_param.add(model_key)
                retry_payload.pop("reasoning", None)
            log.info(
                "(%s) Retrying batch stream without strict schema/reasoning param after HTTP %s",
                self.provider,
                err.code,
            )
            raw_out, diag, err = _run_stream(retry_payload)

        if err is not None:
            self.last_error = err
            return out, err
        if cancel_check and cancel_check():
            return out, None

        # Final pass: catch any remaining items (e.g. JSON array or numbered-line fallback)
        if len(emitted) < len(pending) and raw_out:
            parsed = self._parse_batch_response(raw_out, len(pending))
            for local_num, val in parsed.items():
                _emit_if_new(local_num, val)

        if not out:
            preview = raw_out[:160] if raw_out else diag
            parse_err = TranslationError(
                code="Parse",
                short_label="Empty" if not raw_out else "Parse Err",
                detail=f"({self.provider}) Could not parse batch output: {preview}",
            )
            log.warning(parse_err.detail)
            self.last_error = parse_err
            return {}, parse_err

        self._record_success()
        return out, None

    def set_target_language(self, lang: str):
        norm = normalize_lang_code(lang)
        if norm:
            self.target_lang = norm

    def set_temperature(self, temp: float):
        self.temperature = max(0.0, min(1.5, float(temp)))

    def set_style(self, style: str):
        s = (style or "natural").strip().lower()
        if s in ("natural", "concise", "literal"):
            self.style = s
            with self._cache_lock:
                self.cache.clear()

    @staticmethod
    def _cache_key(text: str, lang: str, context: str = "") -> Tuple[str, str, str]:
        norm = text.strip().lower()
        ctx_tag = ""
        if context and len(norm) <= 8:
            ctx_tag = hashlib.md5(context.encode("utf-8", errors="ignore")).hexdigest()[:8]
        return (norm, lang, ctx_tag)

    def _get_from_cache(self, text: str, lang: str, context: str = "") -> Optional[str]:
        key = self._cache_key(text, lang, context)
        with self._cache_lock:
            val = self.cache.get(key)
            if val is not None:
                self.cache.move_to_end(key)
            return val

    def _add_to_cache(self, text: str, lang: str, translation: str, context: str = ""):
        if not translation:
            return
        key = self._cache_key(text, lang, context)
        with self._cache_lock:
            self.cache[key] = translation
            self.cache.move_to_end(key)
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)

    @staticmethod
    def _is_already_target(text: str, target: str) -> bool:
        return is_already_target(text, target)

    def _system_prompt(self, target: str) -> str:
        target_name = get_language_name(target)
        style_rule = self._style_instruction(target)
        return (
            f"You are a skilled native {target_name} localizer (manga, games, apps, web).\n"
            f"Translate into fluent, natural {target_name} by full meaning.\n"
            f"- {style_rule}\n"
            f"- Keep brand names, proper nouns, and code terms natural. Never output slash alternatives (like 'anh/cô').\n"
            f"- If screen context is provided, use it only to disambiguate pronouns and meaning. Output ONLY the final {target_name} translation."
        )

    @staticmethod
    def _build_user_message(text: str, context: str = "") -> str:
        clean = text.strip()
        if context and context.strip() != clean:
            return f"Context from same screen:\n{context}\n\nTranslate ONLY this item:\n{clean}"
        return clean

    @staticmethod
    def _clean_output(raw: str, original: str) -> str:
        out = _strip_reasoning(raw)
        if not out:
            return ""
        # Strip any leaked instruction/prompt lines echoed by small MT models
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        filtered = [ln for ln in lines if not _PROMPT_LEAK_LINE_RE.match(ln)]
        out = "\n".join(filtered).strip() if filtered else out
        if len(out) >= 2 and out[0] == out[-1] and out[0] in ('"', "'", "“", "”"):
            if not (original.startswith(out[0]) and original.endswith(out[-1])):
                out = out[1:-1].strip()
        return out

    @staticmethod
    def _estimate_max_tokens(
        text: str,
        cap: int = 1024,
        is_batch: bool = False,
        is_remote: bool = False,
    ) -> int:
        cjk_chars = sum(
            1 for c in text
            if (0x4E00 <= ord(c) <= 0x9FFF)
            or (0x3400 <= ord(c) <= 0x4DBF)
            or (0x3040 <= ord(c) <= 0x30FF)
            or (0xAC00 <= ord(c) <= 0xD7AF)
        )
        non_cjk = len(text) - cjk_chars
        if is_batch and is_remote:
            # Generous headroom for Vietnamese UTF-8 tokenization + JSON keys + remote reasoning overhead
            est = max(1024, int(cjk_chars * 5.0 + non_cjk * 1.8) + 384)
        elif is_batch:
            est = max(256, int(cjk_chars * 4.5 + non_cjk * 1.4) + 160)
        else:
            est = max(192 if is_remote else 128, int(cjk_chars * 4.5 + non_cjk * 1.3) + 128)
        return min(cap, est)

    def warmup(self):
        """Primes local llama-server KV cache (skipped for remote paid APIs)."""
        if self.provider != "local":
            return
        try:
            with self._use_client() as (client, url, _):
                client.post(
                    url,
                    json=self._make_payload(self.target_lang, "OK", max_tokens=8, stream=False),
                )
        except Exception:
            pass

    def test_connection(
        self, timeout_s: float = 10.0
    ) -> Tuple[bool, float, Optional[TranslationError]]:
        """
        Lightweight connectivity, auth, quota, and model validation probe.
        Sends a tiny max_tokens=4 request with no retries so broken keys/models
        are surfaced immediately when switching to an API backend.
        """
        t0 = time.perf_counter()
        payload: dict = {
            "messages": [{"role": "user", "content": "OK"}],
            "temperature": 0.0,
            "max_tokens": 4,
            "stream": False,
        }
        if self.model:
            if self.provider == "openrouter" and "," in self.model:
                payload["models"] = [m.strip() for m in self.model.split(",") if m.strip()]
            else:
                payload["model"] = self.model

        try:
            with self._use_client() as (client, url, prov):
                resp = client.post(
                    url,
                    json=payload,
                    timeout=httpx.Timeout(
                        connect=min(8.0, timeout_s),
                        read=timeout_s,
                        write=8.0,
                        pool=timeout_s,
                    ),
                )
        except httpx.TimeoutException as e:
            err = TranslationError(
                code="Timeout",
                short_label="Timeout",
                detail=f"({self.provider}) Connection test timed out: {e}",
            )
            self.last_error = err
            log.warning(err.detail)
            return False, time.perf_counter() - t0, err
        except Exception as e:
            err = TranslationError(
                code="Network",
                short_label="Net Err",
                detail=f"({self.provider}) Connection test failed: {e}",
            )
            self.last_error = err
            log.warning(err.detail)
            return False, time.perf_counter() - t0, err

        dt = time.perf_counter() - t0
        if resp.status_code == 200:
            self._record_success()
            log.info("API probe succeeded for %s (%s) in %.2fs", prov, self.model or "default", dt)
            return True, dt, None

        err = self._classify_http_error(prov, resp)
        self.last_error = err
        log.warning("API probe failed: %s", err.detail)
        return False, dt, err

    def _translate_single_detailed(
        self,
        text: str,
        target_lang: Optional[str] = None,
        context: str = "",
        cancel_check: Optional[Callable[[], bool]] = None,
        timeout_s: Optional[float] = None,
        is_live: bool = False,
    ) -> Tuple[str, bool, Optional[TranslationError]]:
        """Returns (translated_text, succeeded, error)."""
        if not text or not text.strip():
            return "", True, None

        target = target_lang or self.target_lang
        if self._is_already_target(text, target):
            return text, True, None

        cached = self._get_from_cache(text, target, context)
        if cached is not None:
            return cached, True, None

        clean = text.strip()
        # Never feed multi-bubble shared_ctx dumps to HY-MT1.5-1.8B (1.8B echoes the context block
        # on short 2-4 char tags, turning a small tag into a giant chunk of text!)
        hymt_ctx = ""
        if self.is_hymt and context and len(context.strip()) <= 120 and "\n" not in context.strip():
            hymt_ctx = context.strip()

        msg_content = clean if self.is_specialized_mt else self._build_user_message(clean, context)
        payload = self._make_payload(
            target,
            msg_content,
            max_tokens=self._estimate_max_tokens(clean, cap=1024),
            stream=False,
            context=hymt_ctx,
        )

        resp, err = self._post_with_retry(
            payload, cancel_check=cancel_check, timeout_s=timeout_s, is_live=is_live
        )
        if err is not None and err.code in ("400", "422") and "reasoning" in payload:
            self._no_reasoning_param.add((self.provider, self.model))
            retry_payload = dict(payload)
            retry_payload.pop("reasoning", None)
            resp, err = self._post_with_retry(
                retry_payload, cancel_check=cancel_check, timeout_s=timeout_s, is_live=is_live
            )
        if err is not None:
            return text, False, err
        if resp is None:
            return text, False, None

        if resp.status_code == 200:
            try:
                raw_out, diag = self._extract_message_content(resp)
                translated = self._clean_output(raw_out, clean)
                # Guard against 1.8B MT models echoing multiline context on a single-line source
                if self.is_hymt and "\n" not in clean and "\n" in translated:
                    non_empty = [ln.strip() for ln in translated.splitlines() if ln.strip()]
                    if non_empty:
                        translated = non_empty[-1]
                if translated:
                    self._add_to_cache(text, target, translated, context)
                    return translated, True, None
                if diag:
                    empty_err = TranslationError(
                        code="Empty",
                        short_label="Empty",
                        detail=f"({self.provider}) {diag}",
                    )
                    log.warning(empty_err.detail)
                    self.last_error = empty_err
                    return text, False, empty_err
            except Exception as e:
                parse_err = TranslationError(
                    code="Parse",
                    short_label="Bad Resp",
                    detail=f"({self.provider}) Failed to parse response: {e}",
                )
                log.warning(parse_err.detail)
                self.last_error = parse_err
                return text, False, parse_err

        return text, False, None

    def translate_single(
        self,
        text: str,
        target_lang: Optional[str] = None,
        context: str = "",
    ) -> str:
        """Translates a single bubble/item semantically using optional panel context."""
        tr, _, _ = self._translate_single_detailed(text, target_lang=target_lang, context=context)
        return tr

    def translate_parallel_detailed(
        self,
        texts: List[str],
        target_lang: Optional[str] = None,
        on_item_done: Optional[Callable[[int, str, bool], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        timeout_s: Optional[float] = None,
        is_live: bool = False,
    ) -> BatchResult:
        """
        Translates multiple bubbles/list items with full success/error tracking.
        - Local backend: parallel continuous batching slots via ThreadPoolExecutor.
        - Remote APIs: chunked JSON-structured batch calls (respecting max_batch_size)
          to minimize request count and prevent HTTP 429 rate limits.
        - Never caches failed translations.
        """
        if not texts:
            return BatchResult(translations=[])

        target = target_lang or self.target_lang
        shared_ctx = ""
        if len(texts) > 1:
            joined = "\n".join(t.strip() for t in texts if t.strip())
            shared_ctx = joined[:600]

        results: List[str] = list(texts)
        succeeded: Set[int] = set()
        pending: List[Tuple[int, str]] = []

        for idx, text in enumerate(texts):
            if cancel_check and cancel_check():
                return BatchResult(results, succeeded)
            if self._is_already_target(text, target):
                results[idx] = text
                succeeded.add(idx)
                if on_item_done:
                    on_item_done(idx, text, True)
                continue
            cached = self._get_from_cache(text, target, shared_ctx)
            if cached is not None:
                results[idx] = cached
                succeeded.add(idx)
                if on_item_done:
                    on_item_done(idx, cached, True)
            else:
                pending.append((idx, text))

        if not pending:
            return BatchResult(results, succeeded)

        if len(pending) == 1:
            idx, text = pending[0]
            if not (cancel_check and cancel_check()):
                tr, ok, err = self._translate_single_detailed(
                    text,
                    target_lang=target,
                    context=shared_ctx,
                    cancel_check=cancel_check,
                    timeout_s=timeout_s,
                    is_live=is_live,
                )
                results[idx] = tr
                if ok:
                    succeeded.add(idx)
                if on_item_done and not (cancel_check and cancel_check()):
                    on_item_done(idx, tr, ok)
                return BatchResult(results, succeeded, error=err)
            return BatchResult(results, succeeded)

        # Use chunked single-request JSON batching for general chat LLMs (remote APIs & local Gemma/Qwen),
        # EXCEPT specialized single-turn MT models (TranslateGemma / HY-MT) which use native MT prompts!
        if len(pending) > 1 and not self.is_specialized_mt:
            last_err: Optional[TranslationError] = None
            chunk_size = max(1, self.max_batch_size)
            for start in range(0, len(pending), chunk_size):
                if cancel_check and cancel_check():
                    break
                chunk = pending[start : start + chunk_size]
                batch_out, err = self._translate_api_batch_chunk(
                    chunk,
                    target,
                    on_item_done=on_item_done,
                    shared_ctx=shared_ctx,
                    cancel_check=cancel_check,
                    timeout_s=timeout_s,
                    is_live=is_live,
                )
                for idx, orig_text in chunk:
                    if idx in batch_out:
                        results[idx] = batch_out[idx]
                        succeeded.add(idx)
                    elif on_item_done and not (cancel_check and cancel_check()):
                        on_item_done(idx, orig_text, False)

                if err is not None:
                    last_err = err
                    if err.code in ("429", "401", "402", "403", "404", "Timeout", "Network"):
                        break
                    continue

            return BatchResult(results, succeeded, error=last_err)

        # Local llama-server: parallel slot execution
        last_err = None
        future_map = {
            self._executor.submit(
                self._translate_single_detailed,
                text,
                target,
                shared_ctx,
                cancel_check,
                timeout_s,
                is_live,
            ): idx
            for idx, text in pending
        }
        for fut in as_completed(future_map):
            if cancel_check and cancel_check():
                for pending_fut in future_map:
                    pending_fut.cancel()
                break
            idx = future_map[fut]
            try:
                tr, ok, err = fut.result()
            except Exception as e:
                tr, ok, err = texts[idx], False, TranslationError(
                    code="Error", short_label="Err", detail=str(e)
                )
            results[idx] = tr
            if ok:
                succeeded.add(idx)
            elif err is not None:
                last_err = err
            if on_item_done and not (cancel_check and cancel_check()):
                on_item_done(idx, tr, ok)

        return BatchResult(results, succeeded, error=last_err)

    def translate_parallel(
        self,
        texts: List[str],
        target_lang: Optional[str] = None,
        on_item_done: Optional[Callable[[int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> List[str]:
        """Backward-compatible wrapper around translate_parallel_detailed."""
        cb = (lambda i, tr, _ok: on_item_done(i, tr)) if on_item_done else None
        res = self.translate_parallel_detailed(
            texts,
            target_lang=target_lang,
            on_item_done=cb,
            cancel_check=cancel_check,
        )
        return res.translations

    def translate_batch(self, texts: List[str], target_lang: Optional[str] = None) -> List[str]:
        return self.translate_parallel(texts, target_lang=target_lang)

    def translate_single_stream(
        self,
        text: str,
        target_lang: Optional[str] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Iterator[str]:
        """
        Streams a single semantic translation in real-time via SSE.
        Filters out <think>...</think> reasoning blocks and records errors in `self.last_error`.
        """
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

        raw_parts: List[str] = []
        last_visible = ""
        try:
            with self._use_client() as (client, url, prov):
                with client.stream("POST", url, json=payload) as resp:
                    if resp.status_code != 200:
                        resp.read()
                        err = self._classify_http_error(prov, resp)
                        self.last_error = err
                        log.warning(err.detail)
                        return
                    for line in resp.iter_lines():
                        if cancel_check and cancel_check():
                            return
                        if not line or not line.startswith("data: "):
                            continue
                        data = line[6:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                            delta = chunk["choices"][0].get("delta", {}).get("content")
                            if delta:
                                raw_parts.append(delta)
                                visible = _strip_reasoning("".join(raw_parts))
                                if visible and visible != last_visible:
                                    last_visible = visible
                                    yield visible
                        except Exception:
                            continue
        except httpx.TimeoutException as e:
            self.last_error = TranslationError(
                code="Timeout", short_label="Timeout", detail=f"({self.provider}) Stream timed out: {e}"
            )
            log.warning(self.last_error.detail)
            return
        except Exception as e:
            self.last_error = TranslationError(
                code="Network", short_label="Net Err", detail=f"({self.provider}) Stream failed: {e}"
            )
            log.warning(self.last_error.detail)
            return

        final_text = self._clean_output("".join(raw_parts), clean)
        if final_text and not (cancel_check and cancel_check()):
            self._record_success()
            self._add_to_cache(text, target, final_text)

    def close(self):
        self._executor.shutdown(wait=False)
        with self._client_lock:
            slot = self._client_slot
            self._client_slot = None
        if slot is not None:
            slot.retire()
