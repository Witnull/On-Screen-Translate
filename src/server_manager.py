import atexit
import ctypes
from ctypes import wintypes
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple
import httpx

from logger import get_logger

log = get_logger("server")

# Windows Job Object constants for guaranteed orphan-free child termination
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_size_t if False else wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _create_kill_on_close_job() -> Optional[int]:
    """Creates a Windows Job Object that kills all assigned child processes when Python exits."""
    if os.name != "nt":
        return None
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = kernel32.SetInformationJobObject(
            job,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            kernel32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        return None


def _assign_process_to_job(job_handle: Optional[int], proc: subprocess.Popen):
    if os.name != "nt" or not job_handle:
        return
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.AssignProcessToJobObject(
            wintypes.HANDLE(job_handle), wintypes.HANDLE(int(proc._handle))
        )
    except Exception:
        pass


def detect_gpu_vram_mb() -> Optional[Tuple[int, int]]:
    """
    Returns (total_mb, free_mb) of the primary NVIDIA GPU via nvidia-smi,
    or None if no NVIDIA GPU / nvidia-smi is available.
    """
    try:
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.5,
            creationflags=creationflags,
        ).decode("utf-8", errors="ignore").strip()
        first_line = out.splitlines()[0]
        total_str, free_str = [x.strip() for x in first_line.split(",")[:2]]
        return int(float(total_str)), int(float(free_str))
    except Exception:
        return None


class LlamaServerManager:
    def __init__(self, config: dict, root_dir: Path):
        self.config = config.get("server", {})
        self.root_dir = root_dir
        self.host = self.config.get("host", "127.0.0.1")
        self.port = self.config.get("port", 8080)
        self.base_url = f"http://{self.host}:{self.port}"

        exe_rel = self.config.get("exe_path", "exe\\llama-windows-x64-cuda12.4\\llama-server.exe")
        model_rel = self.config.get("model_path", "model\\gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf")
        draft_rel = self.config.get("draft_model_path", "")

        self.exe_path = (self.root_dir / exe_rel).resolve()
        self.model_path = self._resolve_model_path(model_rel)
        self.draft_model_path = (self.root_dir / draft_rel).resolve() if draft_rel else None
        self.spec_type = self.config.get("spec_type", "draft-mtp")
        self.spec_draft_n_max = int(self.config.get("spec_draft_n_max", 4))

        raw_threads = self.config.get("threads", "auto")
        if isinstance(raw_threads, int) or (isinstance(raw_threads, str) and raw_threads.isdigit()):
            self.threads = max(1, int(raw_threads))
        else:
            # Optimal physical-core count for GPU-offloaded tokenization & sampling
            self.threads = max(4, min(8, (os.cpu_count() or 8) // 2))
        self.kv_cache_type = self.config.get("kv_cache_type", "q8_0")
        self.cache_reuse = int(self.config.get("cache_reuse", 256))
        self.reasoning = str(self.config.get("reasoning", "off"))

        configured_ctx = int(self.config.get("ctx_size", 4096))
        configured_slots = self.config.get("parallel_slots", "auto")
        configured_ngl = self.config.get("gpu_layers", "auto")

        (
            self.parallel_slots,
            self.ctx_size,
            self.gpu_layers,       # int or None (None => use llama.cpp --fit on)
            self.use_draft,
            self.use_kv_quant,
            self.fit_margin_mb,
            self.batch_size,
            self.ubatch_size,
        ) = self._auto_scale_resources(configured_slots, configured_ctx, configured_ngl)

        self._lock = threading.Lock()
        self._stopped = False
        self.process: subprocess.Popen | None = None
        self._owned_process = False
        self._job_handle: Optional[int] = None

        atexit.register(self.stop)

    def _resolve_model_path(self, model_rel: str) -> Path:
        candidate = (self.root_dir / model_rel).resolve()
        if candidate.exists():
            return candidate
        model_dir = self.root_dir / "model"
        if model_dir.exists():
            ggufs = [
                p for p in model_dir.glob("*.gguf")
                if not p.name.lower().startswith("mtp-") and "draft" not in p.name.lower()
            ]
            if ggufs:
                return max(ggufs, key=lambda p: p.stat().st_size).resolve()
        return candidate

    def _auto_scale_resources(
        self, configured_slots, configured_ctx: int, configured_ngl
    ) -> Tuple[int, int, Optional[int], bool, bool, int, int, int]:
        """
        Auto-tunes llama-server for optimal translation speed based on free GPU VRAM:
        - Uses single-slot (-np 1) when draft-mtp speculative decoding is active so
          MTP runs at peak tokens/sec with zero multi-slot contention and full KV reuse.
        - Scales prompt prefill batch (-b/-ub), ctx_size, KV quantization, and --fit.
        """
        has_draft = bool(self.draft_model_path and self.draft_model_path.exists())
        # Prevent pairing a mismatched draft model (e.g. Gemma draft with Qwen model)
        if has_draft:
            m_name = self.model_path.name.lower()
            d_name = self.draft_model_path.name.lower()
            for fam in ("gemma", "qwen", "llama", "mistral"):
                if (fam in d_name) != (fam in m_name):
                    has_draft = False
                    break

        # Fast 150ms TCP probe first so we don't stall 2-3s on Windows when port is closed
        if self._is_port_open(timeout=0.15):
            try:
                with httpx.Client(timeout=1.5, trust_env=False) as client:
                    props = client.get(f"{self.base_url}/props")
                    if props.status_code == 200:
                        data = props.json()
                        active_slots = max(1, int(data.get("total_slots", 1)))
                        log.info("Attached to running server -> parallel_slots=%d", active_slots)
                        return active_slots, configured_ctx, 99, has_draft, True, 0, 1024, 1024
            except Exception:
                pass

        vram = detect_gpu_vram_mb()
        if vram is None:
            log.info("Auto-scale: no NVIDIA VRAM detected -> CPU mode (slots=1, ctx=2048)")
            self.threads = max(self.threads, min(8, (os.cpu_count() or 4)))
            return 1, min(configured_ctx, 2048), 0, False, False, 0, 512, 512

        total_mb, free_mb = vram
        model_mb = (
            self.model_path.stat().st_size / (1024 * 1024)
            if self.model_path.exists()
            else 3500.0
        )
        draft_mb = (
            self.draft_model_path.stat().st_size / (1024 * 1024)
            if has_draft
            else 0.0
        )

        # Reserve ~700 MiB for DirectML OCR + Windows DWM compositor
        headroom_mb = free_mb - model_mb - draft_mb - 700.0

        # Explicit slots override if integer
        explicit_slots = None
        if isinstance(configured_slots, int) or (
            isinstance(configured_slots, str) and configured_slots.isdigit()
        ):
            explicit_slots = max(1, int(configured_slots))

        # Explicit ngl override if integer (still overridden to --fit on if it would OOM!)
        explicit_ngl: Optional[int] = None
        if isinstance(configured_ngl, int) or (
            isinstance(configured_ngl, str) and configured_ngl.isdigit()
        ):
            explicit_ngl = int(configured_ngl)

        # With single-shot JSON batching + draft-mtp, 1 slot maximizes MTP acceptance & KV cache reuse
        optimal_slots = 1 if has_draft else 2

        if headroom_mb >= 2000:
            slots, ctx, ngl, use_draft, kv_q, margin = optimal_slots, max(configured_ctx, 4096), 99, has_draft, True, 0
            b_sz, ub_sz = 2048, 1024
        elif headroom_mb >= 900:
            slots, ctx, ngl, use_draft, kv_q, margin = 1, min(max(configured_ctx, 2048), 4096), 99, has_draft, True, 0
            b_sz, ub_sz = 1024, 1024
        elif headroom_mb >= 350:
            slots, ctx, ngl, use_draft, kv_q, margin = 1, min(configured_ctx, 2048), 99, False, True, 0
            b_sz, ub_sz = 1024, 512
        else:
            # Low-VRAM GPU (e.g. GTX 1650 4GB with 4GB model):
            # Let llama.cpp --fit automatically offload the max layers that safely fit in VRAM
            slots, ctx, ngl, use_draft, kv_q, margin = 1, min(configured_ctx, 1536), None, False, False, 768
            b_sz, ub_sz = 512, 512
            self.threads = max(self.threads, min(8, max(4, (os.cpu_count() or 4) // 2)))

        if explicit_slots is not None:
            slots = explicit_slots
        if explicit_ngl is not None and (ngl is not None or explicit_ngl == 0):
            ngl = explicit_ngl

        ngl_desc = f"fit(margin={margin}MiB)" if ngl is None else str(ngl)
        log.info(
            "Auto-scale: GPU %d/%d MiB free, model %.0f MiB -> slots=%d, ctx=%d, ngl=%s, draft=%s, b=%d/%d, threads=%d",
            free_mb, total_mb, model_mb, slots, ctx, ngl_desc, use_draft, b_sz, ub_sz, self.threads,
        )
        return slots, ctx, ngl, use_draft, kv_q, margin, b_sz, ub_sz

    def _build_cmd(self, cpu_fallback: bool = False) -> List[str]:
        if cpu_fallback:
            cpu_threads = max(4, min(8, (os.cpu_count() or 4)))
            return [
                str(self.exe_path),
                "-m", str(self.model_path),
                "-ngl", "0",
                "-c", "1536",
                "-fa", "off",
                "--reasoning", self.reasoning,
                "--cache-reuse", str(self.cache_reuse),
                "-np", "1",
                "--port", str(self.port),
                "--host", self.host,
                "--threads", str(cpu_threads),
            ]

        cmd = [
            str(self.exe_path),
            "-m", str(self.model_path),
            "-fa", "on",
            "-b", str(self.batch_size),
            "-ub", str(self.ubatch_size),
            "--reasoning", self.reasoning,
            "--cache-reuse", str(self.cache_reuse),
            "-np", str(self.parallel_slots),
            "--port", str(self.port),
            "--host", self.host,
            "--threads", str(self.threads),
        ]
        if self.parallel_slots > 1:
            cmd.append("--kv-unified")

        if self.gpu_layers is None:
            # Automatic VRAM fitting (for 4GB GPUs like GTX 1650): omit -ngl and -c so --fit tunes them
            cmd.extend([
                "--fit", "on",
                "--fit-target", str(self.fit_margin_mb),
                "--fit-ctx", str(self.ctx_size),
            ])
        else:
            cmd.extend(["-ngl", str(self.gpu_layers), "-c", str(self.ctx_size)])

        if self.use_kv_quant:
            cmd.extend(["-ctk", str(self.kv_cache_type), "-ctv", str(self.kv_cache_type)])

        if self.use_draft and self.draft_model_path and self.draft_model_path.exists():
            cmd.extend([
                "--spec-type", str(self.spec_type),
                "--spec-draft-model", str(self.draft_model_path),
                "--spec-draft-ngl", str(self.gpu_layers if self.gpu_layers is not None else 99),
                "--spec-draft-n-max", str(self.spec_draft_n_max),
            ])
        elif self.spec_type and self.spec_type.lower() != "none" and not (self.draft_model_path and self.draft_model_path.exists()):
            # Built-in MTP (e.g. Qwen3.5-4B has built-in MTP heads inside the main GGUF)
            if "qwen3.5" in self.model_path.name.lower() or "mtp" in self.model_path.name.lower():
                cmd.extend([
                    "--spec-type", str(self.spec_type),
                    "--spec-draft-n-max", str(self.spec_draft_n_max),
                ])

        return cmd

    def _is_port_open(self, timeout: float = 0.15) -> bool:
        try:
            with socket.create_connection((self.host, int(self.port)), timeout=timeout):
                return True
        except OSError:
            return False

    def is_server_running(self, client: httpx.Client | None = None) -> bool:
        if not self._is_port_open(timeout=0.15):
            return False
        try:
            if client is not None:
                res = client.get(f"{self.base_url}/health")
                return res.status_code == 200
            with httpx.Client(timeout=1.5, trust_env=False) as tmp_client:
                res = tmp_client.get(f"{self.base_url}/health")
                return res.status_code == 200
        except Exception:
            return False

    def _launch_and_wait(self, cmd: List[str], client: httpx.Client, timeout_sec: int) -> Tuple[bool, str]:
        with self._lock:
            if self._stopped:
                return False, "stopped"
            log.info("Launching: %s", " ".join(cmd))
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            self._job_handle = _create_kill_on_close_job()
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=creationflags,
            )
            _assign_process_to_job(self._job_handle, self.process)
            self._owned_process = True

        # Drain stderr in a tiny ring buffer so pipe never blocks and crashes show exact reason
        err_tail: List[str] = []

        def _drain_stderr(pipe):
            try:
                for raw_line in iter(pipe.readline, b""):
                    line = raw_line.decode("utf-8", errors="ignore").rstrip()
                    if line:
                        err_tail.append(line)
                        if len(err_tail) > 12:
                            err_tail.pop(0)
            except Exception:
                pass

        if self.process.stderr is not None:
            threading.Thread(target=_drain_stderr, args=(self.process.stderr,), daemon=True).start()

        start_time = time.perf_counter()
        log.info("Waiting for server to initialize at %s...", self.base_url)
        while time.perf_counter() - start_time < timeout_sec:
            if self._stopped:
                self.stop()
                return False, "stopped"
            proc = self.process
            if proc is None or proc.poll() is not None:
                code = proc.returncode if proc else -1
                tail_msg = "\n".join(err_tail[-6:])
                self._cleanup_process_only()
                return False, f"exit code {code}\n{tail_msg}".strip()
            if self.is_server_running(client):
                log.info("Model ready in %.2fs!", time.perf_counter() - start_time)
                return True, ""
            time.sleep(0.1)

        self._cleanup_process_only()
        return False, "timeout"

    def start(self, timeout_sec: int = 60) -> bool:
        with httpx.Client(timeout=2.0, trust_env=False) as client:
            if self.is_server_running(client):
                log.info("Existing llama-server detected at %s", self.base_url)
                return True

            if not self.exe_path.exists():
                raise FileNotFoundError(f"llama-server executable not found at: {self.exe_path}")
            if not self.model_path.exists():
                raise FileNotFoundError(f"Model file not found at: {self.model_path}")

            ok, err = self._launch_and_wait(self._build_cmd(cpu_fallback=False), client, timeout_sec)
            if ok or self._stopped:
                return ok

            log.warning("GPU launch failed (%s). Retrying in safe CPU fallback mode...", err)
            self.parallel_slots = 1
            ok_cpu, err_cpu = self._launch_and_wait(self._build_cmd(cpu_fallback=True), client, timeout_sec)
            if ok_cpu or self._stopped:
                return ok_cpu

            raise RuntimeError(f"llama-server failed to start even in CPU fallback: {err_cpu}")

    def _cleanup_process_only(self):
        """Stops current process without marking manager permanently stopped (used before fallback retry)."""
        with self._lock:
            proc = self.process
            owned = self._owned_process
            job = self._job_handle
            self.process = None
            self._owned_process = False
            self._job_handle = None

        if owned and proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
        if os.name == "nt" and job:
            try:
                ctypes.windll.kernel32.CloseHandle(wintypes.HANDLE(job))
            except Exception:
                pass

    def stop(self):
        """Guaranteed cleanup of llama-server and its GPU VRAM (idempotent & thread-safe)."""
        with self._lock:
            self._stopped = True
        self._cleanup_process_only()
        log.info("Stopped.")
