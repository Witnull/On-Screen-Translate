import logging
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

_INITIALIZED = False


def setup_logging(root_dir: Path, level: int = logging.INFO) -> logging.Logger:
    """
    Configures rotating file logging (logs/screenhelper.log) plus console output
    when stdout is available (safe under pythonw.exe / run_background.vbs).
    Also hooks uncaught main-thread and worker-thread exceptions.
    """
    global _INITIALIZED
    logger = logging.getLogger("screenhelper")
    if _INITIALIZED:
        return logger

    logger.setLevel(level)
    logger.propagate = False

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    try:
        log_dir = root_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / "screenhelper.log",
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(fmt)
        file_handler.setLevel(level)
        logger.addHandler(file_handler)
    except Exception:
        pass

    if sys.stdout is not None:
        try:
            stream_handler = logging.StreamHandler(sys.stdout)
            stream_handler.setFormatter(fmt)
            stream_handler.setLevel(level)
            logger.addHandler(stream_handler)
        except Exception:
            pass

    def _sys_excepthook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        logger.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_tb))

    def _thread_excepthook(args):
        logger.error(
            "Uncaught exception in thread %s",
            getattr(args.thread, "name", "unknown"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = _sys_excepthook
    threading.excepthook = _thread_excepthook
    _INITIALIZED = True
    return logger


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"screenhelper.{name}")
