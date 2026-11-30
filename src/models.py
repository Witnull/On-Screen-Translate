from dataclasses import dataclass, field
from enum import Enum
from typing import List
from PyQt6.QtCore import QRect


class DisplayMode(str, Enum):
    OVERLAY = "overlay"
    POINTER = "pointer"

    @classmethod
    def from_str(cls, value: str) -> "DisplayMode":
        for m in cls:
            if m.value == value:
                return m
        return cls.OVERLAY

    def next_mode(self) -> "DisplayMode":
        return DisplayMode.POINTER if self == DisplayMode.OVERLAY else DisplayMode.OVERLAY


@dataclass
class Bubble:
    index: int
    rel_rect: QRect      # Logical coordinates relative to snip_rect
    screen_rect: QRect   # Global logical screen coordinates
    original: str
    translated: str = ""
    done: bool = False


@dataclass
class SnipResult:
    req_id: int
    snip_rect: QRect     # Global logical screen coordinates
    target_lang: str
    bubbles: List[Bubble] = field(default_factory=list)
    elapsed_s: float = 0.0
    is_streaming_single: bool = False
    stream_text: str = ""

    @property
    def done_count(self) -> int:
        return sum(1 for b in self.bubbles if b.done)

    @property
    def all_original(self) -> str:
        return "\n\n".join(b.original for b in self.bubbles if b.original)

    @property
    def all_translated(self) -> str:
        if self.is_streaming_single and self.stream_text:
            return self.stream_text
        return "\n\n".join(b.translated or "..." for b in self.bubbles)
