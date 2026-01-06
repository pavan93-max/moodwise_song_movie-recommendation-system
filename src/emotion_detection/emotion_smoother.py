from collections import deque
from typing import Deque

class EmotionSmoother:
    def __init__(self, window_size: int = 7):
        self.window_size = window_size
        self.buffer: Deque[str] = deque(maxlen=window_size)

    def update(self, emotion: str) -> str:
        self.buffer.append(emotion)
        return max(set(self.buffer), key=self.buffer.count)
