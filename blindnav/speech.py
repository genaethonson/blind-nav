"""Non-blocking text-to-speech.

pyttsx3 on Windows often speaks the first phrase and then goes silent when its engine is reused
in a background thread, so this uses Windows SAPI directly (pywin32) and only falls back to a
fresh pyttsx3 engine per phrase when SAPI is unavailable.
"""
from queue import Queue
from threading import Thread


class Speaker:
    def __init__(self):
        self.q: Queue = Queue(maxsize=2)
        Thread(target=self._worker, daemon=True).start()

    def say(self, text: str) -> None:
        if not self.q.full():
            self.q.put(text)

    def _worker(self) -> None:
        try:
            import pythoncom
            import win32com.client
            pythoncom.CoInitialize()
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            voice.Rate = 2      # -10 slow ... 10 fast
            voice.Volume = 100
            while True:
                voice.Speak(self.q.get())
        except Exception as exc:  # noqa: BLE001
            print("SAPI speech unavailable, falling back to pyttsx3:", exc)
            import pyttsx3
            while True:
                text = self.q.get()
                engine = pyttsx3.init()
                engine.setProperty("rate", 190)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
                del engine
