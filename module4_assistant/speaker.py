"""Say the reply out loud, or print it.

PrintSpeaker works everywhere. TtsSpeaker needs the optional offline package
pyttsx3 (pip install pyttsx3) and prints every reply too, so a voice problem
never hides what the assistant said.
"""
import sys
from typing import Protocol


class Speaker(Protocol):
    audible: bool  # True: the microphone must ignore what it says

    def say(self, text: str, language: str) -> None:
        """Return only after the speech has ended (the echo guard depends on it)."""
        ...


class PrintSpeaker:
    audible = False

    def say(self, text: str, language: str) -> None:
        print(f"[assistant] {text}", flush=True)


class TtsSpeaker:
    """Offline voices of the operating system, through pyttsx3."""

    audible = True

    def __init__(self, engine=None):
        if engine is None:
            import pyttsx3  # optional, imported only when asked for
            engine = pyttsx3.init()
        self.engine = engine
        self.printer = PrintSpeaker()
        self.voices = {language: self._find_voice(language) for language in ("ar", "en")}
        for language, voice in self.voices.items():
            if voice is None:
                _warn(f"no '{language}' voice on this computer, these replies are only printed")

    def say(self, text: str, language: str) -> None:
        self.printer.say(text, language)
        voice = self.voices.get(language)
        if voice is None:  # an English voice reading Arabic is worse than silence
            return
        try:
            self.engine.setProperty("voice", voice)
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception as error:  # a driver error must not stop the assistant
            _warn(f"speaking failed, the reply is only printed: {error}")

    def _find_voice(self, language: str):
        name = {"ar": "arabic", "en": "english"}[language]
        for voice in self.engine.getProperty("voices"):
            codes = [c.decode(errors="ignore") if isinstance(c, bytes) else str(c)
                     for c in (getattr(voice, "languages", None) or [])]
            codes = [c.strip("\x05").lower().replace("_", "-") for c in codes]
            label = f"{voice.name} {voice.id}".lower().replace("_", "-")
            if any(c.split("-")[0] == language for c in codes) or name in label \
                    or f"-{language}-" in label:
                return voice.id
        return None


def create_speaker(kind: str = "print") -> Speaker:
    """"print" or "tts". Falls back to printing when the voice cannot start."""
    if kind == "print":
        return PrintSpeaker()
    if kind != "tts":
        raise ValueError(f"unknown speaker '{kind}' (print or tts)")
    try:
        return TtsSpeaker()
    except Exception as error:  # package missing, or no voice driver
        _warn(f"voice output is not available, printing instead: {error}")
        return PrintSpeaker()


def _warn(message: str) -> None:
    print(f"WARNING: {message}", file=sys.stderr, flush=True)
