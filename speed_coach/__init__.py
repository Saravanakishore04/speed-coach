"""Speed Coach - a hands-free voice running coach.

Pipeline: push-to-talk -> speech-to-text -> LangGraph tool-calling agent
(grounded in live run telemetry + ChromaDB run history) -> text-to-speech.
"""

__version__ = "0.1.0"
