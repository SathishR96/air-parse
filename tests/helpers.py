"""Shared test helpers."""

from docparser.clients.vllm import Completion
from docparser.core.exceptions import ModelError
from docparser.core.schemas import BBox, Element, TextRun


def el(name, cat, box, text="", order=0):
    """Build an element from a plain box tuple."""
    return Element(id=name, order=order, category=cat, text=text,
                   bbox=BBox(x0=box[0], y0=box[1], x1=box[2], y1=box[3]))


class FakeGemma:
    """Stand-in for ``GemmaClient`` that replays scripted answers.

    ``texts`` feeds ``ask``; ``objects`` maps a schema name to its answers. The last
    answer repeats. An exception instance is raised instead of returned.
    """

    def __init__(self, texts=(), objects=None):
        self.texts = list(texts)
        self.objects = {name: list(answers) for name, answers in (objects or {}).items()}
        self.prompts = []

    def _next(self, prompt, answers, name):
        self.prompts.append((name, prompt))
        if not answers:
            raise ModelError(f"no answer scripted for {name}")
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def ask(self, prompt, image):
        answer = self._next(prompt, self.texts, "text")
        return answer if isinstance(answer, Completion) else Completion(answer, False)

    async def ask_json(self, prompt, image, schema):
        return schema.model_validate(
            self._next(prompt, self.objects.get(schema.__name__, []), schema.__name__))


def run(x0, y0, x1, y1, text):
    """Build a text-layer run."""
    return TextRun(bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1), text=text)
