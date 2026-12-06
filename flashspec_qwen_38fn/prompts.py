"""Original public synthetic text for calibration, independent of external datasets."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PromptItem:
    prompt: str


_TEXTS = (
    """Explain how a small town can make its public library useful to people of different ages.
A student needs a quiet place to study after school, a parent wants picture books for a young
child, and an older resident would like help reading an online bus timetable. Describe how
staff could organize the rooms and opening hours so these visitors can share the building.

Then consider a rainy Saturday when a reading group, a beginner computer class, and several
families arrive at the same time. Suggest a simple schedule, explain how to keep noise from
interrupting quiet study, and describe a fair way to reserve the computers. Finish with a
short example of a welcoming notice that tells visitors where to ask for assistance.""",
    """Describe the journey of a parcel from a neighborhood shop to a customer in another city.
Begin with checking the address and choosing a box that protects the contents without wasting
space. Explain why the sender keeps a receipt and why a tracking number is useful even when
the delivery is expected to take only a few days. Use ordinary language rather than logistics
terminology, and distinguish an estimated arrival date from a guaranteed delivery date.

Next, discuss what might happen if heavy rain delays the truck or the customer is away when
the courier arrives. Give practical steps the sender and recipient can take, including checking
the tracking information and arranging another delivery. End with a brief, polite message the
shop could send to explain a delay without promising a date it cannot confirm.""",
    "Why does the Moon appear to change shape over a month? Explain the role of sunlight and viewpoint.",
    "Explain this Python word counter and show its result for 'red blue red':\n"
    "def count_words(text):\n    counts = {}\n    for word in text.split():\n"
    "        counts[word] = counts.get(word, 0) + 1\n    return counts",
    "Derive the formula for the sum of the first n positive integers by pairing terms. Check it for n=5.",
    "Explain the difference between a Python list and a tuple, with one appropriate use for each.",
    "A cyclist travels 12 kilometers in 40 minutes. Derive the average speed in kilometers per hour.",
    "Write a Python function that returns the first duplicate in a list using a set, or None if none exists.",
    "How does evaporation cool a wet surface? Explain with a familiar everyday example.",
    "Explain why dividing both sides of 3*x + 6 = 21 by 3 is valid, then solve for x.",
)


def get_prompts(n, split="dev"):
    return [PromptItem(_TEXTS[i % len(_TEXTS)]) for i in range(n)]
