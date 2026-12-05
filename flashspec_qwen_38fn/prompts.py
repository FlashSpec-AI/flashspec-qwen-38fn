from dataclasses import dataclass

@dataclass(frozen=True)
class PromptItem:
    prompt: str

def get_prompts(n, split="dev"):
    return [PromptItem(f"Compute {i + 7} * 13 and explain your calculation.") for i in range(n)]
