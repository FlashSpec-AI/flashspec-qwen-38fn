from dataclasses import dataclass

@dataclass(frozen=True)
class PromptItem:
    prompt: str

def get_prompts(n, split="dev"):
    prompts = []
    for i in range(n):
        text = f"Compute {i + 7} * 13 and explain your calculation."
        if i < 2:
            # Long public synthetic prefills also provide real HC rows at c=1.
            text = "For each independent calculation below, explain your arithmetic step by step. "
            text += " ".join(
                f"Problem {j}: multiply {j + 7 + i} by 13, then add {j + 3}."
                for j in range(1, 17)
            )
        prompts.append(PromptItem(text))
    return prompts
