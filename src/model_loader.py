"""Model and tokenizer loading with automatic GPU/CPU selection.

Depends on: torch, transformers (imported lazily so the rest of the repo, e.g.
            evaluation and plotting, works without them).
Used by:    experiment.py when no custom generate function is supplied.
"""
import os
from typing import Optional, Tuple

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"  # Apache-2.0, ungated, ~3 GB in fp16


def get_device() -> str:
    """Return 'cuda' if a GPU is visible, otherwise 'cpu'."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_id: str = DEFAULT_MODEL_ID, device: Optional[str] = None) -> Tuple[object, object, str]:
    """Load tokenizer and causal LM.

    - GPU: float16 (works on Kaggle T4/P100; bfloat16 is not reliably supported there).
    - CPU: float32 (slower but numerically safe).
    - LEFT padding is required for correct batched generation with decoder-only models.
    - If a gated model is requested, set the HF_TOKEN environment variable
      (in Kaggle: Add-ons > Secrets). The default Qwen model needs no token.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or get_device()
    dtype = torch.float16 if device == "cuda" else torch.float32
    token = os.environ.get("HF_TOKEN") or None

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, token=token)
    except OSError as e:
        raise RuntimeError(
            f"Could not download '{model_id}'. On Kaggle, enable Internet in the notebook "
            "settings (right sidebar). For gated models, accept the license on Hugging Face "
            "and set HF_TOKEN. Original error: " + str(e)
        ) from e

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.to(device)
    model.eval()
    return tokenizer, model, device


def make_generate_fn(tokenizer, model, device: str, max_new_tokens: int = 256,
                     sample: bool = False, temperature: float = 0.7, seed: int = 0):
    """Return generate_fn(list_of_message_lists, n_return) -> list[list[str]].

    Decoding is set explicitly (including repetition_penalty=1.0) so that the
    model's bundled generation_config does not silently change behaviour.
    Greedy mode: do_sample=False. Sampled mode: temperature sampling, no top-k/top-p.
    """
    import torch

    def generate_fn(batch_messages, n_return: int = 1):
        texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in batch_messages]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(device)
        kwargs = dict(max_new_tokens=max_new_tokens, repetition_penalty=1.0,
                      pad_token_id=tokenizer.pad_token_id)
        if sample:
            kwargs.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
                          num_return_sequences=n_return)
            torch.manual_seed(seed)
        else:
            kwargs.update(do_sample=False)
        with torch.no_grad():
            out = model.generate(**enc, **kwargs)
        gen = out[:, enc["input_ids"].shape[1]:]
        decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
        k = n_return if sample else 1
        return [decoded[i * k:(i + 1) * k] for i in range(len(batch_messages))]

    return generate_fn
