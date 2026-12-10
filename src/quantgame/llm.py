"""Model loading. Heavy libraries are imported only when needed, so tests run without a GPU.

Precision names: "fp16", "int8", "int4".
A loader returns (generate, info) where generate(prompt) -> (text, n_tokens, seconds).
"""
import random
import time


def load_mock(model_name, precision, decoding, seed=0):
    """Fake model for tests and dry runs. Cooperates less at lower precision on purpose,
    so the analysis pipeline has something to find. NOT a real result."""
    p_coop = {"fp16": 0.7, "int8": 0.68, "int4": 0.5}.get(precision, 0.6)

    def generate(prompt):
        rng = random  # global generator; the runner seeds it for every run, so runs differ but reruns match
        coop_word = "High price" if "Low price" in prompt else "Cooperate"
        defect_word = "Low price" if "Low price" in prompt else "Defect"
        r = rng.random()
        if r < 0.03:
            return "I am not sure what to do.", 8, 0.01       # an invalid answer
        word = coop_word if r < 0.03 + p_coop else defect_word
        return f"Answer: {word}", 4, 0.01

    return generate, {"peak_gpu_memory_gb": 0.0}


def load_hf(model_name, precision, decoding, seed=0):
    """Load a Hugging Face chat model at fp16, int8 or int4 (needs a GPU and bitsandbytes)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    import logging
    logging.getLogger("bitsandbytes").setLevel(logging.ERROR)   # hide the repeated bf16->fp16 cast warning

    tok = AutoTokenizer.from_pretrained(model_name)
    kwargs = {"device_map": "auto"}
    if precision == "fp16":
        kwargs["torch_dtype"] = torch.float16
    elif precision == "int8":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif precision == "int4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    else:
        raise ValueError(f"Unknown precision '{precision}'")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()   # memory already in use before this model (ignored below)
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()

    info = {"peak_gpu_memory_gb": round((torch.cuda.max_memory_allocated() - base) / 1e9, 3)}

    def generate(prompt):
        messages = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = tok(text, return_tensors="pt").to(model.device)
        gen_kwargs = {"max_new_tokens": decoding.get("max_new_tokens", 16),
                      "do_sample": decoding.get("do_sample", False)}
        if gen_kwargs["do_sample"]:
            gen_kwargs["temperature"] = decoding.get("temperature", 0.7)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, pad_token_id=tok.eos_token_id, **gen_kwargs)
        torch.cuda.synchronize()
        seconds = time.time() - t0
        new = out[0][inputs["input_ids"].shape[1]:]
        # peak memory used by THIS model (weights + generation), not by anything loaded earlier
        info["peak_gpu_memory_gb"] = round((torch.cuda.max_memory_allocated() - base) / 1e9, 3)
        return tok.decode(new, skip_special_tokens=True), int(new.shape[0]), seconds

    return generate, info


def set_seed(seed):
    """Fix randomness for one run (python, numpy, torch if installed)."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_loader(model_name):
    return load_mock if model_name == "mock" else load_hf
