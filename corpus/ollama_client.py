import json
from urllib.request import Request, urlopen

LLAMA = "llama3.2:1b"
QWEN = "hf.co/Qwen/Qwen3-4B-GGUF:Q4_K_M"


def request_text(model, prompt, options, **settings):
    body = dict(model=model, stream=False, options=options, **settings)
    if model == QWEN:
        endpoint = "generate"
        body["raw"] = True
        body["prompt"] = (
            f"<|im_start|>user\n{prompt} /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    else:
        endpoint = "chat"
        body["messages"] = [{"role": "user", "content": prompt}]
    request = Request(
        "http://127.0.0.1:11434/api/" + endpoint,
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        result = json.load(response)
    text = (
        result["response"] if endpoint == "generate" else result["message"]["content"]
    )
    return text.split("</think>")[-1].strip()
