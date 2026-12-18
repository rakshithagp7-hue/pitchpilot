import os

API_KEY = os.getenv("ANTHROPIC_API_KEY", "")  # <- put your key between the quotes
MODEL = "claude-haiku-5-5"


def available():
    return API_KEY.startswith("sk-ant-") and "PASTE" not in API_KEY


def generate(system, prompt, fallback):
    if not available():
        return fallback
    try:
        import anthropic
        r = anthropic.Anthropic(api_key=API_KEY).messages.create(
            model=MODEL, max_tokens=500, system=system,
            messages=[{"role": "user", "content": prompt}])
        return r.content[0].text.strip()
    except Exception as e:
        return fallback + f"\n\n(LLM error: {type(e).__name__}: {e})"