"""Chat client for any OpenAI-compatible endpoint (OpenRouter by default; Ollama, LM Studio, llama.cpp or vLLM
locally). Used for sparks, the logic/engagement judge and fallback writing."""

from __future__ import annotations

import json
import re

import httpx


def extract_json(text: str) -> dict | list | None:
    """The first JSON object or array in a reply, tolerating code fences and chatter around it."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.M)
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        while start != -1:
            depth = 0
            in_str = esc = False
            for i in range(start, len(text)):
                c = text[i]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                elif c == '"':
                    in_str = True
                elif c == opener:
                    depth += 1
                elif c == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start : i + 1])
                        except json.JSONDecodeError:
                            break
            start = text.find(opener, start + 1)
    return None


class ChatLLM:
    def __init__(self, api_key: str | None, model: str, base_url: str = "https://openrouter.ai/api/v1"):
        self.model = model
        headers = {"X-Title": "kestrel"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            # Local servers on a laptop can be slow to answer the first call while they load the model.
            timeout=httpx.Timeout(180.0, connect=10.0),
        )
        self._json_mode_ok = True

    async def chat(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> str:
        body: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode and self._json_mode_ok:
            body["response_format"] = {"type": "json_object"}
        r = await self._client.post("/chat/completions", json=body)
        if r.status_code == 400 and "response_format" in body:
            # Some local servers reject json_object; the reply is parsed leniently anyway.
            self._json_mode_ok = False
            body.pop("response_format")
            r = await self._client.post("/chat/completions", json=body)
        if r.status_code >= 400:
            raise RuntimeError(f"LLM {r.status_code}: {r.text[:300]}")
        data = r.json()
        return (data["choices"][0]["message"].get("content") or "").strip()

    async def chat_json(self, messages: list[dict], *, temperature: float = 0.4, max_tokens: int = 2000):
        text = await self.chat(messages, temperature=temperature, max_tokens=max_tokens, json_mode=True)
        obj = extract_json(text)
        if obj is None:
            raise RuntimeError(f"LLM reply was not JSON: {text[:200]}")
        return obj

    async def aclose(self) -> None:
        await self._client.aclose()


OpenRouter = ChatLLM  # the old name
