import os
import time
import warnings

import mock_llm

BASE_DELAY = 0.05

MOCK_URL = mock_llm.URL
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send messages to the mock or live LLM.

    Retry rate-limit responses (429) up to three times.
    Return the assistant response text when successful.
    """

    mode = os.getenv("LLM_MODE", "mock").lower()

    if mode == "live":
        import requests

        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable is missing."
            )

        url = LIVE_URL
        post_function = requests.post

    else:
        url = MOCK_URL
        post_function = mock_llm.post
        api_key = os.getenv("OPENROUTER_API_KEY", "mock-api-key")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(4):

        response = post_function(
            url,
            headers=headers,
            json=payload,
            timeout=30,
        )

        if response.status_code == 200:

            result = response.json()

            if result["choices"][0].get("finish_reason") == "length":
                warnings.warn(
                    "The response was truncated because max_tokens was reached."
                )

            return result["choices"][0]["message"]["content"]

        if response.status_code == 429:

            if attempt < 3:
                delay = BASE_DELAY * (2 ** attempt)
                time.sleep(delay)
                continue

            raise RuntimeError(
                "LLM request failed: rate limit exceeded after 3 retries."
            )

        if response.status_code == 400:
            raise RuntimeError("LLM request failed: Bad Request (400).")

        if response.status_code == 401:
            raise RuntimeError("LLM request failed: Unauthorized (401).")

        if response.status_code == 404:
            raise RuntimeError("LLM request failed: URL not found (404).")

        raise RuntimeError(
            f"LLM request failed with status code {response.status_code}."
        )