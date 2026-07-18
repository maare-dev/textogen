from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from queue import Queue
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_GENERATE_URL = "http://127.0.0.1:11434/api/generate"
MODEL_NAME = "deepseek-r1:1.5b"

TOPICS_FILE = Path("topics.txt")
OUTPUT_DIR = Path("texts")

EXPECTED_TOPIC_COUNT = 128
WORKER_COUNT = 8

MAX_ATTEMPTS = 3
REQUEST_TIMEOUT_SECONDS = 15 * 60


TEXT_INSTRUCTION = """
Write one coherent English text for typing practice about the supplied topic.

Requirements:
- Write exactly 10 to 15 complete sentences.
- Use clear and natural English.
- Keep every sentence relevant to the supplied topic.
- Vary sentence length and vocabulary.
- Write normal connected prose.
- Write only the text itself.
- Do not add a title or heading.
- Do not use bullet points or numbering.
- Do not use Markdown.
- Do not add notes, explanations, introductions, or commentary.
- Do not mention the instructions or the generation process.
""".strip()


# Matches complete blocks such as:
#
# <think>
# Internal reasoning...
# </think>
THINK_BLOCK_RE = re.compile(
    r"<think\b[^>]*>.*?</think\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)

print_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log(message: str) -> None:
    """Print a complete log line without mixing output from different threads."""
    with print_lock:
        print(message, flush=True)


# ---------------------------------------------------------------------------
# Topics
# ---------------------------------------------------------------------------

def load_topics(path: Path) -> list[str]:
    """Read and validate topics.txt."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Topics file was not found: {path.resolve()}"
        )

    # utf-8-sig also handles a possible UTF-8 BOM at the start of the file.
    topics = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

    if len(topics) != EXPECTED_TOPIC_COUNT:
        raise ValueError(
            f"Expected exactly {EXPECTED_TOPIC_COUNT} non-empty topics, "
            f"but found {len(topics)}."
        )

    normalized_topics = [topic.casefold() for topic in topics]
    duplicate_count = len(normalized_topics) - len(set(normalized_topics))

    if duplicate_count:
        raise ValueError(
            f"topics.txt contains {duplicate_count} duplicate topic(s)."
        )

    return topics


def build_prompt(topic: str) -> str:
    """
    Place the common instruction first and the individual topic after it.
    Both parts are sent to the model as one prompt.
    """
    return f"{TEXT_INSTRUCTION}\n\nTopic: {topic}"


# ---------------------------------------------------------------------------
# Ollama request
# ---------------------------------------------------------------------------

def request_generation(topic: str) -> str:
    """Send one non-streaming generation request to Ollama."""
    payload = {
        "model": MODEL_NAME,
        "prompt": build_prompt(topic),
        "stream": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.8,
            "top_p": 0.9,
            "num_ctx": 2048,
            "num_predict": 700,
        },
    }

    request = Request(
        OLLAMA_GENERATE_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(
            request,
            timeout=REQUEST_TIMEOUT_SECONDS,
        ) as response:
            response_body = response.read().decode("utf-8")
            response_data = json.loads(response_body)

    except HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ollama returned HTTP {exc.code}: {details}"
        ) from exc

    except URLError as exc:
        raise RuntimeError(
            f"Cannot connect to Ollama: {exc.reason}"
        ) from exc

    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "Ollama returned invalid JSON."
        ) from exc

    if "error" in response_data:
        raise RuntimeError(
            f"Ollama error: {response_data['error']}"
        )

    raw_text = response_data.get("response")

    if not isinstance(raw_text, str):
        raise RuntimeError(
            "Ollama response does not contain a string field named 'response'."
        )

    return raw_text


# ---------------------------------------------------------------------------
# Response cleanup
# ---------------------------------------------------------------------------

def clean_generated_text(raw_text: str) -> str:
    """
    Remove complete <think>...</think> blocks and trim whitespace only
    around the resulting answer.

    Internal line breaks inside the actual text are preserved.
    """
    lower_text = raw_text.lower()

    # An unfinished block usually means that generation stopped before
    # the model reached its final answer.
    if "<think" in lower_text and "</think>" not in lower_text:
        raise ValueError(
            "The model returned an unfinished <think> block. "
            "Generation probably ended before the final answer."
        )

    cleaned = THINK_BLOCK_RE.sub("", raw_text)

    # Remove isolated tags in case the model produced malformed markup.
    cleaned = re.sub(
        r"</?think\b[^>]*>",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    # Removes spaces, tabs and line breaks only before and after the answer.
    cleaned = cleaned.strip()

    if not cleaned:
        raise ValueError(
            "The model returned no usable text after cleanup."
        )

    return cleaned


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_text(index: int, text: str) -> None:
    """
    Save raw cleaned text into files named:

    texts/1
    texts/2
    ...
    texts/128

    Files intentionally have no extension.
    """
    output_path = OUTPUT_DIR / str(index)

    # Write to a temporary file first so an interrupted write does not leave
    # a partially generated result under the final filename.
    temporary_path = OUTPUT_DIR / (
        f".{index}.{threading.get_ident()}.tmp"
    )

    temporary_path.write_text(
        text,
        encoding="utf-8",
    )

    temporary_path.replace(output_path)


# ---------------------------------------------------------------------------
# Retry handling
# ---------------------------------------------------------------------------

def generate_with_retries(index: int, topic: str) -> str:
    """Generate one text, retrying temporary failures."""
    last_error: Exception | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            raw_text = request_generation(topic)
            return clean_generated_text(raw_text)

        except Exception as exc:
            last_error = exc

            log(
                f"[{threading.current_thread().name}] "
                f"Topic {index}: attempt "
                f"{attempt}/{MAX_ATTEMPTS} failed: {exc}"
            )

            if attempt < MAX_ATTEMPTS:
                time.sleep(2 ** (attempt - 1))

    assert last_error is not None

    raise RuntimeError(
        f"Topic {index} failed after "
        f"{MAX_ATTEMPTS} attempts: {last_error}"
    ) from last_error


# ---------------------------------------------------------------------------
# Worker threads
# ---------------------------------------------------------------------------

def worker(
    jobs: list[tuple[int, str]],
    errors: Queue[tuple[int, str, str]],
) -> None:
    """
    Process all topics assigned specifically to the current worker.

    Each worker loops until its own topic list is exhausted.
    """
    thread_name = threading.current_thread().name

    log(
        f"[{thread_name}] Started with {len(jobs)} topic(s)."
    )

    for index, topic in jobs:
        try:
            text = generate_with_retries(index, topic)
            save_text(index, text)

            log(
                f"[{thread_name}] Saved file {index}: {topic}"
            )

        except Exception as exc:
            errors.put((index, topic, str(exc)))

            log(
                f"[{thread_name}] FAILED file {index}: {topic}"
            )

    log(f"[{thread_name}] Finished.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    topics = load_topics(TOPICS_FILE)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    indexed_topics = list(
        enumerate(topics, start=1)
    )

    errors: Queue[tuple[int, str, str]] = Queue()
    threads: list[threading.Thread] = []

    for worker_index in range(WORKER_COUNT):
        # Distribution:
        #
        # worker-1: 1, 9, 17, 25, ...
        # worker-2: 2, 10, 18, 26, ...
        # ...
        # worker-8: 8, 16, 24, 32, ...
        jobs = indexed_topics[worker_index::WORKER_COUNT]

        thread = threading.Thread(
            target=worker,
            args=(jobs, errors),
            name=f"worker-{worker_index + 1}",
            daemon=False,
        )

        threads.append(thread)

    # Start exactly eight worker threads.
    for thread in threads:
        thread.start()

    # Wait until all eight workers finish their own topic lists.
    for thread in threads:
        thread.join()

    failures: list[tuple[int, str, str]] = []

    while not errors.empty():
        failures.append(errors.get())

    if failures:
        failures.sort(key=lambda item: item[0])

        error_log_path = OUTPUT_DIR / "errors.log"

        error_log_path.write_text(
            "\n\n".join(
                (
                    f"File: {index}\n"
                    f"Topic: {topic}\n"
                    f"Error: {error}"
                )
                for index, topic, error in failures
            ),
            encoding="utf-8",
        )

        raise SystemExit(
            f"Finished with {len(failures)} failure(s). "
            f"See: {error_log_path.resolve()}"
        )

    log(
        f"Done. Generated {len(topics)} files in: "
        f"{OUTPUT_DIR.resolve()}"
    )


if __name__ == "__main__":
    main()