import io
import os
import re
import time
from typing import Optional

import litellm
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from markdownify import markdownify
from pypdf import PdfReader
from smolagents import LiteLLMModel, PythonInterpreterTool, ToolCallingAgent, tool
from smolagents.models import ChatMessage, MessageRole

litellm.suppress_debug_info = True  # hide the long LiteLLM help messages

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; gaia-course-agent/1.0; student project)"}
MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

INSTRUCTIONS = """You answer factual questions. Always check facts with your tools before answering.
How to choose a tool:
- people, music, films, sports or history: start with wikipedia
- if the question names a Wikipedia version or year, pass that year to wikipedia
- a YouTube link in the question: use watch_video first
- other facts: web_search, then visit_webpage to read the best result
- counting, sorting, tables, reversed text or running code: python_interpreter
Never search for the text of the question itself or for its answer key. Find the facts in real sources.
If a search returns nothing, use fewer and simpler words. Never repeat the same search.
Answer as soon as you have the fact. If you cannot find it, answer exactly: unknown
Your final answer is graded by exact match, so call final_answer with the answer only:
- a number: digits only, no commas and no units unless the question asks for them
- a name or phrase: as few words as possible, no abbreviations
- a list: items separated by a comma and a space
Never write an explanation or the words FINAL ANSWER inside final_answer."""

# ---------- Fair play: hide pages that contain the test questions or answers ----------
BLOCKED_SITES = re.compile(r"gaia|benchmark|huggingface\.co|github|deepwiki|agents-course|harborframework", re.I)
current_question = ""


def simplify(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def is_leak(url, text):
    """True when a page is about the test itself or copies the question."""
    if BLOCKED_SITES.search(url):
        return True
    question = simplify(current_question)[:80]
    return len(question) > 40 and question in simplify(text)


# ---------- Gemini helpers ----------
def is_busy(error):
    words = ["503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "MALFORMED_FUNCTION_CALL", "InternalServerError", "500", "timed out"]
    return any(word in str(error) for word in words)


def ask_gemini(parts):
    """Sends text, images, audio or video to Gemini and returns its reply."""
    for attempt in range(6):
        model = MODELS[attempt % len(MODELS)]
        try:
            response = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                json={"contents": [{"role": "user", "parts": parts}]},
                timeout=300,
            )
            if not response.ok:
                raise RuntimeError(f"{response.status_code} {response.text[:300]}")
            reply = response.json()["candidates"][0]["content"]["parts"]
            return "\n".join(part["text"] for part in reply if part.get("text") and not part.get("thought"))
        except Exception as e:
            if not is_busy(e) or attempt == 5:
                raise
            print(f"{model} is busy, trying again in 15 seconds...")
            time.sleep(15)


class PatientModel(LiteLLMModel):
    """Waits and tries again (switching models) when Google fails."""

    def generate(self, *args, **kwargs):
        for attempt in range(8):
            self.model_id = "gemini/" + MODELS[attempt % len(MODELS)]
            try:
                return super().generate(*args, **kwargs)
            except Exception as e:
                if not is_busy(e) or attempt == 7:
                    raise
                wait = 10 * (attempt // 2 + 1)
                print(f"{self.model_id} failed, trying again in {wait} seconds...")
                time.sleep(wait)


# ---------- Tools ----------
def search_once(query):
    for backend in ["auto", "duckduckgo", "brave", "yahoo", "mojeek"]:
        try:
            results = DDGS(timeout=15).text(query, max_results=10, backend=backend)
            results = [r for r in results if not is_leak(r["href"], r["title"] + " " + r["body"])]
            if results:
                return results
        except Exception:
            pass
        time.sleep(2)  # do not send requests too fast
    return []


@tool
def web_search(query: str) -> str:
    """
    Searches the web and returns titles, links and short descriptions.
    Args:
        query: A few simple search words
    """
    results = search_once(query)
    simple = re.sub(r'site:\S+|filetype:\S+|["()]|\bOR\b|\bAND\b', " ", query)
    simple = " ".join(simple.split())
    if not results and simple != query:
        results = search_once(simple)
    if not results:
        return "No results. Try fewer words, the wikipedia tool, or visit_webpage with an address you know."
    return "\n\n".join(f"{r['title']}\n{r['href']}\n{r['body']}" for r in results)


def read_page(url):
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    if "pdf" in response.headers.get("Content-Type", "").lower() or url.lower().endswith(".pdf"):
        pages = PdfReader(io.BytesIO(response.content)).pages
        return "\n".join(page.extract_text() or "" for page in pages)
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup.select("script, style, nav, footer, .reflist, .navbox, sup.reference"):
        tag.decompose()
    text = markdownify(str(soup), strip=["img"])
    text = re.sub(r"\]\((?!https?://)[^)]*\)", "]", text)  # keep only full links
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


@tool
def visit_webpage(url: str, find: Optional[str] = None) -> str:
    """
    Opens a web page or PDF and returns its text.
    Args:
        url: The full address, starting with https://
        find: Optional word to look for. On long pages, only the parts around this word are returned.
    """
    try:
        text = read_page(url)
        if is_leak(url, text):
            return "This page is about the test itself and is blocked. Use a real source."
        if find:
            spots = [m.start() for m in re.finditer(re.escape(find), text, re.I)][:12]
            if spots:
                return "\n...\n".join(text[max(0, s - 700):s + 700] for s in spots)
            return f"'{find}' is not on this page. The page starts with:\n{text[:5000]}"
        return text[:40000]
    except Exception as e:
        return f"Error opening {url}: {str(e)[:300]}"


def wikipedia_api(**params):
    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "format": "json", **params},
        headers=HEADERS,
        timeout=20,
    )
    response.raise_for_status()
    return response.json()["query"]


@tool
def wikipedia(query: str, year: Optional[int] = None) -> str:
    """
    Finds the best matching English Wikipedia article and returns its full text, including tables.
    Args:
        query: The name of the person, place or thing, for example "Umm Kulthum"
        year: Only when the question asks for the Wikipedia version of a certain year, for example 2022
    """
    try:
        titles = [item["title"] for item in wikipedia_api(list="search", srsearch=query, srlimit=5)["search"]]
        if not titles:
            return f"No Wikipedia article found for {query}."
        url = "https://en.wikipedia.org/wiki/" + titles[0].replace(" ", "_")
        version = "latest"
        if year:
            # The last version of the article saved in that year
            pages = wikipedia_api(prop="revisions", titles=titles[0], rvprop="ids|timestamp", rvlimit=1,
                                  rvdir="older", rvstart=f"{year}-12-31T23:59:59Z")["pages"]
            revisions = list(pages.values())[0].get("revisions")
            if revisions:
                url = f"https://en.wikipedia.org/w/index.php?oldid={revisions[0]['revid']}"
                version = revisions[0]["timestamp"]
        page = visit_webpage(url)
        return f"Article: {titles[0]} (version: {version})\nOther matches: {', '.join(titles[1:])}\n\n{page}"
    except Exception as e:
        return f"Error searching Wikipedia: {str(e)[:300]}"


@tool
def watch_video(url: str, question: str) -> str:
    """
    Watches a YouTube video (picture and sound) and answers a question about it.
    Args:
        url: The full YouTube address
        question: What you want to know about the video
    """
    try:
        return ask_gemini([{"file_data": {"file_uri": url}}, {"text": question}])
    except Exception as e:
        return f"Could not watch the video: {str(e)[:300]}"


# ---------- The agent ----------
def build_agent():
    model = PatientModel(
        model_id="gemini/" + MODELS[0],
        api_key=os.environ["GEMINI_API_KEY"],
        requests_per_minute=10,
    )
    python_tool = PythonInterpreterTool(
        authorized_imports=["pandas", "numpy", "math", "re", "datetime", "json", "random", "time",
                            "statistics", "itertools", "collections", "io", "csv", "string"]
    )
    return ToolCallingAgent(
        tools=[wikipedia, web_search, visit_webpage, watch_video, python_tool],
        model=model,
        instructions=INSTRUCTIONS,
        max_steps=10,
    )


def answer_question(question, attachment=""):
    """Runs the agent, then shortens the answer if it came back as a sentence."""
    global current_question
    current_question = question
    agent = build_agent()
    answer = str(agent.run(question + attachment) or "unknown").strip()
    if len(answer.split()) > 6 or answer.endswith("."):
        prompt = (
            f"Question: {question}\n\nDraft answer: {answer}\n\n"
            "Rewrite the draft as the bare answer in the format the question asks for "
            "(only the number, name or list). Do not change or add facts. "
            "If the draft says the answer was not found, reply: unknown. Reply with nothing else."
        )
        message = ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": prompt}])
        # Gemini sometimes sends an empty reply
        answer = (agent.model.generate([message]).content or "unknown").strip()
    return answer