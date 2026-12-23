# GAIA Agent

My final project for the [Hugging Face Agents Course](https://huggingface.co/learn/agents-course).
An AI agent that answers 20 questions from level 1 of the GAIA benchmark.

## How it works

The agent is a `ToolCallingAgent` from smolagents with a free Gemini model. It repeats three steps
until it finds the answer: think, call a tool, read the result.

| Tool | Use |
| --- | --- |
| `wikipedia` | Reads an article, also as it was in a given year |
| `web_search` | Searches the web with several search engines |
| `visit_webpage` | Reads web pages and PDF files |
| `watch_video` | Answers questions about a YouTube video |
| `python_interpreter` | Calculates, sorts and runs code |

Attached images, audio and Excel files are turned into text before the agent starts.

**Fair play:** pages that contain the benchmark questions or answers are blocked, so the agent has to
find the facts in real sources. All answers come from the agent, with no manual editing.

## Run

```
pip install -r requirements.txt
```

Set two environment variables: `GEMINI_API_KEY` (from Google AI Studio) and `HF_TOKEN` (a read token
from an account with access to the GAIA dataset). Then:

```
python run_all.py   # answers the questions and saves them on your computer
python submit.py    # shows the answers and submits them after you type yes
```

## Problems I solved

- Gemini mixed JSON tool calls with Python code, so I changed from `CodeAgent` to `ToolCallingAgent`.
- The free model was often busy, so the agent waits and switches between two models.
- The course link for attached files was broken, so the files come from the official GAIA dataset.
- The agent once searched for leaked answers, so I blocked those pages and ran every question again.

Built while learning, with help from an AI assistant (Claude).
