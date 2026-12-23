import base64
import io
import json
import mimetypes
import os

import pandas as pd
import requests
from huggingface_hub import hf_hub_download

from agent import answer_question, ask_gemini

API_URL = "https://agents-course-unit4-scoring.hf.space"
ANSWERS_FILE = "answers_v2.json"


def download_attachment(item):
    """Gets the file from the course, or from the official GAIA dataset if the course link is broken."""
    response = requests.get(f"{API_URL}/files/{item['task_id']}", timeout=60)
    if response.ok:
        return response.content
    path = hf_hub_download(
        repo_id="gaia-benchmark/GAIA",
        repo_type="dataset",
        filename=f"2023/validation/{item['file_name']}",
        token=os.environ.get("HF_TOKEN"),
    )
    with open(path, "rb") as f:
        return f.read()


def read_attachment(item):
    """Turns the attached file into text for the agent."""
    name = item["file_name"]
    content = download_attachment(item)
    ending = name.lower().rsplit(".", 1)[-1]
    if ending in ["py", "txt", "csv", "json", "md"]:
        return content.decode("utf-8", errors="replace")
    if ending in ["xlsx", "xls"]:
        sheets = pd.read_excel(io.BytesIO(content), sheet_name=None)
        return "\n\n".join(f"Sheet {title}:\n{sheet.to_csv(index=False)}" for title, sheet in sheets.items())
    mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
    prompt = (
        "Study this file carefully. First describe or transcribe everything in it, "
        f"then answer this question from it: {item['question']}"
    )
    return ask_gemini([
        {"inline_data": {"mime_type": mime, "data": base64.b64encode(content).decode()}},
        {"text": prompt},
    ])


def main():
    response = requests.get(f"{API_URL}/questions", timeout=30)
    response.raise_for_status()
    questions = response.json()

    # Continue from the last run. Unknown answers are tried again.
    answers = {}
    if os.path.exists(ANSWERS_FILE):
        with open(ANSWERS_FILE, encoding="utf-8") as f:
            answers = json.load(f)

    problems = []
    for number, item in enumerate(questions, start=1):
        saved = answers.get(item["task_id"])
        if saved and saved["answer"].lower().strip(".") != "unknown":
            continue
        print(f"\n######## Question {number} of {len(questions)} ########")
        attachment = ""
        if item.get("file_name"):
            try:
                attachment = f"\n\nContent of the attached file {item['file_name']}:\n{read_attachment(item)}"
            except Exception as e:
                # Without the file any answer would be a guess, so skip the question
                print("Could not get the attached file, skipping:", str(e)[:200])
                problems.append(f"{number}: attached file missing ({type(e).__name__})")
                continue
        try:
            answer = answer_question(item["question"], attachment)
        except Exception as e:
            print("Question failed, it will be tried in the next run:", str(e)[:200])
            problems.append(f"{number}: {type(e).__name__}")
            continue
        answers[item["task_id"]] = {"number": number, "question": item["question"], "answer": answer}
        with open(ANSWERS_FILE, "w", encoding="utf-8") as f:
            json.dump(answers, f, ensure_ascii=False, indent=2)

    print("\n================ SUMMARY ================")
    for saved in sorted(answers.values(), key=lambda a: a["number"]):
        print(f"{saved['number']:>2}. {saved['answer']}")
    for problem in problems:
        print("Problem in question", problem)
    print(f"Answered {len(answers)} of {len(questions)}. Nothing was submitted.")


if __name__ == "__main__":
    main()