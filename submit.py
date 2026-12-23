import json

import requests

API_URL = "https://agents-course-unit4-scoring.hf.space"

response = requests.get(f"{API_URL}/questions", timeout=30)
response.raise_for_status()
questions = response.json()

with open("answers_v2.json", encoding="utf-8") as f:
    saved = json.load(f)

answers = []
for number, item in enumerate(questions, start=1):
    answer = saved.get(item["task_id"], {}).get("answer", "unknown")
    answers.append({"task_id": item["task_id"], "submitted_answer": answer})
    print(f"{number:>2}. {answer}")

username = input("\nHugging Face username: ").strip()
code_link = input("GitHub link of this project: ").strip()
if not username or not code_link.startswith("https://github.com/"):
    raise SystemExit("Username or GitHub link is missing. Nothing was sent.")

print(f"\nSending {len(answers)} answers as {username} with {code_link}")
if input("Type yes to submit: ").strip().lower() != "yes":
    raise SystemExit("Cancelled. Nothing was sent.")

response = requests.post(
    f"{API_URL}/submit",
    json={"username": username, "agent_code": code_link, "answers": answers},
    timeout=120,
)
if not response.ok:
    raise SystemExit(f"Submit failed: {response.status_code} {response.text[:500]}")
result = response.json()
print(f"\nScore: {result.get('score')}%  ({result.get('correct_count')} of {result.get('total_attempted')} correct)")
print(result.get("message", ""))
