import json
import time
import getpass
from pathlib import Path
from statistics import mean
import httpx

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "evals/golden_web_questions.jsonl"
RESULTS = ROOT / "evals/results"

RESULTS.mkdir(parents=True, exist_ok=True)


def average(values):
    return round(mean(values), 2) if values else None


def percent(correct, total):
    return round(correct / total * 100, 2) if total else None


questions = [
    json.loads(line)
    for line in QUESTIONS.read_text(
        encoding="utf-8-sig"
    ).splitlines()
    if line.strip()
]

rows = []

with httpx.Client(
    base_url="http://127.0.0.1:8000",
    timeout=180
) as client:

    response = client.get("/api/documents")

    if response.status_code in (401, 403):

        print("Sign in to your local chatbot account.")

        email = input("Email: ")
        password = getpass.getpass("Password: ")

        login = client.post(
            "/api/auth/signin",
            json={"email": email, "password": password}
        )

        login.raise_for_status()
        response = client.get("/api/documents")

    response.raise_for_status()

    documents = response.json()

    if isinstance(documents, dict):
        documents = documents.get(
            "documents",
            documents.get("items", [])
        )

    document_ids = {
        doc["filename"].lower(): doc["id"]
        for doc in documents
        if doc.get("status") == "completed"
    }

    required = {
        q["document"].lower()
        for q in questions
        if q.get("document")
    }

    missing = required - set(document_ids)

    if missing:
        print("Upload and index these documents first:")
        for filename in sorted(missing):
            print("-", filename)
        raise SystemExit(1)

    print("Starting 12-question evaluation...")

    for number, q in enumerate(questions, 1):

        start = time.perf_counter()

        payload = {"question": q["question"]}

        if q.get("document"):
            payload["document_id"] = document_ids[
                q["document"].lower()
            ]

        try:
            response = client.post("/api/ask", json=payload)
            response.raise_for_status()
            data = response.json()

            actual = data.get("source_type")
            searched = data.get("web_search_used", False)

            doc_ids = {
                str(c["chunk_id"])
                for c in data.get("chunks", [])
            }

            web_urls = {
                s["url"]
                for s in data.get("web_sources", [])
            }

            doc_citations = data.get("citations", [])
            web_citations = data.get("web_citations", [])

            valid = (
                all(str(c) in doc_ids for c in doc_citations)
                and all(c in web_urls for c in web_citations)
            )

            if actual == "document":
                valid = valid and bool(doc_citations) and not web_citations
            elif actual == "web":
                valid = valid and bool(web_citations) and not doc_citations
            else:
                valid = (
                    valid and data["abstained"]
                    and not doc_citations and not web_citations
                )

            row = {
                "id": q["id"],
                "question": q["question"],
                "reference_answer": q["reference_answer"],
                "answer": data["answer"],
                "expected_source": q["expected_source_type"],
                "actual_source": actual,
                "expected_web_search": q["expected_web_search"],
                "web_search_used": searched,
                "routing_correct": (
                    searched == q["expected_web_search"]
                    if q["expected_web_search"] is not None
                    else None
                ),
                "source_correct": actual == q["expected_source_type"],
                "citations_valid": valid,
                "document_citations": doc_citations,
                "web_citations": web_citations,
                "abstained": data["abstained"],
                "web_search_latency_ms": data.get(
                    "web_search_latency_ms", 0
                ),
                "total_latency_ms": round(
                    (time.perf_counter() - start) * 1000, 2
                ),
                "manual_correctness": None
            }

            print(
                f"{number}/12 | {q['id']} | "
                f"Expected: {q['expected_source_type']} | "
                f"Actual: {actual}",
                flush=True
            )

        except Exception as exc:

            row = {
                "id": q["id"],
                "expected_source": q["expected_source_type"],
                "expected_web_search": q["expected_web_search"],
                "routing_correct": False,
                "source_correct": False,
                "error": type(exc).__name__
            }

            if isinstance(exc, httpx.HTTPStatusError):
                row["status_code"] = exc.response.status_code

            print(f"{q['id']} failed: {row['error']}")

        rows.append(row)

        (RESULTS / "web_evaluation.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n",
            encoding="utf-8"
        )

        time.sleep(20)

successful = [r for r in rows if "error" not in r]

routing = [
    r for r in rows
    if r.get("expected_web_search") is not None
]

unanswerable = [
    r for r in rows
    if r["expected_source"] == "none"
]

doc_latency = average([
    r["total_latency_ms"] for r in successful
    if r["actual_source"] == "document"
])

web_latency = average([
    r["total_latency_ms"] for r in successful
    if r["actual_source"] == "web"
])

summary = {
    "total_questions": len(questions),
    "successful_requests": len(successful),
    "failed_requests": len(rows) - len(successful),
    "routing_accuracy_percent": percent(
        sum(r["routing_correct"] is True for r in routing),
        len(routing)
    ),
    "source_accuracy_percent": percent(
        sum(r["source_correct"] for r in rows),
        len(questions)
    ),
    "citation_validity_percent": percent(
        sum(r["citations_valid"] for r in successful),
        len(successful)
    ),
    "abstention_accuracy_percent": percent(
        sum(r.get("abstained", False) for r in unanswerable),
        len(unanswerable)
    ),
    "average_document_latency_ms": doc_latency,
    "average_web_answer_latency_ms": web_latency,
    "average_web_search_latency_ms": average([
        r["web_search_latency_ms"]
        for r in successful
        if r["web_search_used"]
    ]),
    "observed_latency_difference_ms": (
        round(web_latency - doc_latency, 2)
        if doc_latency is not None and web_latency is not None
        else None
    )
}

(RESULTS / "web_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print(json.dumps(summary, indent=2))


