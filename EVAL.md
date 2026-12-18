# Evaluation

The fixed public corpus is the Energy Literacy DOCX and the 2022 Energy Saver PDF listed in `data/corpus/README.md`. The 25 question set in `evals/golden_questions.jsonl` has 20 answerable questions drafted from extracted source text and five questions intended to be unanswerable from this corpus. Each answerable question has a labelled PDF page or DOCX source block. Labels and reference answers still need independent review.

Run the local comparison with:

```powershell
$env:HF_HUB_OFFLINE='1'
.venv\Scripts\python.exe -m evals.run_evaluation
```

This run uses the BGE embedding model and cosine similarity locally. It does not call Pinecone or Gemini. Raw top-five rankings for A, B, and the previous default are saved in `evals/results/`.

| Configuration | Tokens / overlap | Chunks | Source Hit@5 | Source Recall@5 | Source MRR@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 320 / 45 | 167 | 0.90 | 0.90 | 0.725 |
| B | 450 / 65 | 126 | 0.85 | 0.85 | 0.767 |
| Previous default | 512 / 75 | 114 | 0.80 | 0.80 | 0.717 |

These are source-location measures on two distinct documents. A hit requires the labelled page or source block to be included in a retrieved chunk. Because each question currently has one labelled location, Recall@5 equals Hit@5; additional relevant locations may be missed. A finds one more source within the top five than B and two more than the previous default. B ranks its first relevant source slightly higher than A on average. We chose A for new uploads because finding the source is the first requirement for a grounded answer. Documents already indexed with 512 / 75 retain their old vectors until reindexed. The configurations have not been run through Pinecone, and answer correctness, faithfulness, abstention quality, latency, and cost have not been measured.

For the A ranking, all 20 answerable questions had a highest cosine score above 0.58; four of five unanswerable questions had a highest score below 0.58. The fifth unanswerable question, about a website password, scored above that cutoff and still needs answer-level refusal. We therefore use 0.58 as a provisional low-evidence cutoff. This is calibrated on the same small set used to report it and is not an independent validation result; a larger held-out set may require changing it.

Both settings missed the labelled passage for the question about the heating/cooling share and for the heat-pump filter schedule. B also missed the labelled whole-home systems passage. The first two misses suggest competition from nearby or similarly worded passages; inspecting the raw rankings and extracted text is necessary before attributing a specific cause.

For a running service with both evaluation documents indexed, run `.venv\Scripts\python.exe -m evals.run_answer_evaluation --api-url http://127.0.0.1:8000`. It checkpoints every response in `evals/results/answer_evaluation.jsonl` and writes citation, abstention, and reference-token-overlap checks to `answer_summary.json`. A repeat run resumes successful rows and retries failed rows. Three consecutive API failures pause the run, preserving partial evidence; the summary records failed and unattempted counts and sets `complete` only when all 25 calls succeed. Token overlap is only a proxy for correctness. The `manual_faithfulness` and `manual_correctness` fields remain `null` until a human reviews each answer against its retrieved chunks and source reference. This answer evaluation has not been executed successfully yet, so no answer-quality numbers are claimed.

Live smoke checks completed separately: the Energy Literacy DOCX indexed into 29 chunks, the Energy Literacy PDF into 37 chunks, and the Energy Saver PDF into 85 chunks. A question about energy literacy returned a grounded answer with two citations from five retrieved chunks. The test PDF deletion returned 204, its subsequent lookup returned 404, and a filtered Pinecone query returned zero remaining matches. On 2026-11-26, a question about a website password returned HTTP 200 with abstention, no citations, and no retrieved chunks. An answerable question returned HTTP 503 from the application after answer generation failed; the 25-question live run was stopped after repeated 503 responses, so answer-quality metrics are still unavailable. A one-call check of another free Gemini model was not permitted by the execution environment and was not performed.

<!-- ASSIGNMENT-07-START -->
## Assignment 07 ? Agentic Web Search Evaluation

### Evaluation dataset

Twelve additional golden questions were used:

- Five document-answerable questions.
- Five questions requiring public web search.
- Two questions without an exact verifiable answer.

The document fixtures cover fictional research, company policy
and technical documentation.

The two unanswerable questions permit either a web search or
direct abstention, provided the final answer correctly abstains.

### Evaluation methodology

Questions were submitted to the running FastAPI application,
using the actual RAG retrieval and web search pipeline.

Routing accuracy was calculated over the ten questions with
specified web-search decisions.

Source accuracy was calculated over all twelve questions.

Citation validity checks whether citations reference retrieved
document identifiers or retrieved web URLs. It does not by
itself establish semantic faithfulness.

The response latency and Tavily search latency were measured
separately.

### Measured results

| Metric | Initial evaluation | Final evaluation |
|---|---:|---:|
| Total questions | 12 | 12 |
| Successful requests | 10 | 12 |
| Failed requests | 2 | 0 |
| Routing accuracy | 90.00% | 90.00% |
| Source accuracy | 83.33% | 91.67% |
| Citation validity among successful requests | 100% | 100% |
| Abstention accuracy | 50.00% | 100.00% |
| Mean document response latency | 9.282 s | 13.113 s |
| Mean web response latency | 8.971 s | 9.368 s |
| Mean web search latency | 1.900 s | 1.601 s |

The final evaluation achieved nine correct routing decisions
out of ten and eleven correct source classifications out of twelve.

Both unanswerable questions were handled successfully.

### Initial evaluation

Two requests failed with HTTP 429 rate-limit errors.

The ten successful initial responses had the expected source
classifications and were manually reviewed against their
reference answers.

### Targeted recovery testing

The failed UEFA Euro 2024 question was retried successfully.
The agent searched the web and correctly answered Spain.

The future electricity consumption question was also retried.
However, the agent returned a projected 2050 electricity value
instead of abstaining from the request for an exact observed value.

The system prompts were revised to distinguish predictions,
estimates and projections from verified observations.

### Final evaluation and error analysis

The complete evaluation was repeated using longer delays
between requests.

All twelve API requests completed successfully, and both
unanswerable questions produced the expected abstention outcome.

The remaining error was W5:

Question: Which country won the UEFA Euro 2024 football championship?

Expected source: Web.

Expected answer: Spain.

Actual source: None.

Actual answer: I could not find an answer in the provided documents.

The agent incorrectly abstained from a public question that
could have been answered using web search.

Because an earlier recovery test answered the same question
correctly, the failure indicates inconsistent routing behavior.

A possible explanation is an overly conservative abstention
decision. The exact internal cause was not established.

### Latency interpretation

The final average Tavily search duration was approximately
1.60 seconds.

The observed mean web-answer latency was 3.745 seconds lower
than the document-answer latency in the final run.

This is a descriptive comparison between different question
groups, not evidence that adding web search reduces latency.

A controlled paired experiment would be required to isolate
the total causal overhead of web search and additional LLM calls.

### Conclusion

The results demonstrate successful integration of LLM-controlled
web search, document-grounded answering, source separation
and evidence-based abstention.

The main remaining limitation is occasional unnecessary
abstention during routing.

The evaluation uses a small controlled dataset and should
not be interpreted as a comprehensive semantic accuracy
benchmark for arbitrary uploaded documents.
<!-- ASSIGNMENT-07-END -->

## Assignment 07: Regression and Unit Test Results

| Test category | Passed |
|---|---:|
| Existing regression tests | 368 |
| Web answer unit tests | 5 |
| Web agent unit tests | 6 |
| Total passed | 379 |
| Failed | 0 |
| Skipped | 19 |

Total execution time: 7.96 seconds.

External API calls are mocked in unit tests to ensure reproducibility and avoid consuming API quotas. Live agent routing is evaluated separately using the 12-question golden dataset.

