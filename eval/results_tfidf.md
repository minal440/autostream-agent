# Evaluation results

Embedder: `tfidf` | LLM: `none (extractive)` | 24 golden questions, 20 hallucination cases

| Metric | Result |
| --- | --- |
| Retrieval hit@1 | 95% |
| Retrieval hit@3 | 100% |
| Answer accuracy | 88% |
| Out-of-scope refusal | 100% |
| Hallucinations caught | 90% |
| Correct answers wrongly flagged | 10% |

## Failed questions

- How many videos can I make on Basic? -> The Basic plan costs $29 per month. Basic plan support is by email only.
- What does a yearly Pro subscription cost? -> Extra seats cost $10 per seat per month. You can cancel your subscription at any time from the Billing page.
- Which platforms can I export videos for? -> Uploaded videos are stored for 30 days after export and then deleted automatically.
