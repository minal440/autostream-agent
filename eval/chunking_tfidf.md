# Chunk-size experiment (tfidf embeddings, extractive answers)

| Chunk size (chars) | Chunks | Hit@1 | Hit@3 | Answer accuracy |
| --- | --- | --- | --- | --- |
| 150 | 22 | 90% | 95% | 83% |
| 300 | 8 | 95% | 100% | 88% |
| 600 | 5 | 90% | 100% | 88% |

Best here: **300 characters** (highest answer accuracy, then hit@1). Very small chunks split a fact from the sentence that gives it context; very large chunks mix several topics in one vector, which blurs similarity. `CHUNK_SIZE` in `autostream/config.py` follows this table.
