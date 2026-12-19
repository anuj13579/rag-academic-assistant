# Evaluation

Benchmarks the RAG pipeline on three things:

1. **Retrieval accuracy**: does the chunk that holds the answer come back, and how high?
2. **Citation correctness**: do the `[Doc, Chunk N]` citations point at chunks that really support the claim?
3. **Unsupported claims**: how much of each answer is not backed by the retrieved chunks?

It runs straight against the indexed Chroma collection and the same code `/query` uses, so you don't need to start the server.

## Quick start

```bash
cd backend
# 1. Draft a benchmark from a collection you've already uploaded (uses DeepSeek)
python -m eval.build_dataset --collection paper-4 --questions 25 --unanswerable 5

# 2. Review eval/datasets/paper-4.jsonl: fix or delete weak questions, add your own,
#    and set "reviewed": true on the ones you keep

# 3. Run it
python -m eval.run --collection paper-4                      # full benchmark
python -m eval.run --collection paper-4 --skip-generation    # retrieval only, no API calls
python -m eval.run --collection paper-4 --limit 5            # quick smoke test
python -m eval.run --collection paper-4 --only-reviewed      # reviewed questions only

# Unit tests for the metric code (no models, no API)
python -m unittest discover -s eval/tests -t .
```

Each run prints a summary and writes `eval/results/<collection>-<timestamp>/`:

| File | Contents |
|------|----------|
| `summary.json` | All metrics and the config used |
| `report.md` | Tables, then every retrieval miss, unsupported claim, mis-cited claim and abstention error |
| `retrieval.jsonl` | For each question and mode: the ranked chunks and the gold chunk's rank |
| `generation.jsonl` | For each question: answer, context, parsed citations, claims and the judge's verdicts |

## Benchmark format

One JSON object per line in `eval/datasets/<collection>.jsonl`:

```json
{"id": "q001", "question": "...", "answerable": true,
 "evidence": ["verbatim quote from the document"],
 "gold_chunks": [{"doc_name": "paper-4.pdf", "chunk_index": 2}],
 "reference_answer": "...", "reviewed": false}
```

- **`evidence`** decides which chunks count as relevant. A chunk is relevant if it contains the quote (or at least 60% of its word trigrams, so a quote cut by a chunk boundary still counts). Because relevance comes from the quote text, the benchmark stays valid if you change chunk size or overlap. Overlapping chunks can both count as relevant.
- **`gold_chunks`** is only used for questions without `evidence`.
- **`"answerable": false`** marks questions the documents don't answer. They test whether the model declines instead of making something up.
- When writing your own questions, multi-part questions can list several evidence quotes; `recall@k` then measures how many of them were retrieved.

## Metrics

### Retrieval accuracy

Measured for each mode, so you can see what each stage adds:

| Mode | Pipeline |
|------|----------|
| `dense` | bge-small embeddings in Chroma |
| `bm25` | BM25 keyword search |
| `hybrid` | dense + BM25 fused with RRF |
| `hybrid_rerank` | hybrid, then cross-encoder rerank (what `/query` uses) |

| Metric | Meaning |
|--------|---------|
| `hit@k` | A relevant chunk is in the top k |
| `recall@k` | Share of a question's evidence quotes found in the top k |
| `mrr` | 1 / rank of the first relevant chunk (0 if not in the top 10) |
| `ndcg@k` | Ranking quality, rewarding relevant chunks near the top |
| `ms/query` | Average retrieval latency on this machine |

### Generation

Each answer goes through the `/query` pipeline (`hybrid_rerank`, `--top-k` chunks, DeepSeek) and is then graded in two judge calls:

1. **Claim extraction.** The answer is split into sentences; each citation belongs to the sentence it ends. The judge breaks each sentence into atomic factual claims.
2. **Claim verification.** The judge sees the claims and the retrieved chunks, but **not** the citations, and says for each claim whether the chunks support it (`full` / `partial` / `none`) and which chunks do. The harness then compares that with what the answer cited. The judge never sees the model's citations, so it can't just agree with them.

**Citation correctness**

| Metric | Meaning |
|--------|---------|
| Citation coverage | Claims that carry a citation (the system prompt requires every claim to) |
| Citation validity | Citations pointing at a chunk the model was actually given; the rest are fabricated |
| Citation accuracy | Cited claims where at least one cited chunk supports the claim |
| UI-resolvable | Citations in the exact `[Doc, Chunk N]` form `frontend/src/lib/citations.js` turns into a working pill |
| Cites gold chunk | Answers that cite the benchmark's gold chunk, when it was retrieved |

**Unsupported claims**

| Metric | Meaning |
|--------|---------|
| Fully supported | Claims every part of which is stated in or entailed by the chunks |
| Partially supported | Claims that add, overstate or change details (numbers, scope, causality) |
| Unsupported | Claims nothing in the retrieved chunks supports, or that a chunk contradicts |
| Answers w/ unsupported | Answers containing at least one unsupported claim |

**Abstention**

| Metric | Meaning |
|--------|---------|
| Correct abstention | Unanswerable questions the model declined to answer |
| False abstention | Answerable questions it declined even though the evidence was retrieved |

Claim and citation rates leave out answers where the model abstained.

## Judge model

By default the judge is the generator itself (DeepSeek), so the model is grading its own work and will tend to be lenient. For numbers you report, use a different model. Any OpenAI-compatible endpoint works; set these in `backend/.env`:

```
EVAL_JUDGE_MODEL=gpt-4o
EVAL_JUDGE_BASE_URL=https://api.openai.com/v1
EVAL_JUDGE_API_KEY=sk-...
```

The judge runs at temperature 0, but LLM verdicts still vary a little between runs. Look at `report.md` to see which claims it flagged, not only the percentages.

## Limitations

- **Draft questions are easy.** `build_dataset` writes one question per chunk, from that chunk, so it favours single-passage lookups. Hand-written, multi-hop and vaguely worded questions give a more honest picture. Review the drafts before you report numbers.
- **The judge checks only against retrieved chunks.** A claim that is true elsewhere in the paper but not in the top-k chunks counts as unsupported. That's intended: the answer must rest on what the model was given.
- **Small benchmark.** With about 25 questions, one question is 4 percentage points, so treat small differences between runs as noise.
