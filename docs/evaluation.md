# Evaluation

The first evaluation run used `--access public`. Eval code is in `evaluation/`. The pipeline retrieves 20 active chunks the caller may see, reranks them with `BAAI/bge-reranker-base`, answers from the top 5 with `gpt-6-luna`, and cites chunk ids.

```bash
.venv/bin/python evaluation/evaluate.py --access public
```

That command writes `artifacts/eval_dev_public.json`. The saved run contains questions, answers, chunk ids, and metric values. It does not contain API keys or database secrets.

## Gold

The run uses QASPER `dev` questions that already have gold evidence: 927 of 1005. A question counts when at least one answerable annotation lists evidence. A visible active chunk is relevant when its cleaned text matches a gold evidence string from the same paper.

907 questions have at least one visible relevant chunk. 20 have none: 16 belong to the three internal papers, and 4 have only short evidence paragraphs that cleaning dropped. Retrieval scores a question with no visible relevant chunk as 0.

## Retrieval on 927 questions

K=5 is the returned set. Recall@20 is the candidate set of 20. MRR@5 uses the first 5. The first evaluation run, `--access public`:

| Metric | Before rerank | After rerank |
|---|---:|---:|
| Recall@5 | 0.1323 | 0.1386 |
| Precision@5 | 0.0498 | 0.0496 |
| MRR@5 | 0.1296 | 0.1181 |
| Recall@20 | 0.2344 | 0.2344 |
| MRR@20 | 0.1425 | 0.1304 |

Recall@20 is the same before and after rerank because rerank reorders the same 20 candidates.

## Generation on a fixed sample of 20

A full generation pass over every answerable `dev` question was too large for this run. Retrieval metrics use all 927 questions. Generation metrics use a fixed sample of 20.

Eligible questions have gold evidence and at least one visible relevant chunk. Those question ids are sorted, then `random.Random(42).sample` selects 20.

| Metric | Value |
|---|---:|
| Answer correctness, token F1 | 0.0864 |
| Answer correctness, judge | 0.1500 |
| Faithfulness | 0.9500 |
| Citation accuracy | 0.0533 |

Token F1 is the max overlap with the cleaned gold answers. The judge is `gpt-6-luna`. Citation accuracy is the F1 of cited chunk ids against gold-relevant chunks.

The 20 questions:

- `06eb9f2320451df83e27362c22eb02f4a426a018` what levels of document preprocessing are looked at?
- `0810b43404686ddfe4ca84783477ae300fdd2ea4` On top of BERT does the RNN layer work better or the transformer layer?
- `09a1173e971e0fcdbf2fbecb1b077158ab08f497` What is the improvement in performance for Estonian in the NER task?
- `1b1b0c71f1a4b37c6562d444f75c92eb2c727d9b` What is the degree of dimension reduction of the efficient aggregation method?
- `1beb4a590fa6127a138f4ed1dd13d5d51cc96809` What are the network's baseline features?
- `1e4dbfc556cf237accb8b370de2f164fa723687b` How is keyphrase diversity measured?
- `21548433abd21346659505296fb0576e78287a74` What dataset is used for this work?
- `28067da818e3f61f8b5152c0d42a531bf0f987d4` Ngrams of which length are aligned using PARENT?
- `3f856097be2246bde8244add838e83a2c793bd17` In the proposed metric, how is content relevance measured?
- `41b70699514703820435b00efbc3aac4dd67560a` what civil field is the dataset about?
- `493e971ee3f57a821ef1f67ef3cd47ade154e7c4` What word embeddings do they test?
- `521280a87c43fcdf9f577da235e7072a23f0673e` How many annotators participated?
- `79a44a68bb57b375d8a57a0a7f522d33476d9f33` Which qualitative metric are used for evaluation?
- `a267d620af319b48e56c191aa4c433ea3870f6fb` What are labels in car speak language dataset?
- `b0d66760829f111b8fad0bd81ca331ddd943ef41` What is future work planed?
- `bd40f33452da7711b65faaa248aca359b27fddb6` What was the performance of multilingual BERT?
- `c6a0b9b5dabcefda0233320dd1548518a0ae758e` Which approach out of two proposed in the paper performed better in experiments?
- `d6e353e0231d09fd5dcba493544d53706f3fe1ab` How is the quality of singing voice measured?
- `d7b60abb0091246e29d1a9c28467de598e090c20` What was the baseline?
- `d859cc37799a508bbbe4270ed291ca6394afce2c` How are prominent topics idenified in Dabiq and Rumiyah?

## Later comparison: corpus-wide and paper-scoped hybrid search

The tables above are the first evaluation run. They stay as recorded. A later comparison used the same 927 public questions, `--access public`, `BAAI/bge-base-en-v1.5`, hybrid search, 20 candidates, rerank with `BAAI/bge-reranker-base`, and top 5.

The default chat search stays corpus-wide: it searches active chunks the caller may see across the collection. The paper-scoped run searched only chunks of the question's paper. Query rewrite was off for that paper-scoped run. Both columns below are after rerank.

| After rerank, 927 questions | Corpus-wide hybrid `bge-base` | Paper-scoped hybrid `bge-base` |
|---|---:|---:|
| Recall@5 | 0.1493 | 0.4231 |
| Precision@5 | 0.0539 | 0.1569 |
| MRR@5 | 0.1187 | 0.3491 |
| Recall@20 | 0.2563 | 0.8276 |

The paper-scoped command was:

```bash
.venv/bin/python evaluation/evaluate.py --access public --embedding-store base --skip-generation --restrict-paper --no-query-rewrite --output artifacts/eval_dev_public_paper_scope.json
```

That run wrote `artifacts/eval_dev_public_paper_scope.json`. The 16 questions on the three internal papers returned no public chunks and scored 0. Generation was not rerun for this comparison.

`BAAI/bge-large-en-v1.5` and query rewrite did not beat hybrid `bge-base`, so those experiments stay off the default path. The default path remains corpus-wide hybrid search with `bge-base`, 20 candidates, rerank, and top 5.

## Paper-scoped retries

The tables above stay as recorded. These retries used the same 927 public questions, `--access public`, hybrid search, 20 candidates, rerank, and top 5, and searched only chunks of the question's paper. Query rewrite was off except in the rewrite row. Default chat search stays corpus-wide, with query rewrite off and `bge-base`.

| After rerank, 927 questions | Paper-scoped `bge-base` | Paper-scoped `bge-large` | Paper-scoped `bge-base` with query rewrite |
|---|---:|---:|---:|
| Recall@5 | 0.4231 | 0.4256 | 0.4282 |
| Precision@5 | 0.1569 | 0.1575 | 0.1586 |
| MRR@5 | 0.3491 | 0.3531 | 0.3510 |
| Recall@20 | 0.8276 | 0.8218 | 0.8261 |

On the same fixed sample of 20, paper-scoped answers used the earlier prompt, then a stricter prompt that answers only from the passages and refuses otherwise.

| Generation, sample of 20 | Earlier prompt | Strict prompt |
|---|---:|---:|
| Answer correctness, token F1 | 0.2113 | 0.2582 |
| Answer correctness, judge | 0.5500 | 0.5500 |
| Faithfulness | 1.0000 | 1.0000 |
| Citation accuracy | 0.3033 | 0.3333 |

The strict prompt is now the default in generation. The default chat search stays corpus-wide.
