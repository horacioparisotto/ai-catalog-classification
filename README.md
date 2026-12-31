# ai-catalog-classification

[![CI](https://github.com/horacioparisotto/ai-catalog-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/horacioparisotto/ai-catalog-classification/actions/workflows/ci.yml)

![ai-catalog-classification: embeddings propose, an LLM chooses twice. 6,102 products reclassified at Tur.com.](docs/banner.png)

Patterns behind the AI catalog reclassification I led at **[Tur.com](https://www.tur.com/)**, a global travel marketplace: **6,102 products** moved from 227 categories that had no rules into **14 categories and 90 subcategories** in three languages, with Customer Support and SEO in the loop. Embeddings propose candidates, a language model (GPT-4.1 mini in production) chooses among them, and people review the cases the model wasn't sure about.

> **Note.** Every sample here was written from scratch, independently, for this portfolio. None of it is employer code, and it contains no employer prompts, taxonomy, products, data or infrastructure details. The taxonomy and products in `testdata/` are invented. The models sit behind small interfaces with deterministic fakes, so everything compiles and runs with no credentials; an optional OpenAI adapter is included.

**Status in production:** shipped, with a search category filter, SEO category pages and a backoffice module, now rolling out as an A/B test against a control group, with no result yet. Customer Support reviewed the 99 products where the model disagreed with itself.
Full case study: [horacioparisotto.com](https://horacioparisotto.com/)<br>
Write-up: [Embeddings, an LLM or an agent? I measured all three](https://horacioparisotto.com/blog/llm-catalog-classification.html)

```bash
go test ./...
go run ./cmd/demo            # fakes, no credentials
OPENAI_API_KEY=... go run ./cmd/demo   # optional, costs a few cents
```

![Output of go run ./cmd/demo: 28 products classified into safe, medium and doubtful zones, a review queue for the doubtful ones, and the blind evaluation.](docs/demo.png)

![go test -cover: all tests pass, 88.1% coverage.](docs/tests.png)

## Patterns

### 1. One text for everything · [`catalog.go`](catalog.go)

The embedding, the prompt and the quote check all read the same text: name, short description and only the opening of the long description, with HTML stripped and a hard length cap. The opening is where operators say what the product is; the itinerary detail further down pulls every tour toward the same generic neighbours.

### 2. Embeddings propose · [`candidates.go`](candidates.go)

Ninety subcategories in one prompt was unreliable. Each product is embedded and compared with the name and description of every subcategory, and only the nearest candidates (30 in production) go to the model. Subcategory descriptions are written for the model, not for the website. Ties break by id so runs are reproducible.

### 3. A model chooses, twice · [`decide.go`](decide.go)

Language models favour options listed first. Every product is classified twice, with the candidates in similarity order and reversed. The two answers and the nearest embedding set a **confidence zone**:

| Zone | Rule | What happens |
|---|---|---|
| safe | both passes and the nearest embedding agree, confidence ≥ 0.90 | accepted |
| medium | both passes agree | accepted, checked in evaluation |
| doubtful | the passes disagree, or the answer isn't one of the candidates | reviewed by a person |

A high reported confidence never overrides a disagreement: if the order changed the answer, the model wasn't sure. A secondary subcategory is kept only when both passes name it, with confidence ≥ 0.70 and a similarity of at least 90% of the main one's. The test `TestBiasedModelIsCaughtByTheReversedPass` feeds a model that always answers the first option and checks it lands in the doubtful zone.

### 4. Attributes only with a verbatim quote · [`attributes.go`](attributes.go)

A model asked to fill a field will fill it. Each extracted attribute must come with the words that support it, and a few lines of code check that those words are really in the product text (ignoring case, accents and punctuation, but not paraphrases) and that the value is in the allowed vocabulary. Anything else is dropped with a reason.

### 5. A blind judge and an arbiter · [`eval.go`](eval.go)

A stronger model grades a sample without seeing the pipeline's answer: it chooses on its own from the same candidates. Only when the two differ does an arbiter decide whether the pipeline's answer is still acceptable. Accuracy is reported **per zone**, because an overall rate hides whether the errors sit where people will look. These are model estimates, not human labels, which is why the doubtful zone goes to people.

### 6. People decide the doubtful zone · [`review.go`](review.go)

Only doubtful products are queued; reviewing everything is how a review stops being read. Reviewers see both answers and why the product was flagged, without confidence scores that anchor them, and choose the first, the second, both (main and secondary) or another subcategory. A human decision always wins, and every decision records who made it. `FirstPickKept` measures how often the model's first answer survived review, which a strict exact-match rate hides.

## Layout

```
catalog.go       product text: HTML stripped, opening only, capped
candidates.go    embedded taxonomy and nearest candidates
decide.go        two passes, confidence zones, secondary rule
attributes.go    verbatim-quote check for extracted attributes
eval.go          blind validator, arbiter, per-zone report
review.go        review queue and human decisions
fake.go          deterministic fake models (one deliberately biased)
openai.go        optional OpenAI adapter (embeddings, JSON answers)
cmd/demo/        runs the whole flow on testdata/
*_test.go        tests for each pattern
```

---

Horacio Parisotto · Senior / Lead Full-Stack, Search & AI Engineer · [Portfolio](https://horacioparisotto.com/) · [LinkedIn](https://www.linkedin.com/in/horacioparisotto/)
