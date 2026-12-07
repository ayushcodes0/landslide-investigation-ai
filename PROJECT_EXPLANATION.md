# Project explanation — design decisions and reasoning

This document explains **why** the system is built the way it is. `README.md`
says what it does; this says why. It is written to be read alongside the paper.

---

## 1. Why agentic AI at all?

The usual deep-learning recipe is: collect tens of thousands of labelled
examples, train a model, deploy it. Geotechnical forensics cannot do this.
Landslide investigations are rare, heterogeneous, and their records are
narrative rather than tabular. The paper's insight is that the knowledge
needed is **already inside general-purpose foundation models** — language
models know how to read a witness statement, vision models know what a person
or a truck looks like — and what is missing is not training data but
**orchestration**.

So the unit of engineering here is the *workflow*, not the *model*. Each stage
is small, inspectable and replaceable, and a human reviews the stages where
judgement matters (reference objects, location and date). That is what makes
the output defensible in an engineering report.

---

## 2. Module A design decisions

### 2.1 Why chunk by witness rather than by token count?

A fixed-size chunker would split one witness's testimony across two vectors and
merge two witnesses into one. Both destroy the thing that makes the output
useful: **attribution**. A claim that cannot be traced to a named witness and a
page number is not evidence.

So the chunk boundary is semantic — one chunk is one coherent observation by
one witness — and each chunk carries `witness_number`, `name`, `identity`,
`source_document` and `page_number` through the whole pipeline. The citation
`[Witness 4, Page 12]` is not generated text; it is rendered from those fields.

### 2.2 Why two chunkers?

With an LLM key, a few-shot splitter is asked to copy statements verbatim into
JSON. Without one, a rule-based splitter locates witness headers by pattern and
segments each testimony at temporal boundaries (`At about 8:45 p.m.`,
`A few days before 23 July 1994`).

The alternative — refusing to run without a key — would make the project
undemonstrable on a machine with no API access, and the alternative of
*pretending* to run would be dishonest. A genuinely different algorithm that is
labelled as such is the only acceptable third option. Both paths emit the same
`WitnessChunk` dataclass, so everything downstream is identical.

### 2.3 Why `IndexFlatIP` on L2-normalised vectors?

For a corpus of tens of chunks, an exact index is both faster to build and
exactly correct — approximate indices (IVF, HNSW) only pay off at scale. And
because the vectors are L2-normalised, the inner product that `IndexFlatIP`
computes **is** the cosine similarity, so no separate normalisation step can
drift out of sync with the scores shown in the UI.

### 2.4 Why show the whole similarity curve?

The paper uses K = 10. Rather than hard-code that and hope, the app plots
cosine similarity for *every* chunk against the query. On these reports the
curve has no sharp elbow — witness statements rarely score very low, because
most of them carry some technical content — which is itself the argument for
keeping a human in the loop on K rather than choosing it automatically.

### 2.5 Why implement BM25 and DPR if the embedding retriever wins?

Because "it wins" is a claim that needs evidence. BM25 is lexical: the
benchmark shows it collapsing to a >90 % zero-score vector on a paraphrased
query, which is exactly the failure mode semantic retrieval is meant to fix.
DPR is reported honestly as *available but not cached* — downloading ~800 MB of
weights mid-demonstration is a worse outcome than saying so.

### 2.6 Why a verification pass on top of citations?

An LLM can emit a citation that looks right and is wrong. So every sentence of
the summary is checked against the chunk it cites, by two independent means:
lexical containment (does the cited chunk actually contain these terms?) and
embedding cosine similarity (does it mean the same thing?). A line that fails
both is annotated **in place** rather than deleted, because a reviewer needs to
see what the system tried to say. Honest "not found in the uploaded documents"
statements are exempt via an absence-marker list, otherwise the pass would
punish the system for being candid.

### 2.7 Why three evaluation metrics?

They measure different things and disagree usefully.

* **ROUGE** measures lexical overlap with a reference summary. It is brutal
  about paraphrase, which is why the score is modest even when the content is
  right.
* **BERTScore** measures semantic overlap, and is correspondingly higher. Its
  absolute value is model-dependent, so the model name is always printed next
  to the number.
* **LLM-as-a-judge** rates five dimensions 1–5 at temperature 0. It is the only
  metric that can notice that a chronology is internally inconsistent — and it
  is the only one that **requires** an API key. In Local Mode it is reported as
  unavailable with the reason. It is never simulated.

---

## 3. Module B design decisions

### 3.1 Why the authors' weights matter

A generic YOLOv8n knows about people and cars; it has no concept of a landslide
scar. Presenting such a model as a landslide detector would be the single most
misleading thing this project could do. The authors released genuinely
fine-tuned weights with the classes `landslide scar` and `landslide debris`, so
those are what the app loads — and `model_status()` reports the weights as
landslide-specific **only** when both expected class names are present in the
checkpoint. Point it at anything else and the UI says, in red, that the weights
are not a landslide model.

Re-training was considered and is **not possible**: the published dataset
archive is a split `.zip` of which only the `.z01` part was uploaded, so it
cannot be reassembled. No retraining was performed, and none is claimed.

### 3.2 Why reference objects are the hard part

Everything downstream is arithmetic; the only place real-world scale enters is
`s_v` and `s_h`. Get the reference wrong and the volume is wrong by that factor
cubed-ish (`V_d` scales with `s_v²·s_h` through the area and the height), which
is why there is a unit test specifically asserting that sensitivity.

Hence three routes and a hard rule: **no dimension is ever assumed for an
unnamed object.** The COCO route only proposes classes that appear in a table
of published priors; classes it detects but cannot size (a "vase") are listed
and explicitly *not used*. The LLM route returns `None` rather than guess.

A practical finding from the bundled samples: the landslide segmenter and the
COCO detector were trained on different imagery, so a photograph that gives a
good scar mask (a bare hillside) typically contains no everyday object, and a
photograph full of everyday objects (a blocked road) often shows no scar. This
is not a bug in either model; it is why manual entry is a first-class route and
not a fallback.

### 3.3 Why α = 1/sin(25°)

A photograph taken from ground level sees the debris surface obliquely, so the
pixel area under-represents the true deposition area. The paper corrects with
`α = 1/sin(α_debris)` using a deposition angle of 25° taken from the GEO
report. Both the perspective (ground-level vs overhead) and the angle are
configurable, and the correction factor is displayed next to the inputs so the
assumption is never hidden inside the number.

### 3.4 Two Monte Carlo modes, never confused

The paper's uncertainty comes from **30 independent LLM estimates** of the
reference dimensions at temperature 1. That requires an API key. When one
exists, the app runs the ensemble, reports how many of the 30 requests actually
succeeded, and resamples those real responses.

When no key exists, there is no ensemble, and the app says so in a yellow box
before you can run anything: *"No genuine LLM ensemble exists in this session,
so the paper's 30-response ensemble cannot be reproduced."* The parametric mode
offered instead propagates the stated dimension bounds (triangular) and a
bounding-box tolerance. Its results are labelled `parametric` in the UI, in the
distribution notes, and in the PDF. The two are never merged into one number.

Outliers beyond mean ± 3 SD are rejected, and the headline figure is the
**median** with a 90 % interval — not the mean, because the volume is a product
of several uncertain quantities and is therefore right-skewed.

---

## 4. Module C design decisions

### 4.1 Why not the paper's data source?

The paper uses Hong Kong CSDI raingauge records. CSDI exposes no open,
key-free API for historical raingauge series, so faithfully automating it is
impossible here. Three routes are offered instead, in descending order of
fidelity:

1. **Upload a CSV** — the faithful route, and the one to use for real work.
2. **Open-Meteo ERA5 archive** — live, free, 1940→present, genuinely real data.
3. **Bundled sample CSVs** — cached ERA5 responses, for offline demonstration.

Nothing is ever synthesised. If all three fail, the app says it has no rainfall
data rather than drawing a plausible curve.

### 4.2 The ERA5 caveat, stated every time

ERA5 is a *reanalysis on a coarse grid*, not a gauge. It smooths localised
convective extremes, so daily peaks read lower than a nearby raingauge would
record. Empirically, sampling offsets smaller than 0.25° return byte-identical
series, so the app uses 0.25° offsets, de-duplicates on values, and tells you
how many distinct cells it actually resolved. For Kwun Lung Lau it reports an
event-day total of 38.4 mm where the Hong Kong gauge network recorded far more
— and the app says why rather than hiding the discrepancy.

### 4.3 Reporting an inconvenient result

For the 1994 window the largest daily rainfall falls **three days after** the
landslide. The app states exactly that: *"the peak in this window did not
trigger the event."* A system that only reported confirming evidence would be
worthless for forensics.

---

## 5. Cross-cutting: the provenance discipline

Every value displayed carries a badge naming the engine that produced it:

| Badge | Meaning |
|---|---|
| `model` | a trained model's own prediction (YOLOv8-Seg) |
| `llm` | generated by a language model |
| `deterministic` | a local rule-based algorithm, no LLM involved |
| `coco-prior` | a real detection sized by a published dimension prior |
| `manual` | typed in by the engineer |
| `parametric` | uncertainty propagated from stated bounds, not an LLM ensemble |
| `ensemble` | resampled from genuine LLM responses |
| `csv` / `open-meteo-era5` | where the rainfall numbers came from |

The same badges appear in the PDF. This is the mechanism that makes the two
operating modes safe: a reader can always tell which engine produced a number,
so nothing deterministic can be mistaken for a model output, and nothing
parametric can be mistaken for the paper's ensemble.

---

## 6. Engineering choices in the application itself

* **One Streamlit script, a dict of page renderers.** A top-level `pages/`
  directory would trigger Streamlit's automatic multipage mode and take the
  navigation out of our hands; a dict keeps one sidebar, one shared session
  state, and one error boundary.
* **An error boundary per page.** Any exception renders as a message plus a
  collapsible traceback instead of a blank screen — during a live
  demonstration, a visible stack trace beats a white page.
* **Radio instead of tabs for the reference-method selector.** Every numeric
  input triggers a Streamlit rerun, and tab selection is client-side state that
  does not reliably survive one. The radio keeps the choice in session state so
  a half-filled form stays open.
* **Settings are a frozen dataclass read from the environment.** No key, URL or
  model name is hard-coded anywhere; `.env.example` documents every variable.
* **83 unit tests**, with the geometry expectations computed by hand from the
  published formulas rather than captured from the code's own output — a test
  that records what the code currently does proves nothing.
