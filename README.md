# Urban Landslide Investigation AI

An end-to-end, runnable reproduction of

> Hansong Pang, Man Kong Lo, Andy Y. F. Leung, Stephen Wu (2026).
> *Reconstruction of landslide events in urban setting using LLM-based Agentic AI
> with multimodal data.* **Soils and Foundations 66**, 101789.
> DOI: [10.1016/j.sandf.2026.101789](https://doi.org/10.1016/j.sandf.2026.101789)
> — Open access (CC BY-NC-ND), Japanese Geotechnical Society / Elsevier.

The paper shows that a **workflow of foundation models** — rather than a single
supervised model trained on landslide data, which barely exists — can
reconstruct a landslide event from the three kinds of evidence an investigator
actually has: **witness statements, site photographs and rainfall records.**
This repository implements that workflow as a working Streamlit application.

---

## 1. Problem statement

Landslide investigation in a dense urban setting is *forensic*: the event has
already happened, and the evidence is scattered, multimodal and often
qualitative. Classical deep learning struggles here because geotechnics is
**data-scarce** — there is no corpus of tens of thousands of labelled landslide
investigations on which to train. The paper's answer is **agentic AI**: compose
general-purpose pre-trained models into a pipeline, and put a human reviewer at
the points where judgement is required.

## 2. Objectives

| # | Objective | Where it lives |
|---|-----------|----------------|
| 1 | Turn an unstructured witness report into retrievable, attributable evidence | Module A |
| 2 | Produce a technical summary in which **every claim carries a citation** | Module A |
| 3 | Measure summary quality objectively (ROUGE, BERTScore, LLM-as-a-judge) | Module A |
| 4 | Segment the landslide scar and debris from a single photograph | Module B |
| 5 | Convert pixels to metres using identified reference objects | Module B |
| 6 | Estimate debris volume, with an explicit uncertainty distribution | Module B |
| 7 | Place the event in its rainfall context | Module C |
| 8 | Consolidate everything into one auditable investigation report | Module D |

## 3. Architecture

```
                    ┌───────────────────────────────────────────┐
  witness report →  │ MODULE A — RAG witness analysis           │
  (PDF / scan)      │  parse → OCR → semantic chunking →        │
                    │  embeddings → FAISS → cosine Top-K →      │
                    │  cited summary → reflection → verify →    │
                    │  ROUGE / BERTScore / LLM-judge            │
                    └──────────────┬────────────────────────────┘
                                   │ location + date
                    ┌──────────────▼────────────────────────────┐
  site photograph → │ MODULE B — geometry from one photo        │
                    │  YOLOv8-Seg (scar, debris) → reference    │
                    │  objects → s_v, s_h → H_s, W_s → F_d →    │
                    │  H_d,ave → V_d → Monte Carlo              │
                    └──────────────┬────────────────────────────┘
                                   │
                    ┌──────────────▼────────────────────────────┐
                    │ MODULE C — rainfall context               │
                    │  Nominatim geocoding → ±14-day window →   │
                    │  daily series → peaks vs event date       │
                    └──────────────┬────────────────────────────┘
                                   │
                    ┌──────────────▼────────────────────────────┐
                    │ MODULE D — consolidated PDF report        │
                    └───────────────────────────────────────────┘
```

## 4. Methodology, module by module

### Module A — witness report analysis (paper §3.1)

1. **Ingestion.** PyMuPDF for the text layer, pdfplumber for tables, and
   Tesseract OCR for any page with fewer than 40 extractable characters.
   Repeated header/footer lines are detected across pages and stripped so they
   cannot leak into a witness statement.
2. **Witness-aware semantic chunking.** With an LLM key, a few-shot splitter is
   prompted to copy each statement *verbatim* into structured JSON
   (`witness_number`, `name`, `identity`, `statement`, `technical_observation`,
   `source_document`, `page_number`). Without a key, a rule-based structural
   splitter locates witness headers and segments each testimony at temporal
   boundaries. Both paths produce the same `WitnessChunk` objects.
3. **Embeddings and vector store.** `text-embedding-3-small` when a key is set,
   otherwise `all-MiniLM-L6-v2`, otherwise TF-IDF + TruncatedSVD. Vectors are
   L2-normalised and stored in a FAISS `IndexFlatIP`, so inner product *is*
   cosine similarity (NumPy brute force if FAISS is unavailable).
4. **Retrieval.** Cosine Top-K (paper default K = 10) with a similarity curve
   over all chunks, so the chosen K can be justified rather than assumed.
   **BM25** and **DPR** baselines are implemented for comparison.
5. **Summarisation.** The retrieved chunks are rendered to text (JSON2Text) and
   summarised into nine fixed sections, each sentence carrying a
   `[Witness 4, Page 12]` citation. A **reflection pass** re-reads the draft
   against the evidence and revises it.
6. **Verification.** Every sentence is checked back against the chunk it cites,
   by lexical containment *and* embedding cosine similarity. Unsupported lines
   are flagged in the UI, not silently removed.
7. **Evaluation.** ROUGE-1/2/L, BERTScore, and a rule-augmented LLM-as-a-judge
   over five dimensions scored 1–5 at temperature 0.

### Module B — image-based geometry (paper §3.2, §5.2)

1. **Segmentation.** YOLOv8n-Seg with the **authors' own fine-tuned weights**
   (classes `landslide scar`, `landslide debris`; conf 0.25). Masks, boxes,
   confidences and debris pixel area are reported per instance, each instance
   can be excluded, and speckle components can be removed as the paper does
   manually in §5.2.2.
2. **Reference objects.** Three routes, always labelled:
   * *Multimodal LLM* — the paper's chain of three sub-prompts (identify →
     verify and score 0–10, revising below 8 → estimate the real dimension).
   * *Local detector + priors* — a COCO-pretrained YOLOv8 finds everyday
     objects which are matched to a table of published dimension priors.
   * *Manual entry* — the engineer's own measurement. Nothing is ever assumed
     for an unnamed object.
3. **Pixel scales.** `s_v = H_v / (y2v − y1v)`, `s_h = L_h / (x2h − x1h)`.
4. **Geometry.**
   `H_s = (y2s − y1s)·s_v`, `W_s = (x2s − x1s)·s_h`,
   `F_d` from the overlap of the scar and debris boxes,
   `H_d,max = F_d·H_s`, `H_d,ave = 0.5·H_d,max`,
   `V_d = A_pixel · s_v · s_h · H_d,ave · α` with `α = 1/sin(α_debris)` and
   `α_debris = 25°` for a ground-level photograph.
5. **Monte Carlo.** With a real LLM ensemble the paper's 30 responses are
   resampled; without one, a clearly-labelled parametric mode propagates the
   stated dimension bounds and a bounding-box tolerance. Both report the median
   and a 90 % confidence interval after mean ± 3 SD outlier rejection.

### Module C — rainfall (paper §3.3)

Location and date are extracted from the Module A summary, shown for human
correction, geocoded through **OpenStreetMap Nominatim**, and used to pull a
±14-day daily rainfall window. Peaks are compared against the event date and
antecedent totals (1/3/7/14/15-day) are tabulated.

### Module D — reporting

A 12-section PDF naming, for every number, the engine that produced it.

---

## 5. Two honest modes

| | **API Mode** | **Local Mode** |
|---|---|---|
| Trigger | `OPENAI_API_KEY` is set | no key |
| Chunking | LLM few-shot splitter | rule-based structural splitter |
| Embeddings | `text-embedding-3-small` | `all-MiniLM-L6-v2` → TF-IDF |
| Summary | LLM + reflection | extractive chronological summariser |
| Reference objects | multimodal chain-of-thought | COCO + priors, or manual |
| Monte Carlo | 30-response LLM ensemble | parametric uncertainty |
| LLM-judge | available | **not** available — reported as unavailable, never invented |

Every output in the UI and in the PDF carries a provenance badge:
`model`, `llm`, `deterministic`, `coco-prior`, `manual`, `parametric`,
`ensemble`, `csv`, `open-meteo-era5`.

---

## 6. Technologies

| Layer | Choice |
|---|---|
| Frontend | Streamlit 1.68, Plotly 7.2, custom dark CSS |
| Documents | PyMuPDF, pdfplumber, pytesseract |
| Retrieval | FAISS (`IndexFlatIP`), sentence-transformers, rank-bm25, DPR |
| Evaluation | rouge-score, bert-score |
| Vision | Ultralytics YOLOv8n-Seg, OpenCV |
| Numerics | NumPy, SciPy, scikit-learn, pandas |
| Reporting | ReportLab, Matplotlib |
| LLM | any OpenAI-compatible endpoint (optional) |

---

## 7. Datasets

| Path | What it is | Provenance |
|---|---|---|
| `models/landslide_yolov8n_seg.pt` | Fine-tuned YOLOv8n-Seg, classes `landslide scar` / `landslide debris` | **The authors' released weights** (Horace-Lo/landslide-image-segmentation) |
| `models/yolov8n.pt` | COCO-pretrained detector | Ultralytics |
| `datasets/sample_witness_reports/*.pdf` | Kwun Lung Lau (1994) and Po Shan Road (1972) witness reports | **Written for this project** from publicly documented observations. Not original transcripts; names are fictitious. Stated on the cover page of each PDF. |
| `datasets/sample_witness_reports/*_SCANNED_for_OCR_DEMO.pdf` | The same report rasterised with no text layer | Generated, to exercise the OCR path |
| `datasets/sample_landslide_images/*.jpg` | Four real landslide photographs | Wikimedia Commons, openly licensed — see `ATTRIBUTION.csv` |
| `datasets/sample_rainfall_data/*.csv` | Daily rainfall, ±14 days around each event | **Real** Open-Meteo ERA5 reanalysis responses, cached |

> Sample data is kept strictly separate from research data. The witness PDFs are
> reconstructions for demonstration and are labelled as such everywhere.

---

## 8. Installation

**Prerequisites:** Python 3.12, plus Tesseract and Poppler for OCR.

```bash
brew install tesseract poppler          # macOS
# sudo apt install tesseract-ocr poppler-utils libgl1   # Debian/Ubuntu
```

```bash
cd ~/Desktop/landslide-investigation-ai
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional — configure an LLM:

```bash
cp .env.example .env
# edit .env and set OPENAI_API_KEY
```

The app runs fully without a key; it simply reports **Local Mode**.

## 9. Running

```bash
source .venv/bin/activate && streamlit run app.py
```

Then open <http://localhost:8501>.

Regenerate the bundled sample data (needs network for the ERA5 CSVs):

```bash
.venv/bin/python -m scripts.make_sample_data
```

Run the tests:

```bash
.venv/bin/python -m pytest -q
```

## 10. Deployment

The repository is **deployment-ready** — `requirements.txt`, `packages.txt`
(apt packages for Tesseract/Poppler) and `.streamlit/config.toml` are all in
place — but it is **not currently deployed to a public URL**.

To deploy on **Hugging Face Spaces** (recommended; `models/` is ~13 MB so it
fits comfortably):

1. Create a Space → SDK **Streamlit** → hardware *CPU basic*.
2. Push this folder to the Space's git remote.
3. Add `OPENAI_API_KEY` under *Settings → Variables and secrets* if you want
   API Mode. Leave it unset for Local Mode.
4. `packages.txt` installs Tesseract and Poppler automatically.

**Streamlit Community Cloud** works the same way (point it at `app.py`);
note that its default container is memory-limited, so keep
`ENABLE_BERTSCORE=false` there unless you have the headroom.

---

## 11. What is reproduced, and what is not

| Paper element | Status |
|---|---|
| RAG witness pipeline, Top-K = 10, cited summary, reflection | **Implemented** |
| BM25 / DPR retrieval comparison | **Implemented** |
| ROUGE-1/2/L, BERTScore, LLM-as-a-judge (5 dimensions, 1–5) | **Implemented** (judge needs a key) |
| YOLOv8-Seg scar/debris segmentation | **Implemented** with the authors' own weights |
| All geometry equations, α = 1/sin(25°) | **Implemented**, unit-tested against hand calculations |
| Monte Carlo median + 90 % CI, ±3 SD rejection | **Implemented** |
| Nominatim geocoding, ±2-week rainfall window | **Implemented** |
| LlamaParse document ingestion | **Substituted** — PyMuPDF + pdfplumber + Tesseract (LlamaParse is a paid hosted service) |
| GPT-5.2 as the reasoning model | **Configurable** — any OpenAI-compatible model; no key → deterministic local engines |
| Hong Kong CSDI raingauge records | **Substituted** — CSDI has no open key-free API. The app offers CSV upload (faithful), live Open-Meteo ERA5, or cached ERA5 samples, and states which was used |
| Re-training the 191-image segmentation dataset | **Not reproducible** — the authors' repository publishes only the first `.z01` part of the split archive, so it cannot be reassembled. The released fine-tuned weights are used instead; no retraining was performed or claimed |

## 12. Limitations

* Witness testimony is subjective; the system reports what was *said*, not what
  was true.
* Volume from a single photograph is an estimate. Perspective, occlusion and
  the choice of reference object dominate the error budget — the Monte Carlo
  interval quantifies that, it does not remove it.
* ERA5 is a gridded reanalysis, not a raingauge: daily peaks read lower than a
  nearby gauge would record. Upload the authority's CSV for quantitative work.
* In Local Mode the LLM-as-a-judge is **unavailable** and is reported as such.
* The COCO detector and the landslide segmenter were trained on different kinds
  of imagery, so a photograph often yields one but not the other. That is why
  manual reference entry exists.
* Every output is an **automated draft** requiring review by a qualified
  geotechnical engineer, and says so.

---

## 13. Sample outputs

Produced by the running application, not drawn by hand:

| Path | What it is |
|---|---|
| `outputs/landslide_investigation_report_*.pdf` | the consolidated 11-page investigation report from a complete Local-Mode run |
| `assets/figures/` | similarity curve, segmentation overlay, volume histogram, rainfall series — regenerate with `.venv/bin/python -m scripts.make_demo_assets` |
| `assets/screenshots/` | the application itself, page by page |
| `Landslide_Investigation_AI_Presentation.pptx` | 12-slide deck built from those figures — regenerate with `.venv/bin/python -m scripts.make_slides` |

Headline numbers from that run (Local Mode, bundled samples):

* 7 pages → 33 chunks → 22 witnesses; Top-10 retrieval, best cosine 0.593
* 48 summary claims checked, 48 supported — 100 % support rate
* ROUGE-1 0.2973 / ROUGE-2 0.1562 / ROUGE-L 0.1574; BERTScore F1 0.8413 (distilbert-base-uncased)
* LLM-as-a-judge: **unavailable** — no API key, reported rather than simulated
* Segmentation: 3 instances, scar 0.84, debris 0.58, debris mask 694,749 px
* Geometry: H_s 73.4 m, W_s 52.5 m, H_d,ave 35.36 m, V_d 145,322 m³ (α = 2.3662)
* Monte Carlo (**parametric**, not the paper's LLM ensemble): median 144,714 m³,
  90 % CI 101,750 – 203,392 m³, 9,928 valid samples of 10,000, 72 outliers rejected
* Rainfall (ERA5): event day 38.4 mm, 3-day 97.3 mm, 14-day 157.4 mm,
  window peak 46.9 mm on 26 July — **three days after** the landslide

## 14. Documentation map

| File | Contents |
|---|---|
| `README.md` | this file |
| `PROJECT_EXPLANATION.md` | why each design decision was taken, in depth |
| `VIVA_QA.md` | 30 examination questions with answers |
| `DEMO_GUIDE.md` | step-by-step demonstration script |
| `Landslide_Investigation_AI_Presentation.pptx` | the 12-slide deck |
