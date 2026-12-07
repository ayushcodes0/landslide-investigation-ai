# Demonstration guide

A 10–12 minute live walkthrough. Everything below has been run end to end in
Local Mode; no step depends on an API key.

---

## Before you start (2 minutes, do it early)

```bash
cd ~/Desktop/landslide-investigation-ai
source .venv/bin/activate
streamlit run app.py
```

Open <http://localhost:8501>. Then **warm the caches once** so nothing
downloads in front of an audience:

* Witness page → *Process sample report* → *Retrieve* → *Generate summary* →
  *Evaluation* tab → *Run evaluation* (this downloads the BERTScore model the
  first time, ~250 MB, and takes about 30 seconds).
* Image page → *Segment sample image*.

Then reload the page to start clean. The models stay cached.

If you want to show **API Mode** instead, put a key in `.env` and restart —
the sidebar badge turns green and reads `API Mode`.

---

## 1 · Dashboard (45 seconds)

Point at the **system status** rows. They are read from the live environment,
not hard-coded:

* `LLM / vision API — not configured — Local Mode`
* `Embedding provider — sentence-transformers`
* `Vector index — FAISS IndexFlatIP`
* `Segmentation weights — fine-tuned landslide YOLOv8n-Seg`
* `OCR engine — tesseract`

**Say:** "The app has two modes. With an API key it runs the paper's LLM
pipeline. Without one it runs genuine local algorithms, and every single
output is labelled with the engine that produced it. Nothing is faked in
either mode."

---

## 2 · Witness Report Analysis (3–4 minutes)

1. Leave the bundled report selected and click **Process sample report**.
   → *7 pages, 9,375 characters, PyMuPDF + pdfplumber*, **33 chunks**.
   Point out the note: *"Removed 2 repeated running header/footer line(s)"* —
   that is a real bug this code fixes, not decoration.

2. Scroll to **extracted witness statements**. Open the *Structured JSON* tab.
   **Say:** "One chunk is one observation by one witness, and it carries the
   witness number, name, identity, document and page. That is what makes the
   citations real."

3. Click **Retrieve relevant statements** → 10 statements with cosine scores.
   Show the similarity curve across all 33 chunks.
   **Say:** "There is no sharp elbow here, which is the argument for a
   human-reviewed K rather than an automatic one."

4. *(Optional, 20 s)* Expand **Benchmark retrieval methods** → *Run benchmark*.
   BM25 and the embedding retriever are compared on spread and overlap of
   their top chunks; DPR is listed but reports that its ~800 MB of weights are
   not cached. On a *paraphrased* question BM25 collapses to mostly zero
   scores — that case is covered by a unit test
   (`test_bm25_is_literal_and_collapses_on_paraphrase`).

5. Click **Generate summary**. Nine sections, every line ending in
   `[Witness N, Page P]`.

6. **Verification** tab → *48 claims checked, 48 supported, 100 % support rate*.
   **Say:** "Each sentence is checked back against the chunk it cites, both
   lexically and by embedding similarity. Unsupported lines get flagged in
   place rather than quietly deleted."

7. **Evaluation** tab → **Run evaluation** →
   ROUGE-1 ≈ 0.297, ROUGE-2 ≈ 0.156, ROUGE-L ≈ 0.157, BERTScore F1 ≈ 0.841.
   **Say:** "ROUGE punishes paraphrase, BERTScore measures meaning — that gap
   is exactly what you'd expect. And the LLM judge is reported as
   *unavailable* here, because there's no key. It is never simulated."

> **If asked to show OCR:** switch the dropdown to the `SCANNED_for_OCR_DEMO`
> PDF and process it — that file has no text layer at all, and the badge
> changes to `PyMuPDF + pdfplumber + Tesseract OCR`.

---

## 3 · Landslide Image Analysis (3–4 minutes)

1. Click **Segment sample image** (Dharan, Nepal).
   → 3 instances; scar 0.84, debris 0.58; debris mask **694,749 px**.
   Point at the badge: **Fine-tuned landslide YOLOv8n-Seg**.
   **Say:** "These are the paper authors' own weights, with the classes
   `landslide scar` and `landslide debris`. A generic YOLO would be useless
   here, and the app refuses to call generic weights a landslide model."

2. Show the overlay — amber scar, violet debris — and the per-instance table
   with the *Use* checkboxes and **Remove speckle components**, which is the
   manual correction from §5.2.2 of the paper.

3. **Reference objects.** Click **Local detector + priors** →
   *"The COCO detector found no recognisable everyday objects in this photo."*
   **Say:** "That is the honest answer, and it is a real finding: the landslide
   segmenter is trained on hillsides, the COCO detector on street scenes. So
   we use manual entry — which is where the paper puts a human anyway."

4. Switch to **Manual entry**. First click **Set vertical reference** with the
   name left blank → *"Give the object a name — no dimension is assumed for an
   unnamed object."* **Say:** "That guard is deliberate."

   Now fill in:

   | | Vertical | Horizontal |
   |---|---|---|
   | Name | `Mature tree on the slope (field estimate)` | `Road lane width at the toe (field estimate)` |
   | Size | 10.0 m (8–12) | 3.5 m (3–4) |
   | Box | x1 600, y1 1500, x2 700, y2 1700 | x1 400, y1 1950, x2 470, y2 1990 |

   Both appear in **Active reference objects** with a `manual input` badge, and
   the boxes are drawn on the photograph.

5. **Compute geometry** →
   `H_s ≈ 73.4 m`, `W_s ≈ 52.5 m`, `H_d,ave ≈ 35.4 m`, `V_d ≈ 145,322 m³`,
   correction factor **2.3662**.
   Open **Full calculation trace** — ten rows, each with the formula, the
   substituted numbers and the result.

6. **Run Monte Carlo simulation.** Read the yellow box aloud first:
   *"No genuine LLM ensemble exists in this session, so the paper's 30-response
   ensemble cannot be reproduced."*
   → median **≈ 144,711 m³**, 90 % CI **≈ 101,748 – 203,389 m³**, from
   **9,928 valid samples of 10,000** with 72 outliers rejected.
   **Say:** "The headline is the median, not the mean, because a product of
   uncertain quantities is right-skewed. And this is labelled *parametric*
   everywhere — it is not the paper's LLM ensemble, and the app will not let
   you confuse the two."

---

## 4 · Rainfall Analysis (2 minutes)

1. Location is pre-filled as `Kwun Lung Lau, Hong Kong`, date `1994-07-23`.
   **Say:** "In a full run these come from the Module A summary; the paper puts
   a human review step right here, so they stay editable."

2. **Geocode the location** → 22.280177, 114.127386, matched to
   **觀龍樓 Kwun Lung Lau**, with the map.

3. Read the **data source policy** box: CSV upload (faithful), live ERA5
   (real but coarse), cached samples. **Say:** "The paper uses Hong Kong CSDI,
   which has no open API. We never synthesise a rainfall value."

4. **Retrieve ERA5 rainfall** →
   event day **38.4 mm**, 3-day antecedent **97.3 mm**, window peak
   **46.9 mm on 26 July 1994**, three ERA5 cells resolved from five requested
   sample points.

5. Scroll to **Findings** and read the third bullet aloud:
   *"The largest daily rainfall fell 3 days AFTER the landslide, so the peak in
   this window did not trigger the event."*
   **Say:** "That is the inconvenient result, reported as-is. A forensic tool
   that only showed confirming evidence would be worthless."

---

## 5 · Final Investigation Report (1 minute)

Show the completion checklist and headline findings, then
**Generate PDF report** → **Download the investigation report (PDF)**.

Open it. Walk the structure: cover with the mode and the *status of this
document* disclaimer, event overview, witness evidence, chronological
reconstruction, verification, evaluation, rainfall, segmentation, reference
objects, geometry, Monte Carlo, source citations, and a closing **limitations**
section.

**Say:** "Every number in here names the engine that produced it, every
narrative line carries its citation, and the document ends by stating its own
limits."

---

## 6 · About the Research (45 seconds — strong closer)

Scroll to the fidelity table. It has three verdicts: **Implemented**,
**Substituted** (with the reason), and **Not reproducible**.

**Say:** "This is the slide I'd want to be marked on. LlamaParse is substituted
because it's a paid hosted service. CSDI is substituted because it has no open
API. The 191-image training set is *not reproducible* — the authors uploaded
only the first part of a split archive, so it cannot be reassembled, and we use
their released weights instead. We did not retrain anything and we don't claim
to."

---

## Questions you should expect

| Question | Short answer |
|---|---|
| "Is the model trained on landslides?" | Yes — the authors' fine-tuned weights. We did not retrain; the dataset archive is incomplete. |
| "Did you run 30 LLM estimates?" | Not in Local Mode. The app says so before you can run anything, and labels the parametric alternative. |
| "Why is ROUGE low?" | It counts shared n-grams and punishes paraphrase. BERTScore (0.84) is the semantic view. |
| "Is it deployed?" | Deployment-ready — `requirements.txt`, `packages.txt` and `.streamlit/config.toml` are in place. Not currently live at a public URL. |
| "Is the witness data real?" | The *events* are publicly documented. The statements were written for this project to reconstruct them, names are fictitious, and each PDF says so on its cover. |

## If something goes wrong

* **Blank or errored page** — each page has an error boundary; expand
  *Traceback*, then click **Rerun** in the Streamlit menu.
* **Evaluation hangs on first use** — it is downloading the BERTScore model.
  Warm it before the demo (see above).
* **Rainfall retrieval fails** — no network. Switch to the **Bundled samples**
  tab, which serves cached real ERA5 responses offline.
* **Nothing loads at all** — confirm the venv is active and run
  `.venv/bin/python -m pytest -q`; 83 tests should pass in about 10 seconds.
