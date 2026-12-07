# Viva / examination questions and answers

Thirty questions, grouped by theme, with answers you can defend. Numbers quoted
here are the ones the application actually produced on the bundled samples in
Local Mode; re-run it and you will see them again.

---

## A. The research and the problem

**1. What problem does the paper solve?**
Reconstructing a landslide event *after the fact* in a dense urban setting,
from the scattered multimodal evidence an investigator actually has — witness
statements, site photographs and rainfall records — rather than predicting one
in advance.

**2. Why can't you just train a deep model for this?**
Geotechnics is data-scarce. There is no corpus of tens of thousands of labelled
urban landslide investigations. Supervised deep learning needs exactly that, so
it is the wrong tool. The paper instead composes pre-trained foundation models
into a workflow, which needs orchestration rather than training data.

**3. What does "agentic AI" mean here specifically?**
A pipeline in which each stage is a focused call to a general-purpose model,
the output of one stage is the structured input of the next, and a human
reviews the stages that require judgement. It is not an autonomous agent
deciding its own goals; it is a designed workflow with checkpoints.

**4. Which case studies does the paper use?**
Kwun Lung Lau (Hong Kong, 23 July 1994) and Po Shan Road (1972). Both are in
the bundled sample data as reconstructed witness reports.

**5. What is your contribution versus the paper's?**
The paper describes the method and reports results. This project is a complete,
runnable implementation of it: every equation, the full RAG pipeline, all three
evaluation metrics, the segmentation and geometry chain, Monte Carlo, the
rainfall integration and the consolidated report — plus a second, deterministic
execution path so the whole workflow can be demonstrated without an API key,
with the engine behind every number labelled.

---

## B. Module A — RAG and witness analysis

**6. Why not chunk the document every 512 tokens?**
Because that destroys attribution. A fixed window splits one witness's
testimony across two vectors and merges two witnesses into one. The chunk
boundary here is semantic — one coherent observation by one witness — and each
chunk carries the witness number, name, identity, source document and page
number, which is what makes the citation `[Witness 4, Page 12]` real rather
than generated text.

**7. How does retrieval actually work?**
Each chunk's statement is embedded and L2-normalised, then stored in a FAISS
`IndexFlatIP`. Because the vectors are unit length, the inner product that
index computes *is* cosine similarity. A query is embedded the same way, and
the top K = 10 chunks by cosine are returned with their scores, witness and
page.

**8. Why an exact index rather than HNSW or IVF?**
Approximate indices trade accuracy for speed at large scale. With tens of
chunks the exact index is both faster to build and exactly correct, so there is
nothing to buy.

**9. How did you choose K = 10?**
It is the paper's value. Rather than take it on trust, the app plots cosine
similarity for every chunk. On these reports there is no sharp elbow — most
witness statements carry some technical content — which argues for a
human-reviewed K rather than an automatic one.

**10. What do the BM25 and DPR baselines show?**
BM25 is purely lexical: on a paraphrased query more than 90 % of its scores are
exactly zero, while a literal query scores well. That is the failure mode
semantic retrieval exists to fix. DPR is implemented but reported as
"weights not cached (~800 MB)" rather than downloaded mid-demonstration.

**11. What is the "reflection" stage?**
A second LLM pass that re-reads the draft summary against the retrieved
evidence and revises it — the self-refine pattern from the paper. It is
optional in the UI and only runs in API Mode.

**12. How do you know the summary isn't hallucinating?**
Every sentence is verified against the chunk it cites, by lexical containment
*and* embedding cosine similarity. On the bundled Kwun Lung Lau report the run
checked 48 claims and found 48 supported — a 100 % support rate. Any
unsupported line is annotated in place, not deleted, so a reviewer sees it.

**13. Your ROUGE-1 was 0.2973. Isn't that bad?**
It is what honest ROUGE looks like against a paraphrased reference. ROUGE
counts shared n-grams, so writing the same facts in different words is punished
heavily. BERTScore on the same pair was 0.8413, which is the semantic view. The
two metrics disagreeing in exactly this direction is the expected result, not a
defect — and reporting a flattering number by tuning the reference text would
be the actual defect.

**14. Why is BERTScore's model name printed next to the score?**
Because the absolute value depends on it. A BERTScore of 0.84 from
`distilbert-base-uncased` is not comparable to 0.84 from `roberta-large`.
Quoting the number without the model is meaningless.

**15. What are the five LLM-judge dimensions?**
Chronological accuracy and consistency; level of detail and focus; use of
witness accounts and evidence; completeness of events and contributing factors;
clarity and readability. Each is scored 1–5 at temperature 0.

**16. What does the judge report in Local Mode?**
That it is unavailable, and why. It is never simulated. A fabricated judge
score would be the easiest lie in this project to tell and the hardest for a
reader to detect, so the code raises rather than invents.

**17. How is OCR triggered?**
Per page. If PyMuPDF extracts fewer than 40 characters from a page, that page
is rasterised and passed to Tesseract. The bundled
`KwunLungLau_1994_SCANNED_for_OCR_DEMO.pdf` has no text layer at all and
exercises this path end to end.

**18. What is `strip_running_headers` for, and why only at page edges?**
Footers like "DEMONSTRATION DATASET — Page 4" were leaking into witness
statements. The fix detects lines repeated across at least half the pages, with
digits normalised so page numbers collapse together. Restricting detection to
the first and last lines of each page matters: an earlier version stripped body
text such as "Witness text 1" because digit-normalisation made it look like
pagination. There is a regression test named for exactly that.

---

## C. Module B — segmentation and geometry

**19. Is your segmentation model trained on landslides, or is it generic?**
It is the authors' own fine-tuned YOLOv8n-Seg, with the classes
`landslide scar` and `landslide debris`. The app verifies this: it reports the
weights as landslide-specific only when both class names are present in the
checkpoint, and displays a red warning otherwise.

**20. Did you re-train it?**
No, and the project never claims to have. The authors' published dataset
archive contains only the first `.z01` part of a split zip, so it cannot be
reassembled. That is documented on the About page and in the README.

**21. Walk through the volume equation.**
`s_v = H_v/(y2v − y1v)` and `s_h = L_h/(x2h − x1h)` convert pixels to metres
from the reference objects. The scar box gives `H_s` and `W_s`. The overlap of
the scar and debris boxes gives the debris movement fraction `F_d`, hence
`H_d,max = F_d·H_s` and `H_d,ave = 0.5·H_d,max`. Finally
`V_d = A_pixel·s_v·s_h·H_d,ave·α`, where `A_pixel` is the debris mask area in
pixels and `α = 1/sin(25°) ≈ 2.366` corrects for the oblique view of the
deposition surface.

**22. Which input dominates the error?**
The reference dimension. `H_d,ave` itself contains `s_v`, so `V_d` scales with
`s_v²·s_h` — a 10 % error in the vertical reference moves the volume by about
21 %. There is a unit test asserting that sensitivity explicitly.

**23. What if no reference object can be identified?**
Then no volume is reported. The COCO route proposes only classes with a
published dimension prior and lists the ones it cannot size; the LLM route
returns nothing rather than guessing; and manual entry refuses an unnamed
object. Nothing is ever assumed.

**24. Why is manual entry needed so often on your samples?**
Because the two models were trained on different imagery. The landslide
segmenter works on bare hillsides, which rarely contain cars or people; the
COCO detector works on street scenes, which rarely show a full scar. Of the
four bundled photographs, none yields both. That is a genuine finding, and it
is why the paper keeps a human in this loop.

**25. Did you really run 30 LLM estimates?**
Not in Local Mode — there is no key, so no ensemble exists, and the app says so
before you can run anything. What runs instead is a parametric Monte Carlo that
propagates the stated dimension bounds and a bounding-box tolerance, labelled
`parametric` everywhere it appears. With a key configured, the real 30-run
ensemble executes and the app reports how many of the 30 actually succeeded.

**26. Why the median and a 90 % interval rather than mean ± SD?**
`V_d` is a product of several uncertain quantities, so its distribution is
right-skewed and the mean sits above the mode. The median is the robust
central estimate. Outliers beyond mean ± 3 SD are rejected first — on the
verification run, 9,928 of 10,000 samples survived, with 72 rejected.

---

## D. Module C — rainfall

**27. The paper uses Hong Kong CSDI data. Why don't you?**
CSDI publishes no open, key-free API for historical raingauge series, so it
cannot be automated here. The app offers three honest routes instead: upload
the authority's CSV (faithful), live Open-Meteo ERA5 (real but coarse), or
cached ERA5 samples. Nothing is ever synthesised.

**28. What's wrong with ERA5, and why use it anyway?**
It is a gridded reanalysis, not a gauge. Distinct values appear only about
0.25° (~25–30 km) apart, so it smooths localised convective extremes and reads
lower than a nearby gauge. It is used because it is real, free and covers 1940
onward — and every screen and the PDF state the limitation.

**29. Your rainfall peak is after the landslide. Doesn't that undermine the
result?**
It is the result. For the 1994 window the largest daily total (46.9 mm) falls
on 26 July, three days *after* the 23 July event, and the app says plainly that
this peak did not trigger the landslide. The event-day total was 38.4 mm with a
97.3 mm three-day antecedent — which is the figure that matters. A system that
reported only confirming evidence would be useless for forensics.

---

## E. Engineering and honesty

**30. What would you do next, with more time?**
Three things. Reassemble or re-collect the segmentation dataset so the model
can be re-trained and evaluated properly rather than used as released; add a
CSDI (or HKO) ingestion adapter so the rainfall module can be faithful rather
than substituted; and run the full API-Mode path end to end so the LLM judge
and the genuine 30-run ensemble produce numbers alongside the deterministic
ones, letting the two modes be compared directly.
