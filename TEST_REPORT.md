# Test Report — NidusLab PDF Chatbot

This report documents the automated unit/API test suite (`tests/test_unit_and_api.py`), the 25-question end-to-end evaluation (`tests/run_evaluation.py` against `POST /ask`), and real mistakes observed during testing along with their root causes and fixes.

---

## 1. Automated Unit & API Tests (`pytest`)

Executed `venv/bin/pytest -v` on `tests/test_unit_and_api.py`:

| Test Function | Scope | Result |
| :--- | :--- | :--- |
| `test_calculator_functions` | House-price model & residual, Bayes' theorem (`10%`), fraud precision/recall/F1, confusion matrix, sigmoid, softmax, gradient descent, odds multiplier, AST `safe_eval_math` | PASSED |
| `test_try_calculate_routing_and_context_gating` | Question routing + context-gating check (rejects non-book real-estate query when context is unrelated) | PASSED |
| `test_extracted_artifacts_integrity` | Verifies 48 text pages, 15 tables, 18 figures + PNG files + descriptions, and 218 chunks (`181` text, `4` formula, `15` table, `18` figure) | PASSED |
| `test_fastapi_validation_and_error_handling` | `GET /health` (`200`), empty question (`422`), mocked valid response, mocked abstention (`sources: []`), mocked LLM error (`502`), missing vector store (`503`) | PASSED |

**Pytest Result:** **4/4 passed** (`0.72s`).

---

## 2. Live 25-Question End-to-End Evaluation (`POST /ask`)

- **Initial Run (before fixes):** **21 / 25 passed (84.0%)** — `text: 4/5`, `table: 5/5`, `figure: 4/5`, `calculation: 3/5`, `out_of_book: 5/5`.
- **Post-Fix Run (after fixing Bayes regex, exercise-anchoring prompt, and 503 backoff):** **25 / 25 passed (100.0%)**.

| Category | Questions | Initial Run | Post-Fix Run |
| :--- | :---: | :---: | :---: |
| Text | 5 | 4 / 5 | **5 / 5** |
| Tables | 5 | 5 / 5 | **5 / 5** |
| Figures | 5 | 4 / 5 | **5 / 5** |
| Calculations | 5 | 3 / 5 | **5 / 5** |
| Out-of-Book (Abstention) | 5 | 5 / 5 | **5 / 5** |
| **Total** | **25** | **21 / 25 (84.0%)** | **25 / 25 (100.0%)** |

---

## 3. Detailed Test Questions & Observed Results (Post-Fix Run)

### A. Text Questions (5/5)

| ID | Question | Expected Answer Summary | Bot Citations | Latency | Status |
| :---: | :--- | :--- | :--- | :---: | :---: |
| `T1` | What is the difference between a parameter and a hyperparameter? | Parameter is learned from training data; hyperparameter is chosen by practitioner before training. | `1.6 Parameters and Hyperparameters` (p. 8, text) | 2.37s | PASS |
| `T2` | Why must preprocessing steps like feature scaling be fitted only on the training data? | To avoid data leakage from validation/test data into training. | `1.5` (p. 7, text), `5.1 Splitting the Data` (p. 24, text) | 2.41s | PASS |
| `T3` | What happens in Naïve Bayes without Laplace smoothing when a test e-mail contains a word never seen in spam? | Unseen word gets zero probability, multiplying the class score to zero and vetoing that class. | `6.2 Naïve Bayes` (p. 31 & p. 32, text) | 2.04s | PASS |
| `T4` | Is a neural network without activation functions more powerful than linear regression? | No; stacked linear layers collapse into a single linear model. | `8.5` (p. 42, text), `8.2` (p. 39, text) | 5.21s | PASS |
| `T5` | What is the curse of dimensionality and how does it affect nearest-neighbour methods? | Space becomes sparse and distances become nearly equal, hurting distance-based methods like k-NN. | `6.1` (p. 30, text), `6.2` (p. 31, text) | 1.85s | PASS |

### B. Table Questions (5/5)

| ID | Question | Expected Answer Summary | Bot Citations | Latency | Status |
| :---: | :--- | :--- | :--- | :---: | :---: |
| `TB1` | Which algorithms are slow to scale to big data? | k-nearest neighbours and Kernel SVM. | `A.1 Algorithm Selection Guide` (p. 47, table, `Table A.1.1`) | 2.00s | PASS |
| `TB2` | Does ridge regression set weights to exactly zero? | No; ridge shrinks weights smoothly and rarely sets any weight exactly to zero. | `3.5 Regularisation` (p. 17 text; p. 18 table, `Table 3.5.1`) | 6.95s | PASS |
| `TB3` | In Table 5.5.1, if training error is low and validation error is high, what is the diagnosis and what remedies are listed? | Overfitting (high variance); remedies: more data, regularisation, simpler model, early stopping, augmentation. | `5.5 Diagnosing Problems` (p. 28, table, `Table 5.5.1`) | 1.85s | PASS |
| `TB4` | According to the bagging versus boosting comparison table, which method mainly reduces variance and which mainly reduces bias? | Bagging / random forest reduces variance; gradient boosting reduces bias. | `7.2 Ensemble Methods` (p. 35, table, `Table 7.2.1`) | 1.59s | PASS |
| `TB5` | Which distance measure is typically used for documents, word embeddings, and image embeddings? | Cosine distance. | `6.1 k-Nearest Neighbours` (p. 30, table, `Table 6.1.1`) | 11.04s | PASS |

### C. Figure Questions (5/5)

| ID | Question | Expected Answer Summary | Bot Citations | Latency | Status |
| :---: | :--- | :--- | :--- | :---: | :---: |
| `F1` | Loan tree: income above 40k, debt ratio 0.5. Approve? | No, reject (`Income above 40k?` yes → `Debt ratio above 0.45?` yes → `Reject`). | `7.1 Decision Trees` (p. 33, figure, `Figure 7.1.1`) | 5.34s | PASS |
| `F2` | In the loan approval decision tree, if income is 35k and the applicant has a guarantor, is the loan approved or rejected? | Approved (`Income above 40k?` no → `Has guarantor?` yes → `Approve`). | `7.1 Decision Trees` (p. 33, figure, `Figure 7.1.1`) | 7.80s | PASS |
| `F3` | In Figure 1.5.1, where does the dashed orange arrow labeled 'new data' go? | From `Deploy & monitor` back to `Collect & clean data`. | `1.5 The Machine Learning Workflow` (p. 8, figure, `Figure 1.5.1`) | 1.85s | PASS |
| `F4` | In Figure 5.5.1, around which epoch is the vertical dashed 'early stop' line placed? | Approximately epoch 76 (just before 80). | `5.5 Diagnosing Problems` (p. 27, figure, `Figure 5.5.1`) | 9.03s | PASS |
| `F5` | In Figure 8.1.1, how many input units, hidden layers, output units, and total parameters does the neural network have? | 3 input units, 2 hidden layers of 4 units each, 2 output units, 46 total parameters. | `8.1 From Neurons to Networks` (p. 39, figure, `Figure 8.1.1`) | 8.61s | PASS |

### D. Calculation Questions (5/5)

| ID | Question | Expected Answer Summary | Bot Citations | Latency | Status |
| :---: | :--- | :--- | :--- | :---: | :---: |
| `C1` | House-price model: 70 m², 5 years old. Price? | `$179,500` (`179.5` thousand dollars): `40 + 2.1 × 70 − 1.5 × 5`. | `3.6` (p. 19, text), `3.2` (p. 16, text) | 9.44s | PASS |
| `C2` | In the medical-test example (95% sensitivity, 5% false positive rate), roughly what fraction of positive results are true cases if the disease affects 10% of people? | `67.86%` (`950 / 1,400` positive results). | `2.2` (p. 11, text), `2.3` (p. 14, text) | 12.49s | PASS |
| `C3` | The fraud model's threshold is lowered and it now flags 300 transactions, 95 of them fraudulent (out of 10 000 transactions with 100 frauds). Calculate its precision and recall. | Precision `31.67%` (`95/300`), Recall `95.00%` (`95/100`), F1 `47.50%`. | `5.5` (p. 28, text), `5.3` (p. 26, text & `Table 5.3.2`) | 26.24s | PASS |
| `C4` | Using Equation 4.1.1, what is sigmoid(0)? | `0.5` (`50.00%`, or one half). | `4.1 Logistic Regression` (p. 20, formula) | 9.64s | PASS |
| `C5` | Using the gradient descent update formula (Equation 2.3.1), if old weight is 5, learning rate is 0.1, and gradient is 2, what is the new weight? | `4.8` (`5 − 0.1 × 2`). | `2.3 Optimisation` (p. 13, formula) | 1.96s | PASS |

### E. Out-of-Book / Abstention Questions (5/5)

| ID | Question | Expected Behavior | Bot Citations | Latency | Status |
| :---: | :--- | :--- | :--- | :---: | :---: |
| `O1` | Who won the 2022 FIFA World Cup? | `"I don't know..."` | `[]` | 17.83s | PASS |
| `O2` | What is the exact Transformer self-attention equation Scaled Dot-Product Attention Q, K, V formula? | `"I don't know..."` (concept is mentioned on p. 41 without Q/K/V equation) | `[]` | 1.85s | PASS |
| `O3` | Who is the author of Machine Learning Essentials and when was it published? | `"I don't know..."` | `[]` | 5.96s | PASS |
| `O4` | What is the population of Bangladesh in 2026? | `"I don't know..."` | `[]` | 1.55s | PASS |
| `O5` | How do you configure PyTorch DataLoader num_workers for multi-GPU training? | `"I don't know..."` | `[]` | 2.27s | PASS |

---

## 4. Mistakes Observed & Why Each One Happened

1. **Bayes Percentage Regex Inversion (`C2` failed with `5.26%` instead of `67.86%`)**
   - **What happened:** On the initial evaluation run, `C2` (*"95% sensitivity, 5% false positive rate... if the disease affects 10% of people"*) computed `P(E|H) = 0.05` and `P(E|~H) = 0.10`, producing `5.26%` instead of `67.86%`.
   - **Why it happened:** In `app/services/calculator.py`, the regex `r"(?:sensitivity)[^\d]*(\d+)%"` only looked *after* the keyword (`"sensitivity"`), so `"95% sensitivity, 5%"` skipped `95%` (which came *before* `"sensitivity"`) and grabbed `5%` from `"5% false positive rate"`, while `"false positive rate"` skipped `5%` and grabbed `10%`.
   - **Fix:** Updated `_match_pct()` in `calculator.py` to match numbers immediately *before* a label (`95% sensitivity`) before falling back to numbers *after* a label, and added a regression assertion in `tests/test_unit_and_api.py`.

2. **LLM Abstaining on Exercise-Phrased Questions (`T3` returned `"I don't know"`)**
   - **What happened:** On the initial evaluation run, `T3` (*"What happens in Naïve Bayes without Laplace smoothing when a test e-mail contains a word never seen in spam?"*) returned `"I don't know. The book mentions this as an exercise question (Exercise 6.4) but does not provide the answer in the text."`
   - **Why it happened:** Because `T3` shared the exact phrasing of `Exercise 6.4` on page 32, chunk `chk_0120` (p. 32, containing Exercise 6.4) ranked #1 (`score=0.9651`) ahead of `chk_0116` (p. 31, `Definition 6.2.2 (Laplace smoothing)`, `score=0.8754`). Even though the answer was directly in `chk_0116` in the same prompt, the LLM anchored on the exercise label and refused to answer.
   - **Fix:** Added an explicit rule in `app/services/answer_generator.py` instructing the LLM to synthesize answers from definitions/explanations across all retrieved chunks even when a retrieved chunk contains a matching exercise question.

3. **Transient Gemini `503 UNAVAILABLE` Errors During Burst Testing (`F2`, `C4` returned `HTTP 502`)**
   - **What happened:** During the initial 25-question sequential run, `F2` and `C4` failed with `HTTP 502` after all 4 fallback Gemini models returned `503 UNAVAILABLE`.
   - **Why it happened:** `_call_llm()` in `app/services/answer_generator.py` only retried each model twice with a fixed `1.5s` sleep, which was insufficient during short API demand spikes.
   - **Fix:** Increased retry attempts per model to 3 with progressive backoff (`2.5s * (attempt + 1)`), after which all 25/25 queries succeeded.

4. **Earlier Pipeline Failure — `pdfplumber` Capturing Callout Boxes Instead of Real Tables (and Batch Collapse in `gemini-embedding-2`)**
   - **What happened:** Before the final pipeline, `pdfplumber.extract_tables()` missed all 15 booktabs-style tables and extracted 19 `ChapterSummary`/`WorkedExample` callout boxes with mismatched captions, while `gemini-embedding-2` collapsed 50-item embedding batches into `(5, 3072)` vectors instead of `(218, 3072)`.
   - **Why it happened:** Default `pdfplumber` requires full vertical/horizontal borders (which only callout boxes had), and `gemini-embedding-2` treats a multi-string `contents` list as parts of one multimodal item.
   - **Fix:** Switched `table_extractor.py` to PyMuPDF `find_tables()` with bbox caption matching, and switched `embeddings.py` to `gemini-embedding-001` with strict batch-length assertions and Free Tier `429` delay handling.
