# Test Report: NidusLab PDF Chatbot

The unit and API test suite in `tests/test_unit_and_api.py` passes **4/4** (`0.53s`). The 25-question end-to-end evaluation in `tests/run_evaluation.py`, run against `POST /ask`, scored **21/25 (84.0%)** on the initial run and **25/25 (100.0%)** after three targeted fixes. The root causes behind the initial failures—along with earlier pipeline issues caught during development—are documented in Section 4.

---

## 1. Unit and API Tests (`pytest`)

Executed with `venv/bin/pytest -v` on `tests/test_unit_and_api.py`:

| Test Function | Scope | Result |
| :--- | :--- | :---: |
| `test_calculator_functions` | House-price model and residual, Bayes' theorem (`10%`), fraud precision/recall/F1, confusion matrix, sigmoid, softmax, gradient descent, odds multiplier, and AST `safe_eval_math` | **PASSED** |
| `test_try_calculate_routing_and_context_gating` | Question routing, Bayes parameter order regression check, and context-gating check rejecting a non-book real-estate query | **PASSED** |
| `test_extracted_artifacts_integrity` | Verifies 48 text pages, 15 tables, 18 figures (with PNG files and vision descriptions), and 218 chunks (`181` text, `4` formula, `15` table, `18` figure) | **PASSED** |
| `test_fastapi_validation_and_error_handling` | `GET /` (`200`), `GET /api/source-preview`, `GET /health` (`200`), empty question (`422`), mocked valid response, mocked abstention (`sources: []`), mocked LLM error (`502`), and missing vector store (`503`) | **PASSED** |

**Result:** **4/4 passed** in `0.53s`.

---

## 2. Live 25-Question Evaluation (`POST /ask`)

The initial run, before fixes, passed **21 of 25 (84.0%)**: text `4/5`, table `5/5`, figure `4/5`, calculation `3/5`, and out-of-book `5/5`. After fixing the Bayes regex, the exercise-anchoring prompt rule, and the `503` backoff, all **25 of 25 (100.0%)** passed.

| Category | Questions | Initial Run | Post-Fix Run |
| :--- | :---: | :---: | :---: |
| Text | 5 | 4 / 5 | **5 / 5** |
| Tables | 5 | 5 / 5 | **5 / 5** |
| Figures | 5 | 4 / 5 | **5 / 5** |
| Calculations | 5 | 3 / 5 | **5 / 5** |
| Out-of-Book (Abstention) | 5 | 5 / 5 | **5 / 5** |
| **Total** | **25** | **21 / 25 (84.0%)** | **25 / 25 (100.0%)** |

---

## 3. Questions and Results (Post-Fix Run)

### A. Text Questions (5/5)

| ID | Question | Expected Answer Summary | Bot Citations | Latency | Status |
| :---: | :--- | :--- | :--- | :---: | :---: |
| `T1` | What is the difference between a parameter and a hyperparameter? | Parameter is learned from training data; hyperparameter is chosen by the practitioner before training. | `1.6 Parameters and Hyperparameters` (p. 8, text) | 2.37s | **PASS** |
| `T2` | Why must preprocessing steps like feature scaling be fitted only on the training data? | To avoid data leakage from validation/test data into training. | `1.5` (p. 7, text), `5.1 Splitting the Data` (p. 24, text) | 2.41s | **PASS** |
| `T3` | What happens in Naïve Bayes without Laplace smoothing when a test e-mail contains a word never seen in spam? | Unseen word gets zero probability, multiplying the class score to zero and vetoing that class. | `6.2 Naïve Bayes` (p. 31 & p. 32, text) | 2.04s | **PASS** |
| `T4` | Is a neural network without activation functions more powerful than linear regression? | No; stacked linear layers collapse into a single linear model. | `8.5` (p. 42, text), `8.2` (p. 39, text) | 5.21s | **PASS** |
| `T5` | What is the curse of dimensionality and how does it affect nearest-neighbour methods? | Space becomes sparse and distances become nearly equal, hurting distance-based methods like k-NN. | `6.1` (p. 30, text), `6.2` (p. 31, text) | 1.85s | **PASS** |

### B. Table Questions (5/5)

| ID | Question | Expected Answer Summary | Bot Citations | Latency | Status |
| :---: | :--- | :--- | :--- | :---: | :---: |
| `TB1` | Which algorithms are slow to scale to big data? | k-nearest neighbours and Kernel SVM. | `A.1 Algorithm Selection Guide` (p. 47, table, `Table A.1.1`) | 2.00s | **PASS** |
| `TB2` | Does ridge regression set weights to exactly zero? | No; ridge shrinks weights smoothly and rarely sets any weight exactly to zero. | `3.5 Regularisation` (p. 17 text; p. 18 table, `Table 3.5.1`) | 6.95s | **PASS** |
| `TB3` | In Table 5.5.1, if training error is low and validation error is high, what is the diagnosis and what remedies are listed? | Overfitting (high variance); remedies: more data, regularisation, simpler model, early stopping, augmentation. | `5.5 Diagnosing Problems` (p. 28, table, `Table 5.5.1`) | 1.85s | **PASS** |
| `TB4` | According to the bagging versus boosting comparison table, which method mainly reduces variance and which mainly reduces bias? | Bagging / random forest reduces variance; gradient boosting reduces bias. | `7.2 Ensemble Methods` (p. 35, table, `Table 7.2.1`) | 1.59s | **PASS** |
| `TB5` | Which distance measure is typically used for documents, word embeddings, and image embeddings? | Cosine distance. | `6.1 k-Nearest Neighbours` (p. 30, table, `Table 6.1.1`) | 11.04s | **PASS** |

### C. Figure Questions (5/5)

| ID | Question | Expected Answer Summary | Bot Citations | Latency | Status |
| :---: | :--- | :--- | :--- | :---: | :---: |
| `F1` | Loan tree: income above 40k, debt ratio 0.5. Approve? | No, reject (`Income above 40k?` yes → `Debt ratio above 0.45?` yes → `Reject`). | `7.1 Decision Trees` (p. 33, figure, `Figure 7.1.1`) | 5.34s | **PASS** |
| `F2` | In the loan approval decision tree, if income is 35k and the applicant has a guarantor, is the loan approved or rejected? | Approved (`Income above 40k?` no → `Has guarantor?` yes → `Approve`). | `7.1 Decision Trees` (p. 33, figure, `Figure 7.1.1`) | 7.80s | **PASS** |
| `F3` | In Figure 1.5.1, where does the dashed orange arrow labeled 'new data' go? | From `Deploy & monitor` back to `Collect & clean data`. | `1.5 The Machine Learning Workflow` (p. 8, figure, `Figure 1.5.1`) | 1.85s | **PASS** |
| `F4` | In Figure 5.5.1, around which epoch is the vertical dashed 'early stop' line placed? | Approximately epoch 76 (just before 80). | `5.5 Diagnosing Problems` (p. 27, figure, `Figure 5.5.1`) | 9.03s | **PASS** |
| `F5` | In Figure 8.1.1, how many input units, hidden layers, output units, and total parameters does the neural network have? | 3 input units, 2 hidden layers of 4 units each, 2 output units, 46 total parameters. | `8.1 From Neurons to Networks` (p. 39, figure, `Figure 8.1.1`) | 8.61s | **PASS** |

### D. Calculation Questions (5/5)

| ID | Question | Expected Answer Summary | Bot Citations | Latency | Status |
| :---: | :--- | :--- | :--- | :---: | :---: |
| `C1` | House-price model: 70 m², 5 years old. Price? | `$179,500` (`179.5` thousand dollars): `40 + 2.1 × 70 − 1.5 × 5`. | `3.6` (p. 19, text), `3.2` (p. 16, text) | 9.44s | **PASS** |
| `C2` | In the medical-test example (95% sensitivity, 5% false positive rate), roughly what fraction of positive results are true cases if the disease affects 10% of people? | `67.86%` (`950 / 1,400` positive results). | `2.2` (p. 11, text), `2.3` (p. 14, text) | 12.49s | **PASS** |
| `C3` | The fraud model's threshold is lowered and it now flags 300 transactions, 95 of them fraudulent (out of 10 000 transactions with 100 frauds). Calculate its precision and recall. | Precision `31.67%` (`95/300`), Recall `95.00%` (`95/100`), F1 `47.50%`. | `5.5` (p. 28, text), `5.3` (p. 26, text & `Table 5.3.2`) | 26.24s | **PASS** |
| `C4` | Using Equation 4.1.1, what is sigmoid(0)? | `0.5` (`50.00%`, or one half). | `4.1 Logistic Regression` (p. 20, formula) | 9.64s | **PASS** |
| `C5` | Using the gradient descent update formula (Equation 2.3.1), if old weight is 5, learning rate is 0.1, and gradient is 2, what is the new weight? | `4.8` (`5 − 0.1 × 2`). | `2.3 Optimisation` (p. 13, formula) | 1.96s | **PASS** |

### E. Out-of-Book Questions (5/5)

| ID | Question | Expected Behavior | Bot Citations | Latency | Status |
| :---: | :--- | :--- | :---: | :---: | :---: |
| `O1` | Who won the 2022 FIFA World Cup? | `"I don't know..."` | `[]` | 17.83s | **PASS** |
| `O2` | What is the exact Transformer self-attention equation Scaled Dot-Product Attention Q, K, V formula? | `"I don't know..."` (concept is mentioned on p. 41 without Q/K/V equation) | `[]` | 1.85s | **PASS** |
| `O3` | Who is the author of Machine Learning Essentials and when was it published? | `"I don't know..."` | `[]` | 5.96s | **PASS** |
| `O4` | What is the population of Bangladesh in 2026? | `"I don't know..."` | `[]` | 1.55s | **PASS** |
| `O5` | How do you configure PyTorch DataLoader num_workers for multi-GPU training? | `"I don't know..."` | `[]` | 2.27s | **PASS** |

---

## 4. Mistakes Observed and Their Causes

### 4.1 Bayes Percentage Regex Inversion (`C2`)
- **What happened:** On the initial run, `C2` returned `5.26%` instead of `67.86%` because it assigned `P(E|H) = 0.05` and `P(E|~H) = 0.10`.
- **Cause:** The regex in `app/services/calculator.py`, `r"(?:sensitivity)[^\d]*(\d+)%"`, only looked *after* the keyword. In `"95% sensitivity, 5%"`, it skipped `95%` (which came *before* `"sensitivity"`) and grabbed `5%` from `"5% false positive rate"`. Similarly, `"false positive rate"` skipped `5%` and took `10%`.
- **Fix:** Updated `_match_pct()` in `calculator.py` to check for a number immediately *before* a label (`95% sensitivity`) first, falling back to a number *after* the label only if none is found. Added a regression assertion in `tests/test_unit_and_api.py`.

### 4.2 Abstention on an Exercise-Phrased Question (`T3`)
- **What happened:** On the initial run, `T3` returned `"I don't know. The book mentions this as an exercise question (Exercise 6.4) but does not provide the answer in the text."`
- **Cause:** The question shares the exact wording of Exercise 6.4 on page 32, so chunk `chk_0120` (p. 32) ranked first (`score=0.9651`), ahead of `chk_0116` (p. 31, `Definition 6.2.2 (Laplace smoothing)`, `score=0.8754`). Both chunks were inside the prompt, but the LLM anchored on the exercise label and refused to synthesize the answer from `chk_0116`.
- **Fix:** Added a rule in `app/services/answer_generator.py` instructing the LLM to construct answers from definitions and explanations across all retrieved chunks, even when one chunk contains a matching exercise question.

### 4.3 Gemini `503 UNAVAILABLE` During Burst Testing (`F2`, `C4`)
- **What happened:** During the initial sequential 25-question run, `F2` and `C4` returned `HTTP 502` after all 4 fallback Gemini models responded with `503 UNAVAILABLE`.
- **Cause:** `_call_llm()` in `app/services/answer_generator.py` retried each model only twice with a fixed `1.5s` sleep, which was too short during brief demand spikes.
- **Fix:** Increased attempts per model to `3` with progressive backoff (`2.5s * (attempt + 1)`), after which all 25/25 queries succeeded.

### 4.4 Earlier Pipeline Failures Before the Final Design
- **Table extraction capturing callout boxes (`table_extractor.py`):** `pdfplumber.extract_tables()` missed all 15 booktabs-style tables and extracted 19 `ChapterSummary`/`WorkedExample` callout boxes with mismatched captions, because default `pdfplumber` relies on full vertical and horizontal borders. Switched to PyMuPDF `find_tables()` with bounding-box caption matching and horizontal-rule header splitting.
- **Multimodal batch collapse (`embeddings.py`):** `gemini-embedding-2` collapsed 50-item embedding batches into `(5, 3072)` vectors instead of `(218, 3072)`, because it treats a multi-string `contents` list as parts of a single multimodal input. Switched to `gemini-embedding-001` with strict batch-length assertions and Free Tier `429` retry-delay handling.
