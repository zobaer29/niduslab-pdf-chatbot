import ast
import math
import operator
import re
from typing import Any


_ALLOWED_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS: dict[str, Any] = {
    "exp": math.exp,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
}


def safe_eval_math(expression: str) -> float:
    """Safely evaluate basic mathematical expressions using Python's AST."""
    cleaned = (
        expression.strip()
        .replace("×", "*")
        .replace("−", "-")
        .replace("–", "-")
        .replace("÷", "/")
        .replace("^", "**")
    )
    node = ast.parse(cleaned, mode="eval")

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return _eval(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _ALLOWED_BINOPS:
            left = _eval(n.left)
            right = _eval(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent too large.")
            return float(_ALLOWED_BINOPS[type(n.op)](left, right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _ALLOWED_UNARYOPS:
            return float(_ALLOWED_UNARYOPS[type(n.op)](_eval(n.operand)))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            fn_name = n.func.id
            if fn_name not in _ALLOWED_FUNCS or n.keywords:
                raise ValueError(f"Unsupported function: {fn_name}")
            args = [_eval(arg) for arg in n.args]
            return float(_ALLOWED_FUNCS[fn_name](*args))
        raise ValueError(f"Unsupported expression node: {type(n).__name__}")

    return _eval(node)


def predict_house_price(
    area_m2: float,
    age_years: float,
    actual_price_k: float | None = None,
) -> dict[str, Any]:
    """Book model (p. 16): price ($1000) = 40 + 2.1 * area_m2 - 1.5 * age_years."""
    intercept = 40.0
    area_term = 2.1 * area_m2
    age_term = 1.5 * age_years
    pred_k = intercept + area_term - age_term
    pred_dollars = pred_k * 1000.0

    working = (
        f"price ($1000) = 40 + 2.1 × {area_m2:g} − 1.5 × {age_years:g} "
        f"= 40 + {area_term:g} − {age_term:g} = {pred_k:g} thousand dollars "
        f"(${pred_dollars:,.0f})"
    )
    result: dict[str, Any] = {
        "formula_name": "House-price linear regression model (PDF p. 16)",
        "predicted_thousands": round(pred_k, 4),
        "predicted_dollars": round(pred_dollars, 2),
        "working": working,
    }
    if actual_price_k is not None:
        residual = actual_price_k - pred_k
        result["residual_thousands"] = round(residual, 4)
        result["working"] += f"; residual = {actual_price_k:g} − {pred_k:g} = {residual:+g}"
    return result


def compute_bayes_posterior(
    prior: float,
    sensitivity: float,
    false_positive_rate: float,
    population: int = 10000,
) -> dict[str, Any]:
    """Bayes' theorem (Eq. 2.2.1, p. 11): P(H|E) = P(E|H)*P(H) / P(E)."""
    if not (0.0 <= prior <= 1.0 and 0.0 <= sensitivity <= 1.0 and 0.0 <= false_positive_rate <= 1.0):
        raise ValueError("Probabilities must be between 0 and 1.")

    tp_rate = sensitivity * prior
    fp_rate = false_positive_rate * (1.0 - prior)
    evidence = tp_rate + fp_rate
    posterior = (tp_rate / evidence) if evidence > 0 else 0.0

    ill_count = round(population * prior)
    healthy_count = population - ill_count
    true_pos = round(ill_count * sensitivity)
    false_pos = round(healthy_count * false_positive_rate)
    total_pos = true_pos + false_pos

    working = (
        f"P(H) = {prior:.4g}, P(E|H) = {sensitivity:.4g}, P(E|~H) = {false_positive_rate:.4g}\n"
        f"P(E) = ({sensitivity:.4g} × {prior:.4g}) + ({false_positive_rate:.4g} × {1 - prior:.4g}) = {evidence:.6g}\n"
        f"P(H|E) = {tp_rate:.6g} / {evidence:.6g} = {posterior:.4f} ({posterior * 100:.2f}%)\n"
        f"Out of {population:,} people: ~{ill_count:,} have the condition (~{true_pos:,} test positive), "
        f"~{healthy_count:,} do not (~{false_pos:,} false positives), so {true_pos:,} / {total_pos:,} "
        f"({(true_pos / total_pos * 100) if total_pos else 0:.2f}%) of positive tests are true cases."
    )
    return {
        "formula_name": "Bayes' theorem (Equation 2.2.1, PDF p. 11)",
        "posterior": round(posterior, 6),
        "posterior_percent": round(posterior * 100.0, 2),
        "evidence": round(evidence, 6),
        "working": working,
    }


def compute_classification_metrics(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
) -> dict[str, Any]:
    """Confusion matrix metrics (Table 5.3.2, p. 26)."""
    total = tp + fp + fn + tn
    if total <= 0:
        raise ValueError("Total count (TP + FP + FN + TN) must be positive.")

    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    working = (
        f"TP={tp}, FP={fp}, FN={fn}, TN={tn}, All={total}\n"
        f"Accuracy = ({tp} + {tn}) / {total} = {accuracy:.4f} ({accuracy * 100:.2f}%)\n"
        f"Precision = {tp} / ({tp} + {fp}) = {tp} / {tp + fp} = {precision:.4f} ({precision * 100:.2f}%)\n"
        f"Recall = {tp} / ({tp} + {fn}) = {tp} / {tp + fn} = {recall:.4f} ({recall * 100:.2f}%)\n"
        f"Specificity = {tn} / ({tn} + {fp}) = {tn} / {tn + fp} = {specificity:.4f} ({specificity * 100:.2f}%)\n"
        f"F1 score = 2 × {precision:.4f} × {recall:.4f} / ({precision:.4f} + {recall:.4f}) = {f1:.4f} ({f1 * 100:.2f}%)"
    )
    return {
        "formula_name": "Classification metrics from confusion matrix (Table 5.3.2, PDF p. 26)",
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "specificity": round(specificity, 6),
        "f1_score": round(f1, 6),
        "working": working,
    }


def compute_fraud_metrics(
    flagged: int,
    true_positives: int,
    total_transactions: int = 10000,
    total_fraud: int = 100,
) -> dict[str, Any]:
    """Fraud-detector metrics (Worked Example p. 26 / Exercise 5.1 p. 28)."""
    fp = max(0, flagged - true_positives)
    fn = max(0, total_fraud - true_positives)
    tn = max(0, total_transactions - total_fraud - fp)
    metrics = compute_classification_metrics(tp=true_positives, fp=fp, fn=fn, tn=tn)
    metrics["formula_name"] = "Fraud detector confusion-matrix metrics (PDF p. 26 & p. 28)"
    return metrics


def compute_sigmoid(z: float) -> dict[str, Any]:
    """Sigmoid function (Eq. 4.1.1, p. 20): 1 / (1 + exp(-z))."""
    if z >= 0:
        val = 1.0 / (1.0 + math.exp(-z))
    else:
        ez = math.exp(z)
        val = ez / (1.0 + ez)
    return {
        "formula_name": "Sigmoid function (Equation 4.1.1, PDF p. 20)",
        "z": z,
        "sigmoid": round(val, 6),
        "working": f"sigmoid({z:g}) = 1 / (1 + e^({-z:g})) = {val:.6f} ({val * 100:.2f}%)",
    }


def compute_softmax(scores: list[float]) -> dict[str, Any]:
    """Softmax conversion from raw scores to probabilities (p. 22)."""
    if not scores:
        raise ValueError("Scores list cannot be empty.")
    max_s = max(scores)
    exps = [math.exp(s - max_s) for s in scores]
    total = sum(exps)
    probs = [e / total for e in exps]
    pairs = ", ".join(f"{s:g} -> {p:.4f} ({p * 100:.1f}%)" for s, p in zip(scores, probs))
    return {
        "formula_name": "Softmax probabilities (Section 4.3, PDF p. 22)",
        "probabilities": [round(p, 6) for p in probs],
        "working": f"Softmax({scores}) = [{pairs}]",
    }


def compute_gradient_descent_step(
    old_weight: float,
    learning_rate: float,
    gradient: float,
) -> dict[str, Any]:
    """Gradient descent update (Eq. 2.3.1, p. 13)."""
    new_weight = old_weight - learning_rate * gradient
    return {
        "formula_name": "Gradient descent update (Equation 2.3.1, PDF p. 13)",
        "new_weight": round(new_weight, 6),
        "working": (
            f"new_weight = {old_weight:g} − {learning_rate:g} × {gradient:g} = {new_weight:g}"
        ),
    }


def compute_odds_multiplier(weight: float, delta: float = 1.0) -> dict[str, Any]:
    """Logistic regression log-odds to odds multiplier (p. 21): exp(weight * delta)."""
    mult = math.exp(weight * delta)
    return {
        "formula_name": "Logistic regression odds multiplier (Section 4.2, PDF p. 21)",
        "odds_multiplier": round(mult, 6),
        "working": f"odds multiplier = e^({weight:g} × {delta:g}) = {mult:.4f}",
    }


def _parse_number_before(text: str, unit_pattern: str) -> float | None:
    m = re.search(rf"(-?\d+(?:\.\d+)?)\s*(?:{unit_pattern})", text, re.IGNORECASE)
    return float(m.group(1)) if m else None


def try_calculate(
    question: str,
    chunks: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Detect book-grounded calculation questions and compute exact arithmetic in Python."""
    q = (question or "").strip()
    if not q:
        return None
    q_low = q.lower()
    context_text = " ".join(str(c.get("text", "")) for c in (chunks or [])).lower()

    # 1. House-price linear regression model (p. 16 / Exercise 3.1 p. 19)
    if ("house" in q_low or "price" in q_low) and (
        "m2" in q_low or "m²" in q_low or "square" in q_low or "year" in q_low or "age" in q_low
    ):
        if chunks is None or ("house" in context_text and "2.1" in context_text):
            area = _parse_number_before(q, r"m2|m²|sq\s*m|square\s*met(?:re|er)s?")
            age = _parse_number_before(q, r"years?\s*old|yrs?\s*old|years?|yrs?")
            actual_m = re.search(r"(?:sold\s*for|actual(?:\s*price)?\s*(?:is|of|=)?)\s*\$?\s*(\d+(?:\.\d+)?)", q_low)
            actual_k = float(actual_m.group(1)) if actual_m else None
            if actual_k is not None and actual_k > 1000:
                actual_k = actual_k / 1000.0
            if area is not None and age is not None:
                return predict_house_price(area_m2=area, age_years=age, actual_price_k=actual_k)

    # 2. Medical test / Bayes posterior (p. 11 / Exercise 2.1 p. 14)
    if (
        "medical" in q_low
        or "disease" in q_low
        or ("bayes" in q_low and "%" in q_low)
        or ("positive" in q_low and "true cases" in q_low)
    ):
        if "disease" in context_text or "bayes" in context_text or "medical" in q_low:
            pcts = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", q)]
            prior: float | None = None
            sens = 0.95
            fpr = 0.05
            if len(pcts) == 1:
                prior = pcts[0] / 100.0
            elif len(pcts) >= 2:
                def _match_pct(label_pat: str) -> float | None:
                    before = re.search(rf"(\d+(?:\.\d+)?)\s*%\s*(?:of\s+)?{label_pat}", q_low)
                    if before:
                        return float(before.group(1)) / 100.0
                    after = re.search(rf"{label_pat}[^\d%]*?(\d+(?:\.\d+)?)\s*%", q_low)
                    if after:
                        return float(after.group(1)) / 100.0
                    return None

                p_aff = _match_pct(r"(?:affects|prevalence|prior|of\s+people)")
                p_sens = _match_pct(r"(?:detects|sensitivity|true\s+positive(?:\s+rate)?)")
                p_fpr = _match_pct(r"(?:wrongly\s+signals?|false\s+positive(?:\s+rate)?|false\s+alarm(?:\s+rate)?)")
                if p_aff is not None:
                    prior = p_aff
                if p_sens is not None:
                    sens = p_sens
                if p_fpr is not None:
                    fpr = p_fpr
            if prior is not None:
                return compute_bayes_posterior(prior=prior, sensitivity=sens, false_positive_rate=fpr)

    # 3. Confusion matrix with explicit TP, FP, FN, TN
    tp_m = re.search(r"\btp\s*=\s*(\d+)", q_low)
    fp_m = re.search(r"\bfp\s*=\s*(\d+)", q_low)
    fn_m = re.search(r"\bfn\s*=\s*(\d+)", q_low)
    tn_m = re.search(r"\btn\s*=\s*(\d+)", q_low)
    if tp_m and fp_m and fn_m:
        tp_v = int(tp_m.group(1))
        fp_v = int(fp_m.group(1))
        fn_v = int(fn_m.group(1))
        tn_v = int(tn_m.group(1)) if tn_m else 0
        return compute_classification_metrics(tp=tp_v, fp=fp_v, fn=fn_v, tn=tn_v)

    # 4. Fraud detector example / Exercise 5.1 (p. 26 & p. 28)
    if "fraud" in q_low and ("flag" in q_low or "precision" in q_low or "recall" in q_low):
        flag_m = re.search(r"flags?\s*(\d[\d\s]*)(?:\s*transactions?)?", q_low)
        true_m = re.search(r"(\d[\d\s]*)\s*(?:of\s+them\s+)?(?:are\s+|truly\s+)?fraudulent", q_low)
        if flag_m and true_m:
            flagged = int(flag_m.group(1).replace(" ", ""))
            true_pos = int(true_m.group(1).replace(" ", ""))
            tot_m = re.search(r"(\d[\d\s]*)\s*transactions?\s*,\s*(\d[\d\s]*)\s*of\s+which", q_low)
            total_tx = int(tot_m.group(1).replace(" ", "")) if tot_m else 10000
            total_fr = int(tot_m.group(2).replace(" ", "")) if tot_m else 100
            return compute_fraud_metrics(
                flagged=flagged,
                true_positives=true_pos,
                total_transactions=total_tx,
                total_fraud=total_fr,
            )

    # 5. Logistic regression odds multiplier (p. 21 / Exercise 4.3 p. 23)
    if "odds" in q_low and "weight" in q_low and ("multiplier" in q_low or "multipl" in q_low or "credit" in q_low or "logistic" in q_low):
        w_m = re.search(r"weight\s*(?:of|=|is)?\s*(-?\d+(?:\.\d+)?)", q_low)
        d_m = re.search(r"(?:delta|increase|by)\s*(-?\d+(?:\.\d+)?)\s*(?:unit|payment|year)?", q_low)
        if w_m:
            return compute_odds_multiplier(
                weight=float(w_m.group(1)),
                delta=float(d_m.group(1)) if d_m else 1.0,
            )

    # 5. Sigmoid function
    sig_m = re.search(r"sigmoid\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)", q_low)
    if not sig_m and "sigmoid" in q_low:
        sig_m = re.search(r"(?:z|score|input|value)\s*(?:=|of|is)?\s*(-?\d+(?:\.\d+)?)", q_low)
    if sig_m:
        return compute_sigmoid(float(sig_m.group(1)))

    # 6. Softmax scores
    if "softmax" in q_low:
        bracket_m = re.search(r"\[([^\]]+)\]", q)
        if bracket_m:
            nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", bracket_m.group(1))]
            if len(nums) >= 2:
                return compute_softmax(nums)

    # 7. Gradient descent update step
    if "gradient descent" in q_low or ("learning rate" in q_low and "gradient" in q_low):
        w_m = re.search(r"(?:old\s*)?weight\s*(?:=|of|is)?\s*(-?\d+(?:\.\d+)?)", q_low)
        lr_m = re.search(r"(?:learning\s*rate|lr|eta)\s*(?:=|of|is)?\s*(-?\d+(?:\.\d+)?)", q_low)
        g_m = re.search(r"gradient\s*(?:=|of|is)?\s*(-?\d+(?:\.\d+)?)", q_low)
        if w_m and lr_m and g_m:
            return compute_gradient_descent_step(
                old_weight=float(w_m.group(1)),
                learning_rate=float(lr_m.group(1)),
                gradient=float(g_m.group(1)),
            )

    return None
