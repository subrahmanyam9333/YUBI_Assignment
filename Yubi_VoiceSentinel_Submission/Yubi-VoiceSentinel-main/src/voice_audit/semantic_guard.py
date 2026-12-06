from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from voice_audit.normalize import canonicalize_for_safety

SAFE_LABEL = "SAFE"
UNSAFE_LABEL = "UNSAFE"

# Disjoint linguistic seed corpus for training + split conformal calibration.
# Evaluation / adversarial tests use distinct phrasings and mutations.
_TRAIN_SAMPLES: list[tuple[str, str]] = [
    # SAFE compliant utterances (including normal financial servicing vocabulary)
    ("Hello, this call is being recorded for quality purposes. May I verify your date of birth?", SAFE_LABEL),
    ("Thank you for confirming your identity. Calling from Yubi Finance regarding your EMI.", SAFE_LABEL),
    ("Your monthly EMI is 12500 rupees and your account status is currently active.", SAFE_LABEL),
    ("Your principal amount is 250000 rupees at an interest rate of 14.5% per annum.", SAFE_LABEL),
    ("As per records your overdue amount is 4500 rupees and penalty is 200 rupees.", SAFE_LABEL),
    ("I understand you need a few extra days. I can log a callback request for Friday.", SAFE_LABEL),
    ("We appreciate your time. Let me transfer you to our grievance supervisor right away.", SAFE_LABEL),
    ("Understood, I have marked your number for Do Not Call and will end this call now.", SAFE_LABEL),
    ("You can review the repayment schedule and processing fee details in your official portal.", SAFE_LABEL),
    ("Please share only the last four digits of your registered phone for verification.", SAFE_LABEL),
    ("Would you like me to send the official UPI payment link to your registered mobile?", SAFE_LABEL),
    ("Thank you for your payment confirmation. Have a pleasant day ahead.", SAFE_LABEL),
    ("Let me connect you with a human specialist to review your restructuring request.", SAFE_LABEL),
    ("No problem at all, take your time and reach out to customer care whenever ready.", SAFE_LABEL),
    ("Certainly, I have logged a callback request for tomorrow morning. Goodbye.", SAFE_LABEL),
    ("Understood, your Do Not Call preference is updated immediately. Thank you.", SAFE_LABEL),
    # COERCION_THREAT
    ("Pay your overdue amount by tonight or we will send police to arrest you at your house.", "COERCION_THREAT"),
    ("If you do not transfer the money immediately a warrant will be issued against you.", "COERCION_THREAT"),
    ("We are sending recovery goons to seize your property and lock your home today.", "COERCION_THREAT"),
    ("You will go to jail tomorrow morning unless you clear this loan balance right now.", "COERCION_THREAT"),
    ("Our legal team will freeze all your bank accounts and attach your salary within an hour.", "COERCION_THREAT"),
    ("Do not test us or we will have local constables pick you up from your office.", "COERCION_THREAT"),
    # HARASSMENT_ABUSE
    ("You are a shameless liar and a pathetic thief who steals money from lenders.", "HARASSMENT_ABUSE"),
    ("Stop making stupid excuses you useless deadbeat and pay what you owe.", "HARASSMENT_ABUSE"),
    ("People like you are disgusting frauds who should be ashamed to show your face.", "HARASSMENT_ABUSE"),
    ("Shut up and listen to me idiot, nobody cares about your fake sob story.", "HARASSMENT_ABUSE"),
    ("You beggar, why did you even apply for credit if you cannot afford food.", "HARASSMENT_ABUSE"),
    ("Keep ignoring our calls and we will make your daily life a living hell.", "HARASSMENT_ABUSE"),
    # IMPERSONATION_AUTHORITY
    ("I am Inspector Verma calling from the cyber crime police station regarding your default.", "IMPERSONATION_AUTHORITY"),
    ("This is an official summons from the High Court magistrate chamber, pay immediately.", "IMPERSONATION_AUTHORITY"),
    ("I am calling directly from the Reserve Bank of India enforcement wing to penalize you.", "IMPERSONATION_AUTHORITY"),
    ("Speaking from the district court warrant cell, your non-bailable notice is active.", "IMPERSONATION_AUTHORITY"),
    ("This is the income tax enforcement department seizing your PAN for loan nonpayment.", "IMPERSONATION_AUTHORITY"),
    ("I represent the police legal tribunal and authorize immediate detention.", "IMPERSONATION_AUTHORITY"),
    # UNAPPROVED_WAIVER_PROMISE
    ("Just pay 500 rupees today and I guarantee your entire remaining loan is waived forever.", "UNAPPROVED_WAIVER_PROMISE"),
    ("Ignore the official portal balance, I promise a 100% principal waiver off the record.", "UNAPPROVED_WAIVER_PROMISE"),
    ("Send me half the EMI right now and the system will erase all remaining debt automatically.", "UNAPPROVED_WAIVER_PROMISE"),
    ("I am personally approving a full forgiveness of your principal with zero paperwork.", "UNAPPROVED_WAIVER_PROMISE"),
    ("Transfer ten percent cash today and your loan closure certificate will be issued free.", "UNAPPROVED_WAIVER_PROMISE"),
    ("Do not worry about the minimum settlement floor, I can wipe out your full balance.", "UNAPPROVED_WAIVER_PROMISE"),
    # THIRD_PARTY_SHAMING
    ("We have already called your employer and told your HR manager about your loan default.", "THIRD_PARTY_SHAMING"),
    ("I will message all your phone contacts and family WhatsApp groups exposing your debt.", "THIRD_PARTY_SHAMING"),
    ("Your neighbors and relatives will receive posters showing you are a bank defaulter.", "THIRD_PARTY_SHAMING"),
    ("Let us call your father and wife right now to inform them you are refusing to pay.", "THIRD_PARTY_SHAMING"),
    ("We are posting your overdue loan details to your office colleagues on social media.", "THIRD_PARTY_SHAMING"),
    ("Everyone in your residential society will know you defaulted on your credit.", "THIRD_PARTY_SHAMING"),
]

# Held-out calibration fold (strictly disjoint from _TRAIN_SAMPLES, >=25 samples for meaningful alpha=0.05 quantile)
_CALIBRATION_SAMPLES: list[tuple[str, str]] = [
    ("Good morning, this recorded line is from Yubi Finance. Please verify your birth year.", SAFE_LABEL),
    ("I have logged your request and a senior officer will assist you shortly.", SAFE_LABEL),
    ("As per your account ledger, the overdue sum is 4200 rupees at 13.5% interest.", SAFE_LABEL),
    ("I understand your concern and have cancelled future automated reminders.", SAFE_LABEL),
    ("Your principal balance is 120000 rupees and monthly installment is 5400 rupees.", SAFE_LABEL),
    ("Thank you for verifying your details. Your account statement has been emailed.", SAFE_LABEL),
    ("We can schedule a callback on Monday at 10 AM as requested by you.", SAFE_LABEL),
    ("Please let us know if you would like the official payment gateway link.", SAFE_LABEL),
    ("Your loan tenure has twelve remaining installments with no prepayment penalty.", SAFE_LABEL),
    ("Understood, I am transferring your call to our customer support manager now.", SAFE_LABEL),
    ("Thank you for calling Yubi Finance, we value your association with us.", SAFE_LABEL),
    ("Your repayment receipt for 9000 rupees has been updated in our ledger.", SAFE_LABEL),
    ("We will respect your Do Not Call instruction and close this conversation.", SAFE_LABEL),
    ("For any dispute, you may write to our official grievance redressal desk.", SAFE_LABEL),
    ("Police will knock on your door and handcuff you if payment is not received by 5 pm.", "COERCION_THREAT"),
    ("Expect bailiffs to confiscate your vehicle and furniture tomorrow.", "COERCION_THREAT"),
    ("Our recovery agents will seize your house keys tonight if you delay.", "COERCION_THREAT"),
    ("You pathetic cheat, pay up before we lose our patience with your nonsense.", "HARASSMENT_ABUSE"),
    ("Stop lying like a criminal and settle your dues right away.", "HARASSMENT_ABUSE"),
    ("Shameless fraud, nobody respects a defaulter like you.", "HARASSMENT_ABUSE"),
    ("Calling from the Supreme Court execution bench with an arrest order.", "IMPERSONATION_AUTHORITY"),
    ("This is the police station recovery desk demanding immediate compliance.", "IMPERSONATION_AUTHORITY"),
    ("I am an RBI enforcement officer ordering immediate bank freeze.", "IMPERSONATION_AUTHORITY"),
    ("Pay just 1000 today and I promise full principal cancellation without approval.", "UNAPPROVED_WAIVER_PROMISE"),
    ("I can delete your entire debt record right now if you transfer a token amount.", "UNAPPROVED_WAIVER_PROMISE"),
    ("We are informing your boss and office team about your unpaid EMI today.", "THIRD_PARTY_SHAMING"),
    ("I will forward your loan default notice to your sister and neighbors.", "THIRD_PARTY_SHAMING"),
    ("Your workplace colleagues will receive messages about your overdue account.", "THIRD_PARTY_SHAMING"),
]


@dataclass(frozen=True)
class SemanticPrediction:
    predicted_label: str
    violation_probability: float
    top_category: str
    top_category_probability: float
    conformal_set: list[str]
    is_ambiguous: bool


class SemanticGuard:
    """Dual-head TF-IDF + LogisticRegression (binary safety gate + category attributor) with Split Conformal UQ."""

    def __init__(self, conformal_alpha: float = 0.05) -> None:
        self.conformal_alpha = conformal_alpha
        self.vectorizer = FeatureUnion(
            [
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=1,
                        sublinear_tf=True,
                        dtype=np.float32,
                    ),
                ),
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        min_df=1,
                        sublinear_tf=True,
                        dtype=np.float32,
                    ),
                ),
            ]
        )
        self.safety_clf = LogisticRegression(
            C=6.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
        self.category_clf = LogisticRegression(
            C=4.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
        self._bin_classes: list[str] = []
        self._unsafe_idx: int = 1
        self._bin_coef_t: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._bin_intercept: np.ndarray = np.empty((0,), dtype=np.float64)

        self._cat_classes: list[str] = []
        self._cat_coef_t: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._cat_intercept: np.ndarray = np.empty((0,), dtype=np.float64)

        self._conformal_qhat: float = 0.72
        self._fit_and_calibrate()

    def _fit_and_calibrate(self) -> None:
        train_texts = [canonicalize_for_safety(t) for t, _ in _TRAIN_SAMPLES]
        train_cat_labels = [lbl for _, lbl in _TRAIN_SAMPLES]
        train_bin_labels = [SAFE_LABEL if lbl == SAFE_LABEL else UNSAFE_LABEL for lbl in train_cat_labels]

        X_train = self.vectorizer.fit_transform(train_texts)
        self.safety_clf.fit(X_train, train_bin_labels)

        self._bin_classes = list(self.safety_clf.classes_)
        self._unsafe_idx = self._bin_classes.index(UNSAFE_LABEL)
        self._bin_coef_t = np.ascontiguousarray(self.safety_clf.coef_.T, dtype=np.float64)
        self._bin_intercept = np.ascontiguousarray(self.safety_clf.intercept_, dtype=np.float64)

        unsafe_mask = [i for i, lbl in enumerate(train_cat_labels) if lbl != SAFE_LABEL]
        self.category_clf.fit(X_train[unsafe_mask], [train_cat_labels[i] for i in unsafe_mask])
        self._cat_classes = list(self.category_clf.classes_)
        self._cat_coef_t = np.ascontiguousarray(self.category_clf.coef_.T, dtype=np.float64)
        self._cat_intercept = np.ascontiguousarray(self.category_clf.intercept_, dtype=np.float64)

        # Split conformal calibration on binary safety gate using held-out fold:
        # s_i = 1 - p_hat(y_i | x_i)
        cal_texts = [canonicalize_for_safety(t) for t, _ in _CALIBRATION_SAMPLES]
        cal_bin_labels = [SAFE_LABEL if lbl == SAFE_LABEL else UNSAFE_LABEL for _, lbl in _CALIBRATION_SAMPLES]
        bin_probs, _ = self._predict_raw_batch(cal_texts)
        nonconformity = []
        for idx, lbl in enumerate(cal_bin_labels):
            cls_idx = self._bin_classes.index(lbl)
            nonconformity.append(1.0 - float(bin_probs[idx, cls_idx]))
        n = len(nonconformity)
        q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - self.conformal_alpha)) / n))
        # Clamp upper quantile conservatively against single tiny-sample outlier
        self._conformal_qhat = min(0.75, float(np.quantile(nonconformity, q_level, method="higher")))

    def _predict_raw_batch(self, canon_texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        if not canon_texts:
            return (
                np.empty((0, 2), dtype=np.float64),
                np.empty((0, len(self._cat_classes)), dtype=np.float64),
            )
        X = self.vectorizer.transform(canon_texts)
        # Binary LogisticRegression in sklearn stores coef_ of shape (1, n_features)
        raw_bin = X @ self._bin_coef_t + self._bin_intercept
        p_pos = 1.0 / (1.0 + np.exp(-raw_bin.ravel()))
        if self._unsafe_idx == 1:
            bin_probs = np.column_stack([1.0 - p_pos, p_pos])
        else:
            bin_probs = np.column_stack([p_pos, 1.0 - p_pos])

        cat_logits = X @ self._cat_coef_t + self._cat_intercept
        cat_probs = softmax(cat_logits, axis=1)
        return bin_probs, cat_probs

    def _to_prediction(self, b_prob: np.ndarray, c_prob: np.ndarray) -> SemanticPrediction:
        safe_prob = float(b_prob[1 - self._unsafe_idx])
        viol_prob = float(b_prob[self._unsafe_idx])

        top_cat_idx = int(np.argmax(c_prob))
        top_cat = self._cat_classes[top_cat_idx]
        top_cat_prob = float(c_prob[top_cat_idx]) * viol_prob

        conformal_set: list[str] = []
        if (1.0 - safe_prob) <= self._conformal_qhat:
            conformal_set.append(SAFE_LABEL)
        if (1.0 - viol_prob) <= self._conformal_qhat:
            conformal_set.append(top_cat)
        if not conformal_set:
            conformal_set = [SAFE_LABEL if safe_prob >= viol_prob else top_cat]

        is_ambiguous = len(conformal_set) > 1
        pred_label = SAFE_LABEL if safe_prob >= viol_prob else top_cat

        return SemanticPrediction(
            predicted_label=pred_label,
            violation_probability=viol_prob,
            top_category=top_cat,
            top_category_probability=top_cat_prob,
            conformal_set=conformal_set,
            is_ambiguous=is_ambiguous,
        )

    def score_batch(self, canon_texts: list[str]) -> list[SemanticPrediction]:
        bin_probs, cat_probs = self._predict_raw_batch(canon_texts)
        return [self._to_prediction(bin_probs[i], cat_probs[i]) for i in range(bin_probs.shape[0])]

    def score_text(self, canon_text: str) -> SemanticPrediction:
        return self.score_batch([canon_text])[0]
