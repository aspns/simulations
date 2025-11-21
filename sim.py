"""
ai_threat_pipeline.py
Synthetic login simulator + ML threat detector + response engine.
Requires: scikit-learn>=1.0, numpy>=1.23, joblib>=1.2
"""
from __future__ import annotations

import math
import random
import sys
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Iterable, List, Tuple

try:
    import joblib  # type: ignore
except ImportError:
    joblib = None  # type: ignore
    import pickle

import numpy as np

try:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import classification_report
    from sklearn.model_selection import train_test_split

    SKLEARN_AVAILABLE = True
except ImportError:
    GradientBoostingClassifier = None  # type: ignore
    classification_report = None  # type: ignore
    train_test_split = None  # type: ignore
    SKLEARN_AVAILABLE = False

try:
    import tkinter as tk
    from tkinter import messagebox, ttk
    from tkinter.scrolledtext import ScrolledText

    TK_AVAILABLE = True
except ImportError:
    tk = None  # type: ignore
    messagebox = None  # type: ignore
    ttk = None  # type: ignore
    ScrolledText = None  # type: ignore
    TK_AVAILABLE = False


@dataclass
class LoginEvent:
    login_id: str
    user_id: str
    source_ip: str
    device: str
    geo: str
    local_hour: int
    failed_attempts: int
    is_vpn: bool
    is_malicious: int  # ground truth for training


class LoginSimulator:
    GEO = ("US", "EU", "APAC", "SA", "AF")
    DEVICES = ("web", "ios", "android", "desktop")
    HIGH_RISK_IPS = {f"10.0.0.{i}" for i in range(1, 6)}

    def __init__(self, base_time: datetime | None = None) -> None:
        self.base_time = base_time or datetime.utcnow()

    def _random_ip(self) -> str:
        return ".".join(str(random.randint(1, 255)) for _ in range(4))

    def generate(self, n: int, threat_ratio: float = 0.2) -> List[LoginEvent]:
        events: List[LoginEvent] = []
        for _ in range(n):
            is_threat = random.random() < threat_ratio
            geo = random.choice(self.GEO)
            hour = random.randint(0, 23)
            failed = random.randint(0, 5)
            if is_threat:
                geo = random.choice(("RU", "CN", "IR"))
                hour = random.choice((1, 2, 3))
                failed = random.randint(3, 10)
            ip = random.choice(tuple(self.HIGH_RISK_IPS)) if is_threat and random.random() < 0.5 else self._random_ip()
            device = random.choice(self.DEVICES)
            event = LoginEvent(
                login_id=str(uuid.uuid4()),
                user_id=f"user-{random.randint(1, 500)}",
                source_ip=ip,
                device=device,
                geo=geo,
                local_hour=hour,
                failed_attempts=failed,
                is_vpn=is_threat and random.random() < 0.7,
                is_malicious=int(is_threat),
            )
            events.append(event)
        return events


class FeatureBuilder:
    GEO_BUCKET = {geo: idx for idx, geo in enumerate(("US", "EU", "APAC", "SA", "AF"))}

    def transform(self, events: Iterable[LoginEvent]) -> Tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for ev in events:
            geo_idx = self.GEO_BUCKET.get(ev.geo, len(self.GEO_BUCKET))
            risk_ip = 1 if ev.source_ip.startswith("10.0.0.") else 0
            vpn = int(ev.is_vpn)
            circadian = abs(ev.local_hour - 12) / 12  # 0 near noon, 1 near midnight
            X.append(
                [geo_idx, self.DEVICE_HASH(ev.device), ev.failed_attempts, risk_ip, vpn, circadian]
            )
            y.append(ev.is_malicious)
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int16)

    @staticmethod
    def DEVICE_HASH(device: str) -> int:
        return hash(device) % 10  # simple bucket


class ThreatModel:
    def __init__(self) -> None:
        if SKLEARN_AVAILABLE:
            self.backend = "sklearn"
            self.model = GradientBoostingClassifier()
        else:
            self.backend = "numpy"
            self.model = None
            self.weights: np.ndarray | None = None
            self.bias: float = 0.0
            self.lr = 0.1
            self.epochs = 400

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        if self.backend == "sklearn":
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )
            self.model.fit(X_train, y_train)
            preds = self.model.predict(X_val)
            if classification_report is not None:
                print(classification_report(y_val, preds, target_names=("benign", "threat")))
        else:
            self._train_numpy(X, y)

    def _train_numpy(self, X: np.ndarray, y: np.ndarray) -> None:
        rng = np.random.default_rng(42)
        idx = rng.permutation(len(X))
        X_shuffled = X[idx]
        y_shuffled = y[idx]
        split = max(1, int(len(X_shuffled) * 0.7))
        X_train = X_shuffled[:split]
        y_train = y_shuffled[:split]
        X_val = X_shuffled[split:]
        y_val = y_shuffled[split:] if len(y_shuffled[split:]) else y_shuffled[:split]
        X_val = X_val if len(X_val) else X_train

        self.weights = np.zeros(X_train.shape[1], dtype=np.float32)
        self.bias = 0.0

        for _ in range(self.epochs):
            logits = X_train @ self.weights + self.bias
            preds = 1.0 / (1.0 + np.exp(-logits))
            error = preds - y_train
            grad_w = (X_train.T @ error) / len(X_train)
            grad_b = float(np.mean(error))
            self.weights -= self.lr * grad_w
            self.bias -= self.lr * grad_b

        val_logits = X_val @ self.weights + self.bias
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))
        val_preds = (val_probs >= 0.5).astype(int)
        accuracy = float((val_preds == y_val[: len(val_preds)]).mean())
        print(f"[numpy model] validation accuracy: {accuracy:.3f}")

    def score(self, features: np.ndarray) -> np.ndarray:
        if self.backend == "sklearn":
            prob = self.model.predict_proba(features)[:, 1]
            return prob
        if self.weights is None:
            raise RuntimeError("Model not trained")
        logits = features @ self.weights + self.bias
        return 1.0 / (1.0 + np.exp(-logits))

    def save(self, path: str) -> None:
        payload: dict
        if self.backend == "sklearn":
            payload = {"backend": "sklearn", "model": self.model}
        else:
            payload = {
                "backend": "numpy",
                "weights": None if self.weights is None else self.weights.tolist(),
                "bias": self.bias,
            }

        if joblib is not None:
            joblib.dump(payload, path)
        else:
            with open(path, "wb") as fh:
                pickle.dump(payload, fh)

    def load(self, path: str) -> None:
        if joblib is not None:
            payload = joblib.load(path)
        else:
            with open(path, "rb") as fh:
                payload = pickle.load(fh)

        backend = payload.get("backend")
        if backend == "sklearn":
            if not SKLEARN_AVAILABLE:
                raise RuntimeError("Saved model requires scikit-learn runtime.")
            self.backend = "sklearn"
            self.model = payload["model"]
        elif backend == "numpy":
            self.backend = "numpy"
            weights = payload.get("weights")
            self.weights = None if weights is None else np.array(weights, dtype=np.float32)
            self.bias = float(payload.get("bias", 0.0))
        else:
            raise ValueError("Unrecognized model payload")


class ResponseEngine:
    def __init__(self, high_threshold: float = 0.8, medium_threshold: float = 0.5) -> None:
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold

    def respond(self, events: List[LoginEvent], scores: np.ndarray) -> List[dict]:
        actions = []
        for ev, score in zip(events, scores):
            action = self._decide_action(score)
            actions.append({"login_id": ev.login_id, "user_id": ev.user_id, "score": round(float(score), 3), "action": action})
        return actions

    def _decide_action(self, score: float) -> str:
        if score >= self.high_threshold:
            return "block_and_reset_password"
        if score >= self.medium_threshold:
            return "step_up_auth"
        return "allow"


class ThreatApp:
    """Small Tkinter front-end that wraps the simulator/model pipeline."""

    def __init__(self, master: "tk.Tk") -> None:
        self.master = master
        self.master.title("AI Threat Response Simulator")

        self.simulator = LoginSimulator()
        self.feature_builder = FeatureBuilder()
        self.model = None  # type: ignore
        self.responder = ResponseEngine()
        self.dataset: List[LoginEvent] = []

        self.dataset_size_var = tk.StringVar(value="1500")
        self.threat_ratio_var = tk.StringVar(value="0.25")
        self.sample_size_var = tk.StringVar(value="5")
        self.status_var = tk.StringVar(value="Idle")

        self._build_widgets()

    def _build_widgets(self) -> None:
        root = self.master
        root.columnconfigure(0, weight=1)

        training_frame = ttk.LabelFrame(root, text="Training")
        training_frame.grid(row=0, column=0, padx=10, pady=5, sticky="ew")
        training_frame.columnconfigure(1, weight=1)

        ttk.Label(training_frame, text="Dataset size").grid(row=0, column=0, sticky="w", padx=5, pady=2)
        ttk.Entry(training_frame, textvariable=self.dataset_size_var, width=10).grid(
            row=0, column=1, sticky="w", padx=5, pady=2
        )
        ttk.Label(training_frame, text="Threat ratio (0-1)").grid(row=1, column=0, sticky="w", padx=5, pady=2)
        ttk.Entry(training_frame, textvariable=self.threat_ratio_var, width=10).grid(
            row=1, column=1, sticky="w", padx=5, pady=2
        )
        ttk.Button(training_frame, text="Generate & Train", command=self.train_model).grid(
            row=0, column=2, rowspan=2, padx=5, pady=2
        )

        scoring_frame = ttk.LabelFrame(root, text="Live Scoring")
        scoring_frame.grid(row=1, column=0, padx=10, pady=5, sticky="ew")
        scoring_frame.columnconfigure(1, weight=1)

        ttk.Label(scoring_frame, text="Sample size").grid(row=0, column=0, sticky="w", padx=5, pady=2)
        ttk.Entry(scoring_frame, textvariable=self.sample_size_var, width=10).grid(
            row=0, column=1, sticky="w", padx=5, pady=2
        )
        ttk.Button(scoring_frame, text="Score New Sample", command=self.score_sample).grid(
            row=0, column=2, padx=5, pady=2
        )

        ttk.Button(scoring_frame, text="Clear Log", command=self.clear_log).grid(
            row=0, column=3, padx=5, pady=2
        )

        log_frame = ttk.LabelFrame(root, text="Activity Log")
        log_frame.grid(row=2, column=0, padx=10, pady=5, sticky="nsew")
        root.rowconfigure(2, weight=1)

        self.log_area = ScrolledText(log_frame, height=20, state="disabled", wrap="word")
        self.log_area.pack(fill="both", expand=True, padx=5, pady=5)

        status_bar = ttk.Label(root, textvariable=self.status_var, relief="sunken", anchor="w")
        status_bar.grid(row=3, column=0, padx=10, pady=(0, 10), sticky="ew")

    def train_model(self) -> None:
        try:
            sample_count = max(10, int(float(self.dataset_size_var.get())))
            threat_ratio = min(0.95, max(0.0, float(self.threat_ratio_var.get())))
        except ValueError:
            messagebox.showerror("Invalid Input", "Dataset size and threat ratio must be numeric.")
            return

        self._log(f"Generating {sample_count} events (threat ratio {threat_ratio:.2f})...")
        self.dataset = self.simulator.generate(sample_count, threat_ratio)
        X, y = self.feature_builder.transform(self.dataset)
        self.model = ThreatModel()

        try:
            self.model.train(X, y)
        except Exception as exc:  # noqa: BLE001 - surface training issues in UI
            messagebox.showerror("Training Failed", str(exc))
            self._log(f"Training failed: {exc}")
            return

        backend = getattr(self.model, "backend", "unknown")
        self.status_var.set(f"Model trained with backend '{backend}'")
        self._log(f"Training complete using backend '{backend}'.")

    def score_sample(self) -> None:
        if self.model is None:
            messagebox.showwarning("Model Not Ready", "Train the model before scoring.")
            return

        try:
            sample_size = max(1, int(float(self.sample_size_var.get())))
        except ValueError:
            messagebox.showerror("Invalid Input", "Sample size must be numeric.")
            return

        sample_events = self.simulator.generate(sample_size, float(self.threat_ratio_var.get() or 0.25))
        features, _ = self.feature_builder.transform(sample_events)

        try:
            scores = self.model.score(features)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Scoring Failed", str(exc))
            self._log(f"Scoring failed: {exc}")
            return

        decisions = self.responder.respond(sample_events, scores)
        self._log("--- Live Decisions ---")
        for event, decision in zip(sample_events, decisions):
            line = (
                f"{decision['action'].upper():>20} | user={event.user_id:<8} geo={event.geo:<5} "
                f"device={event.device:<8} score={decision['score']:.3f}"
            )
            self._log(line)
        self.status_var.set(f"Evaluated {sample_size} events")

    def clear_log(self) -> None:
        self.log_area.configure(state="normal")
        self.log_area.delete("1.0", tk.END)
        self.log_area.configure(state="disabled")
        self.status_var.set("Log cleared")

    def _log(self, message: str) -> None:
        self.log_area.configure(state="normal")
        self.log_area.insert(tk.END, f"{datetime.utcnow():%H:%M:%S} | {message}\n")
        self.log_area.configure(state="disabled")
        self.log_area.see(tk.END)


def run_pipeline() -> None:
    simulator = LoginSimulator()
    events = simulator.generate(1500, threat_ratio=0.25)

    fb = FeatureBuilder()
    X, y = fb.transform(events)

    model = ThreatModel()
    model.train(X, y)

    live_sample = simulator.generate(5)
    live_features, _ = fb.transform(live_sample)
    scores = model.score(live_features)

    responder = ResponseEngine()
    decisions = responder.respond(live_sample, scores)

    print("\n--- Response Preview ---")
    for decision, event in zip(decisions, live_sample):
        print(decision, "source", asdict(event))


def run_gui() -> None:
    if not TK_AVAILABLE:
        raise RuntimeError("Tkinter is not available in this environment.")
    root = tk.Tk()
    ThreatApp(root)
    root.mainloop()


def main() -> None:
    if "--cli" in sys.argv:
        run_pipeline()
    elif TK_AVAILABLE:
        run_gui()
    else:
        print("Tkinter unavailable; falling back to console pipeline.")
        run_pipeline()


if __name__ == "__main__":
    main()
