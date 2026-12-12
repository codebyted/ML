"""
main.py
=======
Network Intrusion Detection System (NIDS) — Backend / ML Engine

Supports: NSL-KDD (.txt, .arff), CICIDS2017 (.csv), any labeled CSV
Works from: Streamlit UI (app.py) OR the command line.

CLI usage:
    python main.py --dataset NSL_TXT
    python main.py --dataset NSL_ARFF
    python main.py --dataset CICIDS2017
    python main.py --dataset CUSTOM_CSV --custom-path path/to/data.csv --label-col label

Design notes
------------
* Zero UI code here — all functions return data/figures, never call plt.show()
* Every artifact needed for inference is bundled together so loading is atomic
* Training runs are versioned and logged to training_logs/
* Prediction accepts CSV, TXT (NSL-KDD), and ARFF files — not just CSV
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import glob
import json
import os
import tempfile
import warnings
from pathlib import Path
from typing import Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.io import arff as scipy_arff
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score, matthews_corrcoef,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

PROJECT_ROOT       = Path(__file__).resolve().parent
DEFAULT_DATA_DIR   = PROJECT_ROOT / "DATA"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
TRAINING_LOGS_DIR  = PROJECT_ROOT / "training_logs"

for _d in (DEFAULT_ARTIFACT_DIR, TRAINING_LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DATASET_TYPES = ["NSL_TXT", "NSL_TXT_20PCT", "NSL_ARFF", "CICIDS2017", "CUSTOM_CSV"]

NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

# ---------------------------------------------------------------------------
# Attack knowledge base — maps raw label strings → user-friendly interpretation
# ---------------------------------------------------------------------------
ATTACK_KNOWLEDGE = {
    # NSL-KDD
    "normal":            {"family": "Normal",        "severity": "none",     "desc": "Legitimate network traffic — no threat detected."},
    "benign":            {"family": "Normal",        "severity": "none",     "desc": "Legitimate network traffic — no threat detected."},
    "neptune":           {"family": "DoS",           "severity": "high",     "desc": "SYN flood — overwhelms a server by sending many half-open connections, making it unreachable for real users."},
    "smurf":             {"family": "DoS",           "severity": "high",     "desc": "ICMP amplification flood — uses broadcast to bombard the victim with traffic."},
    "pod":               {"family": "DoS",           "severity": "medium",   "desc": "Ping of Death — oversized ICMP packet crashes or freezes the target."},
    "teardrop":          {"family": "DoS",           "severity": "medium",   "desc": "Fragmented IP packet overlap causes the target OS to crash when reassembling."},
    "land":              {"family": "DoS",           "severity": "medium",   "desc": "Packet with same source/destination IP causes an infinite loop on the target."},
    "back":              {"family": "DoS",           "severity": "medium",   "desc": "Apache web server DoS via malformed URL, exhausting server resources."},
    "apache2":           {"family": "DoS",           "severity": "medium",   "desc": "HTTP flood targeting Apache, causing legitimate requests to be denied."},
    "mailbomb":          {"family": "DoS",           "severity": "medium",   "desc": "Floods a mail server with messages, making it unavailable."},
    "ipsweep":           {"family": "Probe",         "severity": "medium",   "desc": "IP sweep — scans a range of IPs to find which hosts are alive (reconnaissance)."},
    "portsweep":         {"family": "Probe",         "severity": "medium",   "desc": "Port sweep — checks many ports on one host to discover open services."},
    "satan":             {"family": "Probe",         "severity": "medium",   "desc": "Automated vulnerability scanner — probes for known weaknesses."},
    "nmap":              {"family": "Probe",         "severity": "low",      "desc": "Network mapping tool used by attackers to understand network topology before an attack."},
    "saint":             {"family": "Probe",         "severity": "medium",   "desc": "Automated security scanner probing for exploitable vulnerabilities."},
    "mscan":             {"family": "Probe",         "severity": "low",      "desc": "Mass scanner — probes many hosts quickly looking for vulnerable services."},
    "imap":              {"family": "R2L",           "severity": "high",     "desc": "Exploits IMAP buffer overflow to gain unauthorized access to mail server."},
    "ftp_write":         {"family": "R2L",           "severity": "high",     "desc": "Uses anonymous FTP to write files to the target — unauthorized file placement."},
    "guess_passwd":      {"family": "R2L",           "severity": "high",     "desc": "Password guessing / brute-force attack against login services."},
    "warezclient":       {"family": "R2L",           "severity": "medium",   "desc": "Client downloading illegally distributed software via FTP."},
    "warezmaster":       {"family": "R2L",           "severity": "high",     "desc": "Server hosting illegally distributed software — a serious policy and legal violation."},
    "spy":               {"family": "R2L",           "severity": "high",     "desc": "Unauthorized access to gather sensitive information from the host."},
    "phf":               {"family": "R2L",           "severity": "high",     "desc": "Old CGI exploit — executes arbitrary commands on a web server."},
    "multihop":          {"family": "R2L",           "severity": "high",     "desc": "Attacker uses a compromised host as a stepping stone to attack other systems."},
    "buffer_overflow":   {"family": "U2R",           "severity": "critical", "desc": "Writes beyond a buffer to overwrite memory and execute arbitrary code with root privileges."},
    "rootkit":           {"family": "U2R",           "severity": "critical", "desc": "Installs software to hide attacker presence and maintain persistent root access."},
    "loadmodule":        {"family": "U2R",           "severity": "critical", "desc": "Loads a rogue kernel module to gain root-level system control."},
    "perl":              {"family": "U2R",           "severity": "critical", "desc": "Exploits Perl suid vulnerability to escalate privileges to root."},
    "sqlattack":         {"family": "U2R",           "severity": "critical", "desc": "SQL injection enabling command execution and privilege escalation."},
    "xterm":             {"family": "U2R",           "severity": "critical", "desc": "Exploits an X-terminal vulnerability to spawn a root shell."},
    # CICIDS2017
    "ddos":                         {"family": "DDoS",        "severity": "high",     "desc": "Distributed Denial of Service — thousands of bots flood the target simultaneously."},
    "portscan":                     {"family": "Probe",       "severity": "low",      "desc": "Systematically checks ports to identify running services (reconnaissance)."},
    "bot":                          {"family": "Botnet",      "severity": "high",     "desc": "Host is likely infected and participating in a bot network under attacker control."},
    "infiltration":                 {"family": "Infiltration","severity": "critical", "desc": "Attacker has breached the network perimeter and is moving laterally inside."},
    "web attack – brute force":     {"family": "Web Attack",  "severity": "high",     "desc": "Automated attempts to guess web login credentials."},
    "web attack – xss":             {"family": "Web Attack",  "severity": "high",     "desc": "Cross-site scripting — injects malicious scripts into web pages viewed by other users."},
    "web attack – sql injection":   {"family": "Web Attack",  "severity": "critical", "desc": "Injects SQL code into web inputs to read, modify, or delete database contents."},
    "ftp-patator":                  {"family": "Brute Force", "severity": "high",     "desc": "Automated FTP password brute-force."},
    "ssh-patator":                  {"family": "Brute Force", "severity": "high",     "desc": "Automated SSH password brute-force — if successful, attacker gets shell access."},
    "dos hulk":                     {"family": "DoS",         "severity": "high",     "desc": "HTTP flood that bypasses caching layers to exhaust web server resources."},
    "dos goldeneye":                {"family": "DoS",         "severity": "high",     "desc": "Keeps many HTTP connections open to exhaust server connection limits."},
    "dos slowloris":                {"family": "DoS",         "severity": "medium",   "desc": "Sends partial HTTP headers slowly, tying up server threads."},
    "dos slowhttptest":             {"family": "DoS",         "severity": "medium",   "desc": "Slow HTTP body/header attack — occupies server workers indefinitely."},
    "heartbleed":                   {"family": "Exploit",     "severity": "critical", "desc": "OpenSSL vulnerability — leaks server memory, potentially exposing private keys and passwords."},
}

SEVERITY_COLORS = {
    "none":     "#2ecc71",
    "low":      "#3498db",
    "medium":   "#f39c12",
    "high":     "#e74c3c",
    "critical": "#8e44ad",
}

FAMILY_DESCRIPTIONS = {
    "Normal":       "Legitimate network traffic.",
    "DoS":          "Denial of Service — tries to make a system or service unavailable.",
    "DDoS":         "Distributed DoS — same as DoS but from many sources simultaneously.",
    "Probe":        "Reconnaissance — scans the network to find targets before attacking.",
    "R2L":          "Remote-to-Local — unauthorized access from a remote machine.",
    "U2R":          "User-to-Root — privilege escalation; a local user gaining admin/root.",
    "Brute Force":  "Repeated login attempts to guess passwords.",
    "Web Attack":   "Exploits web application vulnerabilities (XSS, SQLi, etc.).",
    "Botnet":       "Compromised host controlled by an attacker as part of a bot army.",
    "Infiltration": "Attacker has already breached the network perimeter.",
    "Exploit":      "Exploits a known software vulnerability to gain access or data.",
    "Unknown":      "Attack pattern not in the known threat database — treat with caution.",
}


UNKNOWN_ATTACK = {"family": "Unknown", "severity": "high",
                  "desc": "Unrecognized attack pattern. Treat as high severity until confirmed safe."}


def _label_key(label) -> str:
    """Lowercase letters and digits only: "Web Attack \x96 Brute Force" -> "webattackbruteforce".

    CICIDS2017 labels use an en dash that often arrives garbled (cp1252 vs
    UTF-8), and NSL-KDD/KDD99 labels can end with a dot ("normal.").
    """
    return "".join(ch for ch in str(label).lower() if ch.isalnum())


_KNOWLEDGE_BY_KEY = {_label_key(k): v for k, v in ATTACK_KNOWLEDGE.items()}


def get_attack_info(raw_label: str) -> dict:
    """Return human-readable attack info for a raw label string."""
    key = _label_key(raw_label)
    if not key:
        # No label to look up. (An empty key used to match the first entry,
        # "normal", so attacks were described as legitimate traffic.)
        return UNKNOWN_ATTACK
    if key in _KNOWLEDGE_BY_KEY:
        return _KNOWLEDGE_BY_KEY[key]
    # Partial match (e.g. "DoS Hulk (variant)" contains "dos hulk")
    for pattern, info in _KNOWLEDGE_BY_KEY.items():
        if pattern in key or (len(key) >= 3 and key in pattern):
            return info
    return UNKNOWN_ATTACK


def risk_level_from_proba(prob: float, threshold: float = 0.5) -> str:
    """Map attack probability → LOW / MEDIUM / HIGH / CRITICAL risk label."""
    if prob < threshold * 0.5:
        return "LOW"
    elif prob < threshold:
        return "MEDIUM"
    elif prob < threshold + 0.25:
        return "HIGH"
    return "CRITICAL"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def build_config(data_dir: os.PathLike = DEFAULT_DATA_DIR) -> dict:
    """
    Build dataset path config relative to data_dir.

    Folder layout (drop files into any matching sub-folder):
        DATA/
          NSL-KDD/   → .txt and .arff files
          CICIDS2017/ → daily .csv files
          CUSTOM/    → any labeled .csv, .txt, or .arff file

    To add a new dataset family: drop files in DATA/CUSTOM/ (or a new sub-folder)
    and select CUSTOM_CSV with the appropriate label column.
    """
    data_dir = Path(data_dir)
    return {
        "NSL_TXT":       {"train_file": data_dir / "NSL-KDD" / "KDDTrain+.txt",
                          "test_file":  data_dir / "NSL-KDD" / "KDDTest+.txt"},
        "NSL_TXT_20PCT": {"train_file": data_dir / "NSL-KDD" / "KDDTrain+_20Percent.txt",
                          "test_file":  data_dir / "NSL-KDD" / "KDDTest-21.txt"},
        "NSL_ARFF":      {"train_file": data_dir / "NSL-KDD" / "KDDTrain+.arff",
                          "test_file":  data_dir / "NSL-KDD" / "KDDTest+.arff"},
        "CICIDS2017":    {"csv_folder": data_dir / "CICIDS2017"},
        "CUSTOM_CSV":    {"csv_folder": data_dir / "CUSTOM"},
    }


# ---------------------------------------------------------------------------
# Data loading — one function per format
# ---------------------------------------------------------------------------
def _load_nsl_txt(train_file: Path, test_file: Path):
    for f in (train_file, test_file):
        if not Path(f).exists():
            raise FileNotFoundError(f"NSL-KDD file not found: {f}")
    train_df = pd.read_csv(train_file, header=None, names=NSL_KDD_COLUMNS)
    test_df  = pd.read_csv(test_file,  header=None, names=NSL_KDD_COLUMNS)
    for df in (train_df, test_df):
        df.drop(columns=["difficulty"], errors="ignore", inplace=True)
    return train_df, test_df


def _load_nsl_arff(train_file: Path, test_file: Path):
    for f in (train_file, test_file):
        if not Path(f).exists():
            raise FileNotFoundError(f"NSL-KDD ARFF file not found: {f}")

    def _read(path):
        data, _ = scipy_arff.loadarff(str(path))
        df = pd.DataFrame(data)
        for col in df.select_dtypes([object]).columns:
            df[col] = df[col].apply(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x)
        for cand in ("class", "Class", "label", "target"):
            if cand in df.columns:
                df = df.rename(columns={cand: "label"})
                break
        df.drop(columns=["difficulty"], errors="ignore", inplace=True)
        return df

    return _read(train_file), _read(test_file)


def _load_cicids2017(csv_folder: Path, chunk_size: int = 100_000):
    csv_folder = Path(csv_folder)
    if not csv_folder.is_dir():
        raise FileNotFoundError(f"CICIDS2017 folder not found: {csv_folder}")
    csv_files = sorted(glob.glob(str(csv_folder / "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files in {csv_folder}")
    frames = []
    for f in csv_files:
        for chunk in pd.read_csv(f, chunksize=chunk_size, low_memory=False):
            chunk.columns = [c.strip() for c in chunk.columns]
            frames.append(chunk)
    df = pd.concat(frames, ignore_index=True)
    if "Label" in df.columns and "label" not in df.columns:
        df = df.rename(columns={"Label": "label"})
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=num_cols, how="any").reset_index(drop=True)
    return df, None


def _load_custom_csv(path_or_folder: Path, label_col: str = "label"):
    path = Path(path_or_folder)
    if path.is_dir():
        files = sorted(glob.glob(str(path / "*.csv")))
        if not files:
            raise FileNotFoundError(f"No CSV files in {path}")
        df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    elif path.suffix.lower() in (".txt", ""):
        # Try as NSL-KDD style headerless txt
        df = pd.read_csv(path, header=None)
        if df.shape[1] == len(NSL_KDD_COLUMNS):
            df.columns = NSL_KDD_COLUMNS
            df.drop(columns=["difficulty"], errors="ignore", inplace=True)
            label_col = "label"
        elif df.shape[1] == len(NSL_KDD_COLUMNS) - 1:
            df.columns = NSL_KDD_COLUMNS[:-1]
            label_col = "label"
    elif path.suffix.lower() == ".arff":
        data, _ = scipy_arff.loadarff(str(path))
        df = pd.DataFrame(data)
        for col in df.select_dtypes([object]).columns:
            df[col] = df[col].apply(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x)
        for cand in ("class", "Class", "label", "target"):
            if cand in df.columns:
                df = df.rename(columns={cand: "label"})
                label_col = "label"
                break
        df.drop(columns=["difficulty"], errors="ignore", inplace=True)
    else:
        df = pd.read_csv(path, low_memory=False)

    df.columns = [c.strip() for c in df.columns]
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found. Available: {list(df.columns)}")
    if label_col != "label":
        df = df.rename(columns={label_col: "label"})
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=num_cols, how="any").reset_index(drop=True)
    return df, None


def load_dataframe_from_bytes(
    file_bytes: bytes, filename: str, label_col: str = "label"
) -> pd.DataFrame:
    """
    Load any supported file format (csv / txt / arff) from raw bytes.
    Used by the Streamlit uploader for both training data and prediction data.
    Returns a plain DataFrame (may or may not have a label column).
    """
    suffix = Path(filename).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)

    try:
        if suffix == ".arff":
            data, _ = scipy_arff.loadarff(str(tmp_path))
            df = pd.DataFrame(data)
            for col in df.select_dtypes([object]).columns:
                df[col] = df[col].apply(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x)
            for cand in ("class", "Class", "label", "target"):
                if cand in df.columns:
                    df = df.rename(columns={cand: "label"})
                    break
            df.drop(columns=["difficulty"], errors="ignore", inplace=True)

        elif suffix == ".txt" or (suffix == ".csv" and _looks_like_nsl(file_bytes)):
            df = pd.read_csv(tmp_path, header=None)
            if df.shape[1] == len(NSL_KDD_COLUMNS):
                df.columns = NSL_KDD_COLUMNS
                df.drop(columns=["difficulty"], errors="ignore", inplace=True)
            elif df.shape[1] == len(NSL_KDD_COLUMNS) - 1:
                df.columns = NSL_KDD_COLUMNS[:-1]
            else:
                # Unknown txt — try generic
                df = pd.read_csv(tmp_path, low_memory=False)
        else:
            df = pd.read_csv(tmp_path, low_memory=False)

        df.columns = [str(c).strip() for c in df.columns]
        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
        return df
    finally:
        tmp_path.unlink(missing_ok=True)


def _looks_like_nsl(file_bytes: bytes) -> bool:
    """Heuristic: first row has ~42 comma-separated values → likely NSL-KDD."""
    try:
        first_line = file_bytes.decode("utf-8", errors="replace").split("\n")[0]
        return len(first_line.split(",")) in (len(NSL_KDD_COLUMNS), len(NSL_KDD_COLUMNS) - 1)
    except Exception:
        return False


def load_dataset(
    dataset_type: str, config: dict,
    custom_path=None, custom_label_col: str = "label",
):
    if dataset_type not in DATASET_TYPES:
        raise ValueError(f"Unknown dataset_type '{dataset_type}'")
    cfg = config[dataset_type]
    if dataset_type in ("NSL_TXT", "NSL_TXT_20PCT"):
        return _load_nsl_txt(cfg["train_file"], cfg["test_file"])
    if dataset_type == "NSL_ARFF":
        return _load_nsl_arff(cfg["train_file"], cfg["test_file"])
    if dataset_type == "CICIDS2017":
        return _load_cicids2017(cfg["csv_folder"])
    if dataset_type == "CUSTOM_CSV":
        return _load_custom_csv(custom_path or cfg["csv_folder"], label_col=custom_label_col)
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------
# Text columns are "object" in pandas 2 and "str" in pandas 3; include both,
# plus "category", so categorical features are never dropped silently.
CATEGORICAL_DTYPES = ["object", "string", "category"]


def eda_summary(df: pd.DataFrame, label_col: str = "label") -> dict:
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    return {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "dtype_counts": {str(k): int(v) for k, v in df.dtypes.value_counts().items()},
        "missing_values": {str(k): int(v) for k, v in missing.head(15).items()},
        "n_duplicate_rows": int(df.duplicated().sum()),
        "target_distribution": ({str(k): int(v) for k, v in df[label_col].value_counts().items()}
                                if label_col in df.columns else {}),
        "memory_mb": float(df.memory_usage(deep=True).sum() / 1024 ** 2),
        "categorical_features": df.select_dtypes(include=CATEGORICAL_DTYPES).columns.tolist(),
        "numeric_feature_count": int(len(df.select_dtypes(include=[np.number]).columns)),
    }


def plot_correlation_heatmap(df: pd.DataFrame, max_features: int = 40) -> plt.Figure:
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] > max_features:
        numeric_df = numeric_df[numeric_df.var().sort_values(ascending=False).head(max_features).index]
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", center=0, linewidths=0.1,
                cbar_kws={"shrink": 0.6}, ax=ax)
    ax.set_title("Correlation Heatmap — Numeric Features")
    fig.tight_layout()
    return fig


def plot_target_distribution(df: pd.DataFrame, label_col: str = "label") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(x=label_col, data=df, hue=label_col, palette="Set2", legend=False, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Normal (0)", "Attack (1)"])
    ax.set_title("Traffic Class Distribution")
    ax.set_ylabel("Record Count")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Target engineering
# ---------------------------------------------------------------------------
def engineer_binary_target(
    df: pd.DataFrame, dataset_type: str, label_col: str = "label",
    normal_values: Optional[list] = None,
) -> pd.DataFrame:
    df = df.copy()
    df["raw_label"] = df[label_col].astype(str).str.strip()
    df[label_col]   = df["raw_label"]

    if dataset_type in ("NSL_TXT", "NSL_TXT_20PCT", "NSL_ARFF"):
        df[label_col] = df[label_col].apply(lambda x: 0 if x.lower() == "normal" else 1)
    elif dataset_type == "CICIDS2017":
        df[label_col] = df[label_col].apply(lambda x: 0 if x.upper() == "BENIGN" else 1)
    elif dataset_type == "CUSTOM_CSV":
        normal_set = {v.strip().lower() for v in (normal_values or ["normal", "benign"])}
        df[label_col] = df[label_col].apply(lambda x: 0 if x.lower() in normal_set else 1)
    else:
        raise ValueError(f"Unknown dataset_type: {dataset_type}")

    df[label_col] = df[label_col].astype(int)
    return df


# ---------------------------------------------------------------------------
# Train/test split (leakage-safe)
# ---------------------------------------------------------------------------
def split_data(train_df, test_df, test_size=0.25, random_state=RANDOM_SEED, label_col="label"):
    if test_df is not None:
        cols = [c for c in train_df.columns if c not in (label_col, "raw_label")]
        X_tr = train_df[cols].reset_index(drop=True)
        y_tr = train_df[label_col].reset_index(drop=True)
        X_te = test_df[cols].reset_index(drop=True)
        y_te = test_df[label_col].reset_index(drop=True)
        note = "Using official predefined NSL-KDD train/test split."
    else:
        cols = [c for c in train_df.columns if c not in (label_col, "raw_label")]
        X = train_df[cols].reset_index(drop=True)
        y = train_df[label_col].reset_index(drop=True)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        note = f"Stratified random split — {int((1-test_size)*100)}% train / {int(test_size*100)}% test."
    return X_tr, X_te, y_tr, y_te, note


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    cat_cols = X_train.select_dtypes(include=CATEGORICAL_DTYPES).columns.tolist()
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ], remainder="drop")


def fit_transform_preprocessor(preprocessor, X_train, X_test):
    X_tr_enc = preprocessor.fit_transform(X_train)
    X_te_enc = preprocessor.transform(X_test)
    if hasattr(X_tr_enc, "toarray"):
        X_tr_enc = X_tr_enc.toarray()
        X_te_enc = X_te_enc.toarray()
    names = list(preprocessor.get_feature_names_out())
    return X_tr_enc, X_te_enc, names


# ---------------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------------
def select_features_variance_threshold(X_tr, X_te, feature_names, threshold=0.0):
    sel = VarianceThreshold(threshold=threshold)
    X_tr_s = sel.fit_transform(X_tr)
    X_te_s = sel.transform(X_te)
    names = np.array(feature_names)[sel.get_support()]
    return X_tr_s, X_te_s, names


def select_features_random_forest(X_tr, y_tr, X_te, feature_names, top_k=20):
    rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED,
                                n_jobs=-1, class_weight="balanced")
    rf.fit(X_tr, y_tr)
    imp = pd.DataFrame({"feature": feature_names, "importance": rf.feature_importances_}
                       ).sort_values("importance", ascending=False).reset_index(drop=True)
    top_k = min(top_k, len(feature_names))
    top_f = imp.head(top_k)["feature"].values
    idx = [list(feature_names).index(f) for f in top_f]
    return X_tr[:, idx], X_te[:, idx], top_f, imp


def plot_feature_importance(importances_df, top_n=20, title="Feature Importances") -> plt.Figure:
    top = importances_df.head(top_n)
    fig, ax = plt.subplots(figsize=(9, max(4, 0.35 * len(top))))
    sns.barplot(data=top, y="feature", x="importance", hue="feature",
                palette="viridis", legend=False, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Model training & tuning
# ---------------------------------------------------------------------------
DEFAULT_MODEL_PARAMS = dict(
    n_estimators=200, max_depth=None, min_samples_split=2,
    min_samples_leaf=1, class_weight="balanced",
    random_state=RANDOM_SEED, n_jobs=-1,
)


def train_model(X_train, y_train, model_params: Optional[dict] = None) -> RandomForestClassifier:
    params = {**DEFAULT_MODEL_PARAMS, **(model_params or {})}
    m = RandomForestClassifier(**params)
    m.fit(X_train, y_train)
    return m


def tune_model(X_train, y_train, param_grid=None, cv=3):
    param_grid = param_grid or {
        "n_estimators": [100, 200], "max_depth": [None, 20],
        "min_samples_split": [2, 5], "min_samples_leaf": [1, 2],
    }
    base = RandomForestClassifier(class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1)
    gs = GridSearchCV(base, param_grid, scoring="f1", cv=cv, n_jobs=-1, verbose=0)
    gs.fit(X_train, y_train)
    return gs.best_estimator_, gs.best_params_, gs.best_score_


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_model(model, X_test, y_test) -> dict:
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "Accuracy":                    accuracy_score(y_test, y_pred),
        "Precision":                   precision_score(y_test, y_pred, zero_division=0),
        "Recall":                      recall_score(y_test, y_pred, zero_division=0),
        "F1-score":                    f1_score(y_test, y_pred, zero_division=0),
        "Balanced Accuracy":           balanced_accuracy_score(y_test, y_pred),
        "Matthews Correlation Coeff.": matthews_corrcoef(y_test, y_pred),
    }
    if len(np.unique(y_test)) > 1:
        metrics["ROC AUC"] = roc_auc_score(y_test, y_proba)
    cm     = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred,
                                   target_names=["Normal", "Attack"], output_dict=True)
    return {"y_pred": y_pred, "y_proba": y_proba, "metrics": metrics,
            "confusion_matrix": cm, "classification_report": report}


def plot_confusion_matrix(cm: np.ndarray) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Attack"], yticklabels=["Normal", "Attack"], ax=ax)
    ax.set_xlabel("Predicted Label"); ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix"); fig.tight_layout()
    return fig


def plot_precision_recall_curve(y_test, y_proba) -> plt.Figure:
    p, r, _ = precision_recall_curve(y_test, y_proba)
    ap = average_precision_score(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(r, p, label=f"Average Precision = {ap:.4f}", color="#B85042")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve (Attack Class)")
    ax.legend(loc="lower left"); ax.grid(True); fig.tight_layout()
    return fig


def plot_roc_curve(y_test, y_proba) -> plt.Figure:
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}", color="#065A82")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve"); ax.legend(loc="lower right"); fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Persistence — artifacts + training run log
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class PipelineArtifacts:
    model: RandomForestClassifier
    preprocessor: ColumnTransformer
    selected_features: list
    encoded_feature_names: list
    feature_selection_method: str
    dataset_type: str
    metrics: dict
    decision_threshold: float = 0.5   # user-adjustable at inference time


def save_artifacts(
    artifacts: PipelineArtifacts,
    artifact_dir: os.PathLike = DEFAULT_ARTIFACT_DIR,
    run_name: Optional[str] = None,
) -> dict:
    """
    Save model bundle to artifact_dir AND write a versioned JSON log entry
    to training_logs/ so every training run is traceable.
    """
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(artifacts.model,        artifact_dir / "nids_random_forest_model.joblib")
    joblib.dump(artifacts.preprocessor, artifact_dir / "nids_preprocessor.joblib")
    joblib.dump({
        "selected_features":      list(artifacts.selected_features),
        "encoded_feature_names":  list(artifacts.encoded_feature_names),
        "feature_selection_method": artifacts.feature_selection_method,
        "dataset_type":           artifacts.dataset_type,
        "metrics":                {k: float(v) for k, v in artifacts.metrics.items()},
        "decision_threshold":     float(artifacts.decision_threshold),
    }, artifact_dir / "nids_selected_features.joblib")

    # Versioned training log
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_name = run_name or f"run_{ts}"
    log_entry = {
        "run_id":       log_name,
        "timestamp":    ts,
        "dataset_type": artifacts.dataset_type,
        "feature_selection": artifacts.feature_selection_method,
        "n_features":   len(artifacts.selected_features),
        "metrics":      {k: round(float(v), 4) for k, v in artifacts.metrics.items()},
        "decision_threshold": float(artifacts.decision_threshold),
    }
    log_path = TRAINING_LOGS_DIR / f"{log_name}.json"
    with open(log_path, "w") as f:
        json.dump(log_entry, f, indent=2)

    return {
        "model":        str(artifact_dir / "nids_random_forest_model.joblib"),
        "preprocessor": str(artifact_dir / "nids_preprocessor.joblib"),
        "meta":         str(artifact_dir / "nids_selected_features.joblib"),
        "log":          str(log_path),
    }


def load_artifacts(artifact_dir: os.PathLike = DEFAULT_ARTIFACT_DIR) -> PipelineArtifacts:
    artifact_dir = Path(artifact_dir)
    model        = joblib.load(artifact_dir / "nids_random_forest_model.joblib")
    preprocessor = joblib.load(artifact_dir / "nids_preprocessor.joblib")
    meta         = joblib.load(artifact_dir / "nids_selected_features.joblib")
    return PipelineArtifacts(
        model=model, preprocessor=preprocessor,
        selected_features=meta["selected_features"],
        encoded_feature_names=meta["encoded_feature_names"],
        feature_selection_method=meta["feature_selection_method"],
        dataset_type=meta["dataset_type"],
        metrics=meta.get("metrics", {}),
        decision_threshold=meta.get("decision_threshold", 0.5),
    )


def list_training_runs() -> list[dict]:
    """Return all past training run logs, newest first."""
    logs = []
    for p in sorted(TRAINING_LOGS_DIR.glob("*.json"), reverse=True):
        try:
            with open(p) as f:
                logs.append(json.load(f))
        except Exception:
            pass
    return logs


# ---------------------------------------------------------------------------
# Prediction — accepts any supported format, returns enriched DataFrame
# ---------------------------------------------------------------------------
def predict_network_flow(
    dataframe: pd.DataFrame,
    artifacts: PipelineArtifacts,
    decision_threshold: Optional[float] = None,
) -> pd.DataFrame:
    """
    Classify rows. Returns original columns plus:
      prediction         — 0 or 1
      attack_probability — raw model confidence (0-1)
      predicted_label    — "Normal" / "Attack"
      risk_level         — LOW / MEDIUM / HIGH / CRITICAL
      attack_family      — e.g. DoS, Probe, R2L …
      attack_description — plain-English explanation of what the attack does
      severity           — none / low / medium / high / critical
    """
    if dataframe.empty:
        raise ValueError("Input dataframe is empty.")

    threshold = decision_threshold if decision_threshold is not None else artifacts.decision_threshold

    df = dataframe.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Drop label/bookkeeping columns if user left them in
    for col in ("label", "Label", "class", "Class", "target", "raw_label",
                "difficulty", "__predefined_split__"):
        if col in df.columns:
            df = df.drop(columns=[col])

    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0)

    encoded = artifacts.preprocessor.transform(df)
    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()

    feat_idx = {n: i for i, n in enumerate(artifacts.encoded_feature_names)}
    missing = [f for f in artifacts.selected_features if f not in feat_idx]
    if missing:
        raise ValueError(
            f"Input is missing {len(missing)} features the model expects "
            f"(e.g. {missing[:3]}). Upload data with the same columns used during training."
        )
    keep = [feat_idx[f] for f in artifacts.selected_features]
    enc_sel = encoded[:, keep]

    proba = artifacts.model.predict_proba(enc_sel)[:, 1]
    pred  = (proba >= threshold).astype(int)

    result = dataframe.copy()
    result["prediction"]         = pred
    result["attack_probability"] = proba
    result["predicted_label"]    = np.where(pred == 1, "Attack", "Normal")
    result["risk_level"]         = [risk_level_from_proba(p, threshold) for p in proba]

    # Enrich with human-readable attack knowledge. The attack type comes from
    # the file's own label column when it has one (e.g. "neptune" in NSL-KDD);
    # the model itself only predicts Normal vs Attack.
    label_col = next((c for c in ("raw_label", "label", "Label", "class", "Class")
                      if c in result.columns), None)
    labels = result[label_col].astype(str).tolist() if label_col else [None] * len(pred)
    families, descs, severities = [], [], []
    for p, label, risk in zip(pred, labels, result["risk_level"]):
        if p == 0:
            families.append("Normal"); descs.append("No threat detected."); severities.append("none")
        elif label is None:
            families.append("Unknown")
            descs.append("Flagged as an attack. The file has no label column, so the attack "
                         "type is unknown; the severity follows the model's risk level.")
            severities.append(risk.lower())
        else:
            info = get_attack_info(label)
            families.append(info["family"]); descs.append(info["desc"]); severities.append(info["severity"])

    result["attack_family"]      = families
    result["attack_description"] = descs
    result["severity"]           = severities
    return result


# ---------------------------------------------------------------------------
# Full pipeline orchestration
# ---------------------------------------------------------------------------
def run_full_pipeline(
    dataset_type: str,
    data_dir=DEFAULT_DATA_DIR,
    feature_selection_method: str = "random_forest",
    top_k_features: int = 20,
    variance_threshold: float = 0.0,
    test_size: float = 0.25,
    tune: bool = False,
    custom_path=None,
    custom_label_col: str = "label",
    custom_normal_values: Optional[list] = None,
    model_params: Optional[dict] = None,
    decision_threshold: float = 0.5,
    progress_cb=None,
) -> dict:
    def _p(msg):
        if progress_cb:
            progress_cb(msg)

    config = build_config(data_dir)

    _p(f"Loading {dataset_type} dataset…")
    train_df, test_df = load_dataset(
        dataset_type, config,
        custom_path=custom_path, custom_label_col=custom_label_col
    )
    if test_df is not None:
        raw_df = pd.concat([train_df, test_df], ignore_index=True)
        raw_df["__predefined_split__"] = ["train"] * len(train_df) + ["test"] * len(test_df)
    else:
        raw_df = train_df.copy()
        raw_df["__predefined_split__"] = "none"

    _p("Running EDA…")
    eda = eda_summary(raw_df, label_col="label")

    _p("Engineering binary target…")
    raw_df = engineer_binary_target(
        raw_df, dataset_type, label_col="label", normal_values=custom_normal_values
    )
    target_dist = raw_df["label"].value_counts().to_dict()

    _p("Splitting train/test (leakage-safe)…")
    keep_cols = [c for c in raw_df.columns if c != "__predefined_split__"]
    split_input = raw_df[keep_cols]
    if dataset_type in ("NSL_TXT", "NSL_TXT_20PCT", "NSL_ARFF") and \
            set(raw_df["__predefined_split__"].unique()) == {"train", "test"}:
        tr = split_input[raw_df["__predefined_split__"] == "train"]
        te = split_input[raw_df["__predefined_split__"] == "test"]
        X_train, X_test, y_train, y_test, split_note = split_data(tr, te)
        raw_label_test = te["raw_label"].reset_index(drop=True)
    else:
        X_train, X_test, y_train, y_test, split_note = split_data(
            split_input, None, test_size=test_size
        )
        raw_label_test = split_input.loc[X_test.index, "raw_label"]

    _p("Fitting preprocessing (scale + encode on train only)…")
    preprocessor = build_preprocessor(X_train)
    X_tr_enc, X_te_enc, enc_names = fit_transform_preprocessor(preprocessor, X_train, X_test)

    _p(f"Selecting features ({feature_selection_method})…")
    importances_df = None
    if feature_selection_method == "variance_threshold":
        X_tr_f, X_te_f, sel_feats = select_features_variance_threshold(
            X_tr_enc, X_te_enc, enc_names, threshold=variance_threshold)
    else:
        X_tr_f, X_te_f, sel_feats, importances_df = select_features_random_forest(
            X_tr_enc, y_train.values, X_te_enc, enc_names, top_k=top_k_features)

    _p("Training Random Forest classifier…")
    if tune:
        model, best_params, best_cv = tune_model(X_tr_f, y_train)
        _p(f"Best params: {best_params}  CV-F1={best_cv:.4f}")
    else:
        model = train_model(X_tr_f, y_train, model_params=model_params)
        best_params, best_cv = None, None

    _p("Evaluating on held-out test set…")
    ev = evaluate_model(model, X_te_f, y_test)

    artifacts = PipelineArtifacts(
        model=model, preprocessor=preprocessor,
        selected_features=list(sel_feats),
        encoded_feature_names=list(enc_names),
        feature_selection_method=feature_selection_method,
        dataset_type=dataset_type,
        metrics=ev["metrics"],
        decision_threshold=decision_threshold,
    )
    _p("Done.")
    return {
        "raw_df": raw_df, "eda": eda, "target_distribution": target_dist,
        "split_note": split_note,
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "raw_label_test": raw_label_test,  # original attack names, aligned with X_test
        "encoded_feature_names": enc_names, "selected_features": sel_feats,
        "importances_df": importances_df, "model": model,
        "best_params": best_params, "best_cv_score": best_cv,
        "eval_results": ev, "artifacts": artifacts,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args():
    p = argparse.ArgumentParser(description="CyberShield NIDS — command-line training")
    p.add_argument("--dataset", choices=DATASET_TYPES, default="NSL_TXT")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--artifact-dir", default=str(DEFAULT_ARTIFACT_DIR))
    p.add_argument("--feature-selection", choices=["random_forest", "variance_threshold"],
                   default="random_forest")
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--test-size", type=float, default=0.25)
    p.add_argument("--tune", action="store_true")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Decision probability threshold for attack classification")
    p.add_argument("--custom-path", default=None)
    p.add_argument("--label-col", default="label")
    p.add_argument("--normal-values", default="normal,benign")
    return p.parse_args()


def main():
    args = _parse_args()
    result = run_full_pipeline(
        dataset_type=args.dataset, data_dir=args.data_dir,
        feature_selection_method=args.feature_selection,
        top_k_features=args.top_k, test_size=args.test_size,
        tune=args.tune, custom_path=args.custom_path,
        custom_label_col=args.label_col,
        custom_normal_values=args.normal_values.split(","),
        decision_threshold=args.threshold,
        progress_cb=print,
    )
    print("\n" + "=" * 60 + "\nEVALUATION METRICS\n" + "=" * 60)
    for k, v in result["eval_results"]["metrics"].items():
        print(f"{k:35s}: {v:.4f}")

    paths = save_artifacts(result["artifacts"], artifact_dir=args.artifact_dir)
    print("\nArtifacts saved:")
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
