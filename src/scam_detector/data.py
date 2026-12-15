"""Download the raw datasets and build clean train/validation/test files.

Run:  uv run python -m scam_detector.data

Three time periods of scam text messages:
  * old  - UCI SMS Spam Collection (collected around 2011-2012), spam vs ham
  * 2022-23 - real phishing texts from public SMS gateways
           (Nahapetyan et al., IEEE S&P 2024), English only, scams only.
           Split by date: 2022 messages are an "update pool" that we may add
           to training later; 2023 messages are only ever used for testing.
  * 2026 - current-style scams and normal texts written with an LLM
           (data/ai_written_2026.csv, checked by hand)

Models are first trained on old data only, then retrained with the 2022
scams added ("updated"), to see how much a refresh with recent scams helps.
"""

import hashlib
import re
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

UCI_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
GATEWAY_URL = "https://raw.githubusercontent.com/wspr-ncsu/sms-phishing/main/phishing_messages.csv"

# A few very common English words, used to keep only English messages.
ENGLISH_WORDS = set(
    "the you your to is a of and for in on please has have been account click here now".split()
)


DIGESTS = {
    "uci_sms.tsv": "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d",
    "gateway_phishing.csv": "d125c394af792faeb2b71b3f7100cad3b4cece02aff78cb4ec1fb9e7db90f230",
}


def download(url, path):
    """Download a file once; skip if it is already there."""
    if not path.exists():
        print(f"Downloading {path.name} ...")
        urllib.request.urlretrieve(url, path)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != DIGESTS[path.name]:
        raise ValueError(f"Unexpected snapshot for {path.name}. Check the upstream revision and local file before retraining.")


def is_english(text):
    """Mostly plain ASCII characters and at least two common English words."""
    ascii_share = sum(c.isascii() for c in text) / max(len(text), 1)
    words = set(re.findall(r"[a-z']+", text.lower()))
    return ascii_share > 0.95 and len(ENGLISH_WORDS & words) >= 2


def signature(text):
    """Rough fingerprint of a message, so copies of the same scam count once.

    Scammers send the same message thousands of times with a different link,
    name or code each time, so we drop links and numbers and keep the first
    40 letters.
    """
    text = re.sub(r"https?://\S+|\S+\.\S+/\S*", " ", text.lower())
    text = re.sub(r"[^a-z]", "", text)
    return text[:40]


def load_old():
    df = pd.read_csv(RAW / "uci_sms.tsv", sep="\t", header=None, names=["label", "text"])
    df["label"] = (df["label"] == "spam").astype(int)
    return df.drop_duplicates("text")


def load_gateway():
    # The file's header is one column short, so we name the columns ourselves.
    cols = ["row", "object_id", "destination", "text", "sender", "time", "time_error"]
    df = pd.read_csv(RAW / "gateway_phishing.csv", header=0, names=cols, index_col=False)
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].map(is_english)]
    # Resolve tied timestamps by text and source row for reproducible splits.
    # Keep the earliest copy of each scam, so a 2023 repeat of a 2022 scam
    # never ends up in the 2023 test set.
    df = df.assign(sig=df["text"].map(signature)).sort_values(["time", "text", "row"]).drop_duplicates("sig")
    df = df[df["sig"].str.len() >= 20]  # drop messages that are almost only a link
    df["year"] = pd.to_datetime(df["time"], unit="s").dt.year
    df["label"] = 1
    return df


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    download(UCI_URL, RAW / "uci_sms.tsv")
    download(GATEWAY_URL, RAW / "gateway_phishing.csv")

    old = load_old()
    train, rest = train_test_split(old, test_size=0.3, stratify=old["label"], random_state=42)
    val, test_old = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=42)

    gateway = load_gateway()
    gateway = gateway[~gateway["text"].isin(train["text"])]
    update_2022 = gateway[gateway["year"] == 2022]
    test_2023 = gateway[gateway["year"] == 2023]

    test_2026 = pd.read_csv(ROOT / "data" / "ai_written_2026.csv")

    files = {
        "train": train,
        "val": val,
        "update_2022": update_2022,
        "test_old": test_old,
        "test_2023": test_2023,
        "test_2026": test_2026,
    }
    for name, df in files.items():
        cols = ["text", "label", "category"] if "category" in df else ["text", "label"]
        df[cols].to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name:10s} {len(df):6d} messages, {df['label'].mean():.0%} scam")


if __name__ == "__main__":
    main()
