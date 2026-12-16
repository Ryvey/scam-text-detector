"""Tokenization shared by training and hosted inference."""
import re

MAX_LEN = 60


def tokenize(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+|\b[\w-]+\.(com|net|org|info|co|uk|io|top|us)\S*", " <url> ", text)
    text = re.sub(r"\d+", " <num> ", text)
    return re.findall(r"<url>|<num>|[a-z']+|[£$€!?]", text)
