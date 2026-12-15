"""A fixed, deliberately simple feature. Never visit or resolve any domain."""
import re

LINK = re.compile(r"(?:https?://|www\.|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}\b)\S*", re.I)


def has_link(text):
    return LINK.search(text) is not None


def without_links(text):
    return LINK.sub("", text).strip()
