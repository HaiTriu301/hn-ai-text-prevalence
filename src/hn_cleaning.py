"""
src/hn_cleaning.py
==================
Hacker News specific cleaning: turns the raw HTML `text` field into plain text
written by the comment's author, then applies the shared clean_text().

Steps:
  1. Remove code blocks (<pre>...</pre>)           -> code is not natural language
  2. Turn paragraph tags (<p>) into line breaks
  3. Remove all other HTML tags (links keep their visible text)
  4. Decode HTML entities (&#x27; -> ', &gt; -> >, ...)
  5. Drop quoted lines (HN convention: a line starting with ">" quotes someone else)
  6. Remove bare URLs
  7. clean_text(): Unicode normalization, invisible chars, whitespace collapse
"""

import html
import re

from src.text_utils import clean_text

_PRE = re.compile(r"<pre>.*?</pre>", flags=re.IGNORECASE | re.DOTALL)
_P = re.compile(r"<p\s*/?>", flags=re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+")


def clean_hn_html(raw) -> str:
    """Raw HN `text` (HTML) -> cleaned plain text of the author's own words."""
    if raw is None:
        return ""
    s = _PRE.sub(" ", str(raw))
    s = _P.sub("\n", s)
    s = _TAG.sub("", s)
    s = html.unescape(s)
    lines = [ln for ln in s.split("\n") if not ln.lstrip().startswith(">")]
    s = _URL.sub(" ", "\n".join(lines))
    return clean_text(s)
