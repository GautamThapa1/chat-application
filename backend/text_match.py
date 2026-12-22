"""Keyword matching, shared by records and the RAG service."""

import re

_STOPWORDS = frozenset(
    "a about all am an and any are as at be been but by can could did do does for "
    "from had has have how i if in is it its me my no not of on or our should so "
    "tell that the their them there these they this those to was we were what when "
    "where which who why will with would you your".split()
)


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def _forms(word: str) -> set[str]:
    forms = {word}
    if len(word) > 3 and word.endswith("s"):
        forms.add(word[:-1])
        if word.endswith("es"):
            forms.add(word[:-2])
    return forms


def keyword_score(query: str, title: str, content: str) -> float:
    """1.0 if the whole query appears, else the share of its words that do."""
    phrase = query.strip().casefold()
    if not phrase:
        return 0.0
    if phrase in title.casefold() or phrase in content.casefold():
        return 1.0
    terms = [w for w in dict.fromkeys(_words(query)) if w not in _STOPWORDS]
    if not terms:
        return 0.0
    present = set().union(*(_forms(word) for word in _words(f"{title}\n{content}")))
    return sum(bool(_forms(term) & present) for term in terms) / len(terms)
