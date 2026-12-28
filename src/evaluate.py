import re
import unicodedata


def normalize(s):
    return " ".join(re.sub(r"[^\w]+|_", " ", unicodedata.normalize("NFKC", s).casefold()).split())


def score(raw, question):
    answer = normalize(raw)
    aliases = {normalize(a) for a in question["accepted_answers"]} - {""}
    exact = answer in aliases
    # A contradiction may contain a correct alias. Flag it for review only.
    mention = any(f" {alias} " in f" {answer} " for alias in aliases)
    return dict(normalized=answer, invalid=not answer, correct=exact,
                alias_in_nonexact=mention and not exact)
