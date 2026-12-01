"""
Safeguards against unverified company information in LLM output.

verify(text, allowed_text, mode) checks an AI reply BEFORE the visitor sees it:
  * numbers, prices, durations, phone numbers, e-mails and links about Cyberathon must appear in the verified facts
  * sentences that claim something about the company ("Cyberathon offers...", "we charge...") must be supported by the verified facts
  * names / places the company supposedly has or works with must appear in the verified facts
Unverified sentences are removed.  General knowledge (mode "general", or the general part of a "hybrid" answer) is not checked,
except that it may not make claims about Cyberathon itself.
No Streamlit / network code here, so it can be unit-tested on its own.
"""
import re

# sentences that are SAFE by nature: they say that something is NOT known / point to the contact
SAFE = re.compile(r"couldn.?t find|could not find|can.?t (?:confirm|find|see)|cannot (?:confirm|find)|not (?:published|listed|mentioned|available|stated|specified|sure)|"
                  r"doesn.?t (?:say|publish|list|mention|state|specify|have|provide any)|does not (?:say|publish|list|mention|state|specify|have|provide any)|"
                  r"no (?:information|details|data)|isn.?t (?:published|listed|available)|"
                  r"\b(?:please|kindly)\b.*\b(?:contact|ask|call|email|write|check|reach|visit)\b|\bcontact (?:the|our|us|hr|them)\b|\breach out\b", re.I)
# sentences phrased as general guidance (they may mention numbers etc., but only if they do not talk about Cyberathon itself)
GENERAL_MARK = re.compile(r"^\W*(?:in general|generally|typically|usually|often|commonly|many|most|some|companies|organi[sz]ations|as a rule|for most|for many|"
                          r"it(?:'s| is) common|internships? (?:usually|typically|often|generally))\b", re.I)
COMPANY_SUBJECT = re.compile(r"\b(?:cyberathon|we|our|us|the company)\b", re.I)
CLAIM_VERB = re.compile(r"\b(?:offer\w*|provid\w+|charg\w+|pays?|paid|paying|has|have|had|give\w*|gave|guarantee\w*|accept\w*|hire\w*|hiring|require\w*|conduct\w*|"
                        r"run\w*|located|employ\w*|include\w*|cover\w*|train\w*|award\w*|certif\w+|rank\w*|serve\w*|work\w* with|clients?|partner\w*|branch\w*|"
                        r"founded|established|since|specializ\w+|specialis\w+|support\w*|deliver\w*|develop(?:s|ed|ing)?|build(?:s|ing)?|create[sd]?)\b", re.I)
NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL = re.compile(r"https?://[^\s)\]]+|www\.[^\s)\]]+", re.I)
TIME = re.compile(r"\b\d{1,2}(?::\d{2})?\s?(?:am|pm)\b", re.I)
STOP = set("""a an the and or of to in on at for with from by is are was were be been being it its this that these those as but if so than then there their they them you
your i me my we our us he she his her not no yes do does did can could will would should may might must also very just more most some any all each other such into over
about after before up down out off again further once here when where why how what which who whom while during per via etc cyberathon""".split())
WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
         "eleven": "11", "twelve": "12"}
DAYS_MONTHS = set("monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september october november december".split())


UNITS = r"(?:months?|weeks?|days?|years?|hours?|vacanc\w+|positions?|openings?|rounds?|batches|seats|members|projects?|times)"


def numberize(s):
    """'six months' -> '6 months' so spelled-out and digit numbers compare equal ('one of our tracks' is left alone)."""
    return re.sub(r"\b(" + "|".join(WORDS) + r")\b(?=\s+" + UNITS + r"\b)", lambda m: WORDS[m.group(1).lower()], s, flags=re.I)


GENERIC_WORDS = set("""including several various different variety range wide key main many multiple among within through across great good new best top
leading popular specific particular related relevant available possible helpful useful important basic general overall way ways type types kind kinds""".split())


def stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokens(s):
    out = set()
    for w in re.findall(r"[a-z0-9+#.]{3,}", numberize(s).lower()):
        w = w.strip(".")
        if w in STOP:
            continue
        out.add(stem(w))
        if "." in w:                      # node.js -> node, js
            out |= {stem(p) for p in w.split(".") if len(p) >= 2}
    return out


def numbers_in(s):
    s = re.sub(r"^\s*\d+[.)]\s+", "", s, flags=re.M)  # list numbering "1. 2." is not a figure
    return {n.replace(",", "").rstrip(".") for n in NUM.findall(numberize(s))}


def norm_time(t):
    return re.sub(r"[\s]|:00", "", t.lower())


class Facts:
    """The verified information a reply may rely on."""
    def __init__(self, allowed_text):
        self.text = numberize(allowed_text).lower()
        self.tokens = tokens(allowed_text)
        self.numbers = numbers_in(allowed_text)
        self.emails = {e.lower() for e in EMAIL.findall(allowed_text)}
        self.urls = {u.lower().rstrip("/.,") for u in URL.findall(allowed_text)}
        self.times = {norm_time(t) for t in TIME.findall(allowed_text)}


def _sentences(line):
    parts = re.split(r"(?<=[.!?])\s+(?=[^a-z\s])", line.strip())
    return [p for p in parts if p]


def check_sentence(s, facts, strict):
    """Return a reason string if the sentence states something about the company that is not verified, else None."""
    if SAFE.search(s):
        return None
    mentions_company = bool(COMPANY_SUBJECT.search(s))
    if GENERAL_MARK.match(s) and not mentions_company:
        return None
    # figures / contact data must be verified (strict = everything is about the company)
    if strict or mentions_company:
        bad_nums = sorted(n for n in numbers_in(s) if n not in facts.numbers)
        if bad_nums:
            return f"unverified figure(s): {', '.join(bad_nums)}"
        for e in EMAIL.findall(s):
            if e.lower() not in facts.emails:
                return f"unverified e-mail: {e}"
        for t in TIME.findall(s):
            if norm_time(t) not in facts.times:
                return f"unverified time: {t}"
    for u in URL.findall(s):
        if u.lower().rstrip("/.,") not in facts.urls:
            return f"unverified link: {u}"
    # claims about the company must be supported by the verified information
    if mentions_company and CLAIM_VERB.search(s):
        plain = re.sub(r"[*_#`]+", " ", s)
        content = {t for t in tokens(plain) if t not in GENERIC_WORDS and not CLAIM_VERB.fullmatch(t) and not CLAIM_VERB.fullmatch(t + "s")
                   and not CLAIM_VERB.fullmatch(t + "ed") and not CLAIM_VERB.fullmatch(t + "es")}
        if content:
            overlap = len(content & facts.tokens) / len(content)
            if overlap < 0.5:
                return f"unsupported claim about the company (only {int(overlap * 100)}% supported)"
        words = re.findall(r"[A-Za-z][A-Za-z.+#]*", plain)
        ents = {w for i, w in enumerate(words) if i > 0 and w[0].isupper() and len(w) > 2 and w.lower() not in STOP and w.lower() != "cyberathon"
                and stem(w.lower().strip(".")) not in facts.tokens and w.lower() not in DAYS_MONTHS}
        if ents:
            return f"unverified name(s): {', '.join(sorted(ents))}"
    return None


def verify(text, allowed_text, mode):
    """mode: company | unavailable | hybrid | general.   Returns {"text", "removed": [(sentence, reason)], "checked": n}."""
    facts = Facts(allowed_text)
    out_lines, removed, checked = [], [], 0
    in_company_part = mode in ("company", "unavailable")
    for line in text.split("\n"):
        if mode == "hybrid" and re.search(r"at cyberathon", line, re.I):
            in_company_part = True
        stripped = line.strip()
        if not stripped or stripped.startswith("```"):
            out_lines.append(line)
            continue
        kept = []
        for s in _sentences(line):
            checked += 1
            if mode == "general" or (mode == "hybrid" and not in_company_part):
                # general knowledge: only forbid claims about Cyberathon itself
                reason = check_sentence(s, facts, strict=False) if COMPANY_SUBJECT.search(s) and re.search(r"cyberathon", s, re.I) else None
            else:
                reason = check_sentence(s, facts, strict=True)
            if reason:
                removed.append((s, reason))
            else:
                kept.append(s)
        if kept:
            bullet = re.match(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)", line)
            joined = " ".join(kept)
            out_lines.append(joined if not bullet or joined.lstrip().startswith(bullet.group(0).strip()) else bullet.group(0) + joined)
    cleaned = "\n".join(out_lines)
    cleaned = re.sub(r"(?m)^(#+\s.*)\n+(?=#|\Z)", "", cleaned)      # headings left without content
    cleaned = re.sub(r"(?m)^\s*[-*•]\s*$\n?", "", cleaned)          # empty bullets
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return {"text": cleaned, "removed": removed, "checked": checked}
