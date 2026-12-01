"""Step 3: Knowledge base + retriever (TF-IDF, no heavy model downloads, runs on free tiers)."""
import difflib, json, os, re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

DATA = os.path.join(os.path.dirname(__file__), "data")


SEED_PAGES = [  # (keywords in the seed heading, page that backs that topic)
    (("contact", "office hours", "social", "demo"), "https://cyberathon.com/Contact"),
    (("internship",), "https://cyberathon.com/Internship"),
    (("career", "job"), "https://cyberathon.com/Careers"),
    (("service", "web development", "mobile", "marketing", "it services"), "https://cyberathon.com/Services"),
    (("product", "project"), "https://cyberathon.com/Projects"),
]


def seed_source(title):
    t = title.lower()
    for keys, url in SEED_PAGES:
        if any(k in t for k in keys):
            return url
    return "https://cyberathon.com/About"


def load_seed():
    text = open(os.path.join(DATA, "seed_knowledge.md"), encoding="utf-8").read()
    chunks = []
    for block in re.split(r"\n(?=## )", text.strip()):
        head, _, body = block.partition("\n")
        title = head.replace("## ", "").strip()
        chunks.append({"source": seed_source(title), "page": "curated", "title": title,
                       "text": f"{title}: {body.strip()}"})
    return chunks


def load_scraped():
    p = os.path.join(DATA, "chunks.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else []


SYNONYMS = {  # trigger words in the question -> extra words that steer retrieval to the right topic
    "phone numbers whatsapp call": ["phone", "call", "number", "mobile", "whatsapp", "dial", "contact"],
    "email addresses mail": ["email", "mail", "gmail", "write"],
    "office address location": ["address", "location", "located", "where", "map", "visit", "reach", "directions"],
    "office hours timings open": ["timing", "timings", "hours", "open", "close", "closed", "sunday", "saturday", "time", "when"],
    "job openings vacancies careers": ["job", "jobs", "vacancy", "vacancies", "hiring", "opening", "openings",
                                       "career", "careers", "recruit", "position", "salary"],
    "apply registration application form": ["apply", "register", "registration", "enroll", "join", "admission"],
    "internship certificate benefits": ["certificate", "ojt", "fresher", "freshers"],
    "services offer provide": ["service", "services", "offer", "do", "build", "make", "create"],
    "mobile app android ios development": ["app", "apps", "android", "ios", "mobile", "application", "applications"],
    "CEO manager Devanand": ["ceo", "founder", "owner", "director", "boss", "head"],
    "HR team human resource Surabhi": ["hr", "human", "resource", "resources"],
    "Dot Net ASP.NET Razor Entity Framework": [".net", "dotnet", "asp.net", "c#", "asp"],
    "fees stipend cost price duration months": ["fee", "fees", "cost", "stipend", "charges", "duration",
                                                "long", "months"],
    "project cost pricing quotation quote website app software": ["cost", "price", "pricing", "quote", "quotation",
                                                                  "budget", "charge", "charges", "rate", "rates", "much"],
    "project timeline delivery time deadline": ["long", "timeline", "deadline", "delivery", "days", "weeks", "take", "takes"],
    "internship overview tracks available PHP Dot Net Java Python MERN MEAN Android Data Analytics Digital Marketing Graphic Designing HR":
        ["kind", "kinds", "type", "types", "available", "list", "options", "option", "tracks", "track", "domains", "domain",
         "fields", "field", "categories", "category", "programs", "program", "streams", "stream", "provide", "offer", "offers", "offered"],
}

INTERN_WORDS = {"intern", "interns", "internship", "internships", "ojt", "fresher", "freshers", "stipend", "course", "training", "certificate"}
GATES = {  # True = only for internship questions, False = never for internship questions
    "fees stipend cost price duration months": True,
    "office hours timings open": False,
    "services offer provide": False,   # "what internships do you offer" must not jump to Services
    "internship overview tracks available PHP Dot Net Java Python MERN MEAN Android Data Analytics Digital Marketing Graphic Designing HR": True,
    "project cost pricing quotation quote website app software": False,
    "project timeline delivery time deadline": False,
}


FILLER = ("tell give show want need know detail details information info please hello hi hey thank thanks help available like "
          "looking interested get list name good yes ok okay also more company cyberathon offer provide join work learn "
          "can could would will explain describe about ask question questions know").split()


ALIASES = {  # texting / half-word shortcuts -> proper word
    "info": "information", "infos": "information", "pls": "please", "plz": "please", "plss": "please", "u": "you", "ur": "your",
    "abt": "about", "wat": "what", "wht": "what", "whts": "whats", "hw": "how", "wen": "when", "whn": "when", "wer": "where",
    "whr": "where", "cn": "can", "dev": "development", "devs": "development", "mkt": "marketing", "mktg": "marketing",
    "exp": "experience", "reg": "registration", "regn": "registration", "sal": "salary", "num": "number", "nos": "numbers",
    "ph": "phone", "mob": "mobile", "addr": "address", "loc": "location", "tym": "time", "tm": "time", "hrs": "hours",
    "sun": "sunday", "sat": "saturday", "mon": "monday", "cert": "certificate", "certi": "certificate", "vacancy": "vacancy",
    "int": "internship", "intern": "internship", "interns": "internships", "oppurtunity": "opportunity", "opp": "opportunity",
    "comp": "company", "cmpny": "company", "sw": "software", "phn": "phone", "nmbr": "number", "cntct": "contact", "ofc": "office", "mobno": "mobile", "web": "web", "ios": "ios", "app": "app", "apps": "apps",
    "gud": "good", "mrng": "morning", "evng": "evening", "thx": "thanks", "ty": "thanks", "ok": "ok", "bcz": "because",
    "cuz": "because", "bt": "but", "da": "the", "d": "the", "n": "and", "wanna": "want", "gonna": "going", "pricing": "pricing",
    "reqd": "required", "req": "required", "qual": "qualification", "edu": "education", "yr": "year", "yrs": "years",
    "mths": "months", "mnth": "month", "sem": "semester", "grad": "graduate", "ug": "undergraduate", "pg": "postgraduate",
}


GENERIC = {"information", "detail", "about", "tell", "know", "want", "need", "more", "please", "regarding", "give", "show",
           "share", "explain", "describe", "help", "hello", "info", "something", "anything", "everything", "learn", "get", "like",
           "offer", "offers", "provide", "provides", "kind", "kinds", "type", "types", "list", "all", "available", "do",
           "hey", "hi", "hii", "hlo", "namaste", "plz", "pls", "sir", "madam", "kindly", "dear", "good", "morning", "afternoon", "evening", "ok", "okay"}
ANCHORS = {"internship": "Internship overview", "career": "Job openings - current vacancies", "job": "Job openings - current vacancies",
           "service": "Services overview", "contact": "How to reach Cyberathon - contact summary",
           "company": "Company overview", "cyberathon": "Company overview"}


# words that clearly name ANOTHER topic - a question containing them must not inherit the previous internship topic
OTHER_TOPIC = re.compile(r"\b(?:visit\w*|office|open|opens|close\w*|sunday|saturday|holiday\w*|e-?mail|mail|phone|call|address|location|located|"
                         r"contact|whatsapp|website|apps?|seo|jobs?|vacanc\w*|career\w*|services?|products?|projects?|quote|quotation|ceo|team|"
                         r"company|facebook|linkedin|instagram|brochure|demo)\b")
# --- hybrid routing: is the visitor asking about Cyberathon, or something general? ---
OTHER_ORGS = re.compile(r"\b(?:google|microsoft|amazon|apple|tcs|infosys|wipro|accenture|meta|facebook|openai|tesla|netflix|ibm|oracle|adobe|"
                        r"flipkart|zomato|swiggy|paytm|reliance|tata|nvidia|samsung|intel|uber|ola)\b")
STRONG_COMPANY = re.compile(r"\b(?:cyberathon|your|ur|yours|do you|does your|can you (?:offer|provide|give|build|develop|make|help me with)|will you|"
                            r"you (?:offer|provide|have|build|do|take|hire|give|run|conduct|guys)|at cyberathon|with you|from you|this company|the company)\b")
COMPANY_TOPIC = re.compile(r"\b(?:intern(?:s|ship|ships)?\b|ojt|vacanc\w*|career\w*|hiring|recruit\w*|stipend|registration|register|apply|office|address|phone|"
                           r"whatsapp|e-?mail|timings?|visit\w*|ceo|hr|demo|quote|quotation|enquiry|inquiry|contact|location|located|fresher\w*)\b")
CONCEPT = re.compile(r"^(?:what(?:'s)?(?: is| are| does| do| was| were)?\b|who (?:is|was|are|invented|founded|discovered)|why\b|when (?:was|did|is)|"
                     r"where (?:is|was|did)|how (?:does|do|is|are|to|can|should)\b|explain|define|meaning of|difference between|compare|tips|advice|"
                     r"best way|roadmap|tutorial|steps to|guide to|write\b|generate|code\b|give me (?:a |an )?(?:example|code|list|summary)|benefits of|"
                     r"advantages|disadvantages|pros and cons|can you explain|translate|summar(?:y|ize)|calculate|solve)|"
                     r"\bvs\b|\bdifference\b|\bexplain\b|\bmeaning\b|\bdefinition\b|\bexample\b|\baverage\b|\bin india\b|\bin the market\b|\bindustry\b")
HYBRID_MIX = re.compile(r"^(?:what is|what are|explain|define|tell me what)\b.*\b(?:and|also|&)\b.*\b(?:do you|can i|are there|does cyberathon|your|you offer|you provide|cyberathon)\b")

GENERAL_OPENERS = re.compile(r"^(?:tips|advice|roadmap|how to (?:become|learn|prepare|crack|start)|best way|explain|difference between|benefits of|"
                             r"pros and cons|skills (?:needed|required)|future of|scope of|what is an?\b|what are the (?:benefits|advantages|skills))")
SERVICE_TERMS = re.compile(r"\b(?:seo|sem|smm|marketing|websites?|web|apps?|software|ui|ux|design\w*|consult\w*|e-?commerce|android|ios|mobile|devops|agile|testing)\b")
KNOWN_EXTRA = ("btech bca mca bsc msc mba diploma wfh ojt ppo cv resume graduate graduation degree semester branch engineering "
               "college course courses student students fresher freshers experience qualification eligibility").split()

INTERN_CTX = re.compile(r"\b(?:intern(?:s|ship|ships)?\b|ojt|fresher\w*|trainee\w*|training|course\w*|learn\w*|stipend|unpaid|certificat\w*)\b")

# what the visitor wants to know about internships (first match wins) -> topic that answers it
ASPECTS = [
    ("paid", r"\b(?:paid|unpaid|stipend|salary|salaries|earn\w*|money|payment|remuneration|pay|pays)\b", "Is the internship paid"),
    ("fees", r"\b(?:fees?|charges?|cost|costs|price|free|amount|deposit)\b", "Internship fees"),
    ("duration", r"\b(?:duration|how long|months?|weeks?|period|tenure|long)\b", "Internship duration"),
    ("certificate", r"\b(?:certificat\w*|certified)\b", "Internship certificate"),
    ("job", r"\b(?:placement|job after|job offer|get a job|hired?|ppo|permanent|absorb\w*)\b", "Internship certificate"),
    ("eligibility", r"\b(?:eligib\w*|qualif\w*|criteria|requirement\w*|who can|degree|b\.?tech|bca|mca|bsc|msc|diploma|branch|semester|final year|graduat\w*|experience)\b", "Internship eligibility"),
    ("selection", r"\b(?:selection|interview|test|rounds?|process|shortlist\w*)\b", "Internship selection"),
    ("timing", r"\b(?:timing\w*|shift|schedule|batch (?:timing\w*|time|schedule))\b", "Internship timing"),
    ("mode", r"\b(?:online|remote|offline|wfh|work from home|virtual|onsite|on-site|in-person)\b", "Online, remote"),
    ("apply", r"\b(?:apply|register|registration|enrol\w*|join|admission|resume|cv|form|sign ?up)\b", "How to apply for an internship"),
]

# internship domains: the visitor names a technology/field -> its internship track + the related service page
DOMAINS = {
    "python": dict(pages=["/webdevelopment", "/webdesigning"], rx=r"\bpython\b|django|flask", label="Python Development", intern="Python internship", service="Web design and web development services"),
    "php": dict(pages=["/webdevelopment", "/webdesigning"], rx=r"\bphp\b|codeigniter|laravel", label="PHP Development", intern="PHP internship", service="Web design and web development services"),
    "java": dict(pages=["/webdevelopment", "/webdesigning"], rx=r"\bjava\b|spring ?boot|\bjsp\b|servlets?", label="Java Development", intern="Java internship", service="Web design and web development services"),
    "dotnet": dict(pages=["/webdevelopment", "/webdesigning"], rx=r"\.net\b|dot ?net|asp\.?net|\bc#", label="Dot Net Development", intern="Dot Net", service="Web design and web development services"),
    "mern": dict(pages=["/webdevelopment", "/webdesigning"], rx=r"\bmern\b|\breact(?:\.?js)?\b|node ?js|express ?js|mongodb", label="MERN Stack", intern="MERN stack internship", service="Web design and web development services"),
    "mean": dict(pages=["/webdevelopment", "/webdesigning"], rx=r"\bmean stack\b|\bangular", label="MEAN Stack", intern="MEAN stack internship", service="Web design and web development services"),
    "android": dict(pages=["/androiddevelopment"], rx=r"android|kotlin", label="Android Development", intern="Android internship", service="Mobile app and Android development services"),
    "analytics": dict(pages=["/itconsulting"], rx=r"data analy\w*|analytics|big data|power ?bi", label="Data Analytics", intern="Data analytics internship", service="What the company does"),
    "marketing": dict(pages=["/digitalmarketing", "/seomarketing"], rx=r"digital marketing|\bseo\b|\bsem\b|\bsmm\b|social media|marketing", label="Digital Marketing", intern="Digital marketing internship", service="Digital marketing and SEO services"),
    "graphic": dict(pages=["/graphicdesigning"], rx=r"graphic\w*|photoshop|corel ?draw|illustrator|\\bui ?[/&]? ?ux\\b", label="Graphic Designing", intern="Graphic designing internship", service="Graphic design and UI/UX services"),
    "hr": dict(pages=[], rx=r"\bhr\b|human resource\w*", label="HR", intern="HR internship", service=None),
    "web": dict(pages=["/webdevelopment", "/webdesigning"], rx=r"web ?(?:development|developer|design|designing)|website|full ?stack|front ?end|back ?end", label="Web Development", intern="Web development internship tracks", service="Web design and web development services"),
}


ALIASES.update({
    # domain short forms
    "dm": "digital marketing", "gd": "graphic designing", "wd": "web development", "webdev": "web development", "webdevelopment": "web development",
    "fullstack": "full stack", "full-stack": "full stack", "py": "python", "pyton": "python", "pythn": "python", "js": "javascript",
    "uiux": "ui ux", "ui/ux": "ui ux", "mern": "mern", "mean": "mean", "andr": "android", "andriod": "android", "adroid": "android",
    "mkting": "marketing", "digi": "digital", "grafic": "graphic", "graphics": "graphic", "desgn": "design", "dsgn": "design",
    "intrnshp": "internship", "intrnship": "internship", "interns": "internships", "trainee": "intern", "trainees": "interns",
    "vacancys": "vacancies", "vacncy": "vacancy", "vacany": "vacancy", "openings": "openings", "recruitment": "hiring",
    "fee": "fee", "fees": "fees", "stpnd": "stipend", "stipnd": "stipend", "ctc": "salary", "lpa": "salary", "pkg": "salary", "package": "salary",
    "dur": "duration", "wats": "whats", "whts": "whats", "r": "are", "y": "why", "b4": "before", "2day": "today", "tmrw": "tomorrow",
    "frm": "from", "wid": "with", "wit": "with", "wth": "with", "giv": "give", "gimme": "give me", "lemme": "let me", "tel": "tell", "tll": "tell",
    "pls": "please", "plz": "please", "thnx": "thanks", "thanx": "thanks", "tq": "thanks", "tks": "thanks", "ya": "yes", "yep": "yes",
    "bcoz": "because", "coz": "because", "nd": "and", "wanted": "want", "wana": "want", "gud": "good",
    # Hinglish (Hindi written in English letters)
    "kya": "what", "kaise": "how", "kese": "how", "kitna": "how much", "kitni": "how much", "kitne": "how much", "kab": "when",
    "kahan": "where", "kaha": "where", "kidhar": "where", "kaun": "who", "kon": "who", "kyun": "why", "kyon": "why",
    "naukri": "job", "nokri": "job", "kaam": "job", "paisa": "paid", "paise": "paid", "paisey": "paid", "tankhwah": "salary", "tankha": "salary",
    "vetan": "salary", "pagar": "salary", "samay": "time", "waqt": "time", "sampark": "contact", "pata": "address", "mahina": "month",
    "mahine": "months", "saal": "year", "muft": "free", "shuru": "start", "batao": "tell", "bataiye": "tell", "bataye": "tell", "chahiye": "want",
    "chahie": "want", "dijiye": "give", "dedo": "give", "milega": "get", "milegi": "get", "milta": "get", "milti": "get",
    # Marathi
    "kiti": "how much", "kuthe": "where", "kadhi": "when", "kasa": "how", "kay": "what",
    # grammar particles that carry no meaning: dropped
    "ka": "", "ki": "", "ke": "", "hai": "", "hain": "", "ho": "", "hu": "", "hoon": "", "ko": "", "se": "", "par": "", "liye": "", "aap": "",
    "aapka": "your", "apka": "your", "aapki": "your", "apki": "your", "mujhe": "", "mera": "my", "meri": "my", "hum": "", "aur": "and",
    "nahi": "not", "nhi": "not", "toh": "", "bhi": "also", "karna": "", "kare": "", "karo": "", "karu": "", "kar": "", "sakta": "can",
    "sakte": "can", "sakti": "can", "hota": "", "hoti": "", "hote": "", "jata": "", "jati": "", "karte": "", "karta": "", "karti": "", "krte": "", "krta": "", "krti": "", "stk": "stack", "fes": "fees", "fess": "fees", "fe": "fee", "stck": "stack", "stak": "stack", "stac": "stack", "frontend": "front end", "backend": "back end", "mein": "", "ek": "", "yeh": "this", "yah": "this", "woh": "that",
})
FILLER += ("please plz help hello hi namaste namaskar hey ok okay sure thanks thank welcome yes".split())


QWORDS = {"what", "where", "when", "which", "who", "whom", "whose", "why", "how", "does", "should", "would", "could"}
ASPECT_PHRASE = {  # a complete question for each question type
    "paid": "is the {x} internship paid", "fees": "is there any fee for the {x} internship", "duration": "how long is the {x} internship",
    "certificate": "will I get a certificate in the {x} internship", "job": "will I get a job after the {x} internship",
    "eligibility": "who can apply for the {x} internship", "selection": "what is the selection process for the {x} internship",
    "timing": "what are the timings of the {x} internship", "mode": "is the {x} internship online or offline",
    "apply": "how do I apply for the {x} internship",
}
MORE_RE = re.compile(r"^(?:and |ok |okay |please )*(?:tell me |give me |show me )?(?:more|more details?|details?|detailed|elaborate|explain|full details?|"
                     r"more info(?:rmation)?|more about (?:it|that|this)|can you explain|explain more|in detail)(?: please| about it| on it)?$")
FOLLOW_CUE = re.compile(r"^(?:and|also|what about|how about|same|then|ok|okay|so|what of|about|for)\b")
PRONOUN = re.compile(r"\b(?:it|its|that|this|there|same|those|them|these)\b")


def stem(w):
    """Light stemmer: services -> service, vacancies -> vacancy, designing -> design, classes -> class."""
    if len(w) > 6 and w.endswith("ing"):
        w = w[:-3]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and re.search(r"(?:ss|x|z|ch|sh)es$", w):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def analyzer(doc):
    words = [stem(w) for w in re.findall(r"[a-z0-9+#.]+", doc.lower()) if w not in ENGLISH_STOP_WORDS and len(w) > 1]
    return words + [a + " " + b for a, b in zip(words, words[1:])]


def expand(query):
    words = set(re.findall(r"[a-z]+", query.lower()))
    is_intern = bool(words & INTERN_WORDS)
    extra = []
    for key, trig in SYNONYMS.items():
        if words & set(trig):
            need = GATES.get(key)
            if (need is True and not is_intern) or (need is False and is_intern):
                continue
            extra.append(key)
    return query + " " + " ".join(extra)


class KnowledgeBase:
    def __init__(self):
        self.chunks = load_seed() + load_scraped()
        docs = [(c["title"] + " ") * 2 + c["text"] for c in self.chunks]  # headings count double
        self.vec = TfidfVectorizer(analyzer=analyzer, sublinear_tf=True)
        self.matrix = self.vec.fit_transform(docs)
        # rare-keyword index: words found in only 1-2 passages (e.g. "MBA", "Kotlin") are strong topic signals
        self.tokens = [set(w for w in analyzer(d) if " " not in w) for d in docs]
        df = {}
        for t in self.tokens:
            for w in t:
                df[w] = df.get(w, 0) + 1
        self.rare = {w for w, n in df.items() if n <= 2 and len(w) > 2}
        self._tok_by_id = {id(c): t for c, t in zip(self.chunks, self.tokens)}
        self._trig_groups = {}  # a trigger word counts as covered when its synonym group's key words appear in the passage
        for key, trig in SYNONYMS.items():
            keyset = {stem(w) for w in re.findall(r"[a-z0-9+#.]+", key.lower())}
            for t in trig:
                self._trig_groups.setdefault(stem(t), []).append(keyset)
        # words the bot "knows": everything in the KB + synonym triggers + everyday filler words
        trig = {stem(t) for words in SYNONYMS.values() for t in words}
        self.vocab = set(df) | trig | {stem(w) for w in FILLER} | {stem(w) for w in KNOWN_EXTRA}
        # real words the bot can correct typos towards
        clean_docs = re.sub(r"\S+@\S+|https?://\S+", " ", " ".join(docs).lower())
        raw = set(re.findall(r"[a-z]{3,}", clean_docs))
        raw |= {w for words in SYNONYMS.values() for w in words if w.isalpha()}
        raw |= set(FILLER) | set(ALIASES.values())
        self.words = {w for w in raw if w not in ENGLISH_STOP_WORDS and len(w) >= 3}

    def _segment(self, w, depth=0):
        """'pythoninternship' -> ['python', 'internship']  (words typed together without a space)"""
        if w in self.words or w in ENGLISH_STOP_WORDS:
            return [w]
        if depth >= 3:
            return None
        for i in range(len(w) - 3, 2, -1):
            head, tail = w[:i], w[i:]
            if len(tail) >= 3 and (head in self.words or head in ENGLISH_STOP_WORDS):
                rest = self._segment(tail, depth + 1)
                if rest:
                    return [head] + rest
        return None

    def correct(self, query):
        """Fix typos, half-words, slang and Hinglish: 'wat is d fee 4 pyton intrnshp' -> 'what is the fee for python internship'."""
        query = re.sub(r"(?<=[A-Za-z])\s4\s(?=[A-Za-z])", " for ", query)
        query = re.sub(r"(?<=[A-Za-z])\s2\s(?=[A-Za-z])", " to ", query)
        query = re.sub(r"(.)\1{2,}", r"\1\1", query)  # heyyy -> heyy, internshiiip -> internshiip

        def fix(m):
            w, lw = m.group(0), m.group(0).lower()
            if lw in ALIASES:
                return ALIASES[lw]
            if lw in self.words or lw in ENGLISH_STOP_WORDS or len(lw) < 3:
                return w
            if len(lw) >= 7:
                seg = self._segment(lw)
                if seg and len(seg) > 1:
                    return " ".join(seg)
            if len(lw) >= 4:  # half word: 'vacan' -> 'vacancies', 'certi' -> 'certificate'
                longer = [x for x in self.words if x.startswith(lw) and len(x) > len(lw)]
                if longer:
                    return min(longer, key=len)
            if len(lw) >= 4:
                for x in self.words:  # two neighbouring letters swapped
                    if len(x) == len(lw) and x != lw and any(lw[:i] + lw[i + 1] + lw[i] + lw[i + 2:] == x for i in range(len(lw) - 1)):
                        return x
            cutoff = 0.8 if len(lw) >= 6 else 0.85  # short words need a closer match, so real words are left alone
            pool = [x for x in self.words | QWORDS if x[0] == lw[0]]
            close = difflib.get_close_matches(lw, pool, n=1, cutoff=cutoff)
            if close and (lw.startswith(close[0]) or close[0].startswith(lw)) and abs(len(lw) - len(close[0])) >= 2:
                return w  # "internet" is not a typo of "intern": a longer/shorter word that merely contains it is a different word
            return close[0] if close and len(lw) >= 4 else w
        query = re.sub(r"\b(?:[A-Za-z]\s){2,}[A-Za-z]\b", lambda m: m.group(0).replace(" ", ""), query)
        return re.sub(r"\s+", " ", re.sub(r"[A-Za-z]+", fix, query)).strip()

    def is_generic(self, query):
        """'info', 'help', 'give me ur info pls' -> nothing specific was asked."""
        q = self.correct(query)
        toks = [stem(w) for w in analyzer(q) if " " not in w]
        return bool(toks) and all(t in {stem(g) for g in GENERIC} for t in toks)

    def in_domain(self, query):
        """False when most of the question's content words are unknown to the bot (e.g. 'weather in nagpur today')."""
        toks = [w for w in analyzer(query) if " " not in w]
        unknown = [w for w in toks if len(w) > 2 and w not in self.vocab]
        return not (len(unknown) >= 2 and len(unknown) / max(1, len(toks)) >= 0.5)

    def resolve(self, question, ctx):
        """Turn a short follow-up into a complete question using what was discussed before.
        'what about java?' -> 'is the Java Development internship paid' (if the last question was about pay)
        'is it paid?' -> 'is the Python Development internship paid'     'tell me more' -> 'tell me more about the ... internship'"""
        q = self.correct(question)
        ql = q.lower().strip(" ?!.,")
        words = ql.split()
        if not ctx or not words or len(words) > 8:
            return q
        c_dom, c_asp, topic = ctx.get("domains") or [], ctx.get("aspect"), ctx.get("topic")
        label = lambda ds: " and ".join(DOMAINS[d]["label"] for d in ds)
        domains_now = [d for d, info in DOMAINS.items() if re.search(info["rx"], ql)]
        if "web" in domains_now and len(domains_now) > 1:
            domains_now.remove("web")
        aspect_now = next((a for a, rx, _ in ASPECTS if re.search(rx, ql)), None)
        other = OTHER_TOPIC.search(ql)
        if MORE_RE.match(ql):
            if (ctx or {}).get("mode") in ("hybrid", "general"):
                return q  # the AI continues its own explanation using the conversation history
            if c_dom:
                return f"tell me more about the {label(c_dom)} internship"
            return q
        if domains_now and not aspect_now and c_asp and not other and (FOLLOW_CUE.match(ql) or (len(words) <= 2 and not re.search(r"\bintern", ql))):
            return ASPECT_PHRASE[c_asp].format(x=label(domains_now[:2]))
        if aspect_now and not domains_now and c_dom and not other and (PRONOUN.search(ql) or not re.search(r"\bintern", ql)):
            return ASPECT_PHRASE[aspect_now].format(x=label(c_dom))
        if topic == "job" and re.search(r"\b(?:apply|register|registration|join|send|submit)\b", ql) and not re.search(r"\bintern", ql):
            return "how do I apply for a job"
        return q

    def next_ctx(self, ctx, route, top_title):
        """What the conversation is about now (kept in the session for the next question)."""
        t = (top_title or "").lower()
        new = {"topic": None, "domains": [], "aspect": None}
        if route:
            new.update(topic="internship", domains=route["domains"] or (ctx or {}).get("domains", []), aspect=route["aspect"])
        elif re.search(r"job|career|vacanc|opening", t):
            new["topic"] = "job"
        elif "intern" in t:
            new["topic"] = "internship"
        elif re.search(r"phone|email|address|office|hours|visiting|contact|social|demo|reach", t):
            new["topic"] = "contact"
        elif re.search(r"service|web|mobile|digital|seo|software|industr|product|project|graphic|consult", t):
            new["topic"] = "service"
        elif t:
            new["topic"] = "company"
        return new

    def service_page_chunks(self, domain, limit=3):
        """Text scraped from the website's own service page for this field (empty until you run scraper.py)."""
        pages = {p.lower() for p in DOMAINS[domain].get("pages", [])}
        out = [c for c in self.chunks if c.get("page", "").lower() in pages and len(c["text"]) >= 60]
        return out[:limit]

    def coverage(self, q, hits):
        """How much of the question's key terms do the retrieved website passages actually contain? (0..1)"""
        skip = {stem(w) for w in FILLER} | {stem(g) for g in GENERIC}
        toks = {w for w in analyzer(q) if " " not in w and len(w) >= 2 and w not in skip}
        if not hits:
            return 0.0
        if not toks:
            return 1.0  # nothing specific to verify ("tell me about your company")
        have = set()
        for c, _ in hits[:3]:
            have |= self._tok_by_id.get(id(c), set())
        covered = sum(1 for t in toks if t in have or any(keys & have for keys in self._trig_groups.get(t, ())))
        return covered / len(toks)

    def classify_detail(self, question, route=None, hits=None, ctx=None):
        """Question classification + RAG sufficiency check.  Returns {mode, confidence, reason, coverage, found}.
        mode:  'company'     about Cyberathon and the website data covers it            -> answered from website data (RAG)
               'unavailable' about Cyberathon but the website data does not cover it    -> forwarded to the LLM with safeguards
               'hybrid'      general concept that also touches Cyberathon's offerings   -> LLM explains + verified website facts
               'general'     not about Cyberathon                                       -> answered directly by the LLM
        confidence 'low' = the rules are unsure (the app may ask the LLM to arbitrate)."""
        q = self.correct(question).lower()
        found = bool(hits and hits[0][1] > 0.12)
        top = hits[0][1] if hits else 0.0
        cov = self.coverage(q, hits or [])

        def out(mode, conf, reason):
            return {"mode": mode, "confidence": conf, "reason": reason, "coverage": round(cov, 2), "found": found}

        names_company = bool(re.search(r"\bcyberathon\b|\byour\b|\bdo you\b|\bur\b", q))
        if OTHER_ORGS.search(q) and not names_company:
            return out("general", "high", "names another organisation")  # "who is the CEO of Google" is not about Cyberathon
        strong = bool(STRONG_COMPANY.search(q))
        conceptual = bool(CONCEPT.search(q))
        if HYBRID_MIX.search(q) and (found or route):
            return out("hybrid", "high", "general concept + question about Cyberathon")
        if route:
            asks_company = strong or re.search(r"\bintern(?:s|ship|ships)?\b|\bojt\b|stipend|register|apply", q)
            if conceptual and not asks_company:
                return out("hybrid", "high", "general learning question related to an internship field")
            unknown = [w for w in analyzer(q) if " " not in w and len(w) > 2 and w not in self.vocab]
            if unknown:
                return out("unavailable", "high", f"internship question that also asks about {', '.join(unknown[:3])}, which the website never mentions")
            return out("company", "high", "internship question")
        domain_hit = any(re.search(info["rx"], q) for info in DOMAINS.values()) or bool(SERVICE_TERMS.search(q))
        general_opener = bool(GENERAL_OPENERS.search(q)) and not strong
        explicit = strong or (bool(COMPANY_TOPIC.search(q)) and not general_opener)
        if not explicit and found and ctx and ctx.get("topic") not in (None, "general") and len(q.split()) <= 6 and not conceptual:
            explicit = True  # short follow-up inside a company conversation
        if explicit:
            if not found:
                return out("unavailable", "high", "about Cyberathon, but nothing relevant in the website data")
            unknown = [w for w in analyzer(q) if " " not in w and len(w) > 2 and w not in self.vocab]
            if strong and unknown:
                return out("unavailable", "high", f"asks about {', '.join(unknown[:3])}, which the website never mentions")
            if cov < 0.34:
                return out("unavailable", "low", "retrieved passages do not cover the question's key terms")
            if top < 0.2:
                return out("company", "low", "weak match in the website data")
            return out("company", "high", "website data covers the question")
        if conceptual:
            if found and domain_hit:
                return out("hybrid", "high", "general concept related to something Cyberathon offers")
            if found and top >= 0.3:
                return out("general", "low", "general-sounding question with a strong keyword match in the website data")
            return out("general", "high", "general knowledge question")
        if found:
            return out("company", "low" if top < 0.3 else "high", "topic found in the website data")
        return out("general", "high", "no company signal and nothing in the website data")

    def classify(self, question, route=None, hits=None, ctx=None):
        return self.classify_detail(question, route, hits, ctx)["mode"]

    def chunk(self, title_prefix):
        return next((c for c in self.chunks if c["title"].startswith(title_prefix)), None)

    def route(self, query, prev=""):
        """Understand an internship question: WHAT is asked (aspect) and WHICH field is named (domains)."""
        q = self.correct(query).lower()
        inherit = prev and len(q.split()) <= 7 and not OTHER_TOPIC.search(q)  # bare follow-ups ("is it paid?") inherit the topic
        ctx = q + (" " + prev.lower() if inherit else "")
        if not INTERN_CTX.search(ctx):
            return None
        aspect = next((a for a, rx, _ in ASPECTS if re.search(rx, q)), None)
        domains = [d for d, info in DOMAINS.items() if re.search(info["rx"], q)]
        if "web" in domains and len(domains) > 1:
            domains.remove("web")  # a named technology is more specific than "web"
        domains = domains[:2]
        if not aspect and not domains:
            return None
        chunks = []
        if aspect:
            title = next(t for a, _, t in ASPECTS if a == aspect)
            if self.chunk(title):
                chunks.append(self.chunk(title))
        for d in domains:  # the internship track(s) first ...
            c = self.chunk(DOMAINS[d]["intern"])
            if c and c not in chunks:
                chunks.append(c)
        if not aspect:     # ... then the related service page info (shared services only once)
            for d in domains:
                c = self.chunk(DOMAINS[d]["service"]) if DOMAINS[d]["service"] else None
                if c and c not in chunks:
                    chunks.append(c)
            for d in domains:  # real text from the website's service pages, when scraped
                for c in self.service_page_chunks(d):
                    if c not in chunks:
                        chunks.append(c)
        if not chunks:
            return None
        return {"aspect": aspect, "domains": domains, "chunks": chunks}

    def search(self, query, k=4, prev=""):
        r = self.route(query, prev)
        routed = [(c, 2.0 - 0.1 * i) for i, c in enumerate(r["chunks"])] if r else []
        rest = [(c, s) for c, s in self._search(query, k, prev) if all(c is not x for x, _ in routed)]
        return (routed + rest)[:k]

    def _search(self, query, k=4, prev=""):
        query = self.correct(query)
        if not self.in_domain(query):
            return []
        toks = [w for w in analyzer(query) if " " not in w]
        if any(len(w) > 2 and w not in self.vocab for w in toks):  # has an unknown word AND no real topic word matches -> off-topic
            skip = {stem(g) for g in GENERIC} | {stem(f) for f in FILLER}
            content = " ".join(w for w in toks if w not in skip)
            if not content or linear_kernel(self.vec.transform([content]), self.matrix).max() == 0:
                return []
        sims = linear_kernel(self.vec.transform([expand(query)]), self.matrix).ravel()
        core = {stem(w) for w in analyzer(query) if " " not in w and stem(w) not in {stem(g) for g in GENERIC}}
        if len(core) == 1 and next(iter(core)) in ANCHORS:  # bare topic ("internship info") -> the overview of that topic
            for i, c in enumerate(self.chunks):
                if c["title"] == ANCHORS[next(iter(core))]:
                    sims[i] += 1.0
        qw = {w for w in analyzer(query) if " " not in w} & self.rare
        if qw:
            for i, toks in enumerate(self.tokens):
                sims[i] += min(0.4, 0.2 * len(qw & toks))
        idx = sims.argsort()[::-1][:k]
        return [(self.chunks[i], float(sims[i])) for i in idx if sims[i] > 0]

    def score_sentences(self, query, sentences):
        """Relevance of each sentence to the query (used to pick the exact details a question asks for)."""
        if not sentences:
            return []
        sims = linear_kernel(self.vec.transform([expand(query)]), self.vec.transform(sentences)).ravel()
        return [float(x) for x in sims]
