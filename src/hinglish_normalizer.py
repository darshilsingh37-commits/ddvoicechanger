"""Hinglish text normalizer — maps Romanized Hindi, English loans, and mixed text into
pure Devanagari phonetics matching SPRINGLab/F5-Hindi-24KHz's 105-character vocabulary.
"""

from __future__ import annotations

import re

# Allowed characters directly supported by models/cloner/f5_hindi/vocab.txt
ALLOWED_PUNCT = set(" !\"#$%&'()*+,-./0123456789:;=>?@।")

ROMAN_HINDI_WORDS: dict[str, str] = {
    "aa": "आ", "aaj": "आज", "aana": "आना", "aao": "आओ", "aap": "आप", "aapka": "आपका",
    "aapki": "आपकी", "aapke": "आपके", "ab": "अब", "abhi": "अभी", "accha": "अच्छा",
    "achha": "अच्छा", "acha": "अच्छा", "agar": "अगर", "alag": "अलग", "apna": "अपना",
    "apni": "अपनी", "apne": "अपने", "arey": "अरे", "arre": "अरे", "aur": "और",
    "baad": "बाद", "baat": "बात", "babu": "बाबू", "bacha": "बचा", "badhiya": "बढ़िया",
    "badiya": "बढ़िया", "bahar": "बाहर", "bahut": "बहुत", "baja": "बजा", "baje": "बजे",
    "bana": "बना", "band": "बंद", "bas": "बस", "bata": "बता", "batao": "बताओ",
    "batana": "बताना", "behen": "बहन", "beta": "बेटा", "bhai": "भाई", "bhaiya": "भैया",
    "bhej": "भेज", "bhejo": "भेजो", "bhi": "भी", "bilkul": "बिल्कुल", "bohot": "बहुत",
    "bol": "बोल", "bola": "बोला", "boli": "बोली", "bolo": "बोलो", "bolna": "बोलना",
    "bolte": "बोलते", "bro": "ब्रो", "broo": "ब्रो", "chal": "चल", "chala": "चला",
    "chalo": "चलो", "chalte": "चलते", "chahiye": "चाहिए", "chhodo": "छोड़ो", "chota": "छोटा",
    "de": "दे", "dekh": "देख", "dekha": "देखा", "dekho": "देखो", "dekhna": "देखना",
    "dena": "देना", "diya": "दिया", "diye": "दिए", "do": "दो", "dono": "दोनों",
    "dost": "दोस्त", "dosto": "दोस्तों", "ek": "एक", "ekdam": "एकदम", "fir": "फिर",
    "gaana": "गाना", "galat": "गलत", "gaya": "गया", "gayi": "गई", "gaye": "गए",
    "ghar": "घर", "gussa": "गुस्सा", "haan": "हाँ", "haanji": "हाँजी", "hai": "है",
    "hain": "हैं", "han": "हाँ", "har": "हर", "hi": "ही", "ho": "हो", "hoga": "होगा",
    "hogi": "होगी", "hona": "होना", "hota": "होता", "hoti": "होती", "hu": "हूँ",
    "hua": "हुआ", "hui": "हुई", "hum": "हम", "hume": "हमें", "hun": "हूँ", "hoon": "हूँ",
    "idhar": "इधर", "itna": "इतना", "itni": "इतनी", "ja": "जा", "jaa": "जा",
    "jaana": "जाना", "jaao": "जाओ", "jab": "जब", "jagah": "जगह", "jaldi": "जल्दी",
    "jana": "जाना", "janta": "जानता", "janti": "जानती", "ji": "जी", "jhooth": "झूठ",
    "ka": "का", "kaam": "काम", "kab": "कब", "kabhi": "कभी", "kaha": "कहाँ",
    "kahan": "कहाँ", "kahaan": "कहाँ", "kahin": "कहीं", "kaise": "कैसे", "kaisi": "कैसी",
    "kal": "कल", "kam": "कम", "kar": "कर", "kara": "करा", "kare": "करे",
    "karenge": "करेंगे", "karna": "करना", "karne": "करने", "karni": "करनी", "karo": "करो", "karu": "करूँ",
    "karun": "करूँ", "karunga": "करूँगा", "karungi": "करूँगी", "aunga": "आऊँगा", "aungi": "आऊँगी",
    "jaunga": "जाऊँगा", "jaungi": "जाऊँगी", "milunga": "मिलूँगा", "milungi": "मिलूँगी",
    "sunna": "सुनना", "bolni": "बोलनी", "samjha": "समझा", "kaun": "कौन", "ke": "के", "khana": "खाना", "kharab": "खराब",
    "khatam": "खत्म", "khush": "खुश", "ki": "की", "kidhar": "किधर", "kis": "किस",
    "kisi": "किसी", "ko": "को", "koi": "कोई", "kuch": "कुछ", "kya": "क्या",
    "kyu": "क्यों", "kyun": "क्यों", "kyuki": "क्योंकि", "kyunki": "क्योंकि",
    "lag": "लग", "laga": "लगा", "lagta": "लगता", "lagti": "लगती", "le": "ले",
    "lekin": "लेकिन", "lena": "लेना", "liya": "लिया", "liye": "लिए", "lo": "लो",
    "log": "लोग", "maa": "माँ", "maaf": "माफ़", "magar": "मगर", "mai": "मैं",
    "main": "मैं", "maja": "मज़ा", "maza": "मज़ा", "mast": "मस्त", "mat": "मत",
    "matlab": "मतलब", "me": "में", "mein": "में", "mera": "मेरा", "mere": "मेरे",
    "meri": "मेरी", "mil": "मिल", "mila": "मिला", "milenge": "मिलेंगे", "milna": "मिलना",
    "milte": "मिलते", "mujhe": "मुझे", "na": "ना", "nahi": "नहीं", "nahin": "नहीं",
    "namaste": "नमस्ते", "naya": "नया", "nayi": "नई", "ne": "ने", "neeche": "नीचे",
    "nikal": "निकल", "oye": "ओये", "paas": "पास", "padega": "पड़ेगा", "paise": "पैसे",
    "papa": "पापा", "par": "पर", "parso": "परसों", "pata": "पता", "pe": "पे",
    "pehle": "पहले", "phir": "फिर", "pooch": "पूछ", "poocha": "पूछा", "poora": "पूरा",
    "pura": "पूरा", "pyaar": "प्यार", "pyaara": "प्यारा", "pyaari": "प्यारी", "rah": "रह",
    "raha": "रहा", "rahe": "रहे", "rahi": "रही", "rehna": "रहना", "ruk": "रुक",
    "ruko": "रुको", "saath": "साथ", "sab": "सब", "sach": "सच", "sahi": "सही",
    "samajh": "समझ", "samjhe": "समझे", "samjho": "समझो", "se": "से", "shukriya": "शुक्रिया",
    "sirf": "सिर्फ", "so": "सो", "soch": "सोच", "socha": "सोचा", "subah": "सुबह",
    "sun": "सुन", "suna": "सुना", "suno": "सुनो", "tab": "तब", "tak": "तक",
    "tera": "तेरा", "tere": "तेरे", "teri": "तेरी", "tha": "था", "the": "थे",
    "theek": "ठीक", "thi": "थी", "thik": "ठीक", "thoda": "थोड़ा", "thodi": "थोड़ी",
    "to": "तो", "toh": "तो", "tu": "तू", "tujhe": "तुझे", "tum": "तुम",
    "tumhara": "तुम्हारा", "tumhare": "तुम्हारे", "tumhari": "तुम्हारी", "udhar": "उधर",
    "unke": "उनके", "unki": "उनकी", "unse": "उनसे", "upar": "ऊपर", "us": "उस",
    "uska": "उसका", "uske": "उसके", "uski": "उसकी", "usko": "उसको", "waala": "वाला",
    "waali": "वाली", "wala": "वाला", "wali": "वाली", "wale": "वाले", "wahan": "वहाँ",
    "waise": "वैसे", "waqt": "वक्त", "woh": "वह", "wo": "वो", "ya": "या",
    "yaad": "याद", "yaar": "यार", "yahan": "यहाँ", "ye": "ये", "yeh": "यह",
    "zara": "ज़रा", "zyada": "ज़्यादा", "abey": "अबे", "abe": "अबे", "saale": "साले",
    "aaja": "आजा", "aajao": "आजाओ", "aaya": "आया", "aaye": "आए", "aayi": "आई",
    "aayega": "आयेगा", "aayegi": "आयेगी", "aayenge": "आयेंगे", "aaunga": "आऊँगा",
    "jaayega": "जायेगा", "jayega": "जायेगा", "jayegi": "जायेगी", "jayenge": "जायेंगे",
    "jaunga": "जाऊँगा", "ghoomne": "घूमने", "ghumne": "घूमने", "ghoomna": "घूमना",
    "karta": "करता", "karti": "करती", "karte": "करते", "karna": "करना",
    "karunga": "करूँगा", "karoge": "करोगे", "chalta": "चलता", "chalti": "चलती",
    "chalega": "चलेगा", "chalenge": "चलेंगे", "bolta": "बोलता", "bolti": "बोलती",
    "milega": "मिलेगा", "milegi": "मिलेगी", "sham": "शाम", "shaam": "शाम",
}

ENGLISH_LOAN_CANONICAL: dict[str, str] = {
    "actually": "एक्चुअली", "app": "ऐप", "audio": "ऑडियो", "awesome": "ऑसम",
    "basically": "बेसिकली", "best": "बेस्ट", "boss": "बॉस", "breakfast": "ब्रेकफास्ट",
    "busy": "बिज़ी", "bye": "बाय", "call": "कॉल", "calling": "कॉलिंग",
    "cancel": "कैंसल", "chat": "चैट", "check": "चेक", "chill": "चिल",
    "class": "क्लास", "clear": "क्लियर", "college": "कॉलेज", "coffee": "कॉफी",
    "connect": "कनेक्ट", "cool": "कूल", "cutie": "क्यूटी", "cute": "क्यूट",
    "deadline": "डेडलाइन", "definitely": "डेफिनेटली", "dinner": "डिनर",
    "discord": "डिस्कॉर्ड", "download": "डाउनलोड", "drink": "ड्रिंक",
    "evening": "इवनिंग", "exam": "एग्ज़ाम", "fast": "फास्ट", "file": "फाइल",
    "free": "फ्री", "friend": "फ्रेंड", "friends": "फ्रेंड्स", "game": "गेम",
    "genz": "जेन ज़ी", "girl": "गर्ल", "good": "गुड", "group": "ग्रुप",
    "hello": "हेलो", "hey": "हे", "home": "होम", "homework": "होमवर्क",
    "hour": "आवर", "important": "इम्पोर्टेंट", "india": "इंडिया", "indian": "इंडियन",
    "insta": "इंस्टा", "instagram": "इंस्टाग्राम", "issue": "इश्यू", "join": "जॉइन",
    "laptop": "लैपटॉप", "late": "लेट", "leave": "लीव", "link": "लिंक",
    "literally": "लिटरली", "live": "लाइव", "love": "लव", "lunch": "लंच",
    "maam": "मैम", "match": "मैच", "meeting": "मीटिंग", "message": "मैसेज",
    "mic": "माइक", "minute": "मिनट", "minutes": "मिनट्स", "miss": "मिस",
    "morning": "मॉर्निंग", "movie": "मूवी", "mumbai": "मुंबई", "music": "म्यूज़िक",
    "name": "नेम", "nervous": "नर्वस", "nice": "नाइस", "night": "नाइट",
    "no": "नो", "notes": "नोट्स", "number": "नंबर", "obviously": "ऑब्वियसली",
    "office": "ऑफिस", "offline": "ऑफलाइन", "ok": "ओके", "okay": "ओके",
    "online": "ऑनलाइन", "party": "पार्टी", "pc": "पीसी", "phone": "फोन",
    "plan": "प्लान", "please": "प्लीज़", "pls": "प्लीज़", "plz": "प्लीज़",
    "presentation": "प्रेज़ेंटेशन", "problem": "प्रॉब्लम", "project": "प्रोजेक्ट",
    "pune": "पुणे", "quickly": "क्विकली", "ready": "रेडी", "really": "रियली",
    "record": "रिकॉर्ड", "reply": "रिप्लाई", "restaurant": "रेस्टोरेंट", "right": "राइट",
    "room": "रूम", "sample": "सैंपल", "school": "स्कूल", "second": "सेकंड",
    "send": "सेंड", "seriously": "सीरियसली", "share": "शेयर", "sir": "सर",
    "slow": "स्लो", "song": "सॉन्ग", "sorry": "सॉरी", "sound": "साउंड",
    "start": "स्टार्ट", "stop": "स्टॉप", "super": "सुपर", "tea": "टी",
    "telegram": "टेलीग्राम", "test": "टेस्ट", "testing": "टेस्टिंग", "thank": "थैंक",
    "thanks": "थैंक्स", "time": "टाइम", "today": "टुडे", "tomorrow": "टुमॉरो",
    "try": "ट्राई", "urgent": "अर्जेंट", "video": "वीडियो", "voice": "वॉइस",
    "wait": "वेट", "whatsapp": "व्हाट्सऐप", "work": "वर्क", "yeah": "या",
    "yes": "यस", "yesterday": "यस्टरडे", "you": "यू", "delhi": "दिल्ली",
    "bengaluru": "बेंगलुरु", "bangalore": "बैंगलोर", "chennai": "चेन्नई",
    "hyderabad": "हैदराबाद", "kolkata": "कोलकाता",
    "mood": "मूड", "tension": "टेंशन", "same": "सेम", "ditto": "डिट्टो",
    "scene": "सीन", "plan": "प्लान", "traffic": "ट्रैफिक", "sorry": "सॉरी",
}

# Phonetic Roman-Hinglish digraph rules -> Devanagari fallback
_CONSONANTS: list[tuple[str, str]] = [
    ("ksh", "क्ष"), ("gya", "ज्ञ"), ("chh", "छ"),
    ("kh", "ख"), ("gh", "घ"), ("ch", "च"), ("jh", "झ"),
    ("th", "थ"), ("dh", "ध"), ("ph", "फ"), ("bh", "भ"),
    ("sh", "श"), ("ng", "ंग"), ("nk", "ंक"),
    ("k", "क"), ("g", "ग"), ("c", "क"), ("j", "ज"), ("z", "ज़"),
    ("t", "त"), ("d", "द"), ("n", "न"),
    ("p", "प"), ("f", "फ"), ("b", "ब"), ("m", "म"),
    ("y", "य"), ("r", "र"), ("l", "ल"), ("v", "व"), ("w", "व"),
    ("s", "स"), ("h", "ह"), ("q", "क"), ("x", "क्स"),
]

_VOWELS_INDEP: list[tuple[str, str]] = [
    ("aa", "आ"), ("ee", "ई"), ("ii", "ई"), ("oo", "ऊ"), ("uu", "ऊ"),
    ("ai", "ऐ"), ("au", "औ"), ("ae", "ऐ"), ("ei", "ई"), ("ou", "औ"),
    ("a", "अ"), ("i", "इ"), ("u", "उ"), ("e", "ए"), ("o", "ओ"),
]

_MATRAS: list[tuple[str, str]] = [
    ("aa", "ा"), ("ee", "ी"), ("ii", "ी"), ("oo", "ू"), ("uu", "ू"),
    ("ai", "ै"), ("au", "ौ"), ("ae", "ै"), ("ei", "ी"), ("ou", "ौ"),
    ("a", ""), ("i", "ि"), ("u", "ु"), ("e", "े"), ("o", "ो"),
]


def _phonetic_roman_to_devanagari(word: str) -> str:
    """Convert unknown Romanized Hinglish/name token into clean Devanagari syllables."""
    w = word.lower().strip("'")
    if not w:
        return ""
    out: list[str] = []
    i = 0
    n = len(w)
    while i < n:
        # Check consonant cluster / single consonant
        c_hit = None
        for pat, dev in _CONSONANTS:
            if w.startswith(pat, i):
                c_hit = (pat, dev)
                break
        if c_hit is not None:
            pat, dev = c_hit
            i += len(pat)
            # Check following vowel for matra
            v_hit = None
            for vp, vm in _MATRAS:
                if w.startswith(vp, i):
                    v_hit = (vp, vm)
                    break
            if v_hit is not None:
                vp, vm = v_hit
                i += len(vp)
                # Casual Hinglish words ending in single 'a' sound like long aa (e.g. karta, aayega)
                if vp == "a" and i == n:
                    vm = "ा"
                out.append(dev + vm)
            else:
                # Another consonant immediately follows -> halant (except end-of-word)
                if i < n and w[i].isalpha():
                    out.append(dev + "्")
                else:
                    out.append(dev)
            continue

        # Independent vowel at word start or after vowel
        v_hit = None
        for vp, vi in _VOWELS_INDEP:
            if w.startswith(vp, i):
                v_hit = (vp, vi)
                break
        if v_hit is not None:
            vp, vi = v_hit
            i += len(vp)
            out.append(vi)
            continue

        i += 1
    return "".join(out)


def _is_devanagari(tok: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in tok)


def to_unified_devanagari(text: str) -> str:
    """Convert Romanized Hinglish, Devanagari, or mixed-script text to clean Devanagari."""
    if not text or not text.strip():
        return ""
    # Replace unsupported ASCII punctuation cleanly
    text = text.replace("?", "?").replace("!", "!").replace("।", "।")
    parts = re.findall(r"[A-Za-z']+|[0-9]+|[\u0900-\u097f]+|\s+|[^\sA-Za-z0-9\u0900-\u097f]+", text)
    out_parts: list[str] = []
    for tok in parts:
        if tok.isspace() or tok.isdigit():
            out_parts.append(tok)
        elif _is_devanagari(tok):
            out_parts.append(tok)
        elif re.fullmatch(r"[A-Za-z']+", tok):
            key = tok.lower().replace("'", "")
            if key in ROMAN_HINDI_WORDS:
                out_parts.append(ROMAN_HINDI_WORDS[key])
            elif key in ENGLISH_LOAN_CANONICAL:
                out_parts.append(ENGLISH_LOAN_CANONICAL[key])
            else:
                out_parts.append(_phonetic_roman_to_devanagari(key))
        else:
            cleaned = "".join(ch for ch in tok if ch in ALLOWED_PUNCT)
            if cleaned:
                out_parts.append(cleaned)
    res = re.sub(r"\s+", " ", "".join(out_parts)).strip()
    if res and res[-1] not in ".!?।":
        res += "।"
    return res


_ENGLISH_CORE_WORDS: set[str] = {
    "a", "about", "after", "all", "already", "also", "am", "an", "and", "any", "are",
    "around", "as", "ask", "at", "back", "bad", "be", "because", "been", "before",
    "best", "better", "between", "big", "both", "bro", "but", "by", "bye", "call",
    "came", "can", "come", "coming", "could", "day", "did", "do", "does", "doing",
    "done", "down", "during", "each", "even", "every", "feel", "few", "find", "first",
    "for", "from", "get", "getting", "give", "go", "going", "gone", "good", "got",
    "great", "guys", "had", "has", "have", "having", "he", "hello", "help", "her",
    "here", "hey", "hi", "him", "his", "home", "how", "i", "if", "in", "into", "is",
    "it", "its", "just", "keep", "know", "last", "late", "let", "like", "little",
    "long", "look", "lot", "love", "made", "make", "many", "may", "me", "mean",
    "might", "more", "most", "much", "must", "my", "name", "need", "never", "new",
    "next", "nice", "no", "not", "now", "of", "off", "ok", "okay", "old", "on",
    "once", "one", "only", "or", "other", "our", "out", "over", "own", "part",
    "people", "place", "please", "pls", "plz", "put", "really", "right", "said",
    "same", "say", "see", "she", "should", "show", "since", "so", "some", "someone",
    "something", "soon", "sorry", "start", "still", "stop", "such", "sure", "take",
    "tell", "than", "thank", "thanks", "that", "the", "their", "them", "then",
    "there", "these", "they", "thing", "think", "this", "those", "though", "three",
    "time", "to", "today", "tomorrow", "too", "try", "two", "up", "us", "use",
    "very", "wait", "want", "was", "way", "we", "week", "weekend", "well", "were",
    "what", "when", "where", "which", "while", "who", "why", "will", "with", "work",
    "working", "world", "would", "yeah", "year", "yes", "yesterday", "you", "your",
} | set(ENGLISH_LOAN_CANONICAL.keys())


def to_indicf5_hinglish(text: str) -> str:
    """Hybrid Hinglish normalizer for IndicF5-Hinglish:
    - Preserves real English words in clean Latin ASCII (where IndicF5-Hinglish excels).
    - Maps Romanized Hindi words & unknown phonetic Hindi syllables to exact Devanagari
      so Hindi words never get read with weird Westernized spelling.
    """
    if not text or not text.strip():
        return ""
    parts = re.findall(r"[A-Za-z']+|[0-9]+|[\u0900-\u097f]+|\s+|[^\sA-Za-z0-9\u0900-\u097f]+", text)
    out_parts: list[str] = []
    for tok in parts:
        if tok.isspace() or tok.isdigit() or _is_devanagari(tok):
            out_parts.append(tok)
        elif re.fullmatch(r"[A-Za-z']+", tok):
            key = tok.lower().replace("'", "")
            if key in ROMAN_HINDI_WORDS:
                out_parts.append(ROMAN_HINDI_WORDS[key])
            elif key in _ENGLISH_CORE_WORDS:
                out_parts.append(tok)
            else:
                out_parts.append(_phonetic_roman_to_devanagari(key))
        else:
            cleaned = "".join(ch for ch in tok if ch in ALLOWED_PUNCT)
            if cleaned:
                out_parts.append(cleaned)
    res = re.sub(r"\s+", " ", "".join(out_parts)).strip()
    if res and res[-1] not in ".!?।":
        res += "।"
    return res
