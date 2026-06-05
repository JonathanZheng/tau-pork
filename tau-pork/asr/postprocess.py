import re
from num2words import num2words
import cn2an
import opencc

_opencc = opencc.OpenCC("t2s")

# Tamil number words for 0-9999
_TAMIL_ONES = ["", "ஒன்று", "இரண்டு", "மூன்று", "நான்கு", "ஐந்து",
               "ஆறு", "ஏழு", "எட்டு", "ஒன்பது"]
_TAMIL_TEENS = ["பத்து", "பதினொன்று", "பன்னிரண்டு", "பதிமூன்று",
                "பதினான்கு", "பதினைந்து", "பதினாறு", "பதினேழு",
                "பதினெட்டு", "பத்தொன்பது"]
_TAMIL_TENS = ["", "", "இருபது", "முப்பது", "நாற்பது", "ஐம்பது",
               "அறுபது", "எழுபது", "எண்பது", "தொண்ணூறு"]


def _num_to_tamil(n: int) -> str:
    if n == 0:
        return "சுழியம்"
    if n < 10:
        return _TAMIL_ONES[n]
    if n < 20:
        return _TAMIL_TEENS[n - 10]
    if n < 100:
        tens = _TAMIL_TENS[n // 10]
        ones = _TAMIL_ONES[n % 10]
        return tens + (" " + ones if ones else "")
    if n < 1000:
        hundreds = ("நூறு" if n // 100 == 1
                    else _TAMIL_ONES[n // 100] + " நூறு")
        rest = _num_to_tamil(n % 100) if n % 100 else ""
        return hundreds + (" " + rest if rest else "")
    thousands = ("ஆயிரம்" if n // 1000 == 1
                 else _TAMIL_ONES[n // 1000] + " ஆயிரம்")
    rest = _num_to_tamil(n % 1000) if n % 1000 else ""
    return thousands + (" " + rest if rest else "")


# Only convert isolated digit sequences — not codes like "CGC-2", "sample_3", or "09:15"
_DIGIT_RE = re.compile(r'(?<![A-Za-z0-9\-_])(\d{1,5})(?![A-Za-z0-9\-_])')


def postprocess(text: str, language: str) -> str:
    if language == "chinese":
        text = _DIGIT_RE.sub(lambda m: cn2an.an2cn(int(m.group(1))), text)
        text = _opencc.convert(text)
        return text

    if language == "english":
        def _en(m):
            n = int(m.group(1))
            return num2words(n, lang="en") if n <= 99999 else m.group(0)
        return _DIGIT_RE.sub(_en, text)

    if language == "malay":
        def _ms(m):
            n = int(m.group(1))
            return num2words(n, lang="id") if n <= 99999 else m.group(0)
        return _DIGIT_RE.sub(_ms, text)

    if language == "tamil":
        def _ta(m):
            n = int(m.group(1))
            return _num_to_tamil(n) if n <= 9999 else m.group(0)
        return _DIGIT_RE.sub(_ta, text)

    return text