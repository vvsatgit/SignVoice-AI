"""Rule-based sentence generation for recognised sign sequences.

Indian Sign Language has its own grammar, and word order often differs from
English. The rules below are a transparent, editable starting point for the
initial vocabulary. They must be validated with fluent ISL signers before use
in real communication. No details are added that the signer did not express:
if no rule matches, tokens are joined literally in the order they were signed.
"""

from __future__ import annotations

import re
from typing import Iterable

SUPPORTED_LANGUAGES = ("en", "ta")

# Canonical vocabulary and display meanings. Gesture definitions are not stored
# here: the application learns each sign from recorded landmark samples.
SIGN_VOCABULARY: dict[str, dict[str, str]] = {
    "HELLO": {"meaning": "A greeting used when meeting someone.", "category": "Greeting"},
    "THANK YOU": {"meaning": "An expression of gratitude.", "category": "Greeting"},
    "YES": {"meaning": "Agreement or affirmation.", "category": "Response"},
    "NO": {"meaning": "Refusal or negation.", "category": "Response"},
    "HELP": {"meaning": "A request for or offer of assistance.", "category": "Need"},
    "WATER": {"meaning": "Water or a request for water.", "category": "Basic need"},
    "FOOD": {"meaning": "Food or a request for food.", "category": "Basic need"},
    "DOCTOR": {"meaning": "A medical doctor.", "category": "Health"},
    "HOSPITAL": {"meaning": "A hospital or clinic.", "category": "Health"},
    "PAIN": {"meaning": "Physical pain or discomfort.", "category": "Health"},
    "STOP": {"meaning": "A request or instruction to stop.", "category": "Instruction"},
    "PLEASE": {"meaning": "A polite request marker.", "category": "Courtesy"},
    "GOOD": {"meaning": "Something positive or well.", "category": "Description"},
    "BAD": {"meaning": "Something negative or unwell.", "category": "Description"},
    "I": {"meaning": "The person signing (first person).", "category": "Pronoun"},
    "YOU": {"meaning": "The person being addressed (second person).", "category": "Pronoun"},
    "WANT": {"meaning": "Desire for something.", "category": "Need"},
    "NEED": {"meaning": "Necessity of something.", "category": "Need"},
    "GO": {"meaning": "Movement away from the current place.", "category": "Action"},
    "COME": {"meaning": "Movement toward the speaker or a place.", "category": "Action"},
}

INITIAL_VOCABULARY = list(SIGN_VOCABULARY.keys())

EN_WORDS: dict[str, str] = {
    "HELLO": "hello",
    "THANK YOU": "thank you",
    "YES": "yes",
    "NO": "no",
    "HELP": "help",
    "WATER": "water",
    "FOOD": "food",
    "DOCTOR": "doctor",
    "HOSPITAL": "hospital",
    "PAIN": "pain",
    "STOP": "stop",
    "PLEASE": "please",
    "GOOD": "good",
    "BAD": "bad",
    "I": "I",
    "YOU": "you",
    "WANT": "want",
    "NEED": "need",
    "GO": "go",
    "COME": "come",
}

TA_WORDS: dict[str, str] = {
    "HELLO": "வணக்கம்",
    "THANK YOU": "நன்றி",
    "YES": "ஆம்",
    "NO": "இல்லை",
    "HELP": "உதவி",
    "WATER": "தண்ணீர்",
    "FOOD": "உணவு",
    "DOCTOR": "மருத்துவர்",
    "HOSPITAL": "மருத்துவமனை",
    "PAIN": "வலி",
    "STOP": "நிற்கவும்",
    "PLEASE": "தயவுசெய்து",
    "GOOD": "நல்லது",
    "BAD": "மோசமானது",
    "I": "நான்",
    "YOU": "நீங்கள்",
    "WANT": "வேண்டும்",
    "NEED": "தேவை",
    "GO": "செல்",
    "COME": "வா",
}

# Countable objects that take an article in the "I need/want X" rule.
EN_ARTICLE_OBJECTS = {"DOCTOR": "a doctor", "HOSPITAL": "a hospital"}
EN_UNCOUNT_OBJECTS = {"WATER", "FOOD", "HELP", "PAIN"}
TA_OBJECTS = {
    "WATER": "தண்ணீர்",
    "FOOD": "உணவு",
    "HELP": "உதவி",
    "DOCTOR": "மருத்துவர்",
    "HOSPITAL": "மருத்துவமனை",
    "PAIN": "வலி",
    "YOU": "உங்களை",
    "I": "என்னை",
}
TA_DATIVE = {"I": "எனக்கு", "YOU": "உங்களுக்கு"}
TA_PLACES = {"HOSPITAL": "மருத்துவமனை"}


def canonical_token(token: str) -> str:
    """Normalise a token for sentence generation."""
    return re.sub(r"[_\-\s]+", " ", str(token).strip().upper()).strip()


def _clean_tokens(tokens: Iterable[str]) -> list[str]:
    cleaned: list[str] = []
    for token in tokens:
        if token is None:
            continue
        value = canonical_token(token)
        if value:
            cleaned.append(value)
    return cleaned


def _capitalise(sentence: str) -> str:
    if not sentence:
        return sentence
    return sentence[0].upper() + sentence[1:]


def _punctuate(sentence: str) -> str:
    sentence = re.sub(r"\s+", " ", sentence).strip()
    if not sentence:
        return ""
    sentence = sentence.rstrip(".!?")
    return sentence + "."


def _en_word(token: str) -> str:
    return EN_WORDS.get(token, token.lower().replace("_", " "))


def _ta_word(token: str) -> str:
    return TA_WORDS.get(token, token)


def _en_object_phrase(objects: list[str]) -> str:
    parts: list[str] = []
    for token in objects:
        if token in EN_ARTICLE_OBJECTS:
            parts.append(EN_ARTICLE_OBJECTS[token])
        elif token in EN_UNCOUNT_OBJECTS or token in {"I", "YOU"}:
            parts.append("me" if token == "I" else _en_word(token))
        else:
            parts.append(_en_word(token))
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _en_subject(token: str) -> str:
    return {"I": "I", "YOU": "You"}.get(token, _capitalise(_en_word(token)))


def _motion_template(tokens: list[str]) -> bool:
    # Never drop a second action, a negation or an extra object.
    tail = tokens[1:] if tokens and tokens[0] in {"I", "YOU"} else tokens
    return any(tail in ([verb], [verb, "HOSPITAL"], ["HOSPITAL", verb])
               for verb in ("GO", "COME"))


def _generate_en(tokens: list[str]) -> tuple[str, str]:
    n = len(tokens)
    if n == 0:
        return "", "empty"

    # Greetings and fixed expressions with no extra content.
    if tokens == ["THANK YOU"]:
        return "Thank you.", "fixed_expression"
    if tokens == ["HELLO"]:
        return "Hello.", "fixed_expression"
    if tokens == ["PLEASE"]:
        return "Please.", "fixed_expression"

    # Polite prefix: PLEASE + remainder.
    if tokens[0] == "PLEASE" and n > 1:
        remainder, _ = _generate_en(tokens[1:])
        if remainder:
            return _punctuate("Please " + remainder[0].lower() + remainder[1:]), "polite_prefix"
        return "Please.", "fixed_expression"

    # Subject + GOOD/BAD -> copula.
    if n == 2 and tokens[0] in {"I", "YOU"} and tokens[1] in {"GOOD", "BAD"}:
        copula = "am" if tokens[0] == "I" else "are"
        return _punctuate(f"{_en_subject(tokens[0])} {copula} {tokens[1].lower()}"), "subject_adjective"

    # I + PAIN -> I am in pain.
    if tokens == ["I", "PAIN"]:
        return "I am in pain.", "subject_state"

    # Subject + object(s) + NEED/WANT (ISL-style topic order).
    if tokens[-1] in {"NEED", "WANT"}:
        verb = tokens[-1].lower()
        prefix = tokens[:-1]
        subject: str | None = None
        if prefix and prefix[0] in {"I", "YOU"}:
            subject = _en_subject(prefix[0])
            objects = prefix[1:]
        else:
            objects = prefix
        if objects:
            obj_phrase = _en_object_phrase(objects)
            if subject:
                return _punctuate(f"{subject} {verb} {obj_phrase}"), "subject_object_verb"
            return _punctuate(f"{_capitalise(verb)} {obj_phrase}"), "object_verb"

    # GO / COME with a place, in either ISL-style or English-style order.
    if _motion_template(tokens):
        action = "GO" if "GO" in tokens else "COME"
        verb = "go" if action == "GO" else "come"
        others = [t for t in tokens if t not in {"GO", "COME"}]
        subject_token = others[0] if others and others[0] in {"I", "YOU"} else None
        rest = others[1:] if subject_token else others
        if rest:
            # HOSPITAL is the only place noun in the starter vocabulary.
            place_phrase = "to the hospital" if rest[0] == "HOSPITAL" else "to " + _en_object_phrase(rest)
            if subject_token:
                subject = _en_subject(subject_token)
                return _punctuate(f"{subject} {verb} {place_phrase}"), "subject_go_place"
            return _punctuate(f"{_capitalise(verb)} {place_phrase}"), "go_place"
        if subject_token:
            subject = _en_subject(subject_token)
            return _punctuate(f"{subject} {verb}"), "subject_go"
        return _punctuate(_capitalise(verb)), "imperative"

    # Single known words.
    if n == 1:
        token = tokens[0]
        if token in {"I", "YOU"}:
            return _punctuate(_en_subject(token)), "single_word"
        return _punctuate(_capitalise(_en_word(token))), "single_word"

    # Literal fallback: never add words the signer did not sign.
    words = [_en_word(token) for token in tokens]
    if words and words[0] == "i":
        words[0] = "I"
    return _punctuate(_capitalise(" ".join(words))), "literal_join"


def _ta_object_phrase(objects: list[str]) -> str:
    return " ".join(TA_OBJECTS.get(token, _ta_word(token)) for token in objects)


def _generate_ta(tokens: list[str]) -> tuple[str, str]:
    n = len(tokens)
    if n == 0:
        return "", "empty"

    if tokens == ["THANK YOU"]:
        return "நன்றி.", "fixed_expression"
    if tokens == ["HELLO"]:
        return "வணக்கம்.", "fixed_expression"
    if tokens == ["PLEASE"]:
        return "தயவுசெய்து.", "fixed_expression"

    if tokens[0] == "PLEASE" and n > 1:
        remainder, _ = _generate_ta(tokens[1:])
        return _punctuate("தயவுசெய்து " + remainder), "polite_prefix"

    if n == 2 and tokens[0] in {"I", "YOU"} and tokens[1] in {"GOOD", "BAD"}:
        if tokens[0] == "I":
            phrase = "நான் நன்றாக இருக்கிறேன்" if tokens[1] == "GOOD" else "நான் மோசமாக இருக்கிறேன்"
        else:
            phrase = "நீங்கள் நன்றாக இருக்கிறீர்கள்" if tokens[1] == "GOOD" else "நீங்கள் மோசமாக இருக்கிறீர்கள்"
        return _punctuate(phrase), "subject_adjective"

    if tokens == ["I", "PAIN"]:
        return "எனக்கு வலி.", "subject_state"

    # Subject + object(s) + NEED/WANT -> dative subject + object + verb.
    if tokens[-1] in {"NEED", "WANT"}:
        verb_ta = "தேவை" if tokens[-1] == "NEED" else "வேண்டும்"
        prefix = tokens[:-1]
        if prefix and prefix[0] in {"I", "YOU"}:
            dative = TA_DATIVE[prefix[0]]
            objects = prefix[1:]
            if objects:
                return _punctuate(f"{dative} {_ta_object_phrase(objects)} {verb_ta}"), "dative_object_verb"
            return _punctuate(f"{TA_WORDS[prefix[0]]} {_ta_word(tokens[-1])}"), "literal_join"
        if prefix:
            return _punctuate(f"{_ta_object_phrase(prefix)} {verb_ta}"), "object_verb"

    # GO / COME with a place.
    if _motion_template(tokens):
        action = "GO" if "GO" in tokens else "COME"
        others = [t for t in tokens if t not in {"GO", "COME"}]
        subject_token = others[0] if others and others[0] in {"I", "YOU"} else None
        rest = others[1:] if subject_token else others
        if rest:
            place = TA_PLACES.get(rest[0], _ta_object_phrase(rest) + "க்கு")
            if action == "GO":
                place_go = "மருத்துவமனைக்குச்" if rest[0] == "HOSPITAL" else place.replace("க்கு", "க்குச்")
                if subject_token == "I":
                    return _punctuate(f"நான் {place_go} செல்கிறேன்"), "subject_go_place"
                if subject_token == "YOU":
                    return _punctuate(f"நீங்கள் {place_go} செல்கிறீர்கள்"), "subject_go_place"
                return _punctuate(f"{place_go} செல்லுங்கள்"), "go_place"
            if subject_token == "I":
                return _punctuate(f"நான் {place} வருகிறேன்"), "subject_come_place"
            if subject_token == "YOU":
                return _punctuate(f"நீங்கள் {place} வருகிறீர்கள்"), "subject_come_place"
            return _punctuate(f"{place} வாருங்கள்"), "come_place"
        if subject_token == "I":
            return _punctuate(f"நான் {'செல்கிறேன்' if action == 'GO' else 'வருகிறேன்'}"), "subject_go"
        if subject_token == "YOU":
            return _punctuate(f"நீங்கள் {'செல்கிறீர்கள்' if action == 'GO' else 'வருகிறீர்கள்'}"), "subject_go"
        return _punctuate("செல்லுங்கள்" if action == "GO" else "வாருங்கள்"), "imperative"

    if n == 1:
        token = tokens[0]
        if token in TA_WORDS:
            return _punctuate(TA_WORDS[token]), "single_word"
        return _punctuate(token), "single_word"

    words = [_ta_word(token) for token in tokens]
    return _punctuate(" ".join(words)), "literal_join"


def generate_sentence(tokens: Iterable[str], language: str = "en") -> dict:
    """Generate a spoken sentence from recognised sign tokens.

    Returns a dictionary with tokens, language, sentence, rule and editable.
    """
    lang = (language or "en").strip().lower()
    if lang not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language '{language}'. Use 'en' or 'ta'.")
    cleaned = _clean_tokens(tokens)
    if lang == "ta":
        sentence, rule = _generate_ta(cleaned)
    else:
        sentence, rule = _generate_en(cleaned)
    return {
        "tokens": cleaned,
        "language": lang,
        "sentence": sentence,
        "rule": rule,
        "editable": True,
    }


__all__ = [
    "INITIAL_VOCABULARY",
    "SIGN_VOCABULARY",
    "SUPPORTED_LANGUAGES",
    "canonical_token",
    "generate_sentence",
]
