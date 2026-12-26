import pytest

from ml.sentence_generator import INITIAL_VOCABULARY, generate_sentence


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (["I", "WATER", "NEED"], "I need water."),
        (["I", "DOCTOR", "NEED"], "I need a doctor."),
        (["I", "WATER", "WANT"], "I want water."),
        (["YOU", "FOOD", "WANT"], "You want food."),
        (["I", "HELP", "NEED"], "I need help."),
        (["WATER", "NEED"], "Need water."),
        (["WATER", "WANT"], "Want water."),
        (["I", "GO", "HOSPITAL"], "I go to the hospital."),
        (["I", "HOSPITAL", "GO"], "I go to the hospital."),
        (["YOU", "GO", "HOSPITAL"], "You go to the hospital."),
        (["I", "GO"], "I go."),
        (["YOU", "COME"], "You come."),
        (["COME", "HOSPITAL"], "Come to the hospital."),
        (["GO"], "Go."),
        (["I", "GOOD"], "I am good."),
        (["YOU", "BAD"], "You are bad."),
        (["I", "PAIN"], "I am in pain."),
        (["PLEASE", "HELP"], "Please help."),
        (["PLEASE", "STOP"], "Please stop."),
        (["HELLO"], "Hello."),
        (["THANK YOU"], "Thank you."),
        (["YES"], "Yes."),
        (["NO"], "No."),
        (["water", "need"], "Need water."),
        (["thank_you"], "Thank you."),
    ],
)
def test_english_sentence_rules(tokens, expected):
    result = generate_sentence(tokens, "en")
    assert result["sentence"] == expected
    assert result["language"] == "en"
    assert result["editable"] is True


def test_unknown_custom_signs_are_joined_literally_without_inventing_details():
    result = generate_sentence(["CUSTOM SIGN", "WATER"], "en")
    assert result["sentence"] == "Custom sign water."
    assert result["rule"] == "literal_join"
    result = generate_sentence(["I", "CUSTOM SIGN"], "en")
    assert result["sentence"] == "I custom sign."
    assert "need" not in result["sentence"].lower()


def test_empty_and_punctuation_handling():
    assert generate_sentence([], "en")["sentence"] == ""
    assert generate_sentence(["", "   "], "ta")["sentence"] == ""
    result = generate_sentence(["I", "WATER", "NEED"], "en")
    assert result["sentence"].count(".") == 1
    assert result["tokens"] == ["I", "WATER", "NEED"]


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (["I", "WATER", "NEED"], "எனக்கு தண்ணீர் தேவை."),
        (["I", "DOCTOR", "NEED"], "எனக்கு மருத்துவர் தேவை."),
        (["YOU", "FOOD", "WANT"], "உங்களுக்கு உணவு வேண்டும்."),
        (["I", "GO", "HOSPITAL"], "நான் மருத்துவமனைக்குச் செல்கிறேன்."),
        (["GO", "HOSPITAL"], "மருத்துவமனைக்குச் செல்லுங்கள்."),
        (["I", "GOOD"], "நான் நன்றாக இருக்கிறேன்."),
        (["HELLO"], "வணக்கம்."),
        (["THANK YOU"], "நன்றி."),
    ],
)
def test_tamil_sentence_templates(tokens, expected):
    result = generate_sentence(tokens, "ta")
    assert result["sentence"] == expected
    assert result["language"] == "ta"


def test_tamil_literal_fallback_and_unsupported_language():
    result = generate_sentence(["WATER", "CUSTOM SIGN"], "ta")
    assert result["rule"] == "literal_join"
    assert "தண்ணீர்" in result["sentence"]
    with pytest.raises(ValueError, match="Unsupported language"):
        generate_sentence(["HELLO"], "fr")


@pytest.mark.parametrize("language", ["en", "ta"])
@pytest.mark.parametrize("tokens", [["GO", "COME"], ["GO", "HOSPITAL", "NO"]])
def test_ambiguous_motion_preserves_all_words(language, tokens):
    result = generate_sentence(tokens, language)
    assert result["rule"] == "literal_join"
    assert len(result["sentence"].split()) == len(tokens)


def test_initial_vocabulary_has_required_starter_labels():
    required = {
        "HELLO", "THANK YOU", "YES", "NO", "HELP", "WATER", "FOOD", "DOCTOR", "HOSPITAL", "PAIN",
        "STOP", "PLEASE", "GOOD", "BAD", "I", "YOU", "WANT", "NEED", "GO", "COME",
    }
    assert required.issubset(set(INITIAL_VOCABULARY))
    assert len(INITIAL_VOCABULARY) == 20
