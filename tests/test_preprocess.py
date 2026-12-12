import pandas as pd

from src.nlp.preprocess import build_text, clean, for_tfidf


def test_clean_html_entities_and_tags():
    s = "Coque&nbsp;<b>iPhone</b> &eacute;tanche<br/>noire &amp;amp; rouge"
    assert clean(s) == "Coque iPhone étanche noire & rouge"


def test_clean_empty_values():
    assert clean(None) == ""
    assert clean(float("nan")) == ""
    assert clean("   ") == ""


def test_clean_nfc_and_controls():
    assert clean("été\u0007") == "été"


def test_for_tfidf_lower_and_digits():
    assert for_tfidf("Lot de 12 Piles AA") == "lot de 0 piles aa"


def test_build_text_handles_empty_and_duplicate_description():
    df = pd.DataFrame({
        "designation": ["Jeu PS4 FIFA", "Tapis de yoga", "Lampe LED"],
        "description": [None, "Tapis de yoga", "<p>Lampe 10&nbsp;W</p>"],
    })
    out = build_text(df)
    assert out["desc_empty"].tolist() == [True, True, False]
    assert out["text"].tolist() == ["Jeu PS4 FIFA", "Tapis de yoga", "Lampe LED . Lampe 10 W"]
