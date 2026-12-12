"""B2 — prétraitement du texte des annonces (désignation + description).

Étapes, dans l'ordre :
1. décodage des entités HTML (&eacute;, &amp;, &#39;…), y compris doublement encodées ;
2. suppression des balises HTML (<br>, <p>, <li>…) remplacées par un espace ;
3. normalisation Unicode NFC, suppression des caractères de contrôle, espaces insécables -> espace ;
4. réduction des espaces multiples ;
5. descriptions vides ou absentes : chaîne vide + indicateur `desc_empty` (la désignation seule est alors utilisée) ;
6. description identique à la désignation (ou la contenant seulement) : non répétée.

Deux sorties :
- `text` : texte « brut nettoyé » pour le transformer (la casse et les accents portent de l'information) ;
- `text_tfidf` : version en minuscules, accents conservés, chiffres regroupés, pour la baseline TF-IDF.
"""
import html
import re
import unicodedata

import pandas as pd

TAG = re.compile(r"<[^>]+>")
CTRL = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f]")
SPACES = re.compile(r"\s+")
DIGITS = re.compile(r"\d+")


def clean(s) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = str(s)
    for _ in range(2):                    # entités doublement encodées : &amp;eacute;
        s = html.unescape(s)
    s = TAG.sub(" ", s)
    s = unicodedata.normalize("NFC", s)
    s = s.replace(" ", " ").replace("​", "")
    s = CTRL.sub(" ", s)
    return SPACES.sub(" ", s).strip()


def for_tfidf(s: str) -> str:
    s = s.lower()
    s = DIGITS.sub(" 0 ", s)              # les nombres exacts (réf., tailles) n'aident pas à généraliser
    return SPACES.sub(" ", s).strip()


def build_text(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["designation_clean"] = out["designation"].map(clean)
    out["description_clean"] = out["description"].map(clean)
    same = out["description_clean"].str.lower() == out["designation_clean"].str.lower()
    out.loc[same, "description_clean"] = ""
    out["desc_empty"] = out["description_clean"].eq("")
    out["text"] = [d if e else f"{d} . {x}" for d, x, e in zip(out["designation_clean"], out["description_clean"], out["desc_empty"])]
    out["text_tfidf"] = out["text"].map(for_tfidf)
    out["n_chars"] = out["text"].str.len()
    return out
