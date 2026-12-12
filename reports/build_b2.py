"""Rapport B2 (texte) : HTML -> reports/B2_rapport_nlp.pdf.

Lit les sorties de src/nlp (outputs/nlp/tfidf, outputs/nlp/camembert), outputs/explore.json,
la configuration et les commentaires de reports/comments/b2.yaml.
Usage : python -m reports.build_b2
"""
import html
import json

import pandas as pd
import yaml

from reports.common import html_doc, img, nb, pct, table, to_pdf
from reports.figs import learning_curves, per_class_f1, top_confusions
from src.common.config import ROOT, load_config, resolve
from src.nlp.preprocess import build_text, clean

OUT = ROOT / "outputs" / "nlp"
FAM = {"A": "frontière de taxonomie", "B": "information absente du texte (état, lot, format)", "C": "indice trompeur dans le texte", "D": "étiquette douteuse"}
EXAMPLE_ID = 47064          # annonce du sous-échantillon montrée avant / après nettoyage
TERM_CLASSES = [2905, 2583, 1160, 1320, 2403, 1281, 2705, 10]


def esc(s, n=None):
    s = "" if pd.isna(s) else str(s)
    return html.escape(s if n is None or len(s) <= n else s[:n].rsplit(" ", 1)[0] + " …")


def main():
    cfg = load_config("configs/nlp.yaml")
    dcfg = load_config("configs/data.yaml")
    names = {int(k): v for k, v in yaml.safe_load(open(ROOT / "configs/classes.yaml")).items()}
    stats = json.load(open(resolve(dcfg["processed_dir"]) / "split_stats.json"))
    ex = json.load(open(ROOT / "outputs/explore.json"))
    com = yaml.safe_load(open(ROOT / "reports/comments/b2.yaml"))
    b, t = cfg["baseline"], cfg["transformer"]

    mt = json.load(open(OUT / "tfidf/metrics.json"))
    pt = pd.read_csv(OUT / "tfidf/per_class.csv")
    qt = pd.read_csv(OUT / "tfidf/test_predictions.csv")
    grid = pd.read_csv(OUT / "tfidf/grid.csv")
    terms = pd.read_csv(OUT / "tfidf/top_terms.csv")
    mc = json.load(open(OUT / "camembert/metrics.json"))
    pc = pd.read_csv(OUT / "camembert/per_class.csv")
    qc = pd.read_csv(OUT / "camembert/test_predictions.csv")
    hc = pd.read_csv(OUT / "camembert/history.csv")
    tl = json.load(open(OUT / "camembert/token_lengths.json"))
    errs = pd.read_csv(OUT / "camembert/errors/errors.csv")

    m = qc.merge(qt[["row_id", "pred"]], on="row_id", suffixes=("", "_t"))
    ok_c, ok_t = m.pred == m.label, m.pred_t == m.label
    gain = pc.set_index("prdtypecode").f1 - pt.set_index("prdtypecode").f1
    same = int((errs.tfidf_pred_code == errs.pred_code).sum())
    fam_count = pd.Series([v[0] for v in com["errors"].values()]).value_counts()
    split = build_text(pd.read_csv(resolve(dcfg["processed_dir"]) / "split.csv"))
    raw = split.set_index("row_id").loc[EXAMPLE_ID]
    sub_missing = split.description.isna().mean()
    sub_dup = (split.description.notna() & split.description_clean.eq("")).mean()
    dup_text = int(split[split.split == "test"].text.isin(set(split[split.split == "train"].text)).sum())
    n_err_empty = int(errs.desc_empty.sum())
    delta = mc["f1_weighted"] - mt["f1_weighted"]

    def kpi(v, label):
        return f'<div class="kpi"><div class="v">{v}</div><div class="l">{label}</div></div>'

    def m_row(name, mm, extra):
        return [name, extra, nb(mm["f1_weighted"], 3), nb(mm["f1_macro"], 3), pct(mm["accuracy"]), pct(mm["top3_accuracy"]) if "top3_accuracy" in mm else "–",
                nb(mm["f1_weighted_desc_empty"], 3), nb(mm["f1_weighted_desc_present"], 3)]

    gtab = grid.pivot(index="model", columns="C", values="val_f1_weighted")
    gbest = grid.val_f1_weighted.max()
    grows = [[mod] + [f"<b>{nb(v, 4)}</b>" if v == gbest else nb(v, 4) for v in gtab.loc[mod]] for mod in gtab.index]

    def top(code, typ, k=7):
        s = terms[(terms.prdtypecode == code) & (terms.type == typ)].sort_values("rank").term.head(k)
        return ", ".join(esc(x) if typ == "mots" else "<code>" + esc(x).replace(" ", "␣") + "</code>" for x in s)

    body = f"""
<div class="cover"><h1>B2 — Classification des annonces par le texte : TF-IDF contre CamemBERT</h1>
<div class="sub">Rattrapage MD5 · Classification multimodale · Rakuten France (challenge ENS n° 35)</div>
<div class="meta">Kadiatou Aliou DIALLO · Mastère Data &amp; IA · HETIC · décembre 2026 · code : dépôt Git <code>classification-produits</code></div></div>

<div class="kpis">{kpi(nb(mc['f1_weighted'], 3), "F1 pondéré test — CamemBERT")}{kpi(nb(mt['f1_weighted'], 3), "F1 pondéré test — TF-IDF + SVM")}
{kpi(("+" if delta >= 0 else "") + nb(delta * 100, 1) + " pts", "écart CamemBERT − baseline")}{kpi(pct(ex['share_desc_empty_after_cleaning'], 0), "annonces sans description utile")}</div>

<p><b>En bref.</b> Sur le même découpage que B1 ({nb(stats['split_counts']['train'])} / {nb(stats['split_counts']['val'])} / {nb(stats['split_counts']['test'])} annonces, 27 classes),
CamemBERT-base ajusté atteint un F1 pondéré de <b>{nb(mc['f1_weighted'], 3)}</b> sur le test, contre {nb(mt['f1_weighted'], 3)} pour une baseline
TF-IDF (mots et caractères) + SVM linéaire déjà solide. Le texte est bien plus informatif que l'image (F1 de 0,662 en B1).
La difficulté principale vient des {pct(ex['share_desc_empty_after_cleaning'], 0)} d'annonces réduites à leur titre.</p>

<h2>1. Données et prétraitement</h2>
<p>Chaque annonce a une <b>désignation</b> (titre, médiane de {nb(ex['designation_chars_median'])} caractères) et une <b>description</b> facultative
(médiane de {nb(ex['description_chars_median_nonempty'])} caractères quand elle existe). Les annonces proviennent de nombreux vendeurs :
balisage HTML, entités, textes en anglais ou en allemand, références produit. Les constats faits sur les {nb(stats['n_subset'])} annonces du sous-échantillon
(<code>src/data/explore.py</code> et <code>src/nlp/preprocess.py</code>) fixent les traitements. Les libellés de classes cités sont <b>indicatifs</b> : le jeu ne fournit que des codes,
et ces libellés ont été déduits de la lecture d'annonces (<code>configs/classes.yaml</code>).</p>
{table(["Constat", "Part", "Traitement (src/nlp/preprocess.py)"], [
        ["Description absente", pct(sub_missing), "chaîne vide + indicateur <code>desc_empty</code> ; le titre seul est utilisé"],
        ["Description contenant des balises HTML", pct(ex['share_desc_with_html']), "balises remplacées par un espace (pour ne pas coller les mots de deux paragraphes)"],
        ["Texte contenant des entités HTML (&amp;eacute; …)", pct(ex['share_text_with_entities']), "double <code>html.unescape</code> : certaines entités sont encodées deux fois (&amp;amp;eacute;)"],
        ["Description identique au titre, ou vide une fois les balises retirées", pct(sub_dup), "description vidée pour ne pas compter deux fois les mêmes mots"],
        ["Espaces insécables, caractères de contrôle", "–", "normalisation Unicode NFC, remplacement par des espaces, réduction des espaces multiples"],
        ["Vide après nettoyage (total)", pct(ex['share_desc_empty_after_cleaning']), "suivi à part dans les métriques (F1 « sans description » / « avec description »)"],
    ], align=["l", "r", "l"])}
<div class="box small"><b>Exemple (annonce {EXAMPLE_ID}, classe {int(raw.prdtypecode)}).</b><br>
<b>Brut :</b> <code>{esc(raw.description)}</code><br><b>Nettoyé :</b> {esc(clean(raw.description))}</div>
<p><b>Deux versions du texte.</b> Pour CamemBERT, le texte nettoyé garde la casse, les accents et la ponctuation : son tokenizer
SentencePiece et le pré-entraînement en tirent parti. Pour le TF-IDF, on passe en minuscules et on remplace chaque nombre par « 0 »,
en faisant l'hypothèse que les références, dimensions et prix exacts se généralisent mal. Ce « 0 » isolé est ignoré par le TF-IDF de mots
(jetons d'au moins deux caractères), mais reste visible pour le TF-IDF de caractères. On ne supprime pas les mots vides : les n-grammes « jeu en », « de jardin »
ou « pour chien » sont discriminants. Les descriptions vides ne sont pas complétées artificiellement : c'est une caractéristique de la classe
(97 % des lots de livres 2403 et 95 % des cartes 1160 n'en ont pas, contre 0 % des jeux PC 2905).</p>

<h2>2. Baseline : TF-IDF + modèle linéaire</h2>
<p><b>Représentation.</b> On concatène deux TF-IDF (<code>sublinear_tf</code>, <code>min_df</code> = {b['min_df']}) : des n-grammes de <b>mots</b> 1 à 2 sur
le texte complet, et des n-grammes de <b>caractères</b> {b['char_ngrams'][0]} à {b['char_ngrams'][1]} (<code>char_wb</code>) sur les {b['char_max_chars']} premiers
caractères. Les n-grammes de caractères rattrapent les fautes, les mots collés et les variantes (piscine, piscines). La limite à {b['char_max_chars']} caractères garde
le titre et le début de la description, et a permis de faire tenir l'entraînement dans la mémoire du poste (3 Go). Total : {nb(mt['n_features'])} variables.
<b>Déséquilibre :</b> <code>class_weight="balanced"</code>. <b>Sélection</b> sur la validation, en grille modèle × C :</p>
{table(["Modèle / C"] + [f"{c:g}" for c in gtab.columns], grows)}
<p class="small">F1 pondéré de validation. Pour la régression logistique, C est multiplié par 10 : sa régularisation n'est pas à la même échelle.
Le modèle retenu, SVM linéaire avec C = {mt['best_C']:g}, est réentraîné sur le jeu d'entraînement et évalué une seule fois sur le test.</p>
<p><b>Termes les plus discriminants</b> (plus forts coefficients du SVM, par classe ; liste complète dans <code>top_terms.csv</code>) :</p>
{table(["Classe", "n-grammes de mots", "n-grammes de caractères (␣ = espace)"], [[f"{c} {names[c]}", top(c, 'mots'), top(c, 'caractères', 5)] for c in TERM_CLASSES], cls="tight", align=["l", "l", "l"])}
<p>Les classes à vocabulaire propre (2905 « en téléchargement », 2583 « piscine, spa », 1160 « mtg, carte, vf ») atteignent un F1 de 0,94 à 1,00.
À l'inverse, pour les livres neufs (2705), plusieurs des termes les plus forts sont des mots grammaticaux (« qui, mais, ses »), ce qui suggère
que le SVM s'appuie sur le <i>style</i> d'un résumé de quatrième de couverture. Les livres d'occasion (10) sont reconnus à leurs titres en anglais ou en allemand
(« in, and, die »). Ces deux classes, que le titre seul ne départage pas, sont parmi les plus faibles de la baseline (F1 de 0,68 et 0,56).</p>

<h2>3. Modèle principal : CamemBERT ajusté</h2>
<p><b>Modèle.</b> <code>{t['checkpoint']}</code> ({nb(mc['params_millions'], 0)} millions de paramètres), un RoBERTa pré-entraîné sur 138 Go de français (OSCAR). On y ajoute une
tête de classification à 27 sorties, et tout le réseau est ajusté.</p>
<p><b>Longueur des séquences.</b> Titre et description sont encodés comme une <i>paire</i> (<code>&lt;s&gt; titre &lt;/s&gt;&lt;/s&gt; description &lt;/s&gt;</code>)
avec <code>truncation="only_second"</code> : seule la description est coupée, le titre, plus informatif, ne l'est jamais. La longueur médiane est de
{tl['p50']} tokens, le 90<sup>e</sup> centile de {tl['p90']} et le 95<sup>e</sup> de {tl['p95']}. Avec <code>max_length</code> = {t['max_length']}, {pct(tl['share_truncated'], 0)} des annonces sont tronquées.
On ne perd que la fin de longues descriptions, souvent des caractéristiques techniques ou du texte promotionnel. Passer à 512 tokens multiplierait par quatre
la partie quadratique du coût d'attention pour les séquences les plus longues ; nous ne l'avons pas testé. Le padding est dynamique, par batch, ce qui évite de payer 256 tokens pour un titre seul.</p>
<div class="fig"><img src="{img(OUT / 'camembert/token_lengths.png')}" style="width:72%"><div class="cap">Figure 1 — Longueur en tokens des annonces d'entraînement (titre + description).</div></div>
{table(["Paramètre", "Valeur", "Raison"], [
        ["Déséquilibre", f"entropie croisée pondérée, poids ∝ fréquence<sup>−{t['class_weight_power']}</sup> ; lissage {t['label_smoothing']}", "même recette qu'en B1 : les classes rares remontent sans sacrifier les grandes"],
        ["Optimisation", f"AdamW, LR {t['lr_backbone']:g} (encodeur) / {t['lr_head']:g} (tête), weight decay {t['weight_decay']}, warmup {pct(t['warmup_ratio'], 0)} puis cosinus", "LR usuel de fine-tuning BERT ; tête neuve apprise plus vite"],
        ["Entraînement", f"batch {t['batch_size']}, au plus {t['epochs']} époques, arrêt après {t['patience']} époques sans gain, fp16, clip {t['grad_clip']}", "sélection sur le F1 pondéré de validation"],
    ], cls="hyp", align=["l", "l", "l"])}

<h2>4. Résultats sur le test ({nb(mc['n_test'])} annonces)</h2>
{table(["Modèle", "Détail", "F1 pondéré", "F1 macro", "Accuracy", "Top-3", "F1 sans description", "F1 avec description"],
       [m_row("TF-IDF + SVM (baseline)", mt, f"{nb(mt['n_features'])} variables, C = {mt['best_C']:g}"),
        (m_row("CamemBERT (principal)", mc, f"meilleure époque {mc['best_epoch']} / {mc['epochs_run']}, {nb(mc['train_seconds'] / 60, 0)} min sur T4"), "tot")],
       align=["l", "l"] + ["r"] * 6)}
<div class="fig"><img src="{learning_curves([hc], ['CamemBERT'], 'Figure 2 — Courbes d’apprentissage de CamemBERT (validation, 4 500 annonces)')}" style="width:96%"></div>
{com['results']}
<p>Sur {pct((ok_c & ~ok_t).mean())} des annonces du test, CamemBERT a raison et la baseline se trompe ; l'inverse ne concerne que {pct((~ok_c & ok_t).mean())} des annonces.
Autrement dit, CamemBERT corrige {pct(ok_c[~ok_t].mean(), 0)} des erreurs du SVM, et le SVM {pct(ok_t[~ok_c].mean(), 0)} de celles de CamemBERT.
Les deux modèles échouent ensemble sur {pct((~ok_c & ~ok_t).mean())} des annonces.</p>

<div class="fig"><img src="{per_class_f1(pt, pc, 'TF-IDF + SVM', 'CamemBERT', names, 'Figure 3 — F1 par classe (test), trié par F1 de CamemBERT')}" style="width:80%"></div>
<div class="two"><div><p><b>Plus grands gains de CamemBERT :</b> {', '.join(f"{k} ({'+' if v >= 0 else ''}{nb(v, 2)})" for k, v in gain.sort_values(ascending=False).head(5).items())}.</p>
<p><b>Classes où la baseline reste devant :</b> {', '.join(f"{k} ({nb(v, 2)})" for k, v in gain.sort_values().head(4).items() if v <= -0.005) or 'aucune'}.</p>
{com['per_class']}
</div><div><p><b>Principales confusions</b> (CamemBERT) :</p>
{table(["Réelle → prédite", "n", "%"], [[f"{a} → {p}", n, pct(s, 0)] for a, p, n, s in top_confusions(OUT / 'camembert/confusion_matrix.csv', 7)])}
</div></div>
<div class="fig"><img src="{img(OUT / 'camembert/confusion_matrix.png')}" style="width:66%"><div class="cap">Figure 4 — Matrice de confusion de CamemBERT, normalisée par ligne (%).
La diagonale est nettement plus marquée qu'en B1 ; les blocs restants correspondent aux mêmes familles : livres et revues (10, 2280, 2403, 2705), jouets (1140, 1280, 1281) et maison (1560, 1920, 2060, 2582).</div></div>

<h2>5. Analyse de 20 textes mal classés (CamemBERT)</h2>
<p>Même méthode de sélection qu'en B1 (<code>src/nlp/errors.py</code>) : on prend l'erreur la plus confiante de chacune des paires de confusion les plus fréquentes. L'échantillon est volontairement orienté : il illustre les confusions fréquentes.
{n_err_empty} des 20 annonces n'ont pas de description.
La prédiction de la baseline est indiquée ; dans {same} cas sur 20, elle commet la même erreur.
Familles : {'; '.join(f"{FAM[k]} : {fam_count.get(k, 0)}" for k in FAM)}.</p>
{table(["#", "Réel → prédit", "Texte (titre en gras, début de description)", "Fam.", "Commentaire"],
       [[r.n, f"{r.prdtypecode} → {r.pred_code}<br><span class='small'>{pct(r.confidence, 0)} · SVM {int(r.tfidf_pred_code)}{' ✓' if r.tfidf_pred_code == r.prdtypecode else ''}</span>",
         f"<b>{esc(r.designation_clean, 110)}</b><br><span class='small'>{esc(r.description_clean, 150) or '<i>(sans description)</i>'}</span>",
         com['errors'][r.n][0], com['errors'][r.n][1]] for r in errs.itertuples()], cls="brk tight", align=["r", "l", "l", "l", "l"])}
<div class="box">{com['errors_summary']}</div>

<h2>6. Limites et pistes</h2>
<ul>{com['limits']}
<li><b>Quasi-doublons :</b> {dup_text} annonces de test sur {nb(mc['n_test'])} ont un texte nettoyé identique à une annonce d'entraînement (produits distincts).
Le découpage reste celui demandé, mais ces cas peuvent flatter légèrement les scores texte.</li></ul>
<p class="small"><b>Reproduire :</b> <code>python -m src.data.prepare</code>, <code>python -m src.data.explore</code>, puis <code>python -m src.nlp.baseline</code>, <code>python -m src.nlp.train_transformer</code>,
<code>python -m src.nlp.errors</code> et <code>python -m reports.build_b2</code>. Les valeurs du rapport sont lues dans <code>outputs/</code>, <code>data/processed/</code> et <code>configs/</code> ; les commentaires sont dans <code>reports/comments/b2.yaml</code>.</p>
"""
    out = ROOT / "reports/B2_rapport_nlp.html"
    out.write_text(html_doc("B2 — Classification des annonces par le texte", body), encoding="utf-8")
    to_pdf(out, ROOT / "reports/B2_rapport_nlp.pdf")
    print("ok", ROOT / "reports/B2_rapport_nlp.pdf")


if __name__ == "__main__":
    main()
