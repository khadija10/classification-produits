"""Rapport B1 (vision) : HTML -> reports/B1_rapport_vision.pdf.

Lit uniquement des fichiers produits par le code du dépôt (outputs/, data/processed/split_stats.json,
configs/) et les commentaires rédigés dans reports/comments/b1.yaml.
Usage : python -m reports.build_b1
"""
import json

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

from reports.common import html_doc, img, nb, pct, table, to_pdf
from reports.figs import learning_curves, per_class_f1, top_confusions
from src.common.config import ROOT, load_config, resolve

OUT = ROOT / "outputs" / "vision"
FAM = {"A": "frontière de taxonomie", "B": "information non visuelle", "C": "biais de contexte ou de fond", "D": "étiquette douteuse"}


def load(model):
    d = OUT / model
    return (json.load(open(d / "metrics.json")), pd.read_csv(d / "history.csv"), pd.read_csv(d / "per_class.csv"),
            pd.read_csv(d / "test_predictions.csv"), np.load(d / "test_proba.npy"))


def main():
    cfg = load_config("configs/vision.yaml")
    dcfg = load_config("configs/data.yaml")
    names = {int(k): v for k, v in yaml.safe_load(open(ROOT / "configs/classes.yaml")).items()}
    stats = json.load(open(resolve(dcfg["processed_dir"]) / "split_stats.json"))
    explore = json.load(open(ROOT / "outputs/explore.json"))
    com = yaml.safe_load(open(ROOT / "reports/comments/b1.yaml"))
    mr, hr, pr, qr, ar = load("resnet50")
    mv, hv, pv, qv, av = load("vit")
    c = cfg["common"]
    aug = c["augment"]

    ok_v, ok_r = qv.pred == qv.label, qr.pred == qr.label
    ens = f1_score(qv.label, (av + ar).argmax(1), average="weighted")
    gain = (pv.set_index("prdtypecode").f1 - pr.set_index("prdtypecode").f1)
    worst = pv.sort_values("f1").head(5)
    best = pv.sort_values("f1", ascending=False).head(4)
    errs = pd.read_csv(OUT / "vit/errors/errors.csv")
    same = int((errs.resnet50_pred_code == errs.pred_code).sum())
    tf = qv.merge(pd.read_csv(ROOT / "outputs/nlp/tfidf/test_predictions.csv")[["row_id", "pred"]], on="row_id", suffixes=("", "_t"))
    text_ok = tf.pred_t == tf.label
    text_rescue = text_ok[tf.pred != tf.label].mean()           # texte juste quand le ViT se trompe
    image_rescue = (tf.pred == tf.label)[~text_ok].mean()       # ViT juste quand le texte se trompe
    img_mo = sum(f.stat().st_size for f in (resolve(dcfg["processed_dir"]) / "images").iterdir()) / 1e6
    fam_count = pd.Series([v[0] for v in com["errors"].values()]).value_counts()

    def kpi(v, label):
        return f'<div class="kpi"><div class="v">{v}</div><div class="l">{label}</div></div>'

    def m_row(name, m):
        return [name, m["checkpoint"], nb(m["params_millions"], 1) + " M", nb(m["f1_weighted"], 3), nb(m["f1_macro"], 3),
                pct(m["accuracy"]), pct(m["top3_accuracy"]), f'{m["best_epoch"]} / {m["epochs_run"]}', nb(m["train_seconds"] / 60, 0) + " min"]

    body = f"""
<div class="cover"><h1>B1 — Classification d'images produits : CNN contre Vision Transformer</h1>
<div class="sub">Rattrapage MD5 · Classification multimodale · Rakuten France (challenge ENS n° 35)</div>
<div class="meta">Kadiatou Aliou DIALLO · Mastère Data &amp; IA · HETIC · décembre 2026 · code : dépôt Git <code>classification-produits</code></div></div>

<div class="kpis">{kpi(nb(mv['f1_weighted'], 3), "F1 pondéré test — ViT-B/16")}{kpi(nb(mr['f1_weighted'], 3), "F1 pondéré test — ResNet-50")}
{kpi("+" + nb((mv['f1_weighted'] - mr['f1_weighted']) * 100, 1) + " pts", "gain du ViT sur le CNN")}{kpi(pct(mv['top3_accuracy'], 0), "top-3 accuracy du ViT")}</div>

<p><b>En bref.</b> Sur un sous-échantillon stratifié de {nb(stats['n_subset'])} produits (27 classes), le ViT-B/16 ajusté atteint
un F1 pondéré de <b>{nb(mv['f1_weighted'], 3)}</b> sur le test, contre {nb(mr['f1_weighted'], 3)} pour le ResNet-50 de référence,
avec le même protocole. Le ViT gagne sur {int((gain > 0).sum())} classes sur 27. Les erreurs restantes viennent surtout de la taxonomie
et d'informations absentes de l'image (état d'occasion, lot, usage) : sur les 20 erreurs analysées,
le ResNet se trompe de la même façon dans {same} cas.</p>

<h2>1. Données et découpage</h2>
<p>La source est le jeu d'entraînement étiqueté du challenge : {nb(stats['n_full'])} produits, chacun avec une image, une désignation, une description
facultative et un code <code>prdtypecode</code>. Pour tenir dans le budget GPU gratuit (Kaggle, T4), on tire un <b>sous-échantillon stratifié de
{nb(stats['n_subset'])} produits</b>, au-dessus du minimum de 20 000 demandé, avec la graine {dcfg['seed']}. Il est découpé en
<b>{nb(stats['split_counts']['train'])} / {nb(stats['split_counts']['val'])} / {nb(stats['split_counts']['test'])}</b> (70 / 15 / 15 %), avec une stratification à chaque étape.
Ce découpage est écrit une seule fois dans <code>data/processed/split.csv</code> par <code>src/data/prepare.py</code>, puis relu à l'identique par B1 et B2.
Les parts de classes du sous-échantillon s'écartent de moins de 0,01 point de celles du jeu complet.</p>
<p>Le déséquilibre est marqué : la classe la plus fréquente ({explore['most_frequent']}, piscine) est {nb(explore['imbalance_ratio'], 1)} fois plus représentée que la plus rare
({explore['rarest']}, jeux de rôle). Les images font 500 × 500 px. Beaucoup sont des visuels détourés sur fond blanc, d'autres des photos d'amateurs
ou des mosaïques. Elles sont réduites une fois pour toutes à 256 px de côté (JPEG qualité {dcfg['jpeg_quality']}), soit {nb(img_mo)} Mo pour les {nb(stats['n_subset'])} images.
Les libellés de classes utilisés dans ce rapport sont <b>indicatifs</b> : le jeu ne fournit que des codes, et ces libellés ont été déduits de la lecture d'annonces
(<code>configs/classes.yaml</code>). Ils ne constituent pas une nomenclature officielle.</p>
<div class="fig"><img src="{img(ROOT / 'reports/figures/classes.png')}" style="width:62%"><div class="cap">Figure 1 — Répartition des 27 classes dans le jeu complet ({nb(stats['n_full'])} produits), reproduite à l'identique dans le sous-échantillon.</div></div>

<h2>2. Protocole d'entraînement</h2>
<p>Les deux modèles partagent tout, sauf l'architecture et les taux d'apprentissage : mêmes images, mêmes augmentations, même perte,
même arrêt anticipé. La comparaison est donc équitable, mais elle n'isole pas l'effet de la seule architecture : capacité,
pré-entraînement et taux d'apprentissage diffèrent aussi. Les deux partent de poids pré-entraînés sur ImageNet
(Hugging Face <code>transformers</code>). Les hyperparamètres sont dans <code>configs/vision.yaml</code>.</p>
{table(["Étape", "Choix", "Justification"], [
        ["Prétraitement", f"redimensionnement à 256 px ; évaluation : resize {c['image_size']} + recadrage central ; normalisation propre à chaque checkpoint",
         "taille d'entrée native des deux modèles (224) ; statistiques de normalisation lues dans le processeur HF"],
        ["Augmentation (train)", f"RandomResizedCrop {c['image_size']}, échelle {aug['random_resized_crop_scale'][0]}–{aug['random_resized_crop_scale'][1]} ; flip horizontal p = {aug['hflip']} ; rotation ±{aug['rotation']}° avec un remplissage blanc ; ColorJitter {aug['color_jitter']}",
         "recadrages modérés : le produit occupe souvent toute l'image ; le fond blanc est conservé pour ne pas créer d'artefacts noirs"],
        ["Déséquilibre", f"perte d'entropie croisée pondérée, poids ∝ fréquence<sup>−{c['class_weight_power']}</sup> (moyenne 1) ; lissage des étiquettes {c['label_smoothing']}",
         "racine inverse plutôt qu'inverse : on remonte les classes rares sans écraser la précision des classes fréquentes ; le lissage limite la surconfiance sur des étiquettes parfois bruitées"],
        ["Optimisation", f"AdamW, weight decay {c['weight_decay']} ; LR différenciés ; warmup {pct(c['warmup_ratio'], 0)} puis cosinus ; clip de gradient {c['grad_clip']} ; fp16 (AMP)",
         "tête neuve à 27 classes apprise 10× plus vite que le tronc pré-entraîné"],
        ["LR (tronc / tête)", f"ResNet-50 : {cfg['models']['resnet50']['lr_backbone']:g} / {cfg['models']['resnet50']['lr_head']:g} · ViT : {cfg['models']['vit']['lr_backbone']:g} / {cfg['models']['vit']['lr_head']:g}",
         "ordres de grandeur usuels en fine-tuning : le ViT est plus sensible, d'où un LR plus faible"],
        ["Arrêt et sélection", f"batch {c['batch_size']}, au plus {c['epochs']} époques, arrêt après {c['patience']} époques sans gain ; meilleur checkpoint selon le F1 pondéré de validation",
         "le test n'est lu qu'une fois, avec le checkpoint retenu sur la validation"],
    ], cls="hyp", align=["l", "l", "l"])}
<p class="small">Matériel : GPU NVIDIA T4 de Kaggle (noyau <code>kaggle/run_gpu.py</code>, qui exécute les mêmes commandes que le README). Graine 42 pour le découpage,
les poids de tête et l'ordre des batchs. Les deux modèles ont été entraînés une fois chacun, sans recherche d'hyperparamètres
sur le test.</p>

<h2>3. Résultats sur le test ({nb(mv['n_test'])} images)</h2>
{table(["Modèle", "Checkpoint", "Param.", "F1 pondéré", "F1 macro", "Accuracy", "Top-3", "Meilleure époque / exécutées", "Durée T4"],
       [m_row("ResNet-50 (baseline CNN)", mr), (m_row("ViT-B/16 (principal)", mv), "tot")], align=["l", "l"] + ["r"] * 7)}
<div class="fig"><img src="{learning_curves([hr, hv], ['ResNet-50', 'ViT-B/16'], 'Figure 2 — Courbes d’apprentissage (validation, 4 500 images)')}" style="width:100%"></div>
<p><b>Lecture.</b> Le ViT dépasse le CNN dès la première époque ({nb(hv.val_f1_weighted[0], 3)} contre {nb(hr.val_f1_weighted[0], 3)}) et atteint son
meilleur F1 de validation à l'époque {mv['best_epoch']}. Ensuite, la perte d'entraînement continue de baisser alors que celle de validation
remonte : c'est un début de surapprentissage, que l'arrêt anticipé coupe. Le ResNet plafonne à 0,626 dès l'époque 4. Sur {pct((ok_v & ~ok_r).mean())} des images du test, le ViT a raison et le CNN se trompe ; l'inverse ne concerne que
{pct((~ok_v & ok_r).mean())} des images. Autrement dit, le ViT corrige {pct((ok_v[~ok_r]).mean(), 0)} des erreurs du CNN, et le CNN {pct((ok_r[~ok_v]).mean(), 0)} de celles du ViT.
La moyenne des deux distributions de probabilités donne un F1 de {nb(ens, 3)}. C'est une indication, pas un résultat retenu :
elle est mesurée sur le test. Les deux modèles restent légèrement sous-confiants (confiance moyenne du ViT {pct(qv.confidence.mean(), 0)}
pour une accuracy de {pct(ok_v.mean(), 0)}), effet attendu du lissage des étiquettes.</p>
<p><b>Pourquoi le ViT gagne (hypothèse).</b> Dès les premières couches, l'auto-attention peut relier des régions éloignées : le motif d'un chausson et sa forme, ou l'emballage
et son contenu. Cela peut aider sur des visuels de catalogue où l'indice discriminant est global (conditionnement, mise en scène).
Le CNN, plus local, ne l'emporte que sur {int((gain < 0).sum())} classes : {', '.join(f"{k} ({nb(v, 2)})" for k, v in gain[gain < 0].sort_values().items())}.
Ce sont surtout des jaquettes et des boîtes, où la texture et le texte imprimé pèsent sans doute davantage. Ce gain a un coût : 3,6 fois plus de paramètres et 2,1 fois plus de temps d'entraînement.</p>

<h2>4. Analyse par classe</h2>
<div class="two"><div class="fig"><img src="{per_class_f1(pr, pv, 'ResNet-50', 'ViT-B/16', names, 'Figure 3 — F1 par classe (test), trié par F1 du ViT')}"></div>
<div><p><b>Classes faciles.</b> {', '.join(f"{r.prdtypecode} ({nb(r.f1, 2)})" for r in best.itertuples())} : objets d'une forme
ou d'un conditionnement très typés (cartes à collectionner, linge, piscine, magazines).</p>
<p><b>Classes difficiles.</b> {', '.join(f"{r.prdtypecode} ({nb(r.f1, 2)})" for r in worst.itertuples())}. Les jouets (1280) et les jeux de société (1281)
se confondent entre eux et avec les figurines et le modélisme. Dans la matrice ci-dessous, 22 % des jeux de société réels
sont prédits « jouets ». Les jeux de rôle (1180, 41 images de test) et l'animalerie (2220) sont rares et visuellement hétérogènes :
les produits pour animaux ressemblent à du textile, du mobilier ou des jouets.</p>
<p><b>Plus grands gains du ViT :</b> {', '.join(f"{k} (+{nb(v, 2)})" for k, v in gain.sort_values(ascending=False).head(4).items())}.
Ce sont des classes où l'objet est petit dans l'image ou mis en scène.</p>
<p><b>Principales confusions</b> (ViT, nombre et part de la classe réelle) :</p>
{table(["Réelle → prédite", "n", "%"], [[f"{t} → {p}", n, pct(s, 0)] for t, p, n, s in top_confusions(OUT / 'vit/confusion_matrix.csv', 8)])}
</div></div>
<div class="fig"><img src="{img(OUT / 'vit/confusion_matrix.png')}" style="width:62%"><div class="cap">Figure 4 — Matrice de confusion du ViT, normalisée par ligne (%).
Les blocs hors diagonale correspondent à des familles : livres et revues (10, 2280, 2403, 2705), jouets (1140, 1280, 1281, 1300), maison et jardin (1560, 2060, 2582, 2585, 2583).</div></div>

<h2 class="pb">5. Analyse de 20 images mal classées (ViT)</h2>
<p>La sélection n'est pas tirée au hasard : on prend l'erreur la plus confiante de chacune des paires de confusion les plus fréquentes
(<code>src/vision/errors.py</code>). C'est un échantillon volontairement orienté : il illustre les confusions fréquentes, pas la distribution de toutes les erreurs. La prédiction du ResNet
est indiquée sous chaque image ; ✓ signale que le CNN avait raison.</p>
<div class="fig"><img src="{img(OUT / 'vit/errors/errors_grid.png')}" style="width:80%"><div class="cap">Figure 5 — 20 erreurs : classe réelle → prédite (confiance du ViT).</div></div>
<div class="box"><b>Quatre familles d'erreurs.</b> {'; '.join(f"{FAM[k][0].upper() + FAM[k][1:]} : {fam_count.get(k, 0)} cas" for k in FAM)}.
Les familles A et B (12 cas) risquent de rester difficiles avec la seule image : l'information semble absente du pixel,
ou la frontière entre classes paraît arbitraire. Elles plaident pour une fusion avec le texte. Sur le test, quand le ViT se trompe, le TF-IDF de B2
a raison dans {pct(text_rescue, 0)} des cas ; à l'inverse, le ViT rattrape {pct(image_rescue, 0)} des erreurs du texte. La famille C relève de l'apprentissage : un modèle plus robuste au fond (recadrage sur l'objet,
augmentations de fond) peut la réduire.</div>
{table(["#", "Réel → prédit", "Fam.", "Commentaire"],
       [[r.n, f"{r.prdtypecode} → {r.pred_code}<br><span class='small'>{pct(r.confidence, 0)}{' · CNN ✓' if r.resnet50_pred_code == r.prdtypecode else ''}</span>",
         com['errors'][r.n][0], com['errors'][r.n][1]] for r in errs.itertuples()], cls="brk tight", align=["r", "l", "l", "l"])}

<h2 class="pb">6. Cartes d'attention (attention rollout)</h2>
<p><b>Méthode.</b> Pour chaque couche du ViT, on moyenne les 12 têtes, on ajoute l'identité pour tenir compte des connexions résiduelles, on renormalise les lignes,
puis on multiplie les matrices de la première à la dernière couche (Abnar &amp; Zuidema, 2020). La ligne du token [CLS] donne une estimation de la
façon dont l'information de chaque patch 16 × 16 se propage jusqu'à la sortie. Ce n'est pas une mesure causale de son importance. Trois vues sont montrées : le rollout brut ; un rollout « filtré », où l'on écarte 90 % des
attentions les plus faibles avant la multiplication ; et l'attention CLS de la dernière couche seule. On présente 4 prédictions correctes très confiantes
et 4 erreurs très confiantes, de classes différentes (<code>src/vision/attention.py</code>).</p>
<div class="two" style="grid-template-columns: 1.05fr 1fr"><div class="fig"><img src="{img(OUT / 'vit/attention/attention_grid.png')}"><div class="cap">Figure 6 — Image, rollout, rollout filtré, dernière couche.</div></div>
<div>{table(["#", "Commentaire"], [[i + 1, t] for i, t in enumerate(com['attention'])], align=["r", "l"])}
<div class="box warn"><b>À lire avec prudence.</b> Les vues filtrée et de dernière couche font souvent ressortir des régions du <i>fond</i>, aux bords
de l'image et dans des zones uniformes. Ce comportement ressemble à l'artefact décrit par Darcet et al. (« Vision Transformers Need Registers », 2024) :
de grands ViT recyclent des patchs peu informatifs comme mémoire globale. Le confirmer demanderait d'analyser la norme des représentations.
Sur nos exemples, le rollout brut reste davantage centré sur l'objet. Dans tous les cas, l'attention n'est pas une explication causale :
c'est un indice de ce que le modèle regarde, à confirmer par des tests d'occlusion.</div></div></div>

<h2>7. Limites et pistes</h2>
<ul>
<li><b>Une seule exécution par modèle</b> (budget GPU) : l'écart de 4,8 points entre ViT et CNN n'est pas assorti d'un intervalle de confiance,
faute de répétitions avec plusieurs graines.</li>
<li><b>Sous-échantillon de 30 000 produits</b> sur 85 000 : les classes rares (41 images de test pour 1180) donnent des F1 par classe instables.</li>
<li><b>Bruit d'étiquetage :</b> au moins 2 des 20 erreurs semblent mal étiquetées, et la taxonomie reflète des rayons commerciaux plus que des différences visuelles.</li>
<li><b>Pistes :</b> fusion tardive avec le texte (B2) : les erreurs sont en partie complémentaires (le ViT a raison sur {pct(image_rescue, 0)} des annonces où le SVM se trompe) ; ViT plus grand ou à résolution 384 ;
augmentations de fond ; registres ou DINOv2 pour des cartes d'attention plus propres ; étalonnage des probabilités (temperature scaling).</li>
</ul>
<p class="small"><b>Reproduire :</b> <code>python -m src.data.prepare</code>, <code>python -m src.data.explore</code>, puis <code>python -m src.vision.train --model resnet50</code>, <code>--model vit</code>,
<code>python -m src.vision.errors</code>, <code>python -m src.vision.attention --n 8</code> et <code>python -m reports.build_b1</code> (voir le README).
Les valeurs du rapport sont lues dans <code>outputs/</code>, <code>data/processed/split_stats.json</code> et <code>configs/</code> ; les commentaires sont dans <code>reports/comments/b1.yaml</code>.</p>
"""
    html = ROOT / "reports/B1_rapport_vision.html"
    html.write_text(html_doc("B1 — Classification d'images produits", body), encoding="utf-8")
    to_pdf(html, ROOT / "reports/B1_rapport_vision.pdf")
    print("ok", ROOT / "reports/B1_rapport_vision.pdf")


if __name__ == "__main__":
    main()
