# Données (non versionnées)

Source : *Rakuten France Multimodal Product Data Classification*, Challenge Data ENS, challenge n° 35
(https://challengedata.ens.fr/challenges/35). Accès après création d'un compte.

Placer dans `data/raw/` :

- `X_train_update.csv`
- `Y_train_CVw08PX.csv`
- `images.zip` (contient `images/image_train/image_<imageid>_product_<productid>.jpg`)

Puis `python -m src.data.prepare` produit `data/processed/` (sous-échantillon stratifié, découpage, images 256 px).
