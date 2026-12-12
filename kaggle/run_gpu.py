"""Exécution des entraînements GPU sur Kaggle (notebook « script », accélérateur GPU, Internet activé).

Le noyau clone le dépôt Git public, pointe DATA_DIR vers le jeu de données Kaggle privé
(contenant processed/split.csv et processed/images/) et lance les étapes demandées.
Variable TASK : "b1" (ResNet-50 + ViT + erreurs + attention) ou "b2" (CamemBERT + erreurs).
Les sorties sont écrites dans /kaggle/working/outputs, récupérées ensuite par `kaggle kernels output`.
"""
import glob
import os
import subprocess
import sys

REPO_URL = "__REPO_URL__"
TASK = "__TASK__"


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"git clone --depth 1 {REPO_URL} /kaggle/working/repo")
os.chdir("/kaggle/working/repo")
split = glob.glob("/kaggle/input/**/split.csv", recursive=True)
assert split, "split.csv introuvable dans /kaggle/input"
data_dir = os.path.dirname(os.path.dirname(split[0]))      # .../<racine>/processed/split.csv
os.environ["DATA_DIR"] = data_dir
os.environ["OUTPUT_DIR"] = "/kaggle/working/outputs"
print("DATA_DIR =", data_dir, flush=True)
sh(f"{sys.executable} -m pip install -q -r requirements.txt")
sh("nvidia-smi")
if TASK == "b1":
    sh(f"{sys.executable} -m src.vision.train --model resnet50")
    sh(f"{sys.executable} -m src.vision.train --model vit")
    sh(f"{sys.executable} -m src.vision.errors --model vit")
    sh(f"{sys.executable} -m src.vision.errors --model resnet50 --other vit")
    sh(f"{sys.executable} -m src.vision.attention --n 8")
elif TASK == "b2":
    sh(f"{sys.executable} -m src.nlp.train_transformer")
# les poids (plusieurs centaines de Mo) ne sont pas téléchargés : cartes d'attention déjà produites ici
sh("find /kaggle/working/outputs -name best.pt -delete || true")
sh("rm -rf /kaggle/working/repo")
