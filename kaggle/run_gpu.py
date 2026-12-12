"""Exécution des entraînements GPU sur Kaggle (noyau « script », accélérateur GPU, Internet activé).

Le noyau reçoit deux jeux de données Kaggle privés :
- le code du dépôt (instantané de ce dépôt Git : src/, configs/, requirements.txt) ;
- les données préparées (processed/split.csv et processed/images/).
Il pointe DATA_DIR vers les données, OUTPUT_DIR vers /kaggle/working/outputs, puis lance la tâche.
TASK : "b1" (ResNet-50 + ViT + erreurs + attention) ou "b2" (CamemBERT).
Les sorties (métriques, prédictions, figures) sont récupérées par `kaggle kernels output`.
"""
import glob
import os
import shutil
import subprocess
import sys

TASK = "__TASK__"


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


code = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/configs/vision.yaml", recursive=True)]
assert code, "code du dépôt introuvable dans /kaggle/input"
shutil.copytree(os.path.dirname(code[0]), "/kaggle/working/repo")
os.chdir("/kaggle/working/repo")
split = glob.glob("/kaggle/input/**/processed/split.csv", recursive=True)
assert split, "processed/split.csv introuvable dans /kaggle/input"
os.environ["DATA_DIR"] = os.path.dirname(os.path.dirname(split[0]))
os.environ["OUTPUT_DIR"] = "/kaggle/working/outputs"
print("DATA_DIR =", os.environ["DATA_DIR"], flush=True)
import torch  # noqa: E402

print("torch", torch.__version__, "| CUDA :", torch.cuda.is_available(), flush=True)
if not torch.cuda.is_available():   # échec immédiat plutôt que des heures d'entraînement sur CPU
    shutil.rmtree("/kaggle/working/repo")
    raise SystemExit("Aucun GPU attribué : vérifier l'accélérateur du noyau et la vérification du compte Kaggle")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv || true")
if TASK == "b1":
    sh(f"{sys.executable} -m src.vision.train --model resnet50")
    sh(f"{sys.executable} -m src.vision.train --model vit")
    sh(f"{sys.executable} -m src.vision.errors --model vit")
    sh(f"{sys.executable} -m src.vision.errors --model resnet50 --other vit")
    sh(f"{sys.executable} -m src.vision.attention --n 8")
elif TASK == "b2":
    sh(f"{sys.executable} -m src.nlp.train_transformer")
# les poids (plusieurs centaines de Mo) ne sont pas rapatriés : les cartes d'attention sont produites ici
sh("find /kaggle/working/outputs -name best.pt -delete || true")
shutil.rmtree("/kaggle/working/repo")
