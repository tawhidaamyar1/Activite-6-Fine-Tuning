
# Activité 6 : Fine-tuning des LLMs

Fine-tuning LoRA du modèle **Qwen2.5-1.5B-Instruct** pour classer des tâches et répondre
uniquement avec un objet JSON : `{"categorie": ..., "priorite": ..., "bloquant": ...}`.

## Contenu du dépôt
- `finetune_classification_colab.ipynb` : notebook principal exécuté sur Google Colab (GPU T4)
- `finetune_classification.ipynb`, `fine_tuning_v1.ipynb`, `fine_tune_test.ipynb` : notebooks du cours
- `train.jsonl` (24 exemples), `val.jsonl` (7 exemples) : données
- `courbe_loss.png` : courbes de loss
- `Fine Tuning des LLMs V2.pdf` : support de cours

## Méthode
1. Évaluation du modèle de base sur `val.jsonl` (ligne de base).
2. SFT avec LoRA (r=16, alpha=32, dropout=0.05, toutes les couches linéaires),
   5 epochs, learning rate 2e-4, scheduler cosine, float32 (la T4 ne gère pas bfloat16).
3. Sauvegarde de l'adaptateur, rechargement avec le modèle de base, nouvelle évaluation.
4. Fusion de l'adaptateur dans le modèle de base et vérification du modèle fusionné.

## Résultats sur val.jsonl (7 exemples)
| Métrique | Modèle de base | Fine-tuné (LoRA) | Fusionné |
|---|---|---|---|
| JSON valide | 57 % | 100 % | à compléter (section 16) |
| Catégorie correcte | 0 % | 57 % | à compléter (section 16) |
| Priorité correcte | 0 % | 43 % | à compléter (section 16) |
| Bloquant correct | 43 % | 86 % | à compléter (section 16) |
| Correspondance exacte | 0 % | 29 % | à compléter (section 16) |

![Courbe de loss](courbe_loss.png)

## Limites
- Le jeu de validation sert aussi de jeu de test (7 exemples) : les scores sont
  un peu optimistes et varient beaucoup d'un exemple à l'autre.
- Les poids de l'adaptateur et du modèle fusionné ne sont pas dans le dépôt
  (taille supérieure à la limite de GitHub).

## Reproduire
Ouvrir `finetune_classification_colab.ipynb` dans Google Colab (GPU T4), envoyer
`train.jsonl` et `val.jsonl`, puis exécuter les cellules dans l'ordre.