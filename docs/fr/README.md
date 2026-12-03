# LoopE

[English](../../README.md) · [日本語](../ja/README.md) · [繁體中文](../zh-Hant/README.md) · Français · [Español](../es/README.md) · [Русский](../ru/README.md)

**LoopE (Loop Elevation)** est une architecture d'inférence IA et de mémoire en graphe entièrement écrite en Rust, articulée autour de l'itération conditionnelle (Attention-Drip) et de bases de données externes `.loope`. Sans Self-Attention ni balayage Top-K exhaustif, elle sépare l'inférence de l'apprentissage pour offrir une exécution **rapide, économe en mémoire et basse consommation**.

### Architecture de base

- **La dimension `D` comme norme de performance** : toutes les bases montées partagent une résolution vectorielle `f32` non quantifiée configurable `D` (par défaut `256D`, tout entier positif), sans concaténer les dimensions selon le nombre de sources.
- **Montage multi-bases (Mémoire de base + Mémoire additionnelle)** :
  - **Base de lecture seule (`PreLearning`)** : fichiers binaires `LOOPEB03` précompilés (rétrocompatibles `LOOPEB02`) depuis des sources `.jsqnl`. Au démarrage, seuls l'en-tête et la table pivot sont chargés ; nœuds, vecteurs, centroïdes, arêtes, index et contenus sont lus à la demande.
  - **Partitionnement hiérarchique à 2 niveaux & routage ICF** : les nœuds sont stockés dans des plages contiguës `[node_start, node_end)` par catégorie principale/secondaire. Le routage par fréquence inverse de catégorie (ICF) et centroïdes réduit immédiatement l'espace de recherche et renvoie `Break` en cas de preuves insuffisantes.
  - **Montage balisé par langue** : montez plusieurs langues simultanément via `--db ja:PATH` / `--db en:PATH` avec routage automatique selon la langue de la requête.
  - **Base additionnelle (`PostLearning` / `INJECT`)** : couche `.loope` légère et inscriptible permettant d'ajouter immédiatement des nœuds et des liens croisés sans modifier les bases de lecture seule.
- **Exploration de graphe sans Top-K (`GraphEngine`)** :
  1. Sélection des candidats d'entrée via recherche d'index en `O(log M)` et routage ICF à 2 niveaux.
  2. Itération de `DripStages` dans le budget `L-par`, en ne parcourant que les arêtes de la partition, le voisinage physique et les liens croisés.
  3. Réévaluation face au vecteur fixe `anchor_vector` et au vecteur évolutif `current_vector` selon `G-par` (adhérence au sujet) et `E-par` (énergie expressive) pour choisir `Emit`, `Finish` ou `Break`.
  4. Lecture différée sur disque uniquement pour les nœuds effectivement émis (`Emit`).
- **Garde de sécurité intégrée** : intègre une garde de sécurité à sûreté intégrée (fail-closed) sur les chemins d'inférence, de compilation et d'injection.

### Démarrage rapide

Lancez `cargo run --bin loope-gui -- --port 8787` et ouvrez `http://127.0.0.1:8787`. Sans chemin de base, l’interface crée une base de démonstration. `import` convertit les jeux de données pris en charge en JSQNL, `supervise` produit du JSQNL supervisé par un modèle enseignant et `calibrate` ajuste le profil du compilateur. Les requêtes ordinaires utilisent les bases montées.

```sh
# Exécuter les tests et l'exemple d'atteignabilité
cargo test --offline --all-targets
cargo run --offline --example reachability

# Compiler une base de connaissances en lecture seule (PreLearning)
cargo run --release --bin loope-compile -- build \
  --output knowledge-256d.loope \
  --dim 256 \
  /path/to/dataset.jsqnl

# Injecter dynamiquement dans une base additionnelle (PostLearning / INJECT)
cargo run --release --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "Note" \
  --body "Connaissance ajoutée à l'overlay sans modifier la base principale." \
  --cross-link knowledge-256d:0

# Interroger plusieurs bases sans balayage Top-K
cargo run --release --bin loope-compile -- query \
  --db en:knowledge-256d.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "volcano magma"

# Inspecter l'en-tête à la demande
cargo run --release --bin loope-compile -- info knowledge-256d.loope

# Lancer l'interface Web (serveur HTTP en bibliothèque standard Rust)
cargo run --release --bin loope-gui -- --port 8787 \
  --db en:knowledge-256d.loope \
  --overlay overlay.loope
```

### Structure des modules

| Module | Rôle |
| --- | --- |
| [`src/core.rs`](../../src/core.rs) | `LoopE`, `LoopDecision` (`Continue` / `Emit` / `Finish` / `Return` / `Break`), `SequenceExit` |
| [`src/parameters.rs`](../../src/parameters.rs) | `EPar` (entier au pas de 0,001), `GPar` (`0..=10`), `LPar` (entier décimal en précision arbitraire) |
| [`src/learning.rs`](../../src/learning.rs) | Traits `PreLearning` et `PostLearning` |
| [`src/knowledge.rs`](../../src/knowledge.rs) | `KnowledgeRecord`, `LoopeDb`, `LoopeCodec`, `cosine_similarity`, `normalize_f32` |
| [`src/drip.rs`](../../src/drip.rs) | `AttentionDrip`, `DripStages`, `ReevaluationPolicy`, `emotion_alignment` |
| [`src/inference.rs`](../../src/inference.rs) | `DripVectorState` (`anchor_vector` fixe + `current_vector` évolutif), `Inference` |
| [`src/compiler.rs`](../../src/compiler.rs) | Compilateur `LOOPEB03`, `BinaryGraphDb` à la demande, `MemoryBank` multi-bases, `BinaryPreLearner`, `OverlayPostLearner` |
| [`src/graph_engine.rs`](../../src/graph_engine.rs) | Routage ICF à 2 niveaux et moteur d'inférence multi-bases sans Top-K (`GraphEngine`) |
| [`src/safety.rs`](../../src/safety.rs) | Garde de sécurité intégrée à sûreté intégrée (fail-closed) |
| [`src/teacher.rs`](../../src/teacher.rs) | Calibration itérative du compilateur (`CompilerProfile`) |

## Licence

LoopE est distribué sous [licence MIT](../../LICENSE).
