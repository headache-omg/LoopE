# LoopE

[English](../../README.md) · [日本語](../ja/README.md) · [繁體中文](../zh-Hant/README.md) · Français · [Español](../es/README.md) · [Русский](../ru/README.md)

**LoopE (Loop Elevation)** est un moteur d'inférence à mémoire de graphe 100 % Rust sans GPU, sans Softmax et sans balayage Top-K exhaustif. Il associe des bases binaires `LOOPEB04` lues à la demande, un **pipeline Drip en 3 étapes (`Attention-Drip v2` + `Bamboo-Drip` + `Espresso-Drip`)**, des sessions multi-tours `DripSession` (`chat`), des overlays atomiques (`INJECT`) et une **garde de sécurité fail-closed verrouillée à 256 étapes** sur le montage et chaque étape Drip.

### Architecture de base

- **Dimension vectorielle partagée `D`** : toutes les bases montées partagent une résolution `f32` non quantifiée configurable `D` (par défaut `256D`).
- **Montage multi-bases (`LOOPEB04` + Overlay atomique)** :
  - **Base de lecture seule (`PreLearning`)** : format binaire `LOOPEB04` / `LOOPEB03` (compatible `LOOPEB02`) avec en-tête auto-descriptif 192B, postings pondérés 6B unifiés, vecteurs `[Key|Value]` adjacents, plafond équilibré par catégorie (`<= 8 192`) et métadonnées de polarité DI intégrées.
  - **Routage ICF par base & montage multilingue** : quotas indépendants par base (`--db ja:PATH` / `--db en:PATH` / `--db any:PATH`) et `Break` immédiat en cas de preuves insuffisantes.
  - **Overlay inscriptible (`PostLearning` / `INJECT`)** : ajout transactionnel avec retour arrière automatique en mémoire si la sauvegarde disque échoue.
- **Pipeline Drip en 3 étapes (`GraphEngine` / `DripSession`)** :
  1. **Attention-Drip v2** : séparation Q/K/V, porte non-Softmax à 4 têtes (sujet / intention / polarité DI / `E-par`), recoupement local `k <= 16` et couverture résiduelle multi-sauts.
  2. **Bamboo-Drip** : liaison de slots numériques/unités sur les nœuds `@BAMBOO_V1`, calcul CPU exact avec explication étape par étape, et distillation auto-vérifiée depuis GSM8K (`distill-bamboo`).
  3. **Espresso-Drip** : revectorisation par phrase des preuves multi-nœuds, déduplication, alignement sur l'ordre de la requête et synthèse déterministe.
- **Garde de sécurité verrouillée à 256 étapes** : appliquée de bout en bout (`Compile`, `Inject`, `Mount`, `Query`, `DripV2`, `Bamboo`, `Espresso`, `Emit`) avec preuves cryptographiques chaînées (`DripGateProof`) et canari d'intégrité à l'exécution.

### Démarrage rapide

```sh
cargo test --offline --all-targets
cargo run --release --bin loope-compile -- build --format v4 --output knowledge-v4.loope --dim 256 /path/to/dataset.jsqnl
cargo run --release --bin loope-compile -- distill-bamboo --output bamboo.jsqnl --gsm8k /path/to/gsm8k_train.jsonl
cargo run --release --bin loope-compile -- build --format v4 --output bamboo-v4.loope --dim 256 bamboo.jsqnl
cargo run --release --bin loope-compile -- chat --db en:knowledge-v4.loope --db any:bamboo-v4.loope
cargo run --release --bin loope-gui -- --port 8787 --db en:knowledge-v4.loope --overlay overlay.loope
```

### Structure des modules

| Module | Rôle |
| --- | --- |
| [`src/core.rs`](../../src/core.rs) | `LoopE`, `LoopDecision`, `SequenceExit` |
| [`src/parameters.rs`](../../src/parameters.rs) | `EPar`, `GPar`, `LPar` |
| [`src/learning.rs`](../../src/learning.rs) | Traits `PreLearning` et `PostLearning` |
| [`src/knowledge.rs`](../../src/knowledge.rs) | `KnowledgeRecord`, `LoopeDb`, `cosine_similarity`, `normalize_f32` |
| [`src/drip.rs`](../../src/drip.rs) | `AttentionDrip`, `DripStages`, `ReevaluationPolicy` |
| [`src/drip_v2.rs`](../../src/drip_v2.rs) | Attention-Drip v2 (Q/K/V, 4 têtes non-Softmax, couverture résiduelle) |
| [`src/bamboo_drip.rs`](../../src/bamboo_drip.rs) | Bamboo-Drip (`@BAMBOO_V1`, évaluateur CPU exact, `distill-bamboo`) |
| [`src/espresso_drip.rs`](../../src/espresso_drip.rs) | Espresso-Drip (synthèse déterministe multi-nœuds par phrase) |
| [`src/format_v4.rs`](../../src/format_v4.rs) | Format `LOOPEB04` (192B, postings 6B, DI embarqué, payloads compacts) |
| [`src/learn_opt.rs`](../../src/learn_opt.rs) | Séparation titre/corps, stemming déterministe, expansion de synonymes protégée DI |
| [`src/lexicon.rs`](../../src/lexicon.rs) | Chargeur binaire léger de lexiques |
| [`src/polarity.rs`](../../src/polarity.rs) | Observation de polarité DI et négation (option [`src/polarity_unidic.rs`](../../src/polarity_unidic.rs)) |
| [`src/inference.rs`](../../src/inference.rs) | `DripVectorState`, `Inference` |
| [`src/compiler.rs`](../../src/compiler.rs) | Compilateur `LOOPEB04`/`LOOPEB03`, `BinaryGraphDb` à la demande, `MemoryBank` scellé à 256 étapes |
| [`src/graph_engine.rs`](../../src/graph_engine.rs) | Moteur multi-bases `GraphEngine` et `DripSession` |
| [`src/safety.rs`](../../src/safety.rs) | Garde de sécurité à 256 étapes, `DripGateProof` et canari d'intégrité |
| [`src/teacher.rs`](../../src/teacher.rs) | Calibration et supervision (`CompilerProfile`, `supervise`) |

## Licence

LoopE est distribué sous [licence MIT](../../LICENSE).
