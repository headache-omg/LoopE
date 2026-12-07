# LoopE

[English](../../README.md) · [日本語](../ja/README.md) · [繁體中文](../zh-Hant/README.md) · Français · [Español](../es/README.md) · [Русский](../ru/README.md)

**LoopE (Loop Elevation)** est un moteur d'inférence à mémoire de graphe écrit en Rust. Il fonctionne sur le CPU et répond à partir d'enregistrements stockés dans des fichiers `.loope`, grâce à une itération conditionnelle plutôt qu'à Softmax ou à un balayage Top-K complet. Avec des bases `LOOPEB04`, la requête traverse un **pipeline Drip en 3 étapes** : `Attention-Drip v2` cherche les preuves, `Bamboo-Drip` calcule et `Espresso-Drip` condense. S'il manque des preuves ou un nombre requis, LoopE renvoie `Break` au lieu de deviner.

## Démarrage rapide

Installez Git et une version stable récente de Rust avec Cargo. La première compilation peut nécessiter un accès réseau pour télécharger les dépendances verrouillées.

```sh
git clone https://github.com/headache-omg/LoopE.git
cd LoopE
cargo run --release --locked --bin loope-gui -- --port 8787
```

1. Ouvrez [la démo locale](http://127.0.0.1:8787) sur la même machine. Le serveur écoute uniquement sur `127.0.0.1`.
2. Saisissez `LoopE とは何ですか？` (« Qu'est-ce que LoopE ? »), puis cliquez sur **Run Drip**. Les données de démonstration et une partie de l'interface sont en japonais.
3. Consultez **Drip Step Trace** et **Visited Nodes (Lazy Seek)** pour voir les décisions et les enregistrements à l'origine de la réponse.

Appuyez sur Ctrl+C pour arrêter le serveur. Si le port 8787 est occupé, indiquez-en un autre. La démo contient deux enregistrements en mémoire et utilise l'ancien chemin Attention-Drip. Pour essayer le pipeline en 3 étapes, [créez votre propre mémoire](#créer-et-interroger-votre-propre-mémoire).

## Architecture

```mermaid
flowchart TD
    Source["Source JSQNL"] --> Build["build (PreLearning)"]
    Build --> Base["Bases en lecture seule"]
    Notes["Nouveaux enregistrements et liens croisés"] --> Inject["inject (PostLearning)"]
    Inject --> Overlay["Overlay inscriptible"]
    Base --> Mount["MemoryBank: audit de montage"]
    Overlay --> Mount
    Query["CLI / chat / Web GUI"] --> Gate["Contrôle de la requête en 256 étapes"]
    Gate -->|Block| Stop["Break"]
    Gate -->|Allow| Route["Routage par langue et catégorie"]
    Mount --> Route
    Route -->|preuves insuffisantes| Stop
    Route -->|LOOPEB04| V2["1. Attention-Drip v2"]
    Route -->|sans LOOPEB04| V1["Attention-Drip"]
    V2 --> Bamboo["2. Bamboo-Drip<br/>nœuds de méthode uniquement"]
    Bamboo -->|nombre manquant| Stop
    Bamboo --> Espresso["3. Espresso-Drip<br/>au moins deux nœuds"]
    Espresso --> Emit["Contrôle de la sortie en 256 étapes"]
    V1 --> Emit
    Emit --> Result["Réponse et trace Drip"]
    Emit -->|Block| Stop
```

### Conception

- **Une dimension commune `D`** : toutes les bases montées utilisent des vecteurs `f32` non quantifiés de même dimension. La valeur par défaut est 256, et la plage valide va de 1 à 65 536.
- **Bases et overlay** :
  - **Base (`PreLearning`)** : fichier en lecture seule compilé depuis JSQNL. Les nœuds, vecteurs, arêtes et textes sont lus sur le disque à la demande. `LOOPEB04` comporte un en-tête autodescriptif de 192 octets, des postings pondérés de 6 octets et des vecteurs `[Key|Value]` adjacents. `LOOPEB03` et `LOOPEB02` peuvent aussi être montés.
  - **Overlay (`PostLearning` / `INJECT`)** : fichier `.loope` inscriptible pour les nouveaux enregistrements et leurs liens vers les bases. Les bases ne sont pas modifiées, et un échec de sauvegarde laisse l'état en mémoire intact.
- **Routage** : des index de caractéristiques et deux niveaux de catégories réduisent la recherche. Quand plusieurs bases `LOOPEB04` sont montées, chacune conserve sa part de candidats.
- **Étiquettes de langue** : montez les bases avec `ja:`, `en:` ou `any:`. La détection repose uniquement sur l'écriture : les kanas et caractères chinois donnent `ja`, les lettres ASCII donnent `en`, et le reste interroge toutes les bases. **Les requêtes en français sont normalement classées `en` ; utilisez donc `any:` pour une base en français.**
- **Pipeline Drip en 3 étapes** (actif si au moins une base admissible pour la requête est au format `LOOPEB04`) :
  1. **Attention-Drip v2** compare jusqu'à 16 candidats locaux avec des vecteurs Query, Key et Value distincts et quatre têtes : sujet, intention, polarité DI et style `E-par`. Il poursuit ensuite les parties de la requête encore non couvertes. La tête de polarité nécessite un lexique défini par `LOOPE_POLARITY`.
  2. **Bamboo-Drip** associe les nombres et unités de la requête à une méthode `@BAMBOO_V1` enregistrée, effectue un calcul `f64` déterministe et explique les étapes.
  3. **Espresso-Drip** sélectionne des phrases dans au moins deux nœuds, retire les répétitions et suit l'ordre de la requête. Il n'ajoute que des formules de liaison fixes.
- **Garde de sécurité en 256 étapes** : filtre déterministe, fondé sur des règles, contre les contenus dangereux. Il couvre `Compile`, `Inject`, `Mount`, `Query`, `DripV2`, `Bamboo`, `Espresso` et `Emit`. Un contrôle bloqué ou incomplet arrête l'étape concernée. `DripGateProof` relie les contrôles du montage, de la requête et des étapes Drip afin de détecter celles qui seraient omises. Il s'agit d'un contrôle d'intégrité, pas d'une protection cryptographique. Pour les grandes bases, l'audit de montage examine un échantillon de 24 enregistrements au maximum.

### Paramètres

| Paramètre | Valeur par défaut (CLI) | Signification |
| --- | --- | --- |
| `--epar` | `3.5` | Intensité expressive souhaitée, de `0` à `10` par pas de `0.001` |
| `--gpar` | `8.0` | Degré d'attachement au sujet initial, de `0` à `10` |
| `--lpar` | `6` | Budget d'itérations, entier décimal de taille illimitée |
| `--hops` | `4` | Nombre maximal de nœuds suivis dans le budget `L-par` |
| `--threshold` | `0.25` | Seuil de similarité, de `0` à `1` |

## Comparaison avec d'autres approches

| Approche | Mécanisme habituel | Différences et points communs avec LoopE |
| --- | --- | --- |
| Transformer | L'auto-attention combine les représentations des tokens à l'aide de poids appris. | LoopE parcourt des enregistrements de graphe sans Softmax ni poids neuronaux appris. Il ne génère pas de texte libre ; comparer la qualité des réponses exige donc une tâche adaptée aux deux systèmes. |
| Génération augmentée par récupération (RAG) | Récupère des preuves externes et les transmet à un générateur. | LoopE récupère aussi des preuves externes, mais compose la réponse à partir de textes enregistrés, de modèles de calcul et de formules de liaison fixes. |
| Recherche et raisonnement sur graphe | Suit les relations avec un algorithme de recherche ou des règles d'inférence. | LoopE suit les arêtes, les enregistrements proches et les liens croisés, guidé par les parties non couvertes de la requête et limité par `L-par`. |

## Reproduire les benchmarks

```sh
cargo test --locked --all-targets
cargo run --release --locked --example reachability
cargo run --release --locked --example graph_query_bench
```

- [Accessibilité](../../examples/reachability.rs) exécute cinq petits graphes orientés avec des limites de 1 et 4 itérations, dont une impasse, un cycle et un objectif hors limite.
- [Benchmark de requêtes](../../examples/graph_query_bench.rs) monte deux bases `LOOPEB03` d'un enregistrement et vérifie deux requêtes connues ainsi qu'une requête sans correspondance. Après 50 tours de préchauffage, il mesure 1 000 tours des trois requêtes. La compilation, le montage et HTTP sont exclus.

Sous Linux, cette commande mesure le pic de mémoire du processus, compilation et montage des bases compris :

```sh
cargo build --release --locked --example graph_query_bench
python3 - <<'PYTHON'
import os

path = "./target/release/examples/graph_query_bench"
pid = os.posix_spawn(path, [path], os.environ)
_, status, usage = os.wait4(pid, 0)
print(f"Peak process RSS: {usage.ru_maxrss} KiB")
raise SystemExit(os.waitstatus_to_exitcode(status))
PYTHON
```

### Résultats

Mesures sous Linux x86-64, en mode release, avec rustc 1.99.1, à la révision `0bb6e4b` :

| Test | Résultat |
| --- | --- |
| Suite de tests complète | **56 / 56 réussis** |
| Accessibilité | L'objectif direct demande 1 évaluation. L'objectif à 3 sauts en demande 3, avec une limite de 4. Les trois autres cas renvoient `None`. |
| Requêtes (3 000 mesures) | **p50 48,73 µs**, **p95 71,95 µs** |
| Pic de mémoire du processus (RSS) | **18 092 KiB** |

Ces mesures portent sur de très petites bases `LOOPEB03`. Elles n'évaluent ni le pipeline en 3 étapes, ni les grandes bases, ni la qualité des réponses.

## Créer et interroger votre propre mémoire

JSQNL contient un enregistrement JSON par ligne. Les lignes qui commencent par `--` sont des commentaires. Enregistrez cet exemple sous le nom `dataset.jsqnl` :

```json
{"external_id":1,"kind":"Concept","category":"geology","title":"Volcano","prompt":"What is a volcano?","body":"A volcano is an opening in the crust where magma reaches the surface."}
{"external_id":2,"kind":"Concept","category":"biology","title":"Photosynthesis","prompt":"What is photosynthesis?","body":"Photosynthesis is how plants turn light into chemical energy."}
```

**1. Créez une base.** Indiquez `--format v4`, car le format par défaut, `LOOPEB03`, n'active pas le pipeline en 3 étapes.

```sh
cargo run --release --locked --bin loope-compile -- build \
  --format v4 --dim 256 --output knowledge-v4.loope dataset.jsqnl
```

**2. Créez une base de calcul.** Cette commande écrit 28 formules intégrées, en japonais et en anglais. Ajoutez `--gsm8k /path/to/gsm8k_train.jsonl` pour extraire d'autres méthodes de GSM8K. Seules celles qui retrouvent la réponse d'origine sont conservées.

```sh
cargo run --release --locked --bin loope-compile -- distill-bamboo --output bamboo.jsqnl
cargo run --release --locked --bin loope-compile -- build \
  --format v4 --dim 256 --output bamboo-v4.loope bamboo.jsqnl
```

**3. Ajoutez un enregistrement à un overlay.** `--cross-link` attend le nom de la base montée et l'identifiant d'un nœud.

```sh
cargo run --release --locked --bin loope-compile -- inject overlay.loope \
  --dim 256 \
  --title "Note" \
  --body "Knowledge appended to the overlay DB without modifying base DBs." \
  --cross-link knowledge-v4:0
```

**4. Lancez une requête.** Le résultat JSON contient la réponse, la trace et les durées.

```sh
cargo run --release --locked --bin loope-compile -- query \
  --db en:knowledge-v4.loope \
  --db any:bamboo-v4.loope \
  --overlay overlay.loope \
  --epar 3.5 --gpar 8.0 --lpar 6 \
  "volcano magma"
```

**5. Dialoguez.** Essayez `What is the area of a circle with radius 5?`. Sans le rayon, LoopE renvoie `Break`. La session retient le dernier sujet et le dernier calcul. `/reset` les efface et `/exit` quitte.

```sh
cargo run --release --locked --bin loope-compile -- chat \
  --db en:knowledge-v4.loope \
  --db any:bamboo-v4.loope
```

**6. Inspectez un fichier ou ouvrez l'interface web.**

```sh
cargo run --release --locked --bin loope-compile -- info knowledge-v4.loope
cargo run --release --locked --bin loope-gui -- --port 8787 \
  --db en:knowledge-v4.loope \
  --overlay overlay.loope
```

Autres commandes :

- `import` convertit en JSQNL les jeux de données `simpleqa`, `gsm8k`, `mmmlu`, `bpo`, `deepsearchqa`, `aqua`, `frontierscience`, `wmt24pp` et `longwriter`.
- `supervise` étiquette les enregistrements et `calibrate` ajuste un profil de compilation. Les deux nécessitent un serveur de modèle compatible OpenAI, par défaut à l'adresse `127.0.0.1:1234`.

## Modules

| Module | Rôle |
| --- | --- |
| [`src/core.rs`](../../src/core.rs) | Contrôle de boucle `LoopE`, `LoopDecision` (`Continue` / `Emit` / `Finish` / `Return` / `Break`), `SequenceExit` |
| [`src/parameters.rs`](../../src/parameters.rs) | `EPar`, `GPar`, `LPar` |
| [`src/learning.rs`](../../src/learning.rs) | Traits `PreLearning` et `PostLearning` |
| [`src/knowledge.rs`](../../src/knowledge.rs) | `KnowledgeRecord`, `LoopeDb`, `LoopeCodec`, fonctions vectorielles |
| [`src/inference.rs`](../../src/inference.rs) | `Inference` et `DripVectorState` (vecteur d'ancrage fixe et vecteur courant évolutif) |
| [`src/drip.rs`](../../src/drip.rs) | `AttentionDrip`, `DripStages`, `ReevaluationPolicy` |
| [`src/drip_v2.rs`](../../src/drip_v2.rs) | Attention-Drip v2 : score Q/K/V, quatre têtes, suivi des parties non couvertes de la requête |
| [`src/bamboo_drip.rs`](../../src/bamboo_drip.rs) | Bamboo-Drip : association des nombres, évaluateur arithmétique, formules intégrées, extraction depuis GSM8K |
| [`src/espresso_drip.rs`](../../src/espresso_drip.rs) | Espresso-Drip : sélection de phrases et synthèse déterministe |
| [`src/compiler.rs`](../../src/compiler.rs) | Compilateur de bases, `BinaryGraphDb` à la demande, `MemoryBank` avec audit de montage et overlays |
| [`src/format_v4.rs`](../../src/format_v4.rs) | Structure `LOOPEB04`, postings pondérés, contenus compacts |
| [`src/graph_engine.rs`](../../src/graph_engine.rs) | `GraphEngine` et sessions multi-tours `DripSession` |
| [`src/safety.rs`](../../src/safety.rs) | Garde de sécurité en 256 étapes, `SafetySeal`, `DripGateProof`, autodiagnostic |
| [`src/learn_opt.rs`](../../src/learn_opt.rs) | Options d'indexation : séparation titre/corps, racinisation, expansion de synonymes |
| [`src/lexicon.rs`](../../src/lexicon.rs) | Chargeur expérimental de carte lexicale (`LOOPE_LEXICON`) |
| [`src/polarity.rs`](../../src/polarity.rs) | Contrôles expérimentaux de polarité DI et de négation (`LOOPE_POLARITY`) |
| [`src/polarity_unidic.rs`](../../src/polarity_unidic.rs) | Segmenteur japonais pour les contrôles de polarité (`--features unidic`) |
| [`src/teacher.rs`](../../src/teacher.rs) | Étiquetage et calibration du compilateur avec un modèle local |

## Licence

LoopE est distribué sous [licence MIT](../../LICENSE).
