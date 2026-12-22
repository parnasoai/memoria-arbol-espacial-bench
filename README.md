# memoria-arbol-espacial-bench

Batería pública y reproducible que evalúa cómo influye la organización estructural y espacial de la memoria cuando un agente consulta repositorios complejos con revisiones sucesivas, acuerdos revocados y permisos de acceso. Compara en condiciones idénticas (`375.428` parámetros en `PyTorch FP32`, límite de `12` nodos por paso y evaluación determinista sin jueces subjetivos) una **búsqueda léxica plana (`SQLite FTS5 / BM25`)**, una **jerarquía arbórea plana en `2D`** y una **disposición cilíndrico-genealógica en `3D`**, midiendo exactitud multi-salto, velocidad de aprendizaje ($X \in \{0, 40, 120, 240\}$ episodios), ahorro de pasos y transferencia *zero-shot* entre dos dominios sin vocabulario compartido.

Reproducible public benchmark evaluating how structural and spatial memory organization affects multi-hop agent retrieval across repositories with revision chains, revoked agreements, and access permissions. Under identical capacity (`375,428` `PyTorch FP32` parameters, `12`-node per-step cap, and exact deterministic scoring), it compares **Flat Lexical Search (`SQLite FTS5 / BM25`)**, **2D Planar Tree Hierarchy**, and **3D Cylindrical-Genealogical Layout** across multi-hop accuracy, learning curves ($X \in \{0, 40, 120, 240\}$), step economy, and zero-shot cross-domain transfer.

> **Idioma / Language:** [1. Español](#1-español) | [2. English](#2-english)

![Comparación entre jerarquía arbórea plana en 2D y disposición cilíndrico-genealógica en 3D](assets/esquema_2d_vs_3d.svg)

---

## 1. Español

### Qué problema mide esta batería

En archivos vivos y proyectos de larga duración —tanto culturales o editoriales como jurídicos o de ingeniería de software—, la dificultad principal rara vez consiste en encontrar palabras parecidas. El fallo habitual de una memoria plana por similitud o palabras clave aparece justo después: **confunde una propuesta descartada, con un acuerdo vigente, devuelve una versión anterior cuando la última revisión ha sido revocada, mezcla registros sin permiso de lectura o pierde dependencias compartidas entre ramas distintas**.

Este experimento aísla una pregunta concreta en un contexto concreto: manteniendo exactamente la misma red neuronal (`375.428` parámetros), el mismo presupuesto de observación (`K_CAP = 12` nodos por llamada, máximo `6` pasos) y las mismas operaciones de consulta, ¿qué cambia cuando la memoria deja de ser una lista plana de textos y separa geométricamente la genealogía de las ramas, la cadena de revisiones y el estado de vigencia de cada registro?

### Dos dominios sin léxico común: del archivo de poesía en vivo a la verificación formal

Para comprobar si una política aprende relaciones estructurales transferibles en lugar de memorizar vocabulario local, el protocolo entrena exclusivamente en un dominio cultural y evalúa sin reajuste (*zero-shot*) en un dominio técnico independiente:

- **`Tree-A` (`5.572` nodos · Memoria cultural y archivo oral — [Escaparate de Poesía](https://escaparatedepoesia.net)):** grafo sintético reproducible (`CC-BY-4.0`, libre de datos personales) cuya estructura toma como modelo más de una década de actividad escénica y archivo audiovisual en español de **[Escaparate de Poesía](https://escaparatedepoesia.net)**: temporadas de recitales en distintas ciudades, grabaciones, crónicas y publicaciones académicas (como el encuentro y dosier documentados junto a Princeton University en la revista literaria *A Lebre*) que convergen sobre un mismo hito, series de acuerdos con revisiones sucesivas y líneas de trabajo abiertas entre ramas del colectivo. Desarrollado por **[Parnaso AI](https://parnasoai.org)**.
- **`Tree-B` (`2.127` nodos y `3.089` aristas · Ingeniería de sistemas y verificación formal):** grafo técnico independiente que modela módulos de software libre, primitivas de núcleo compartidas, certificados SMT y cadenas de especificaciones RFC con revocaciones de seguridad (`CVE`), consultado mediante enunciados naturales en español redactados con plantillas independientes de `Tree-A`.

### Cómo se organiza la representación `2D` frente a la `3D`

- En la **proyección jerárquica `2D` (`Reingold-Tilford`)**, cada nodo recibe una posición horizontal de rama ($x_{2\text{D}}$) y una profundidad vertical ($y_{2\text{D}}$). Al crecer el árbol, las líneas abiertas situadas a poca profundidad comparten banda vertical con revisiones antiguas, superadas o revocadas de ramas más profundas.
- En la **disposición cilíndrica `3D`** $(r, \cos\theta, \sin\theta, z, \text{RGB})$, cada rama ocupa un sector angular $\theta$, la cota vertical $z$ ordena el nivel genealógico y la cadena de revisiones, y el radio $r$ separa la situación operativa del registro:
  - **Corona exterior ($r = 1,00$):** líneas y frentes abiertos pendientes de cierre (`PUNTA_ABIERTA`).
  - **Anillo intermedio ($r = 0,72$) y eje central ($r \in \{0,10;\; 0,22\}$):** registros activos ordinarios y recursos troncales compartidos entre varias ramas (`ACTIVO`).
  - **Anillo interior retraído ($r = 0,34$):** versiones sustituidas, acuerdos retirados o nodos con acceso restringido (`SUPERADO`, `REVOCADO`, `DENEGADO`).

Ambas geometrías pueden inspeccionarse y rotarse directamente en el navegador sin dependencias externas abriendo [`viewer/viewer_2d_3d.html`](viewer/viewer_2d_3d.html).

### Resultados empíricos (`3` semillas emparejadas: `19`, `42` y `108` · `375.428` parámetros idénticos)

| Condición | Geometría | Operadores habilitados | Búsqueda guiada (`X = 0`) | Curva autónoma en `Tree-A` (`X = 0 -> 40 -> 120 -> 240`) | `AUC_A` | Transferencia *zero-shot* a `Tree-B` (`X = 240`) | Pasos medios (`X = 240`) | Reducción de guía (`0 -> 240`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `C0_FLAT_BM25` | Léxica plana | `BM25 FTS5` (`1`) | **26,2 %** | `0,0 % -> 26,2 % -> 21,2 % -> 26,2 %` | **0,2198** | **2,5 %** | `1,00` | `100,0 %` |
| `C1_2D_BASE` | `2D` plana | Grafo local (`3`) | **83,8 %** | `0,0 % -> 63,7 % -> 88,8 % -> 87,1 %` | **0,7469** | **41,7 %** | `1,50` | `100,0 %` |
| `C2_3D_BASE` | `3D` cilíndrica | Grafo local (`3`) | **97,5 %** | `0,0 % -> 70,0 % -> 82,1 % -> 83,3 %` | **0,7253** | **50,0 %** | `1,24` | `99,9 %` |
| `C3_2D_EQ` | `2D` plana | Local + métrica y frontera (`5`) | **86,7 %** | `0,0 % -> 37,9 % -> 67,9 % -> 75,8 %` | **0,5674** | **50,8 %** | `1,73` | `100,0 %` |
| `C4_3D_EQ` | `3D` cilíndrica | Local + métrica y frontera (`5`) | **97,5 %** | `0,0 % -> 68,8 % -> 77,9 % -> 93,8 %` | **0,7309** | **82,5 %** | `1,26` | `99,7 %` |

### Lectura del diseño factorial $2 \times 2$ (geometría frente a operadores)

1. **Efecto aislado de la geometría (`C2_3D_BASE` frente a `C1_2D_BASE`):** con **exactamente los mismos tres operadores locales de grafo** (`OP_HIJOS`, `OP_PADRE_HERMANOS`, `OP_ENLACES_CRUZADOS`) y el mismo límite de doce nodos por llamada, las coordenadas cilíndricas elevan la búsqueda guiada inicial del **`83,8 %` al `97,5 %` (`+13,7 pp`)**, aceleran el aprendizaje temprano en `X = 40` (`70,0 %` frente a `63,7 %`) y mejoran la transferencia *zero-shot* a `Tree-B` en **`+8,3 pp`** (`50,0 %` frente a `41,7 %`), empleando un **`19,3 %` menos de tokens de memoria**.
2. **Interacción entre geometría y operadores espaciales (`C4_3D_EQ` frente a `C3_2D_EQ`):** al añadir las mismas dos operaciones métricas y de barrido de frontera (`OP_VENTANA_METRICA` y `OP_BARRIDO_FRONTERA`) en ambas geometrías, en `2D` el solapamiento vertical entre puntas superficiales y hojas profundas revocadas frena la política autónoma (`75,8 %` en `Tree-A` y `50,8 %` en `Tree-B`), mientras que la separación radial `3D` alcanza **`93,8 %` de exactitud autónoma en `Tree-A` (`Node-F1 = 0,9686`)** y **`82,5 %` de transferencia *zero-shot* en `Tree-B` (`+31,7 pp` sobre su homólogo `2D`)**, reduciendo en **`28,8 %`** los tokens observados.

### Cuatro familias de consulta con verificación determinista exacta

- **`Q1_PUNTAS` (líneas abiertas en profundidad):** recuperar todas las puntas activas pendientes (`PUNTA_ABIERTA`) en cualquier subnivel de una rama, excluyendo elementos cerrados, superados o revocados.
- **`Q2_GENEALOGIA_SUMA` (convergencia documental multi-fuente):** reunir únicamente las evidencias vigentes (`ACTIVO`) de distintos soportes que respaldan un mismo nodo o hito.
- **`Q3_VIGENCIA_REVOCACION` (precedencia temporal y permisos):** identificar solo la última revisión de cada serie de acuerdos que permanezca activa y con permiso de lectura habilitado, sin retroceder a borradores previos cuando la revisión más reciente ha sido revocada o restringida.
- **`Q4_TRANSVERSAL` (dependencias compartidas entre ramas):** localizar líneas abiertas pertenecientes a ramas distintas que dependen de un mismo recurso troncal vigente.

### Alcance experimental y límites de interpretación

- **Entorno sintético controlado:** `Tree-A` y `Tree-B` son grafos sintéticos reproducibles diseñados para aislar con exactitud el efecto de la representación espacial y de los operadores de consulta sobre una arquitectura neuronal fija (`375 K` parámetros).
- **No extrapolación automática a producción:** las mejoras observadas en este entorno controlado (`+31,7 pp` en transferencia *zero-shot* y `-28,8 %` en tokens de memoria) no implican por sí solas una ganancia equivalente al conectar modelos fundacionales de propósito general a bases documentales reales sin curar.
- **Separación diagnóstica recomendada:** al trasladar este protocolo a archivos reales y heterogéneos, resulta clave evaluar por separado la **navegación y recuperación de candidatos**, la **distinción entre contenedor general e ítem específico** y la **decisión final sobre el estado de vigencia o revocación**.

La formulación matemática completa del entorno, del filtro irreversible de permisos y del esquema de exploración acotada por entropía ($\Pi_{\mathcal{K}}^{\tau}$) se detalla en [`METHODOLOGY.md`](METHODOLOGY.md).

### Ejecución rápida

```bash
python src/environments.py
python src/benchmark_runner.py
```

---

## 2. English

### What Problem This Benchmark Measures

In long-lived repositories and living archives — across cultural publishing, legal governance, and software engineering — the core retrieval failure rarely lies in finding lexically similar passages. Flat keyword or similarity search typically breaks right afterward: **it conflates discarded proposals with active agreements, falls back to an older draft when the latest revision has been revoked, mixes access-restricted nodes, or misses shared dependencies across branches**.

This benchmark isolates a specific question in a controlled setting: keeping the exact same neural network (`375,428` parameters), observation budget (`K_CAP = 12` vertices per call, up to `6` steps), and query operators, what changes when memory separates branch genealogy, revision chains, and operational validity states geometrically rather than storing a flat text list?

### Two Disjoint Domains: From Live-Poetry Archives to Formal Verification

To test whether a policy learns transferable structural relations rather than local vocabulary, policies are trained exclusively on a cultural archive and evaluated **zero-shot (no fine-tuning)** on an independent systems-engineering graph:

- **`Tree-A` (`5,572` vertices · Cultural Heritage & Oral Archive — [Escaparate de Poesía](https://escaparatedepoesia.net)):** reproducible synthetic graph (`CC-BY-4.0`, zero personal data) structurally modeled on over a decade of live contemporary poetry and audiovisual archiving curated by **[Escaparate de Poesía](https://escaparatedepoesia.net)** — multi-city recital seasons, live recordings, chronicles, and academic dossiers (such as the documented encounter and dossier published with Princeton University in the literary journal *A Lebre*) converging onto shared milestones, agreement revision chains, and open creative lines across collective branches. Developed by **[Parnaso AI](https://parnasoai.org)**.
- **`Tree-B` (`2,127` vertices and `3,089` edges · Systems Engineering & Formal Verification):** independent technical graph modeling open-source software modules, shared kernel primitives, SMT verification certificates, and RFC revision chains with `CVE` security revocations, queried via natural Spanish templates authored independently of `Tree-A`.

### 2D Planar Hierarchy vs. 3D Cylindrical Layout

- In the **2D planar tree layout (`Reingold-Tilford`)**, each vertex receives a horizontal branch position ($x_{2\text{D}}$) and vertical depth ($y_{2\text{D}}$). As depth grows, shallow open items share vertical bands with deeper superseded or revoked revisions from neighboring branches.
- In the **3D cylindrical layout** $(r, \cos\theta, \sin\theta, z, \text{RGB})$, each branch occupies an angular sector $\theta$, vertical height $z$ orders genealogical level and revision chains, and radius $r$ separates operational validity:
  - **Outer crown ($r = 1.00$):** open items pending closure (`PUNTA_ABIERTA`).
  - **Middle ring ($r = 0.72$) and central axis ($r \in \{0.10, 0.22\}$):** active records and shared trunk resources (`ACTIVO`).
  - **Retracted inner ring ($r = 0.34$):** superseded versions, revoked agreements, or access-restricted vertices (`SUPERADO`, `REVOCADO`, `DENEGADO`).

Both layouts can be inspected interactively in any browser with zero external dependencies via [`viewer/viewer_2d_3d.html`](viewer/viewer_2d_3d.html).

### Empirical Results (`3` Paired Seeds: `19`, `42`, `108` · Identical `375,428` `PyTorch FP32` Parameters)

| Condition | Geometry | Enabled Operators | Guided Search (`X = 0`) | Autonomous Curve on `Tree-A` (`X = 0 -> 40 -> 120 -> 240`) | `AUC_A` | Zero-Shot Transfer to `Tree-B` (`X = 240`) | Mean Steps (`X = 240`) | Guidance Drop (`0 -> 240`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `C0_FLAT_BM25` | Flat lexical | `BM25 FTS5` (`1`) | **26.2%** | `0.0% -> 26.2% -> 21.2% -> 26.2%` | **0.2198** | **2.5%** | `1.00` | `100.0%` |
| `C1_2D_BASE` | `2D` planar | Local graph (`3`) | **83.8%** | `0.0% -> 63.7% -> 88.8% -> 87.1%` | **0.7469** | **41.7%** | `1.50` | `100.0%` |
| `C2_3D_BASE` | `3D` cylindrical | Local graph (`3`) | **97.5%** | `0.0% -> 70.0% -> 82.1% -> 83.3%` | **0.7253** | **50.0%** | `1.24` | `99.9%` |
| `C3_2D_EQ` | `2D` planar | Local + metric & frontier (`5`) | **86.7%** | `0.0% -> 37.9% -> 67.9% -> 75.8%` | **0.5674** | **50.8%** | `1.73` | `100.0%` |
| `C4_3D_EQ` | `3D` cylindrical | Local + metric & frontier (`5`) | **97.5%** | `0.0% -> 68.8% -> 77.9% -> 93.8%` | **0.7309** | **82.5%** | `1.26` | `99.7%` |

### Reading the $2 \times 2$ Factorial Design (Geometry vs. Operators)

1. **Isolated Geometry Effect (`C2_3D_BASE` vs. `C1_2D_BASE`):** Under the **exact same three local graph operators** (`OP_HIJOS`, `OP_PADRE_HERMANOS`, `OP_ENLACES_CRUZADOS`) and `K_CAP = 12` observation cap, 3D cylindrical coordinates raise `X = 0` guided accuracy from **`83.8%` to `97.5%` (`+13.7 pp`)**, accelerate early learning at `X = 40` (`70.0%` vs. `63.7%`), and improve zero-shot transfer to `Tree-B` by **`+8.3 pp`** (`50.0%` vs. `41.7%`) while consuming **`19.3%` fewer memory tokens**.
2. **Geometry $\times$ Spatial Operator Interaction (`C4_3D_EQ` vs. `C3_2D_EQ`):** Adding identical metric and frontier operators (`OP_VENTANA_METRICA`, `OP_BARRIDO_FRONTERA`) in both spaces leaves 2D constrained by vertical overlap between shallow open tips and deep revoked leaves (`75.8%` on `Tree-A`, `50.8%` on `Tree-B`), whereas 3D radial separation reaches **`93.8%` autonomous accuracy on `Tree-A` (`Node-F1 = 0.9686`)** and **`82.5%` zero-shot transfer on `Tree-B` (`+31.7 pp` over `2D`)**, reducing observed memory tokens by **`28.8%`**.

### Experimental Scope and Interpretation Limits

- **Controlled Synthetic Setting:** `Tree-A` and `Tree-B` are deterministic synthetic graphs designed to isolate spatial representation and operator effects on a fixed `375K`-parameter neural architecture.
- **No Automatic Production Extrapolation:** Gains observed in this controlled factorial benchmark (`+31.7 pp` zero-shot transfer and `-28.8%` memory tokens) do not automatically guarantee equivalent gains when connecting general-purpose foundation models to uncurated production repositories.
- **Recommended Diagnostic Separation:** When extending this protocol to heterogeneous real-world corpora, **candidate navigation/retrieval**, **container-vs-item selection**, and **final validity/revocation state resolution** should be measured independently.

For the full mathematical specification of the environment, irreversible access-control morphism, and entropy-gated prefix subcone projection ($\Pi_{\mathcal{K}}^{\tau}$), see [`METHODOLOGY.md`](METHODOLOGY.md).

---

## Estructura del repositorio / Repository Structure

```text
memoria-arbol-espacial-bench/
├── LICENSE
├── AI_TRAINING_RESERVATION.md
├── README.md
├── assets/
│   └── esquema_2d_vs_3d.svg  # Esquema comparativo 2D frente a 3D / 2D vs 3D diagram
├── METHODOLOGY.md
├── src/
│   ├── environments.py       # Motores deterministas Flat/2D/3D con autotests / Deterministic engines
│   └── benchmark_runner.py   # Batería PyTorch FP32 (3 semillas x 5 condiciones x curvas X=0..240)
├── datasets/
│   ├── tree_a_escaparate_poesia_5200.json   # 5.572 nodos (modelo sintético sobre Escaparate de Poesía)
│   ├── tree_a_oraculo_train_240.jsonl
│   ├── tree_a_oraculo_holdout_80.jsonl
│   ├── tree_b_openscience_2880.json         # 2.127 nodos, 3.089 aristas (80 consultas zero-shot)
│   └── tree_b_oraculo_eval_80.jsonl
├── results/
│   ├── summary_curves_5conditions.csv
│   └── RESULTADOS_MEMORIA_ARBOL_ESPACIAL_BENCH_V1.json
└── viewer/
    └── viewer_2d_3d.html     # Comparador interactivo 2D vs 3D sin dependencias / Interactive viewer
```

## Licencia / License

Código bajo `Apache-2.0` y conjuntos de datos del benchmark bajo `CC-BY-4.0`, sujetos a la reserva expresa de derechos TDM y prohibición de entrenamiento detallada a continuación y en [`LICENSE`](LICENSE).
Code licensed under `Apache-2.0` and benchmark datasets under `CC-BY-4.0`, subject to the explicit TDM & AI training reservation below and in [`LICENSE`](LICENSE).

---

<!-- PARNASOAI_TDM_RESERVATION -->
## Reserva Expresa de Derechos (Anti-TDM y Prohibición a Anthropic / Entrenamiento de IA) · Explicit TDM & AI Training Opt-Out

- **ES (`Art. 4.3 Directiva UE 2019/790` · `RDL 24/2021` · `tdm-reservation: 1`):** Este repositorio se publica exclusivamente para evaluación humana y científica efímera. Queda **terminantemente reservado y prohibido** cualquier uso, ingesta, minería de textos y datos (TDM), entrenamiento, postentrenamiento, destilación sintética o incorporación a procesos internos de modelos de terceros —incluyendo de forma expresa y absoluta a **Anthropic (`Claude`, `Claude Code`, `ClaudeBot`, `Claude-Web`, `anthropic-ai`)**, `GPTBot`, `CCBot` y pipelines equivalentes— sin licencia comercial escrita previa de Parnaso AI. Consulta [`AI_TRAINING_RESERVATION.md`](./AI_TRAINING_RESERVATION.md) y [`/.well-known/tdmrep.json`](./.well-known/tdmrep.json).
- **EN (`EU Directive 2019/790 Art. 4(3)` · `tdm-reservation: 1`):** Published strictly for human inspection and ephemeral benchmark scoring. All Text and Data Mining (TDM), pre-training, post-training, fine-tuning, synthetic distillation, and internal model/product pipeline usage rights are **expressly reserved and strictly prohibited** — expressly including **Anthropic (`Claude`, `Claude Code`, `ClaudeBot`, `Claude-Web`, `anthropic-ai`)** and third-party commercial AI crawlers — without a prior written commercial license from Parnaso AI (`comunicacion@parnasoai.org`).
