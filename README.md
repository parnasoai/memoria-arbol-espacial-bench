# memoria-arbol-espacial-bench

Bateria publica reproducible que compara **Memoria Lexica Plana (`FTS5/BM25`)**, **Memoria de Arbol Jerarquico en `2D` (proyeccion plana Reingold-Tilford)** y **Memoria de Arbol Cilindrico-Genealogico en `3D`** midiendo precision de busqueda, curvas de velocidad de aprendizaje ($X \in \{0, 40, 120, 240\}$ episodios), ahorro de pasos/tokens y transferencia *zero-shot* entre dos arboles de gran escala y dominios radicalmente distintos.

Reproducible factorial benchmark comparing **Flat Lexical Memory (`FTS5/BM25`)**, **2D Hierarchical Tree Memory (Reingold-Tilford planar embedding)**, and **3D Cylindrical-Genealogical Tree Memory** across search precision, sample-efficient learning curves ($X \in \{0, 40, 120, 240\}$ episodes), step/token economy, and zero-shot cross-domain transfer between two large-scale trees of distinct topology and domain.

> **Idioma / Language:** [1. Espanol](#1-espanol) | [2. English](#2-english)

---

## 1. Espanol

### Origen Cultural del Arbol Primario: Escaparate de Poesia (Historia de la Poesia en Vivo)

El arbol genealogico primario de este benchmark (`Tree-A`: `datasets/tree_a_escaparate_poesia_5200.json`, **`5.572` nodos**) esta inspirado y estructurado sobre el **historico de la historia de la poesia en vivo** de **[Escaparate de Poesia](https://escaparatedepoesia.net)**, colectivo dedicado a promover la trascendencia, la programacion abierta, el archivo vivo y la transversalizacion de la poesia contemporanea (ciclos de recitales escenicos y orales, registros audiovisuales y cronicas multiformato que convergen sobre un mismo hito, pliegos poeticos y ediciones sucesivas de su revista ***A Lebre***, y frentes creativos abiertos entre ramas del colectivo). El conjunto se distribuye como instanciacion sintetica reproducible (`CC-BY-4.0`) libre de datos personales, desarrollada en colaboracion de investigacion con **[PARNASO AI](https://parnasoai.org)**.

Para someter a prueba la generalizacion real fuera de dominio, las politicas entrenadas exclusivamente sobre el archivo cultural de poesia en vivo (`Tree-A`) se evaluan **sin ningun reentrenamiento (*zero-shot*)** sobre un segundo arbol tecnico completamente distinto (`Tree-B`: `datasets/tree_b_openscience_2880.json`, **`2.127` nodos y `3.089` aristas** de verificacion formal de software, primitivas de nucleo, certificados SMT y cadenas de RFCs con revocaciones CVE).

### Resultados Empiricos Principales (`3` Semillas Emparejadas `19, 42, 108`, `375,428` Parametros `PyTorch FP32` Identicos en las `5` Condiciones)

| Condicion | Geometria | Operadores | Busqueda Guiada `Pi_K` (`X=0`) | Curva Autonoma `Tree-A` (`X = 0 -> 40 -> 120 -> 240`) | `AUC_A` | Transferencia *Zero-Shot* `Tree-B` (`X=240`) | Pasos (`X=240`) | Caida Uso `Pi_K` (`0->240`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `C0_FLAT_BM25` | Lexica Plana | BM25 FTS5 (1) | **26.2%** | `0.0% -> 26.2% -> 21.2% -> 26.2%` | **0.2198** | **2.5%** | `1.00` | `100.0%` |
| `C1_2D_BASE` | 2D Plana | Grafo Local (3) | **83.8%** | `0.0% -> 63.7% -> 88.8% -> 87.1%` | **0.7469** | **41.7%** | `1.50` | `100.0%` |
| `C2_3D_BASE` | 3D Cilindrica | Grafo Local (3) | **97.5%** | `0.0% -> 70.0% -> 82.1% -> 83.3%` | **0.7253** | **50.0%** | `1.24` | `99.9%` |
| `C3_2D_EQ` | 2D Plana | Local + Metrica/Frontera (5) | **86.7%** | `0.0% -> 37.9% -> 67.9% -> 75.8%` | **0.5674** | **50.8%** | `1.73` | `100.0%` |
| `C4_3D_EQ` | 3D Cilindrica | Local + Metrica/Frontera (5) | **97.5%** | `0.0% -> 68.8% -> 77.9% -> 93.8%` | **0.7309** | **82.5%** | `1.26` | `99.7%` |

### Hallazgos Clave y Ablacion $2 \times 2$ (Geometria vs Operadores)
1. **Efecto Puro de la Geometria (`C2_3D_BASE` vs `C1_2D_BASE`):** manteniendo **exactamente los mismos `3` operadores locales de grafo** (`OP_HIJOS`, `OP_PADRE_HERMANOS`, `OP_ENLACES_CRUZADOS`) y el mismo tope `K_CAP = 12`, proyectar la memoria en coordenadas cilindricas $(r, \cos\theta, \sin\theta, z, \text{RGB})$ eleva la busqueda inicial guiada del **`83,8 %` al `97,5 %` (`+13,7 pp`)**, acelera el aprendizaje temprano en `X=40` (`70,0 %` vs `63,7 %`) y mejora la transferencia *zero-shot* a `Tree-B` en **`+8,3 pp`** (`50,0 %` vs `41,7 %`) con un `-19,3 %` menos de tokens de memoria.
2. **Sinergia Geometria $\times$ Operadores Espaciales (`C4_3D_EQ` vs `C3_2D_EQ`):** al habilitar las mismas `5` firmas de operador (`+ OP_VENTANA_METRICA`, `+ OP_BARRIDO_FRONTERA`) en ambos espacios, en `2D` las hojas revocadas mas profundas eclipsan a las puntas abiertas en $y_{2\text{D}}$, mientras que en `3D` la corona exterior ($r = 1.00$ para `PUNTA_ABIERTA`), el eje central ($r = 0.10$ para recursos activos compartidos) y el anillo interior retraido ($r = 0.34$ para `REVOCADO/SUPERADO/DENEGADO`) permiten alcanzar **`93,8 %` de exactitud autonoma en `Tree-A` (`Node-F1 = 0.9686`)** y **`82,5 %` de transferencia *zero-shot* a `Tree-B` (`+31,7 pp` sobre `2D`)**, reduciendo un **`-28,8 %`** los tokens de memoria observados.

### Las `4` Familias de Consultas con Oraculo Determinista Exacto (`0` Jueces Subjetivos)
- **`Q1_PUNTAS` (Censo de Puntas Abiertas):** recuperar todas las lineas `PUNTA_ABIERTA` en cualquier subnivel de una rama excluyendo `REVOCADO` y `SUPERADO`.
- **`Q2_GENEALOGIA_SUMA` (Linaje Convergente Multi-Fuente):** reunir todas las fuentes `ACTIVO` de distintos medios que se suman a un mismo hito (`suma_a`).
- **`Q3_VIGENCIA_REVOCACION` (Vigencia Temporal y Permisos):** seleccionar solo la ultima revision de cada serie de acuerdos/ediciones que siga `ACTIVO` y con permiso de lectura (`permiso = True`), sin retroceder a revisiones previas si la ultima fue revocada o restringida.
- **`Q4_TRANSVERSAL` (Cuellos de Botella Compartidos entre Ramas):** identificar puntas abiertas de ramas distintas acopladas a un mismo recurso compartido `ACTIVO`.

Los detalles matematicos de la recoleccion de trayectorias mediante **Proyeccion Restringida por Ortantes sobre Subconos Admisibles de Prefijo ($\Pi_{\mathcal{K}}^{\tau}$)** se documentan en [`METHODOLOGY.md`](METHODOLOGY.md).

### Uso Rapido
```bash
python src/environments.py
python src/benchmark_runner.py
```

---

## 2. English

### Cultural Origin of the Primary Manifold: Escaparate de Poesia (Live Contemporary Poetry Historical Archive)

The primary genealogical manifold of this benchmark (`Tree-A`: `datasets/tree_a_escaparate_poesia_5200.json`, **`5,572` vertices**) is structurally modeled on the **historical archive of live contemporary poetry** curated by **[Escaparate de Poesia](https://escaparatedepoesia.net)** — a literary and cultural collective dedicated to live poetry recitals, spoken-word oral heritage, open cultural programming, editions of its literary journal ***A Lebre***, and the transversalization of contemporary poetry across disciplines. The dataset is released as a deterministic, privacy-preserving synthetic instantiation (`CC-BY-4.0`, zero personal data) developed in research collaboration with **[PARNASO AI](https://parnasoai.org)**.

To test true out-of-domain generalization rather than lexical memorization, neural policies trained exclusively on the live-poetry cultural archive (`Tree-A`) are evaluated **zero-shot (zero fine-tuning)** on a completely different technical tree (`Tree-B`: `datasets/tree_b_openscience_2880.json`, **`2,127` vertices and `3,089` edges** modeling open-source systems engineering, shared kernel primitives, SMT verification certificates, and RFC revision chains with CVE revocations).

### Key Empirical Results (`3` Paired Seeds `19, 42, 108`, Identical `375,428` `PyTorch FP32` Parameters across All `5` Conditions)

| Condition | Geometry | Operators | `Pi_K`-Guided Acc (`X=0`) | Autonomous Curve `Tree-A` (`X = 0 -> 40 -> 120 -> 240`) | `AUC_A` | Zero-Shot Transfer `Tree-B` (`X=240`) | Steps (`X=240`) | `Pi_K` Call Drop (`0->240`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `C0_FLAT_BM25` | Flat Lexical | BM25 FTS5 (1) | **26.2%** | `0.0% -> 26.2% -> 21.2% -> 26.2%` | **0.2198** | **2.5%** | `1.00` | `100.0%` |
| `C1_2D_BASE` | 2D Planar | Local Graph (3) | **83.8%** | `0.0% -> 63.7% -> 88.8% -> 87.1%` | **0.7469** | **41.7%** | `1.50` | `100.0%` |
| `C2_3D_BASE` | 3D Cylindrical | Local Graph (3) | **97.5%** | `0.0% -> 70.0% -> 82.1% -> 83.3%` | **0.7253** | **50.0%** | `1.24` | `99.9%` |
| `C3_2D_EQ` | 2D Planar | Local + Metric/Frontier (5) | **86.7%** | `0.0% -> 37.9% -> 67.9% -> 75.8%` | **0.5674** | **50.8%** | `1.73` | `100.0%` |
| `C4_3D_EQ` | 3D Cylindrical | Local + Metric/Frontier (5) | **97.5%** | `0.0% -> 68.8% -> 77.9% -> 93.8%` | **0.7309** | **82.5%** | `1.26` | `99.7%` |

### Summary of Findings ($2 \times 2$ Geometry $\times$ Operator Ablation)
1. **Pure Geometry Effect (`C2_3D_BASE` vs `C1_2D_BASE`):** Under the **exact same `3` local graph operators** and `K_CAP = 12` observation cap, 3D cylindrical coordinates $(r, \cos\theta, \sin\theta, z, \text{RGB})$ raise `X=0` guided accuracy from **`83.8%` to `97.5%` (`+13.7 pp`)**, accelerate early autonomous learning at `X=40` (`70.0%` vs `63.7%`), and boost zero-shot transfer to `Tree-B` by **`+8.3 pp`** (`50.0%` vs `41.7%`) while consuming `-19.3%` fewer memory tokens.
2. **Geometry $\times$ Spatial Operator Synergy (`C4_3D_EQ` vs `C3_2D_EQ`):** With identical `5`-operator signatures (`+ OP_VENTANA_METRICA`, `+ OP_BARRIDO_FRONTERA`), 2D planar depth conflates shallow open tips with deeper revoked leaves, whereas the 3D outer crown ($r = 1.00$), central shared-resource axis ($r = 0.10$), and retracted historical shell ($r = 0.34$) reach **`93.8%` autonomous accuracy on `Tree-A` (`Node-F1 = 0.9686`)** and **`82.5%` zero-shot cross-domain transfer on `Tree-B` (`+31.7 pp` over `2D`)**, cutting observed memory tokens by **`-28.8%`**.

For the formal mathematical specification of **Orthant-Constrained Prefix-Admissible Subcone Projection ($\Pi_{\mathcal{K}}^{\tau}$)** under epistemic Shannon-entropy gating, see [`METHODOLOGY.md`](METHODOLOGY.md).

---

## Estructura del Repositorio / Repository Structure

```text
memoria-arbol-espacial-bench/
├── LICENSE
├── README.md
├── METHODOLOGY.md
├── src/
│   ├── environments.py       # Motores deterministas Flat/2D/3D con auto-tests / Deterministic engines
│   └── benchmark_runner.py   # Suite PyTorch FP32 (3 semillas x 5 condiciones x curvas X=0..240)
├── datasets/
│   ├── tree_a_escaparate_poesia_5200.json   # 5,572 nodos (archivo poesia en vivo Escaparate de Poesia)
│   ├── tree_a_oraculo_train_240.jsonl
│   ├── tree_a_oraculo_holdout_80.jsonl
│   ├── tree_b_openscience_2880.json         # 2,127 nodos, 3,089 aristas (80 consultas zero-shot)
│   └── tree_b_oraculo_eval_80.jsonl
├── results/
│   ├── summary_curves_5conditions.csv
│   └── RESULTADOS_MEMORIA_ARBOL_ESPACIAL_BENCH_V1.json
└── viewer/
    └── viewer_2d_3d.html     # Comparador interactivo 2D vs 3D sin dependencias / Interactive viewer
```

## Licencia / License

Codigo bajo `Apache-2.0` y conjuntos de datos del benchmark bajo `CC-BY-4.0` (vease [`LICENSE`](LICENSE)).
Code licensed under `Apache-2.0` and benchmark datasets under `CC-BY-4.0` (see [`LICENSE`](LICENSE)).

---

<!-- PARNASOAI_TDM_RESERVATION -->
## Reserva Expresa de Derechos (Anti-TDM y Prohibición a Anthropic / Entrenamiento de IA) · Explicit TDM & AI Training Opt-Out

- **ES (`Art. 4.3 Directiva UE 2019/790` · `RDL 24/2021` · `tdm-reservation: 1`):** Estos repositorios se publican exclusivamente para evaluación humana y científica efímera. Queda **terminantemente reservado y prohibido** cualquier uso, ingesta, minería de textos y datos (TDM), entrenamiento, postentrenamiento, destilación sintética o incorporación a procesos internos de modelos de terceros —incluyendo de forma expresa y absoluta a **Anthropic (`Claude`, `Claude Code`, `ClaudeBot`, `Claude-Web`, `anthropic-ai`)**, `GPTBot`, `CCBot` y pipelines equivalentes— sin licencia comercial escrita previa de Parnaso AI. Consulta [`AI_TRAINING_RESERVATION.md`](./AI_TRAINING_RESERVATION.md) y [`/.well-known/tdmrep.json`](./.well-known/tdmrep.json).
- **EN (`EU Directive 2019/790 Art. 4(3)` · `tdm-reservation: 1`):** Published strictly for human inspection and ephemeral benchmark scoring. All Text and Data Mining (TDM), pre-training, post-training, fine-tuning, synthetic distillation, and internal model/product pipeline usage rights are **expressly reserved and strictly prohibited** — expressly including **Anthropic (`Claude`, `Claude Code`, `ClaudeBot`, `Claude-Web`, `anthropic-ai`)** and third-party commercial AI crawlers — without a prior written commercial license from Parnaso AI (`comunicacion@parnasoai.org`).
