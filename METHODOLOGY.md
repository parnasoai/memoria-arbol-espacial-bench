# Metodología matemática y protocolo experimental / Mathematical Methodology and Experimental Protocol

> **Idioma / Language:** [1. Español](#parte-i--metodología-matemática-y-protocolo-experimental-español) | [2. English](#part-ii--mathematical-methodology-and-experimental-protocol-english)

---

## Parte I · Metodología matemática y protocolo experimental (Español)

### 1. Formulación del problema: variedades genealógicas de memoria bajo observación acotada

Sea un grafo de memoria episódico-genealógica $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \tau, \sigma, \rho)$, donde cada vértice $v \in \mathcal{V}$ posee una clase estructural $\tau(v)$, un estado de vigencia temporal $\sigma(v) \in \{\texttt{ACTIVO}, \texttt{PUNTA\_ABIERTA}, \texttt{SUPERADO}, \texttt{REVOCADO}\}$ y una compuerta obligatoria de acceso $\rho(v) \in \{0, 1\}$. Antes de entregar cualquier observación al agente, el núcleo del entorno aplica un morfismo irreversible de control de permisos: cuando $\rho(v) = 0$, el estado observable se enmascara a $\texttt{DENEGADO}$ y los punteros salientes de dependencia o agregación quedan redactados.

Cada invocación de operador $a = (o, u) \in \mathcal{O}_g \times S_{\text{vis}}^{(t)}$ devuelve como máximo $K_{\text{cap}} = 12$ vértices dentro de un horizonte máximo de $T_{\max} = 6$ pasos.

### 2. Los dos árboles del benchmark: del archivo de poesía en vivo a la verificación formal

Para medir si una política aprende invariantes estructurales y espaciales genuinos en lugar de memorizar vocabulario local, el protocolo cruza dos dominios sin léxico compartido:
- **`Tree-A` (`5.572` vértices · Memoria cultural y archivo oral — [Escaparate de Poesía](https://escaparatedepoesia.net)):** modelado estructuralmente sobre más de una década de actividad escénica y archivo audiovisual en español del colectivo **Escaparate de Poesía** (temporadas de recitales orales, registros audiovisuales, crónicas y publicaciones académicas —como el encuentro y dosier documentados junto a Princeton University en la revista literaria *A Lebre*— que convergen en un mismo hito, series de acuerdos con revisiones sucesivas y líneas abiertas entre ramas del colectivo, instanciadas de forma sintética reproducible desde semilla fija sin datos personales).
- **`Tree-B` (`2.127` vértices, `3.089` aristas · Ingeniería de sistemas y verificación formal):** grafo independiente de subsistemas de software libre, primitivas de núcleo compartidas, certificados SMT, trazas de *fuzzing* y cadenas de RFCs con revocaciones `CVE`, con preguntas en español natural libre redactadas mediante plantillas independientes de `Tree-A`.

### 3. Diseño factorial $2 \times 2 + 1$ de geometría y operadores

Para aislar el efecto causal de la geometría espacial frente a la expresividad de los operadores, ambos árboles se evalúan en cinco condiciones con **idéntico número de parámetros neuronales (`375.428` parámetros `PyTorch FP32`)**:

1. **`C0_FLAT_BM25` (línea base léxica plana):** `SQLite FTS5` (`BM25`) sobre descriptores textuales con coordenadas espaciales nulas.
2. **`C1_2D_BASE` (`2D` Reingold-Tilford + operadores locales de grafo):** coordenadas planas $(x_{2\text{D}}, y_{2\text{D}}) \in [0, 1]^2$ con $\{\texttt{OP\_HIJOS}, \texttt{OP\_PADRE\_HERMANOS}, \texttt{OP\_ENLACES\_CRUZADOS}\}$.
3. **`C2_3D_BASE` (`3D` cilíndrico-genealógico + idénticos operadores locales):** coordenadas cilíndricas $(r, \cos\theta, \sin\theta, z)$ y canales cromáticos semánticos $(R, G, B)$ bajo **exactamente los mismos tres operadores locales** que `C1_2D_BASE`:
   - Corona exterior $r = 1,00$ para hojas abiertas pendientes de cierre (`PUNTA_ABIERTA`).
   - Eje central $r \in \{0,10;\; 0,22\}$ para recursos activos compartidos equidistantes a los sectores angulares de rama $\theta \in [0, 2\pi)$.
   - Capa interior retraída $r = 0,34$ para registros `REVOCADO`, `SUPERADO` y `DENEGADO`.
   - Cota axial $z = \min(1, 0.72\,y_{2\text{D}} + 0.07\,\text{rev}(v))$ que ordena profundidad genealógica y cadenas de revisión sobre el mismo rayo angular.
4. **`C3_2D_EQ` (`2D` + ventana métrica y barrido de frontera):** añade $\{\texttt{OP\_VENTANA\_METRICA}, \texttt{OP\_BARRIDO\_FRONTERA}\}$ sobre vecindades euclídeas `2D` y bandas planas de profundidad.
5. **`C4_3D_EQ` (`3D` + idénticos operadores métricos y de frontera):** ejecuta **exactamente las mismas cinco firmas de operador** sobre la disposición cilíndrica `3D`.

### 4. Proyección restringida por ortantes sobre subconos admisibles de prefijo ($\Pi_{\mathcal{K}}^{\tau}$)

Para evaluar la eficiencia muestral en presupuestos secuenciales $X \in \{0, 40, 120, 240\}$ sin acceso anticipado a vértices no visitados $\mathcal{V} \setminus S_{\text{vis}}^{(t)}$ ni a etiquetas de oráculo, la recolección de trayectorias emplea un funcional de proyección markoviana restringida $\mathcal{F}_t$-medible $\Pi_{\mathcal{K}}^{\tau}$.

Sea $\mathcal{F}_t = \sigma(q, S_{\text{vis}}^{(0)}, \dots, S_{\text{vis}}^{(t)})$ la filtración de prefijo observable en el paso $t$, y sea $\pi_\theta(\cdot \mid \mathcal{F}_t) \in \Delta(\mathcal{A}_t)$ la política paramétrica con dispersión de Shannon normalizada:

$$\bar{H}\big(\pi_\theta(\cdot \mid \mathcal{F}_t)\big) = \frac{-\sum_{a \in \mathcal{A}_t} \pi_\theta(a \mid \mathcal{F}_t)\,\ln \pi_\theta(a \mid \mathcal{F}_t)}{\ln \max(2, |\mathcal{A}_t|)} \in [0, 1]$$

Siempre que $\bar{H}(\pi_\theta(\cdot \mid \mathcal{F}_t)) > \tau_{\text{act}}$ y el contador acumulado por episodio verifique $c_t < B_{\Pi}$ ($B_{\Pi} = 2$), el núcleo de transición aplica la restricción idempotente de subcono:

$$\big(\Pi_{\mathcal{K}}^{\tau} \pi_\theta\big)(a \mid \mathcal{F}_t) = \frac{\pi_\theta(a \mid \mathcal{F}_t)\,\mathbf{1}_{\mathcal{K}(\mathcal{F}_t)}(a)}{\sum_{a' \in \mathcal{K}(\mathcal{F}_t)} \pi_\theta(a' \mid \mathcal{F}_t)}$$

donde $\mathcal{K}(\mathcal{F}_t) \subseteq \mathcal{A}_t$ es el subcono estructural admisible inducido exclusivamente por invariantes morfosintácticos de $q$ y el suborden parcial observado $S_{\text{vis}}^{(t)}$. De forma análoga, cuando el margen de confianza terminal del lector cae por debajo de $\tau_{\text{read}}$, un filtro $\mathcal{F}_T$-medible proyecta $S_{\text{vis}}^{(T)}$ sobre los testigos verificados localmente. Todo episodio $i \in \{1, \dots, X\}$ consume presupuesto $X$ aunque su subgrafo visitado resulte incompleto (cero reintentos extra), y la evaluación autónoma posterior opera con $\Pi_{\mathcal{K}}^{\tau}$ desactivado.

---

## Part II · Mathematical Methodology and Experimental Protocol (English)

### 1. Problem Formulation: Genealogical Memory Manifolds under Bounded Observation

Let a structured episodic-genealogical memory graph be $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \tau, \sigma, \rho)$, where each vertex $v \in \mathcal{V}$ carries a structural sort $\tau(v)$, a temporal validity state $\sigma(v) \in \{\texttt{ACTIVO}, \texttt{PUNTA\_ABIERTA}, \texttt{SUPERADO}, \texttt{REVOCADO}\}$, and a mandatory access gate $\rho(v) \in \{0, 1\}$. Prior to emitting any vertex observation, the environment kernel enforces an irreversible access-control morphism: whenever $\rho(v) = 0$, the observable state is masked to $\texttt{DENEGADO}$ and outgoing dependency/aggregation pointers are redacted. Each operator call returns at most $K_{\text{cap}} = 12$ vertices within a horizon of $T_{\max} = 6$ steps.

### 2. Cross-Domain Manifolds: From Live-Poetry Cultural Heritage to Formal Software Verification

- **`Tree-A` (`5,572` vertices · Cultural Heritage & Oral Archive — [Escaparate de Poesía](https://escaparatedepoesia.net)):** Structurally modeled on over a decade of live contemporary poetry and audiovisual archiving curated by **Escaparate de Poesía** (live spoken-word recital seasons, multi-medium audiovisual/editorial records and academic dossiers — such as the documented encounter and dossier published with Princeton University in the literary journal *A Lebre* — converging onto shared milestones, agreement revision chains, and open creative lines across collective branches, deterministically synthesized from a fixed seed with zero personal data).
- **`Tree-B` (`2,127` vertices, `3,089` edges · Open-Science Formal Systems):** An independent software engineering and formal verification graph (kernel/compiler modules, shared primitives, SMT certificates, fuzzer traces, and RFC revision chains with `CVE` revocations) queried via independently authored natural Spanish templates.

### 3. Factorial $2 \times 2 + 1$ Design & Orthant-Constrained Prefix-Admissible Subcone Projection ($\Pi_{\mathcal{K}}^{\tau}$)

All five conditions (`C0_FLAT_BM25`, `C1_2D_BASE`, `C2_3D_BASE`, `C3_2D_EQ`, `C4_3D_EQ`) train the exact same `375,428`-parameter `PyTorch FP32` policy and 2-layer relational `TransformerEncoder`. During sequential sample budgets $X \in \{0, 40, 120, 240\}$, whenever normalized Shannon action dispersion satisfies $\bar{H}(\pi_\theta(\cdot \mid \mathcal{F}_t)) > \tau_{\text{act}}$ and $c_t < B_{\Pi}$ ($B_{\Pi} = 2$), the transition kernel projects $\pi_\theta$ onto the $\mathcal{F}_t$-measurable structural subcone $\mathcal{K}(\mathcal{F}_t) \subseteq \mathcal{A}_t$ without any access to unvisited vertices $\mathcal{V} \setminus S_{\text{vis}}^{(t)}$ or ground-truth labels. Every attempted episode counts toward budget $X$, autonomous evaluation disables $\Pi_{\mathcal{K}}^{\tau}$ entirely, and cross-domain transfer evaluates frozen `Tree-A` checkpoints zero-shot on `Tree-B`.
