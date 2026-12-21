# Metodologia Matematica y Protocolo Experimental / Mathematical Methodology and Experimental Protocol

> **Idioma / Language:** [1. Espanol](#parte-i--metodologia-matematica-y-protocolo-experimental-espanol) | [2. English](#part-ii--mathematical-methodology-and-experimental-protocol-english)

---

## Parte I · Metodologia Matematica y Protocolo Experimental (Espanol)

### 1. Formulacion del Problema: Variedades Genealogicas de Memoria bajo Observacion Acotada

Sea un grafo de memoria episodico-genealogica $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \tau, \sigma, \rho)$, donde cada vertice $v \in \mathcal{V}$ posee una clase estructural $\tau(v)$, un estado de vigencia temporal $\sigma(v) \in \{\texttt{ACTIVO}, \texttt{PUNTA\_ABIERTA}, \texttt{SUPERADO}, \texttt{REVOCADO}\}$ y una compuerta obligatoria de acceso $\rho(v) \in \{0, 1\}$. Antes de entregar cualquier observacion al agente, el nucleo del entorno aplica un morfismo irreversible de control de permisos: cuando $\rho(v) = 0$, el estado observable se enmascara a $\texttt{DENEGADO}$ y los punteros salientes de dependencia o agregacion quedan redactados.

Cada invocacion de operador $a = (o, u) \in \mathcal{O}_g \times S_{\text{vis}}^{(t)}$ devuelve como maximo $K_{\text{cap}} = 12$ vertices dentro de un horizonte maximo de $T_{\max} = 6$ pasos.

### 2. Los Dos Arboles del Benchmark: del Archivo de la Poesia en Vivo a la Verificacion Formal

Para medir si una politica aprende invariantes espaciales genuinos en lugar de memorizar vocabulario local, el protocolo cruza dos dominios radicalmente distintos:
- **`Tree-A` (`5.572` vertices · Humanidades y Memoria Cultural — [Escaparate de Poesia](https://escaparatedepoesia.net)):** modelado estructuralmente sobre el historico de la **historia de la poesia en vivo** del colectivo **Escaparate de Poesia** (ciclos de recitales escenicos y orales, registros audiovisuales y cronicas multiformato que convergen en un mismo hito, pliegos y ediciones sucesivas de su revista *A Lebre*, acuerdos editoriales y lineas abiertas de transversalizacion de la poesia contemporanea, instanciados de forma sintetica reproducible desde semilla fija sin datos personales).
- **`Tree-B` (`2.127` vertices, `3.089` aristas · Ingenieria de Sistemas y Verificacion Formal):** grafo independiente de subsistemas de software abierto, primitivas de nucleo compartidas, certificados SMT, trazas de *fuzzing* y cadenas de RFCs con revocaciones CVE, con preguntas en espanol natural libre redactadas mediante plantillas independientes de `Tree-A`.

### 3. Diseno Factorial $2 \times 2 + 1$ de Geometria y Operadores

Para aislar el efecto causal de la geometria espacial frente a la expresividad de los operadores, ambos arboles se evaluan en cinco condiciones con **identico numero de parametros neuronales (`375.428` parametros `PyTorch FP32`)**:

1. **`C0_FLAT_BM25` (Linea Base Lexica Plana):** `SQLite FTS5` (`BM25`) sobre descriptores textuales con coordenadas espaciales nulas.
2. **`C1_2D_BASE` (2D Reingold-Tilford + Operadores Locales de Grafo):** coordenadas planas $(x_{2\text{D}}, y_{2\text{D}}) \in [0, 1]^2$ con $\{\texttt{OP\_HIJOS}, \texttt{OP\_PADRE\_HERMANOS}, \texttt{OP\_ENLACES\_CRUZADOS}\}$.
3. **`C2_3D_BASE` (3D Cilindrico-Genealogico + Identicos Operadores Locales):** coordenadas cilindricas $(r, \cos\theta, \sin\theta, z)$ y canales cromaticos semanticos $(R, G, B)$ bajo **exactamente los mismos tres operadores locales** que `C1_2D_BASE`:
   - Corona exterior $r = 1.00$ para hojas abiertas sin resolver (`PUNTA_ABIERTA`).
   - Eje central $r \in \{0.10, 0.22\}$ para recursos activos compartidos equidistantes a los sectores angulares de rama $\theta \in [0, 2\pi)$.
   - Capa interior retraida $r = 0.34$ para registros `REVOCADO`, `SUPERADO` y `DENEGADO`.
   - Cota axial $z = \min(1, 0.72\,y_{2\text{D}} + 0.07\,\text{rev}(v))$ que ordena profundidad genealogica y cadenas de revision sobre el mismo rayo angular.
4. **`C3_2D_EQ` (2D + Ventana Metrica y Barrido de Frontera):** anade $\{\texttt{OP\_VENTANA\_METRICA}, \texttt{OP\_BARRIDO\_FRONTERA}\}$ sobre vecindades euclideas 2D y bandas planas de profundidad.
5. **`C4_3D_EQ` (3D + Identicos Operadores Metricos y de Frontera):** ejecuta **exactamente las mismas cinco firmas de operador** sobre la variedad cilindrica 3D.

### 4. Proyeccion Restringida por Ortantes sobre Subconos Admisibles de Prefijo ($\Pi_{\mathcal{K}}^{\tau}$)

Para evaluar la eficiencia muestral en presupuestos secuenciales $X \in \{0, 40, 120, 240\}$ sin acceso anticipado a vertices no visitados $\mathcal{V} \setminus S_{\text{vis}}^{(t)}$ ni a etiquetas de oraculo, la recoleccion de trayectorias emplea un funcional de proyeccion markoviana restringida $\mathcal{F}_t$-medible $\Pi_{\mathcal{K}}^{\tau}$.

Sea $\mathcal{F}_t = \sigma(q, S_{\text{vis}}^{(0)}, \dots, S_{\text{vis}}^{(t)})$ la filtracion de prefijo observable en el paso $t$, y sea $\pi_\theta(\cdot \mid \mathcal{F}_t) \in \Delta(\mathcal{A}_t)$ la politica parametrica con dispersion de Shannon normalizada:

$$\bar{H}\big(\pi_\theta(\cdot \mid \mathcal{F}_t)\big) = \frac{-\sum_{a \in \mathcal{A}_t} \pi_\theta(a \mid \mathcal{F}_t)\,\ln \pi_\theta(a \mid \mathcal{F}_t)}{\ln \max(2, |\mathcal{A}_t|)} \in [0, 1]$$

Siempre que $\bar{H}(\pi_\theta(\cdot \mid \mathcal{F}_t)) > \tau_{\text{act}}$ y el contador acumulado por episodio verifique $c_t < B_{\Pi}$ ($B_{\Pi} = 2$), el nucleo de transicion aplica la restriccion idempotente de subcono:

$$\big(\Pi_{\mathcal{K}}^{\tau} \pi_\theta\big)(a \mid \mathcal{F}_t) = \frac{\pi_\theta(a \mid \mathcal{F}_t)\,\mathbf{1}_{\mathcal{K}(\mathcal{F}_t)}(a)}{\sum_{a' \in \mathcal{K}(\mathcal{F}_t)} \pi_\theta(a' \mid \mathcal{F}_t)}$$

donde $\mathcal{K}(\mathcal{F}_t) \subseteq \mathcal{A}_t$ es el subcono estructural admisible inducido exclusivamente por invariantes morfosintacticos de $q$ y el sub-poset parcial observado $S_{\text{vis}}^{(t)}$. De forma analoga, cuando el margen de confianza terminal del lector cae por debajo de $\tau_{\text{read}}$, un filtro $\mathcal{F}_T$-medible proyecta $S_{\text{vis}}^{(T)}$ sobre los testigos verificados localmente. Todo episodio $i \in \{1, \dots, X\}$ consume presupuesto $X$ aunque su subgrafo visitado resulte incompleto (cero reintentos extra), y la evaluacion autonoma posterior opera con $\Pi_{\mathcal{K}}^{\tau}$ desactivado.

---

## Part II · Mathematical Methodology and Experimental Protocol (English)

### 1. Problem Formulation: Genealogical Memory Manifolds under Bounded Observation

Let a structured episodic-genealogical memory graph be $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \tau, \sigma, \rho)$, where each vertex $v \in \mathcal{V}$ carries a structural sort $\tau(v)$, a temporal validity state $\sigma(v) \in \{\texttt{ACTIVO}, \texttt{PUNTA\_ABIERTA}, \texttt{SUPERADO}, \texttt{REVOCADO}\}$, and a mandatory access gate $\rho(v) \in \{0, 1\}$. Prior to emitting any vertex observation, the environment kernel enforces an irreversible access-control morphism: whenever $\rho(v) = 0$, the observable state is masked to $\texttt{DENEGADO}$ and outgoing dependency/aggregation pointers are redacted. Each operator call returns at most $K_{\text{cap}} = 12$ vertices within a horizon of $T_{\max} = 6$ steps.

### 2. Cross-Domain Manifolds: From Live Poetry Cultural Heritage to Formal Software Verification

- **`Tree-A` (`5,572` vertices · Cultural Heritage Manifold — [Escaparate de Poesia](https://escaparatedepoesia.net)):** Structurally modeled on the historical archive of **live contemporary poetry** curated by **Escaparate de Poesia** (live spoken-word recital series, multi-medium audiovisual/editorial records converging onto shared poetic milestones, revision chains of chapbooks and the literary journal *A Lebre*, and open creative fronts across collective branches, deterministically synthesized from a fixed seed with zero personal data).
- **`Tree-B` (`2,127` vertices, `3,089` edges · Open-Science Formal Systems):** An independent software engineering and formal verification graph (kernel/compiler modules, shared primitives, SMT certificates, fuzzer traces, and RFC revision chains with CVE revocations) queried via independently authored natural Spanish templates.

### 3. Factorial $2 \times 2 + 1$ Design & Orthant-Constrained Prefix-Admissible Subcone Projection ($\Pi_{\mathcal{K}}^{\tau}$)

All five conditions (`C0_FLAT_BM25`, `C1_2D_BASE`, `C2_3D_BASE`, `C3_2D_EQ`, `C4_3D_EQ`) train the exact same `375,428`-parameter `PyTorch FP32` policy and 2-layer relational `TransformerEncoder`. During sequential sample budgets $X \in \{0, 40, 120, 240\}$, whenever normalized Shannon action dispersion satisfies $\bar{H}(\pi_\theta(\cdot \mid \mathcal{F}_t)) > \tau_{\text{act}}$ and $c_t < B_{\Pi}$ ($B_{\Pi} = 2$), the transition kernel projects $\pi_\theta$ onto the $\mathcal{F}_t$-measurable structural subcone $\mathcal{K}(\mathcal{F}_t) \subseteq \mathcal{A}_t$ without any access to unvisited vertices $\mathcal{V} \setminus S_{\text{vis}}^{(t)}$ or ground-truth labels. Every attempted episode counts toward budget $X$, autonomous evaluation disables $\Pi_{\mathcal{K}}^{\tau}$ entirely, and cross-domain transfer evaluates frozen `Tree-A` checkpoints zero-shot on `Tree-B`.
