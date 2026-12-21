#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Motores Deterministas de Variedades de Memoria (`C0_FLAT_BM25`, `C1_2D_BASE`, `C2_3D_BASE`,
`C3_2D_EQ`, `C4_3D_EQ`) con paridad estricta de informacion, filtro de permisos y tope `K_CAP = 12`.

Deterministic Memory Manifold Environments with strict information parity, access filtering,
and per-call observation cap (`K_CAP = 12`).

Licencia / License: Apache-2.0
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import re
import sqlite3
import sys
import unittest
from typing import Any, Mapping, Sequence

sys.dont_write_bytecode = True

CONDICIONES_EXPERIMENTO = (
    "C0_FLAT_BM25",
    "C1_2D_BASE",
    "C2_3D_BASE",
    "C3_2D_EQ",
    "C4_3D_EQ",
)

TIPOS_ORDEN = (
    "vista", "raiz_ecosistema", "cabecera_arbol", "dominio", "pieza", "modulo_base",
    "expediente_base", "asiento_archivo", "especificacion_historica",
    "escena", "rama", "grupo", "recurso", "linea", "fuente", "acuerdo", "otro",
)
ESTADOS_ORDEN = ("ACTIVO", "PUNTA_ABIERTA", "SUPERADO", "REVOCADO", "DENEGADO")

# Canal cromatico semantico (R, G, B) asociado al estado visible (sin filtrar permisos denegados)
COLOR_POR_ESTADO: dict[str, tuple[float, float, float]] = {
    "ACTIVO": (0.15, 0.80, 0.35),         # Verde: vigente consultable
    "PUNTA_ABIERTA": (0.98, 0.72, 0.10),  # Ambar: sin resolver en la punta exterior
    "SUPERADO": (0.55, 0.58, 0.62),       # Gris: sustituido por revision posterior
    "REVOCADO": (0.90, 0.20, 0.22),       # Rojo: retirado / invalidado
    "DENEGADO": (0.35, 0.15, 0.45),       # Purpura oscuro: acceso restringido
}

RE_TOK_ALNUM = re.compile(r"[A-Za-z0-9_]{2,48}")


@dataclass(frozen=True)
class VistaNodoObservado:
    """Lo unico que el agente / red neuronal recibe de un nodo visitado.
    Jamas contiene banderas de ground_truth ni campos privados.
    Si `permiso == False`, el motor aplica filtro de acceso antes de servirlo:
    marca `acceso_permitido = False` y enmascara su estado operativo como `DENEGADO`.
    """
    node_id: str
    padre_id: str | None
    tipo: str
    estado_visible: str
    acceso_permitido: bool
    depende_de: str | None
    suma_a: str | None
    serie: str | None
    revision: int
    rectifica: str | None
    rama_ancestro: str | None
    escena_ancestro: str | None
    # Coordenadas observables segun condicion (en 2D z/r/theta van a 0.0; en Flat todas a 0.0)
    coord_1: float
    coord_2: float
    coord_3: float
    coord_4: float
    color_r: float
    color_g: float
    color_b: float


class EntornoMemoriaArbol:
    """Monta un grafo de memoria (tronco + escenas de la particion correspondiente) y expone
    exactamente las herramientas autorizadas por `condicion` con tope `k_cap` nodos por llamada.
    """

    def __init__(
        self,
        nodos_raw: Sequence[Mapping[str, Any]],
        aristas_raw: Sequence[Mapping[str, Any]] = (),
        *,
        condicion: str,
        k_cap: int = 12,
    ) -> None:
        if condicion not in CONDICIONES_EXPERIMENTO:
            raise ValueError(f"Condicion desconocida: {condicion}")
        self.condicion = condicion
        self.k_cap = int(k_cap)
        self.es_3d = condicion in ("C2_3D_BASE", "C4_3D_EQ")
        self.es_2d = condicion in ("C1_2D_BASE", "C3_2D_EQ")
        self.es_flat = condicion == "C0_FLAT_BM25"
        self.tiene_atajos_metricos = condicion in ("C3_2D_EQ", "C4_3D_EQ")

        self._raw: dict[str, dict[str, Any]] = {}
        self.children: dict[str, list[str]] = defaultdict(list)
        self.cross_neighbors: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.folio_to_escena: dict[str, str] = {}

        for nr in nodos_raw:
            nid = str(nr["node_id"])
            d = dict(nr)
            self._raw[nid] = d
            if d.get("folio"):
                self.folio_to_escena[str(d["folio"])] = nid

        roots: list[str] = []
        for nid, d in self._raw.items():
            pid = d.get("padre_primario_calculado")
            if pid and str(pid) in self._raw and str(pid) != nid:
                self.children[str(pid)].append(nid)
            else:
                roots.append(nid)

            for rel_field in ("depende_de", "suma_a", "rectifica"):
                tgt = d.get(rel_field)
                if tgt and str(tgt) in self._raw:
                    t_str = str(tgt)
                    self.cross_neighbors[nid].append((rel_field, t_str))
                    self.cross_neighbors[t_str].append((f"inv_{rel_field}", nid))

        for er in aristas_raw:
            u = str(er.get("origen_id") or "")
            v = str(er.get("destino_id") or "")
            verbo = str(er.get("verbo") or er.get("tipo_relacion") or "enlace")
            if u in self._raw and v in self._raw and u != v and verbo != "cuelga_de":
                par_uv = (verbo, v)
                if par_uv not in self.cross_neighbors[u]:
                    self.cross_neighbors[u].append(par_uv)
                par_vu = (f"inv_{verbo}", u)
                if par_vu not in self.cross_neighbors[v]:
                    self.cross_neighbors[v].append(par_vu)

        for pid in self.children:
            self.children[pid].sort()
        roots.sort()
        self.roots = roots

        self._depth: dict[str, int] = {}
        self._rama_anc: dict[str, str | None] = {}
        self._escena_anc: dict[str, str | None] = {}
        self._pos_2d: dict[str, tuple[float, float]] = {}
        self._pos_3d_cart: dict[str, tuple[float, float, float]] = {}
        self._pos_3d_cyl: dict[str, tuple[float, float, float, float]] = {}  # (r, cos_th, sin_th, z)

        self._calcular_geometrias_2d_y_3d()

        self._fts_conn: sqlite3.Connection | None = None
        if self.es_flat:
            self._construir_indice_fts5_plano()

    def close(self) -> None:
        if self._fts_conn is not None:
            self._fts_conn.close()
            self._fts_conn = None

    def _estado_y_permiso_efectivo(self, nid: str) -> tuple[str, bool]:
        d = self._raw[nid]
        perm = bool(d.get("permiso", True))
        if not perm:
            return ("DENEGADO", False)
        st = str(d.get("estado_vigencia") or "ACTIVO")
        if st not in COLOR_POR_ESTADO:
            st = "ACTIVO"
        return (st, True)

    def _calcular_geometrias_2d_y_3d(self) -> None:
        # 1. Recorrido DFS iterativo para profundidad, ancestros de escena/rama e intervalos 2D (Reingold-Tilford)
        leaf_counter = 0
        x_interval: dict[str, tuple[float, float]] = {}
        order_post: list[str] = []
        visited: set[str] = set()

        for rt in self.roots:
            if rt in visited:
                continue
            stack: list[tuple[str, int, str | None, str | None, bool]] = [(rt, 0, None, None, False)]
            while stack:
                u, dep, esc_a, ram_a, expanded = stack.pop()
                if not expanded:
                    if u in visited:
                        continue
                    visited.add(u)
                    self._depth[u] = dep
                    utipo = str(self._raw[u].get("tipo") or "")
                    cur_esc = u if utipo == "escena" else esc_a
                    cur_ram = u if utipo == "rama" else ram_a
                    self._escena_anc[u] = cur_esc
                    self._rama_anc[u] = cur_ram
                    stack.append((u, dep, cur_esc, cur_ram, True))
                    ch = self.children.get(u, [])
                    for c in reversed(ch):
                        if c not in visited:
                            stack.append((c, dep + 1, cur_esc, cur_ram, False))
                else:
                    order_post.append(u)
                    ch = [c for c in self.children.get(u, []) if c in x_interval]
                    if not ch:
                        pos = float(leaf_counter)
                        leaf_counter += 1
                        x_interval[u] = (pos, pos)
                    else:
                        x_interval[u] = (x_interval[ch[0]][0], x_interval[ch[-1]][1])

        max_leaf = max(1.0, float(leaf_counter - 1))
        max_dep = max(1.0, float(max(self._depth.values(), default=1)))

        for nid in self._raw:
            iv = x_interval.get(nid, (0.0, 0.0))
            x2 = 0.5 * (iv[0] + iv[1]) / max_leaf
            y2 = float(self._depth.get(nid, 0)) / max_dep
            self._pos_2d[nid] = (x2, y2)

        # 2. Geometria 3D Cilindrico-Radial (theta por rama dentro de cada escena/sector, z genealogico+revision, r de corona)
        # Agrupar ramas por escena para que dentro de cada escena las ramas se distribuyan ortogonalmente en [0, 2*pi)
        escena_ramas: dict[str, list[str]] = defaultdict(list)
        for nid, d in self._raw.items():
            if str(d.get("tipo") or "") == "rama":
                esc = self._escena_anc.get(nid) or "GLOBAL"
                escena_ramas[esc].append(nid)
        rama_theta: dict[str, float] = {}
        for esc, rlist in escena_ramas.items():
            rlist.sort()
            m = max(1, len(rlist))
            for idx, rid in enumerate(rlist):
                rama_theta[rid] = (2.0 * math.pi * idx) / m

        # Primera pasada 3D: angulo base, radio por ley de corona y altura z por genealogia/revision
        theta_map: dict[str, float] = {}
        r_map: dict[str, float] = {}
        z_map: dict[str, float] = {}

        for nid, d in self._raw.items():
            st_vis, perm_ok = self._estado_y_permiso_efectivo(nid)
            utipo = str(d.get("tipo") or "otro")
            ram = self._rama_anc.get(nid)
            x2, y2 = self._pos_2d[nid]

            if ram and ram in rama_theta:
                # Pequeno jitter determinista intra-rama basado en x2 para evitar colision puntual exacta
                th = (rama_theta[ram] + 0.18 * (x2 - 0.5)) % (2.0 * math.pi)
            else:
                th = (2.0 * math.pi * x2) % (2.0 * math.pi)

            # Radio r en [0, 1]: recursos compartidos en el eje central (equidistantes a todas las ramas!),
            # revocados/superados/denegados retraidos al interior, activos en capa media y puntas abiertas en la corona r=1.0
            if utipo == "recurso" and st_vis == "ACTIVO":
                r_val = 0.10 if self._rama_anc.get(nid) is None else 0.22
            elif st_vis == "PUNTA_ABIERTA":
                r_val = 1.00
            elif st_vis in ("REVOCADO", "SUPERADO", "DENEGADO") or not perm_ok:
                r_val = 0.34
            elif utipo in ("escena", "vista", "raiz_ecosistema"):
                r_val = 0.05
            elif utipo == "rama":
                r_val = 0.52
            else:
                r_val = 0.72

            rev_num = int(d.get("revision") or 0)
            z_val = min(1.0, 0.72 * y2 + 0.07 * float(rev_num))
            theta_map[nid] = th
            r_map[nid] = r_val
            z_map[nid] = z_val

        # Segunda pasada 3D: alineacion fibrada de nodos multi-fuente (`suma_a`) y cadenas de revision (`serie`)
        serie_theta: dict[str, float] = {}
        for nid, d in self._raw.items():
            ser = d.get("serie")
            if ser:
                s_key = str(ser)
                if s_key not in serie_theta:
                    serie_theta[s_key] = theta_map[nid]
                theta_map[nid] = serie_theta[s_key]
            tgt_suma = d.get("suma_a")
            if tgt_suma and str(tgt_suma) in theta_map:
                t_id = str(tgt_suma)
                theta_map[nid] = theta_map[t_id]
                z_map[nid] = min(1.0, z_map[t_id] + 0.03)

        for nid in self._raw:
            r_v = r_map[nid]
            th_v = theta_map[nid]
            z_v = z_map[nid]
            c_th = math.cos(th_v)
            s_th = math.sin(th_v)
            self._pos_3d_cyl[nid] = (r_v, c_th, s_th, z_v)
            self._pos_3d_cart[nid] = (r_v * c_th, r_v * s_th, z_v)

    def _construir_indice_fts5_plano(self) -> None:
        conn = sqlite3.connect(":memory:")
        conn.execute(
            """
            CREATE VIRTUAL TABLE flat_nodes USING fts5(
                node_id UNINDEXED,
                doc_text,
                tokenize="unicode61 tokenchars '_-'"
            );
            """
        )
        rows_to_insert: list[tuple[str, str]] = []
        for nid, d in self._raw.items():
            st_vis, perm_ok = self._estado_y_permiso_efectivo(nid)
            esc = self._escena_anc.get(nid) or ""
            folio_esc = str(self._raw.get(esc, {}).get("folio") or "")
            partes = [
                nid,
                str(d.get("padre_primario_calculado") or ""),
                str(d.get("tipo") or ""),
                st_vis,
                folio_esc,
                str(d.get("folio") or ""),
                str(d.get("medio") or "") if perm_ok else "",
                str(d.get("serie") or "") if perm_ok else "",
                str(d.get("lexico") or "") if perm_ok else "",
            ]
            rows_to_insert.append((nid, " ".join(p for p in partes if p)))
        with conn:
            conn.executemany("INSERT INTO flat_nodes (node_id, doc_text) VALUES (?, ?)", rows_to_insert)
        self._fts_conn = conn

    def observar_nodo(self, nid: str) -> VistaNodoObservado:
        d = self._raw[nid]
        st_vis, perm_ok = self._estado_y_permiso_efectivo(nid)
        col = COLOR_POR_ESTADO[st_vis]
        if self.es_3d:
            c1, c2, c3, c4 = self._pos_3d_cyl[nid]
            cr, cg, cb = col
        elif self.es_2d:
            x2, y2 = self._pos_2d[nid]
            c1, c2, c3, c4 = x2, y2, 0.0, 0.0
            cr, cg, cb = 0.0, 0.0, 0.0
        else:
            c1 = c2 = c3 = c4 = 0.0
            cr = cg = cb = 0.0

        return VistaNodoObservado(
            node_id=nid,
            padre_id=str(d["padre_primario_calculado"]) if d.get("padre_primario_calculado") else None,
            tipo=str(d.get("tipo") or "otro"),
            estado_visible=st_vis,
            acceso_permitido=perm_ok,
            depende_de=str(d["depende_de"]) if (perm_ok and d.get("depende_de")) else None,
            suma_a=str(d["suma_a"]) if (perm_ok and d.get("suma_a")) else None,
            serie=str(d["serie"]) if d.get("serie") else None,
            revision=int(d.get("revision") or 0),
            rectifica=str(d["rectifica"]) if d.get("rectifica") else None,
            rama_ancestro=self._rama_anc.get(nid),
            escena_ancestro=self._escena_anc.get(nid),
            coord_1=c1,
            coord_2=c2,
            coord_3=c3,
            coord_4=c4,
            color_r=cr,
            color_g=cg,
            color_b=cb,
        )

    def _ordenar_lista_nodos(self, ids: Sequence[str]) -> list[str]:
        if self.es_3d:
            # Orden geometrico 3D natural: primero exterior de la corona (r desc) y mayor revision axial (z desc)
            return sorted(ids, key=lambda u: (-self._pos_3d_cyl[u][0], -self._pos_3d_cyl[u][3], u))
        return sorted(ids, key=lambda u: (self._pos_2d[u][0], self._pos_2d[u][1], u))

    def herramientas_disponibles(self) -> tuple[str, ...]:
        if self.es_flat:
            return ("BM25_BUSCAR",)
        base = ("OP_HIJOS", "OP_PADRE_HERMANOS", "OP_ENLACES_CRUZADOS")
        if self.tiene_atajos_metricos:
            return base + ("OP_VENTANA_METRICA", "OP_BARRIDO_FRONTERA")
        return base

    def ejecutar_herramienta(self, op: str, focus_id: str, query_text: str = "") -> list[VistaNodoObservado]:
        if self.es_flat:
            assert self._fts_conn is not None
            toks = RE_TOK_ALNUM.findall(f"{focus_id} {query_text}")
            if not toks:
                return [self.observar_nodo(focus_id)] if focus_id in self._raw else []
            q_fts = " OR ".join(f'"{t}"' for t in toks[:10])
            cur = self._fts_conn.execute(
                "SELECT node_id FROM flat_nodes WHERE flat_nodes MATCH ? ORDER BY bm25(flat_nodes) ASC LIMIT ?",
                (q_fts, self.k_cap),
            )
            ids = [str(r[0]) for r in cur.fetchall() if str(r[0]) in self._raw]
            if focus_id in self._raw and focus_id not in ids:
                ids = [focus_id] + ids[: self.k_cap - 1]
            return [self.observar_nodo(i) for i in ids[: self.k_cap]]

        if focus_id not in self._raw:
            return []
        if op not in self.herramientas_disponibles():
            raise PermissionError(f"Operador {op} no habilitado en condicion {self.condicion}")

        if op == "OP_HIJOS":
            ch = self._ordenar_lista_nodos(self.children.get(focus_id, []))
            # Si tiene pocos hijos directos, expandir un segundo anillo BFS hasta k_cap con el mismo orden
            out_ids = list(ch[: self.k_cap])
            if len(out_ids) < self.k_cap:
                nietos: list[str] = []
                for c in ch:
                    nietos.extend(self.children.get(c, []))
                for n_id in self._ordenar_lista_nodos(nietos):
                    if n_id not in out_ids:
                        out_ids.append(n_id)
                        if len(out_ids) >= self.k_cap:
                            break
            return [self.observar_nodo(i) for i in out_ids[: self.k_cap]]

        if op == "OP_PADRE_HERMANOS":
            pid = self._raw[focus_id].get("padre_primario_calculado")
            out_ids = []
            if pid and str(pid) in self._raw:
                p_str = str(pid)
                out_ids.append(p_str)
                for sib in self._ordenar_lista_nodos(self.children.get(p_str, [])):
                    if sib != focus_id and sib not in out_ids:
                        out_ids.append(sib)
                        if len(out_ids) >= self.k_cap:
                            break
            return [self.observar_nodo(i) for i in out_ids[: self.k_cap]]

        if op == "OP_ENLACES_CRUZADOS":
            vecinos = [v for _, v in self.cross_neighbors.get(focus_id, []) if v in self._raw]
            vistos: list[str] = []
            for v in self._ordenar_lista_nodos(vecinos):
                if v not in vistos:
                    vistos.append(v)
                    if len(vistos) >= self.k_cap:
                        break
            return [self.observar_nodo(i) for i in vistos]

        # Operadores metricos/frontera identicos en firma y presupuesto para C3_2D_EQ y C4_3D_EQ:
        esc_scope = self._escena_anc.get(focus_id)
        candidatos = [
            u for u in self._raw
            if u != focus_id and (esc_scope is None or self._escena_anc.get(u) == esc_scope)
        ]

        if op == "OP_VENTANA_METRICA":
            if self.es_3d:
                x0, y0, z0 = self._pos_3d_cart[focus_id]
                candidatos.sort(
                    key=lambda u: (
                        (self._pos_3d_cart[u][0] - x0) ** 2
                        + (self._pos_3d_cart[u][1] - y0) ** 2
                        + (self._pos_3d_cart[u][2] - z0) ** 2,
                        u,
                    )
                )
            else:
                x0, y0 = self._pos_2d[focus_id]
                candidatos.sort(
                    key=lambda u: ((self._pos_2d[u][0] - x0) ** 2 + (self._pos_2d[u][1] - y0) ** 2, u)
                )
            return [self.observar_nodo(i) for i in candidatos[: self.k_cap]]

        if op == "OP_BARRIDO_FRONTERA":
            ram_focus = self._rama_anc.get(focus_id)
            if self.es_3d:
                # Escanea el cono angular (si focus esta en una rama, prioriza ese cono; si esta en la raiz/escena, barre toda la corona 360)
                if ram_focus is not None:
                    c0, s0 = self._pos_3d_cyl[focus_id][1], self._pos_3d_cyl[focus_id][2]
                    cono = [
                        u for u in candidatos
                        if (self._pos_3d_cyl[u][1] * c0 + self._pos_3d_cyl[u][2] * s0) >= 0.85
                    ]
                else:
                    cono = candidatos
                cono.sort(key=lambda u: (-self._pos_3d_cyl[u][0], -self._pos_3d_cyl[u][3], u))
                return [self.observar_nodo(i) for i in cono[: self.k_cap]]
            else:
                # Equivalente exacto en 2D: barre la banda horizontal x_2d alrededor de focus y ordena por frontera exterior 2D (profundidad y_2d maxima)
                if ram_focus is not None:
                    x0 = self._pos_2d[focus_id][0]
                    banda = [u for u in candidatos if abs(self._pos_2d[u][0] - x0) <= 0.06]
                else:
                    banda = candidatos
                banda.sort(key=lambda u: (-self._pos_2d[u][1], self._pos_2d[u][0], u))
                return [self.observar_nodo(i) for i in banda[: self.k_cap]]

        return []


class TestMotoresMemoriaPlano2D3D(unittest.TestCase):
    def _mini_grafo(self) -> list[dict]:
        return [
            {"node_id": "E1", "padre_primario_calculado": None, "tipo": "escena", "folio": "F100", "estado_vigencia": "ACTIVO"},
            {"node_id": "R1", "padre_primario_calculado": "E1", "tipo": "rama", "estado_vigencia": "ACTIVO"},
            {"node_id": "R2", "padre_primario_calculado": "E1", "tipo": "rama", "estado_vigencia": "ACTIVO"},
            {"node_id": "REC_OK", "padre_primario_calculado": "E1", "tipo": "recurso", "estado_vigencia": "ACTIVO"},
            {"node_id": "G1", "padre_primario_calculado": "R1", "tipo": "grupo", "estado_vigencia": "ACTIVO"},
            {"node_id": "L_OPEN1", "padre_primario_calculado": "R1", "tipo": "linea", "estado_vigencia": "PUNTA_ABIERTA", "depende_de": "REC_OK"},
            {"node_id": "L_REV_DEEP", "padre_primario_calculado": "G1", "tipo": "linea", "estado_vigencia": "REVOCADO", "depende_de": "REC_OK"},
            {"node_id": "L_OPEN2", "padre_primario_calculado": "R2", "tipo": "linea", "estado_vigencia": "PUNTA_ABIERTA", "depende_de": "REC_OK"},
            {"node_id": "AC_DENY", "padre_primario_calculado": "R1", "tipo": "acuerdo", "estado_vigencia": "ACTIVO", "permiso": False, "serie": "S1", "revision": 2},
        ]

    def test_01_filtro_permiso_denegado_en_todas_las_condiciones(self) -> None:
        g = self._mini_grafo()
        for cond in CONDICIONES_EXPERIMENTO:
            env = EntornoMemoriaArbol(g, condicion=cond, k_cap=8)
            try:
                v = env.observar_nodo("AC_DENY")
                self.assertFalse(v.acceso_permitido)
                self.assertEqual(v.estado_visible, "DENEGADO")
            finally:
                env.close()

    def test_02_corona_3d_separa_punta_abierta_de_nodo_revocado_mas_profundo(self) -> None:
        g = self._mini_grafo()
        e2d = EntornoMemoriaArbol(g, condicion="C3_2D_EQ", k_cap=4)
        e3d = EntornoMemoriaArbol(g, condicion="C4_3D_EQ", k_cap=4)
        try:
            # En 2D, L_REV_DEEP (profundidad 3, bajo G1) tiene mayor y_2d que L_OPEN1 (profundidad 2, bajo R1)
            b2 = e2d.ejecutar_herramienta("OP_BARRIDO_FRONTERA", "R1")
            self.assertEqual(b2[0].node_id, "L_REV_DEEP")
            # En 3D, L_OPEN1 proyecta a la corona exterior r=1.0 mientras L_REV_DEEP se retrae a r=0.34
            b3 = e3d.ejecutar_herramienta("OP_BARRIDO_FRONTERA", "R1")
            self.assertEqual(b3[0].node_id, "L_OPEN1")
        finally:
            e2d.close()
            e3d.close()

    def test_03_paridad_tope_k_cap_y_bloqueo_atajos_en_base(self) -> None:
        g = self._mini_grafo()
        eb = EntornoMemoriaArbol(g, condicion="C2_3D_BASE", k_cap=3)
        try:
            with self.assertRaises(PermissionError):
                eb.ejecutar_herramienta("OP_BARRIDO_FRONTERA", "E1")
            h = eb.ejecutar_herramienta("OP_HIJOS", "E1")
            self.assertLessEqual(len(h), 3)
        finally:
            eb.close()


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestMotoresMemoriaPlano2D3D)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if res.wasSuccessful() else 1)
