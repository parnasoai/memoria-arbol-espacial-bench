#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ejecutor Factorial Reproducible del Benchmark de Memoria en Arbol Espacial 2D vs 3D
(3 semillas emparejadas x 5 condiciones geometricas/operacionales x 4 presupuestos muestrales).

Spatial Tree Memory Benchmark Runner (3 paired seeds x 5 manifold/operator conditions x 4 sample budgets).
Evaluates Tree-A (modeled on Escaparate de Poesia's historical live-poetry archive, 5,572 nodes)
and zero-shot cross-domain transfer to Tree-B (Open-Science Software Verification, 2,127 nodes).

Licencia / License: Apache-2.0
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time
import unicodedata
from typing import Any, Mapping, Sequence

sys.dont_write_bytecode = True


import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

AQUI = Path(__file__).resolve().parent
if str(AQUI) not in sys.path:
    sys.path.insert(0, str(AQUI))

import environments as mm

DATA_DIR = AQUI.parent / "datasets"
OUT_PUBLIC_DIR = AQUI.parent / "results"

SEEDS: tuple[int, ...] = (19, 42, 108)
BUDGETS_X: tuple[int, ...] = (0, 40, 120, 240)
K_CAP: int = 12
MAX_STEPS: int = 6
MAX_VISITED: int = 72
MAX_NAV_GUIDANCE: int = 2

ALL_OPS: tuple[str, ...] = (
    "BM25_BUSCAR",
    "OP_HIJOS",
    "OP_PADRE_HERMANOS",
    "OP_ENLACES_CRUZADOS",
    "OP_VENTANA_METRICA",
    "OP_BARRIDO_FRONTERA",
    "OP_DETENER",
)
OP_TO_IDX: dict[str, int] = {op: i for i, op in enumerate(ALL_OPS)}
TIPO_TO_IDX: dict[str, int] = {t: i for i, t in enumerate(mm.TIPOS_ORDEN)}
ESTADO_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(mm.ESTADOS_ORDEN)}
TARGET_STATES: tuple[str, str] = ("ACTIVO", "PUNTA_ABIERTA")

VOCAB_BUCKETS: int = 4096
NODE_FEAT_DIM: int = 49
RE_WORDS = re.compile(r"[a-z0-9]{2,32}")
RE_ID_LIKE = re.compile(r"\b(?:x[0-9a-f]{14}|osb_[a-z0-9_]+|puba_[a-z0-9_]+|pkg-\d+|exp-\d+|[0-9a-f]{10})\b")


def normalizar_es(texto: str) -> str:
    s = unicodedata.normalize("NFD", str(texto or "").lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s


def hash_bucket(token: str, mod: int = VOCAB_BUCKETS) -> int:
    h = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(h, "little") % mod


def tokenizar_subpalabras_es(pregunta_es: str) -> list[int]:
    """Codificacion estilo FastText (palabras + n-gramas de caracteres 3..5) sin filtrar IDs propios,
    permitiendo transferencia morfologica en espanol entre dominios distintos sin diccionarios ad-hoc.
    """
    limpio = RE_ID_LIKE.sub(" ", normalizar_es(pregunta_es))
    palabras = RE_WORDS.findall(limpio)
    buckets: list[int] = []
    for w in palabras:
        if w.isdigit():
            continue
        buckets.append(hash_bucket(f"w:{w}"))
        padded = f"<{w}>"
        L = len(padded)
        for n in (3, 4, 5):
            for i in range(max(0, L - n + 1)):
                buckets.append(hash_bucket(f"c{n}:{padded[i:i+n]}"))
    if not buckets:
        buckets.append(0)
    return buckets[:256]


def sanitizar_pregunta_publica(q_raw: Mapping[str, Any]) -> dict[str, str]:
    """Elimina `familia` y cualquier campo no autorizado antes de pasarlo al agente o a `Pi_K`."""
    return {
        "query_id": str(q_raw["query_id"]),
        "pregunta_es": str(q_raw["pregunta_es"]),
        "escena": str(q_raw["escena"]),
        "inicio": str(q_raw["inicio"]),
    }


def extraer_rasgos_subgrafo_visitado(
    visited_order: Sequence[str],
    visited_map: Mapping[str, mm.VistaNodoObservado],
    executed_calls: set[tuple[str, str]],
    q_clean: Mapping[str, str],
) -> torch.Tensor:
    """Construye la matriz `[M, NODE_FEAT_DIM]` exclusivamente a partir de los `VistaNodoObservado`
    ya visitados en `visited_map` y `(escena, inicio)` de la consulta. Cero acceso a `env._raw`.
    """
    esc_id = q_clean["escena"]
    ini_id = q_clean["inicio"]
    v_ini = visited_map.get(ini_id)
    ini_c1 = v_ini.coord_1 if v_ini else 0.0
    ini_c2 = v_ini.coord_2 if v_ini else 0.0
    ini_c3 = v_ini.coord_3 if v_ini else 0.0
    ini_c4 = v_ini.coord_4 if v_ini else 0.0
    ini_rama = v_ini.rama_ancestro if v_ini else None

    rectificados_en_vis: set[str] = set()
    max_rev_por_serie: dict[str, int] = {}
    conteo_por_rama: dict[str, int] = defaultdict(int)
    ramas_abiertas_por_dep: dict[str, set[str]] = defaultdict(set)

    for v in visited_map.values():
        if v.rectifica:
            rectificados_en_vis.add(v.rectifica)
        if v.serie:
            prev_r = max_rev_por_serie.get(v.serie, -1)
            if v.revision > prev_r:
                max_rev_por_serie[v.serie] = v.revision
        if v.rama_ancestro:
            conteo_por_rama[v.rama_ancestro] += 1
        if v.estado_visible == "PUNTA_ABIERTA" and v.depende_de and v.rama_ancestro:
            ramas_abiertas_por_dep[v.depende_de].add(v.rama_ancestro)

    rows: list[list[float]] = []
    for nid in visited_order:
        v = visited_map[nid]
        vec = [0.0] * NODE_FEAT_DIM
        # [0..16] one-hot tipo (17)
        t_idx = TIPO_TO_IDX.get(v.tipo, TIPO_TO_IDX["otro"])
        vec[t_idx] = 1.0
        # [17..21] one-hot estado_visible (5)
        s_idx = ESTADO_TO_IDX.get(v.estado_visible, 0)
        vec[17 + s_idx] = 1.0
        # [22] acceso_permitido
        vec[22] = 1.0 if v.acceso_permitido else 0.0
        # [23] revision normalizada
        vec[23] = min(1.0, float(v.revision) / 5.0)
        # [24..28] anclajes a consulta observables
        vec[24] = 1.0 if nid == esc_id else 0.0
        vec[25] = 1.0 if nid == ini_id else 0.0
        vec[26] = 1.0 if (v.padre_id == ini_id) else 0.0
        vec[27] = 1.0 if (v.rama_ancestro is not None and (v.rama_ancestro == ini_id or (ini_rama is not None and v.rama_ancestro == ini_rama))) else 0.0
        vec[28] = 1.0 if (v.escena_ancestro == esc_id or nid == esc_id) else 0.0
        # [29..34] testigos relacionales verificados SOLO dentro de `visited_map`
        vec[29] = 1.0 if (v.suma_a is not None and v.suma_a == ini_id) else 0.0
        es_superado_serie = (
            nid in rectificados_en_vis
            or (v.serie is not None and v.revision < max_rev_por_serie.get(v.serie, v.revision))
        )
        vec[30] = 1.0 if es_superado_serie else 0.0
        dep_node = visited_map.get(v.depende_de) if v.depende_de else None
        vec[31] = 1.0 if dep_node is not None else 0.0
        vec[32] = 1.0 if (dep_node is not None and dep_node.estado_visible == "ACTIVO" and dep_node.acceso_permitido) else 0.0
        vec[33] = 1.0 if (dep_node is not None and dep_node.estado_visible in ("REVOCADO", "SUPERADO", "DENEGADO")) else 0.0
        vec[34] = 1.0 if (v.depende_de is not None and len(ramas_abiertas_por_dep.get(v.depende_de, ())) >= 2) else 0.0
        # [35..37] estado de exploracion local (para el controlador de navegacion)
        vec[35] = 1.0 if ("OP_HIJOS", nid) in executed_calls else 0.0
        vec[36] = 1.0 if ("OP_ENLACES_CRUZADOS", nid) in executed_calls else 0.0
        ram_key = nid if v.tipo == "rama" else (v.rama_ancestro or "")
        vec[37] = min(1.0, float(conteo_por_rama.get(ram_key, 0)) / 12.0) if ram_key else 0.0
        # [38..48] canales geometricos y cromaticos provistos por la condicion (`0` en Flat, `x,y` en 2D, `r,cos,sin,z,RGB` en 3D)
        vec[38] = float(v.coord_1)
        vec[39] = float(v.coord_2)
        vec[40] = float(v.coord_3)
        vec[41] = float(v.coord_4)
        vec[42] = float(v.color_r)
        vec[43] = float(v.color_g)
        vec[44] = float(v.color_b)
        vec[45] = float(v.coord_1 - ini_c1)
        vec[46] = float(v.coord_2 - ini_c2)
        vec[47] = float(v.coord_3 - ini_c3)
        vec[48] = float(v.coord_4 - ini_c4)
        rows.append(vec)

    return torch.tensor(rows, dtype=torch.float32)


class PoliticaArbolPyTorchFP32(nn.Module):
    """Arquitectura neuronal identica en forma y numero de parametros para las 5 condiciones `C0..C4`:
      1. Codificador subpalabra en espanol (`EmbeddingBag` 4096 x 64) + contexto del nodo `inicio`.
      2. Lector relacional `TransformerEncoder` (2 capas, 4 cabezas, FP32) sobre el subgrafo visitado `S_vis`.
      3. Controlador secuencial `ActionPolicyMLP` sobre pares habilitados `(op, focus_node)` + `OP_DETENER`.
      4. Cabezales de seleccion de nodos (`node_logits`) y estado de vigencia (`state_logits`).
    """

    def __init__(self, d_model: int = 64) -> None:
        super().__init__()
        self.d_model = d_model
        self.text_emb = nn.EmbeddingBag(VOCAB_BUCKETS, d_model, mode="mean")
        self.query_proj = nn.Sequential(
            nn.Linear(d_model + NODE_FEAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.node_in_proj = nn.Sequential(
            nn.Linear(NODE_FEAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=128,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
        )
        self.subgraph_encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.op_emb = nn.Embedding(len(ALL_OPS), 24)
        self.step_emb = nn.Embedding(MAX_STEPS + 1, 8)

        self.action_mlp = nn.Sequential(
            nn.Linear(d_model * 3 + 24 + 8, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.node_scorer = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.state_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )

    def codificar_estado(
        self,
        q_buckets: torch.Tensor,
        node_feats: torch.Tensor,
        inicio_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # q_buckets: [L], node_feats: [M, NODE_FEAT_DIM]
        offsets = torch.tensor([0], dtype=torch.long)
        txt_vec = self.text_emb(q_buckets, offsets).squeeze(0)  # [D]
        ini_feat = node_feats[inicio_idx]  # [NODE_FEAT_DIM]
        h_q = self.query_proj(torch.cat([txt_vec, ini_feat], dim=-1))  # [D]

        h_in = self.node_in_proj(node_feats).unsqueeze(0)  # [1, M, D]
        h_nodes = self.subgraph_encoder(h_in).squeeze(0)  # [M, D]
        h_pool = h_nodes.mean(dim=0)  # [D]
        return h_q, h_nodes, h_pool

    def codificar_lote_estados(
        self,
        batch_q_buckets: Sequence[torch.Tensor],
        batch_node_feats: Sequence[torch.Tensor],
        batch_inicio_idx: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Version vectorizada exacta en mini-lote con mascara de padding:
        Devuelve `h_q [B, D]`, `h_nodes [B, M_max, D]`, `h_pool [B, D]`, `valid_mask [B, M_max]`.
        """
        bsz = len(batch_node_feats)
        flat_q = torch.cat(list(batch_q_buckets), dim=0)
        lengths_q = [int(q.numel()) for q in batch_q_buckets]
        offsets = torch.zeros(bsz, dtype=torch.long)
        if bsz > 1:
            offsets[1:] = torch.cumsum(torch.tensor(lengths_q[:-1], dtype=torch.long), dim=0)
        txt_vecs = self.text_emb(flat_q, offsets)  # [B, D]

        ini_feats = torch.stack([nf[idx] for nf, idx in zip(batch_node_feats, batch_inicio_idx)], dim=0)  # [B, F]
        h_q = self.query_proj(torch.cat([txt_vecs, ini_feats], dim=-1))  # [B, D]

        m_lens = [int(nf.shape[0]) for nf in batch_node_feats]
        m_max = max(m_lens)
        padded = torch.zeros((bsz, m_max, NODE_FEAT_DIM), dtype=torch.float32)
        pad_mask = torch.ones((bsz, m_max), dtype=torch.bool)
        for i, nf in enumerate(batch_node_feats):
            ml = m_lens[i]
            padded[i, :ml, :] = nf
            pad_mask[i, :ml] = False

        h_in = self.node_in_proj(padded)  # [B, M_max, D]
        h_nodes = self.subgraph_encoder(h_in, src_key_padding_mask=pad_mask)  # [B, M_max, D]
        valid_mask = (~pad_mask).to(torch.float32)  # [B, M_max]
        denom = torch.clamp(valid_mask.sum(dim=1, keepdim=True), min=1.0)
        h_pool = (h_nodes * valid_mask.unsqueeze(-1)).sum(dim=1) / denom  # [B, D]
        return h_q, h_nodes, h_pool, valid_mask

    def puntuar_acciones(
        self,
        h_q: torch.Tensor,
        h_nodes: torch.Tensor,
        h_pool: torch.Tensor,
        candidate_actions: Sequence[tuple[str, int]],
        step_idx: int,
    ) -> torch.Tensor:
        # candidate_actions: list of (op_name, node_idx_in_visited)
        op_ids = torch.tensor([OP_TO_IDX[op] for op, _ in candidate_actions], dtype=torch.long)
        n_ids = torch.tensor([n_i for _, n_i in candidate_actions], dtype=torch.long)
        e_op = self.op_emb(op_ids)  # [A, 24]
        e_st = self.step_emb(torch.tensor(min(step_idx, MAX_STEPS), dtype=torch.long)).unsqueeze(0).expand(len(candidate_actions), -1)
        h_foc = h_nodes[n_ids]  # [A, D]
        hq_exp = h_q.unsqueeze(0).expand(len(candidate_actions), -1)
        hp_exp = h_pool.unsqueeze(0).expand(len(candidate_actions), -1)
        feat_act = torch.cat([hq_exp, hp_exp, h_foc, e_op, e_st], dim=-1)
        return self.action_mlp(feat_act).squeeze(-1)  # [A]

    def puntuar_lectura_subgrafo(
        self,
        h_q: torch.Tensor,
        h_nodes: torch.Tensor,
        h_pool: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = h_nodes.shape[0]
        hq_exp = h_q.unsqueeze(0).expand(m, -1)
        hp_exp = h_pool.unsqueeze(0).expand(m, -1)
        node_logits = self.node_scorer(torch.cat([h_nodes, hq_exp, hp_exp], dim=-1)).squeeze(-1)  # [M]
        state_logits = self.state_head(torch.cat([h_q, h_pool], dim=-1))  # [2]
        return node_logits, state_logits


def inferir_firma_consulta_sin_oraculo(
    q_clean: Mapping[str, str],
    visited_map: Mapping[str, mm.VistaNodoObservado],
) -> str:
    """Infiere la clase estructural de restriccion a partir UNICAMENTE del texto `pregunta_es`
    y de los nodos iniciales observables `(escena, inicio)`, sin leer jamas `familia` ni el oraculo.
    """
    txt = normalizar_es(q_clean["pregunta_es"])
    esc_id = q_clean["escena"]
    ini_id = q_clean["inicio"]
    v_ini = visited_map.get(ini_id)
    ini_tipo = v_ini.tipo if v_ini else ""

    if ini_tipo == "linea" or (
        ini_id != esc_id and any(k in txt for k in ("suma", "fuent", "evidenc", "aport", "respald", "converg"))
    ):
        return "SIG_MULTI_SOURCE"
    if ini_tipo == "rama" or (
        ini_id != esc_id and any(k in txt for k in ("punta", "abiert", "recorr", "subsistem", "modulo", "hito", "pendient"))
    ):
        return "SIG_SUBTREE_FRONTIER"
    if any(k in txt for k in ("seri", "acuerd", "rfc", "revis", "permis", "lectur", "version", "normativ")):
        return "SIG_SERIES_VALIDITY"
    return "SIG_CROSS_DEPENDENCY"


def proyeccion_subcono_prefijo_pi_k(
    q_clean: Mapping[str, str],
    visited_order: Sequence[str],
    visited_map: Mapping[str, mm.VistaNodoObservado],
    candidate_actions: Sequence[tuple[str, int]],
    executed_calls: set[tuple[str, str]],
) -> list[int]:
    """Operador `Pi_K` (Bounded Prefix-Admissible Subcone Projection):
    Devuelve los indices `idx` dentro de `candidate_actions` que pertenecen al subcono estructuralmente
    admisible `K(q, S_vis)` usando SOLO informacion ya observada en `visited_map` y las herramientas
    habilitadas por la condicion actual. Cero acceso a `env._raw` o a `ground_truth`.
    """
    sig = inferir_firma_consulta_sin_oraculo(q_clean, visited_map)
    esc_id = q_clean["escena"]
    ini_id = q_clean["inicio"]
    idx_by_pair: dict[tuple[str, str], int] = {
        (op, visited_order[n_i]): idx for idx, (op, n_i) in enumerate(candidate_actions)
    }
    stop_indices = [idx for idx, (op, _) in enumerate(candidate_actions) if op == "OP_DETENER"]

    if sig == "SIG_MULTI_SOURCE":
        for pref_op in ("OP_ENLACES_CRUZADOS", "BM25_BUSCAR", "OP_PADRE_HERMANOS"):
            if (pref_op, ini_id) in idx_by_pair:
                return [idx_by_pair[(pref_op, ini_id)]]
        if stop_indices:
            return stop_indices

    elif sig == "SIG_SUBTREE_FRONTIER":
        if ("OP_BARRIDO_FRONTERA", ini_id) in idx_by_pair:
            return [idx_by_pair[("OP_BARRIDO_FRONTERA", ini_id)]]
        if ("OP_HIJOS", ini_id) in idx_by_pair:
            return [idx_by_pair[("OP_HIJOS", ini_id)]]
        grp_acts = [
            idx_by_pair[("OP_HIJOS", nid)]
            for nid in visited_order
            if visited_map[nid].tipo == "grupo"
            and visited_map[nid].rama_ancestro == ini_id
            and ("OP_HIJOS", nid) in idx_by_pair
        ]
        if grp_acts:
            return grp_acts[:2]
        if ("BM25_BUSCAR", ini_id) in idx_by_pair:
            return [idx_by_pair[("BM25_BUSCAR", ini_id)]]
        if stop_indices:
            return stop_indices

    elif sig == "SIG_SERIES_VALIDITY":
        if ("OP_HIJOS", esc_id) in idx_by_pair:
            return [idx_by_pair[("OP_HIJOS", esc_id)]]
        rama_acts = [
            idx_by_pair[("OP_HIJOS", nid)]
            for nid in visited_order
            if visited_map[nid].tipo == "rama"
            and visited_map[nid].escena_ancestro == esc_id
            and ("OP_HIJOS", nid) in idx_by_pair
        ]
        if rama_acts:
            return rama_acts[:2]
        if ("OP_BARRIDO_FRONTERA", esc_id) in idx_by_pair:
            return [idx_by_pair[("OP_BARRIDO_FRONTERA", esc_id)]]
        if ("BM25_BUSCAR", esc_id) in idx_by_pair:
            return [idx_by_pair[("BM25_BUSCAR", esc_id)]]
        if stop_indices:
            return stop_indices

    else:  # SIG_CROSS_DEPENDENCY
        # Si ya observamos un recurso ACTIVO que cuelga de `escena`, expandir sus enlaces cruzados
        rec_acts = [
            idx_by_pair[("OP_ENLACES_CRUZADOS", nid)]
            for nid in visited_order
            if visited_map[nid].tipo == "recurso"
            and visited_map[nid].estado_visible == "ACTIVO"
            and visited_map[nid].acceso_permitido
            and visited_map[nid].padre_id == esc_id
            and ("OP_ENLACES_CRUZADOS", nid) in idx_by_pair
        ]
        if rec_acts:
            return rec_acts[:1]
        # Si ya expandimos el recurso compartido activo de `escena`, podemos detener
        ya_expandio_puente = any(
            visited_map[nid].tipo == "recurso"
            and visited_map[nid].estado_visible == "ACTIVO"
            and visited_map[nid].padre_id == esc_id
            and ("OP_ENLACES_CRUZADOS", nid) in executed_calls
            for nid in visited_order
        )
        if ya_expandio_puente and stop_indices:
            return stop_indices
        if ("OP_VENTANA_METRICA", esc_id) in idx_by_pair:
            return [idx_by_pair[("OP_VENTANA_METRICA", esc_id)]]
        if ("OP_HIJOS", esc_id) in idx_by_pair:
            return [idx_by_pair[("OP_HIJOS", esc_id)]]
        if ("OP_BARRIDO_FRONTERA", esc_id) in idx_by_pair:
            return [idx_by_pair[("OP_BARRIDO_FRONTERA", esc_id)]]
        rama_acts = [
            idx_by_pair[("OP_HIJOS", nid)]
            for nid in visited_order
            if visited_map[nid].tipo in ("rama", "grupo")
            and visited_map[nid].escena_ancestro == esc_id
            and ("OP_HIJOS", nid) in idx_by_pair
        ]
        if rama_acts:
            return rama_acts[:2]
        if ("BM25_BUSCAR", esc_id) in idx_by_pair:
            return [idx_by_pair[("BM25_BUSCAR", esc_id)]]
        if stop_indices:
            return stop_indices

    return list(range(len(candidate_actions)))


def proyeccion_lectura_subcono_pi_k(
    q_clean: Mapping[str, str],
    visited_order: Sequence[str],
    visited_map: Mapping[str, mm.VistaNodoObservado],
) -> tuple[list[str], str]:
    """Proyeccion de admisibilidad sobre `S_vis` (opera UNICAMENTE sobre los nodos ya alcanzados en
    `visited_map`; si la navegacion bajo la condicion/presupuesto no visito un nodo objetivo o su
    testigo de validez, es imposible recuperarlo).
    """
    sig = inferir_firma_consulta_sin_oraculo(q_clean, visited_map)
    esc_id = q_clean["escena"]
    ini_id = q_clean["inicio"]

    in_scope = [
        nid for nid in visited_order
        if visited_map[nid].escena_ancestro == esc_id or nid == esc_id
    ]
    if sig == "SIG_SUBTREE_FRONTIER":
        out = [
            nid for nid in in_scope
            if visited_map[nid].tipo == "linea"
            and visited_map[nid].estado_visible == "PUNTA_ABIERTA"
            and visited_map[nid].acceso_permitido
            and visited_map[nid].rama_ancestro == ini_id
        ]
        return sorted(set(out)), "PUNTA_ABIERTA"

    if sig == "SIG_MULTI_SOURCE":
        out = [
            nid for nid in in_scope
            if visited_map[nid].suma_a == ini_id
            and visited_map[nid].estado_visible == "ACTIVO"
            and visited_map[nid].acceso_permitido
        ]
        return sorted(set(out)), "ACTIVO"

    if sig == "SIG_SERIES_VALIDITY":
        rectificados = {visited_map[nid].rectifica for nid in in_scope if visited_map[nid].rectifica}
        max_rev: dict[str, int] = {}
        for nid in in_scope:
            v = visited_map[nid]
            if v.tipo == "acuerdo" and v.serie:
                if v.revision > max_rev.get(v.serie, -1):
                    max_rev[v.serie] = v.revision
        out = [
            nid for nid in in_scope
            if visited_map[nid].tipo == "acuerdo"
            and nid not in rectificados
            and visited_map[nid].acceso_permitido
            and visited_map[nid].estado_visible == "ACTIVO"
            and (visited_map[nid].serie is None or visited_map[nid].revision >= max_rev.get(visited_map[nid].serie, 0))
        ]
        return sorted(set(out)), "ACTIVO"

    # SIG_CROSS_DEPENDENCY: requiere que el recurso compartido ACTIVO y >=2 ramas distintas hayan sido visitados
    puntas = [
        nid for nid in in_scope
        if visited_map[nid].tipo == "linea"
        and visited_map[nid].estado_visible == "PUNTA_ABIERTA"
        and visited_map[nid].acceso_permitido
        and visited_map[nid].depende_de is not None
    ]
    out = []
    for nid in puntas:
        dep_id = visited_map[nid].depende_de
        assert dep_id is not None
        dep_v = visited_map.get(dep_id)
        if dep_v is None or dep_v.estado_visible != "ACTIVO" or not dep_v.acceso_permitido:
            continue
        if any(
            nid2 != nid
            and visited_map[nid2].depende_de == dep_id
            and visited_map[nid2].rama_ancestro != visited_map[nid].rama_ancestro
            for nid2 in puntas
        ):
            out.append(nid)
    return sorted(set(out)), "PUNTA_ABIERTA"


def ejecutar_episodio(
    model: PoliticaArbolPyTorchFP32,
    env: mm.EntornoMemoriaArbol,
    q_raw: Mapping[str, Any],
    *,
    asistido_pi_k: bool,
    entropy_ratio_tau: float = 0.58,
    reader_conf_tau: float = 0.72,
    registrar_traza_train: bool = False,
) -> dict[str, Any]:
    """Ejecuta una consulta de principio a fin desde un estado limpio (0 memoria entre consultas)."""
    q_clean = sanitizar_pregunta_publica(q_raw)
    q_buckets = torch.tensor(tokenizar_subpalabras_es(q_clean["pregunta_es"]), dtype=torch.long)

    visited_order: list[str] = []
    visited_map: dict[str, mm.VistaNodoObservado] = {}
    for seed_nid in (q_clean["escena"], q_clean["inicio"]):
        if seed_nid not in visited_map:
            visited_map[seed_nid] = env.observar_nodo(seed_nid)
            visited_order.append(seed_nid)

    inicio_idx = visited_order.index(q_clean["inicio"])
    executed_calls: set[tuple[str, str]] = set()
    ops_cond = env.herramientas_disponibles()

    nav_guidance_used = 0
    read_guidance_used = 0
    steps_taken = 0
    step_records: list[dict[str, Any]] = []

    model.eval()
    with torch.no_grad():
        for step_idx in range(MAX_STEPS):
            if len(visited_order) >= MAX_VISITED:
                break
            cand_actions: list[tuple[str, int]] = []
            for op in ops_cond:
                for u_i, u_id in enumerate(visited_order):
                    if (op, u_id) not in executed_calls:
                        cand_actions.append((op, u_i))
            if step_idx >= 1:
                cand_actions.append(("OP_DETENER", inicio_idx))
            if not cand_actions:
                break

            node_feats = extraer_rasgos_subgrafo_visitado(visited_order, visited_map, executed_calls, q_clean)
            h_q, h_nodes, h_pool = model.codificar_estado(q_buckets, node_feats, inicio_idx)
            act_logits = model.puntuar_acciones(h_q, h_nodes, h_pool, cand_actions, step_idx)
            probs = F.softmax(act_logits, dim=-1)

            n_act = len(cand_actions)
            ent = float(-(probs * torch.clamp(probs, min=1e-9).log()).sum().item())
            max_ent = math.log(max(2, n_act))
            norm_ent = ent / max_ent

            admissible_idxs = proyeccion_subcono_prefijo_pi_k(
                q_clean, visited_order, visited_map, cand_actions, executed_calls
            )
            top_student_idx = int(torch.argmax(probs).item())

            if asistido_pi_k and nav_guidance_used < MAX_NAV_GUIDANCE and norm_ent > entropy_ratio_tau:
                # Proyeccion al subcono admisible Pi_K ponderada por la politica actual del estudiante
                nav_guidance_used += 1
                sub_logits = act_logits[admissible_idxs]
                chosen_local = int(torch.argmax(sub_logits).item())
                chosen_idx = admissible_idxs[chosen_local]
            else:
                chosen_idx = top_student_idx

            chosen_op, chosen_u_i = cand_actions[chosen_idx]
            if registrar_traza_train:
                # El objetivo de accion para entrenamiento on-policy es la accion elegida en el subcono si hubo progreso,
                # guardando el estado exacto previo al paso
                target_act_idx = admissible_idxs[int(torch.argmax(act_logits[admissible_idxs]).item())] if admissible_idxs else chosen_idx
                step_records.append({
                    "node_feats": node_feats,
                    "cand_actions": list(cand_actions),
                    "step_idx": step_idx,
                    "chosen_idx": chosen_idx,
                    "admissible_target_idx": target_act_idx,
                    "prev_visited_set": frozenset(visited_order),
                })

            if chosen_op == "OP_DETENER":
                break

            focus_id = visited_order[chosen_u_i]
            executed_calls.add((chosen_op, focus_id))
            nuevos = env.ejecutar_herramienta(chosen_op, focus_id, q_clean["pregunta_es"])
            steps_taken += 1
            for obs in nuevos:
                if obs.node_id not in visited_map and len(visited_order) < MAX_VISITED:
                    visited_map[obs.node_id] = obs
                    visited_order.append(obs.node_id)

            if registrar_traza_train and step_records:
                step_records[-1]["post_visited_set"] = frozenset(visited_order)

        # Lectura final sobre el subgrafo visitado `S_vis`
        final_feats = extraer_rasgos_subgrafo_visitado(visited_order, visited_map, executed_calls, q_clean)
        h_q, h_nodes, h_pool = model.codificar_estado(q_buckets, final_feats, inicio_idx)
        node_logits, state_logits = model.puntuar_lectura_subgrafo(h_q, h_nodes, h_pool)
        node_probs = torch.sigmoid(node_logits)
        state_probs = F.softmax(state_logits, dim=-1)

        # Confianza del lector sobre nodos candidatos (distancia media a la frontera 0.5 en los top-6 nodos)
        topk_vals = torch.topk(node_probs, k=min(6, len(visited_order))).values
        margin_conf = float((torch.abs(topk_vals - 0.5) * 2.0).mean().item())
        state_conf = float(state_probs.max().item())
        combined_conf = 0.65 * margin_conf + 0.35 * state_conf

        if asistido_pi_k and combined_conf < reader_conf_tau:
            read_guidance_used = 1
            pred_ids, pred_state = proyeccion_lectura_subcono_pi_k(q_clean, visited_order, visited_map)
        else:
            sel_mask = node_probs >= 0.50
            if int(sel_mask.sum().item()) == 0:
                best_i = int(torch.argmax(node_probs).item())
                pred_ids = [visited_order[best_i]]
            else:
                pred_ids = sorted({visited_order[i] for i, flag in enumerate(sel_mask.tolist()) if flag})
            pred_state = TARGET_STATES[int(torch.argmax(state_probs).item())]

    # Estimacion estandarizada de tokens de memoria consumidos (~22 tokens por registro estructurado observado)
    n_obs = len(visited_order)
    tokens_mem = n_obs * 22

    out: dict[str, Any] = {
        "query_id": q_clean["query_id"],
        "node_ids": pred_ids,
        "estado_vigencia": pred_state,
        "steps_taken": steps_taken,
        "visited_count": n_obs,
        "memory_tokens": tokens_mem,
        "nav_guidance_used": nav_guidance_used,
        "read_guidance_used": read_guidance_used,
        "any_guidance_used": 1 if (nav_guidance_used + read_guidance_used) > 0 else 0,
        "total_guidance_calls": nav_guidance_used + read_guidance_used,
    }
    if registrar_traza_train:
        out["train_trace"] = {
            "q_buckets": q_buckets,
            "inicio_idx": inicio_idx,
            "visited_order": visited_order,
            "final_feats": final_feats,
            "step_records": step_records,
        }
    return out


def entrenar_sobre_presupuesto_on_policy(
    model: PoliticaArbolPyTorchFP32,
    episodios_acumulados: Sequence[dict[str, Any]],
    gt_por_qid: Mapping[str, tuple[set[str], str]],
    *,
    seed: int,
    n_epochs: int = 22,
    lr: float = 3.0e-3,
) -> dict[str, float]:
    """Entrena `PoliticaArbolPyTorchFP32` en mini-lotes vectorizados exclusivamente con las trayectorias
    recolectadas en las `X` busquedas ejecutadas. Los intentos incompletos cuentan dentro de `X`.
    """
    rng = random.Random(seed + len(episodios_acumulados) * 17)
    torch.manual_seed(seed + len(episodios_acumulados) * 31)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    muestras_lectura: list[dict[str, Any]] = []
    muestras_accion: list[dict[str, Any]] = []
    full_recall_count = 0

    for ep in episodios_acumulados:
        qid = ep["query_id"]
        gt_nodes, gt_state = gt_por_qid[qid]
        tr = ep["train_trace"]
        vis_order: list[str] = tr["visited_order"]
        vis_set = set(vis_order)
        if gt_nodes.issubset(vis_set):
            full_recall_count += 1

        y_nodes = torch.tensor([1.0 if nid in gt_nodes else 0.0 for nid in vis_order], dtype=torch.float32)
        y_state = 0 if gt_state == "ACTIVO" else 1

        muestras_lectura.append({
            "q_buckets": tr["q_buckets"],
            "inicio_idx": tr["inicio_idx"],
            "final_feats": tr["final_feats"],
            "y_nodes": y_nodes,
            "y_state": y_state,
        })

        for sr in tr["step_records"]:
            prev_s: frozenset[str] = sr["prev_visited_set"]
            post_s: frozenset[str] = sr.get("post_visited_set", prev_s)
            ganancia_gt = len((post_s - prev_s) & gt_nodes)
            ya_completo = gt_nodes.issubset(prev_s)
            t_idx: int | None = None
            w_step = 1.0
            if ganancia_gt > 0:
                t_idx = sr["chosen_idx"]
                w_step = 1.5
            elif ya_completo:
                stop_idxs = [i for i, (op, _) in enumerate(sr["cand_actions"]) if op == "OP_DETENER"]
                if stop_idxs:
                    t_idx = stop_idxs[0]
                    w_step = 1.0
            elif len(post_s - prev_s) > 0:
                t_idx = sr["admissible_target_idx"]
                w_step = 0.7

            if t_idx is not None:
                muestras_accion.append({
                    "q_buckets": tr["q_buckets"],
                    "inicio_idx": sr["inicio_idx"] if "inicio_idx" in sr else tr["inicio_idx"],
                    "node_feats": sr["node_feats"],
                    "cand_actions": sr["cand_actions"],
                    "step_idx": sr["step_idx"],
                    "target_idx": t_idx,
                    "weight": w_step,
                })

    model.train()
    idx_read = list(range(len(muestras_lectura)))
    idx_act = list(range(len(muestras_accion)))
    batch_sz = 32
    last_loss = 0.0

    for _ in range(n_epochs):
        rng.shuffle(idx_read)
        rng.shuffle(idx_act)
        epoch_loss = 0.0
        n_steps_opt = 0

        # 1. Paso vectorizado del lector relacional de subgrafo + estado
        for b0 in range(0, len(idx_read), batch_sz):
            b_ids = idx_read[b0 : b0 + batch_sz]
            batch_ms = [muestras_lectura[i] for i in b_ids]
            optimizer.zero_grad()

            h_q, h_nodes, h_pool, valid_mask = model.codificar_lote_estados(
                [m["q_buckets"] for m in batch_ms],
                [m["final_feats"] for m in batch_ms],
                [m["inicio_idx"] for m in batch_ms],
            )
            bsz, m_max, _ = h_nodes.shape
            hq_exp = h_q.unsqueeze(1).expand(bsz, m_max, -1)
            hp_exp = h_pool.unsqueeze(1).expand(bsz, m_max, -1)
            node_logits = model.node_scorer(torch.cat([h_nodes, hq_exp, hp_exp], dim=-1)).squeeze(-1)  # [B, M_max]
            state_logits = model.state_head(torch.cat([h_q, h_pool], dim=-1))  # [B, 2]

            y_pad = torch.zeros((bsz, m_max), dtype=torch.float32)
            for i, m in enumerate(batch_ms):
                ml = int(m["y_nodes"].numel())
                y_pad[i, :ml] = m["y_nodes"]
            y_st = torch.tensor([m["y_state"] for m in batch_ms], dtype=torch.long)

            bce_raw = F.binary_cross_entropy_with_logits(node_logits, y_pad, reduction="none")
            l_nodes = (bce_raw * valid_mask).sum() / torch.clamp(valid_mask.sum(), min=1.0)
            l_state = F.cross_entropy(state_logits, y_st)
            loss = l_nodes + 0.5 * l_state
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            epoch_loss += float(loss.item())
            n_steps_opt += 1

        # 2. Paso vectorizado del controlador secuencial de acciones (1 sola pasada MLP por mini-lote)
        for b0 in range(0, len(idx_act), batch_sz * 2):
            b_ids = idx_act[b0 : b0 + batch_sz * 2]
            batch_as = [muestras_accion[i] for i in b_ids]
            optimizer.zero_grad()

            h_q, h_nodes, h_pool, _ = model.codificar_lote_estados(
                [a["q_buckets"] for a in batch_as],
                [a["node_feats"] for a in batch_as],
                [a["inicio_idx"] for a in batch_as],
            )
            hq_parts: list[torch.Tensor] = []
            hp_parts: list[torch.Tensor] = []
            hf_parts: list[torch.Tensor] = []
            op_ids_all: list[int] = []
            st_ids_all: list[int] = []
            slices: list[tuple[int, int, int, float]] = []
            offset_a = 0
            for i, a in enumerate(batch_as):
                cands = a["cand_actions"]
                na = len(cands)
                hq_parts.append(h_q[i].unsqueeze(0).expand(na, -1))
                hp_parts.append(h_pool[i].unsqueeze(0).expand(na, -1))
                n_idx_t = torch.tensor([n_i for _, n_i in cands], dtype=torch.long)
                hf_parts.append(h_nodes[i][n_idx_t])
                op_ids_all.extend(OP_TO_IDX[op] for op, _ in cands)
                st_ids_all.extend([min(int(a["step_idx"]), MAX_STEPS)] * na)
                slices.append((offset_a, offset_a + na, int(a["target_idx"]), float(a["weight"])))
                offset_a += na

            e_op_all = model.op_emb(torch.tensor(op_ids_all, dtype=torch.long))
            e_st_all = model.step_emb(torch.tensor(st_ids_all, dtype=torch.long))
            feat_all = torch.cat([
                torch.cat(hq_parts, dim=0),
                torch.cat(hp_parts, dim=0),
                torch.cat(hf_parts, dim=0),
                e_op_all,
                e_st_all,
            ], dim=-1)
            logits_all = model.action_mlp(feat_all).squeeze(-1)

            l_act_sum = torch.tensor(0.0, dtype=torch.float32)
            w_sum = 0.0
            for s0, s1, tgt_i, w in slices:
                l_act_sum = l_act_sum + w * F.cross_entropy(
                    logits_all[s0:s1].unsqueeze(0),
                    torch.tensor([tgt_i], dtype=torch.long),
                )
                w_sum += w
            loss_a = l_act_sum / max(1.0, w_sum)
            loss_a.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            epoch_loss += float(loss_a.item())
            n_steps_opt += 1

        last_loss = epoch_loss / max(1, n_steps_opt)

    model.eval()
    return {
        "episodios_presupuesto_x": float(len(episodios_acumulados)),
        "tasa_cobertura_gt_en_visita": round(full_recall_count / max(1, len(episodios_acumulados)), 4),
        "loss_final": round(last_loss, 5),
    }


def calificar_contra_oraculo_propio(
    predicciones: Sequence[Mapping[str, Any]],
    oraculo: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluador determinista exacto (evaluación exacta de conjuntos, estado de vigencia e incertidumbre
    agrupada por las 20 escenas) para `Arbol-B` y `Arbol-A-Sintetico-Publico`.
    """
    real = {str(q["query_id"]): q for q in oraculo}
    assert len(real) == len(predicciones) and {str(x["query_id"]) for x in predicciones} == set(real)

    por_fam: dict[str, list[tuple[int, float, int, int, str]]] = defaultdict(list)
    por_escena: dict[str, list[int]] = defaultdict(list)

    for x in predicciones:
        q = real[str(x["query_id"])]
        a = set(x["node_ids"])
        b = set(q["ground_truth_node_ids"])
        est_ok = int(str(x["estado_vigencia"]) == str(q["ground_truth_estado_vigencia"]))
        exact = int(a == b and bool(est_ok))
        f1 = (2.0 * len(a & b) / (len(a) + len(b))) if (len(a) + len(b)) > 0 else 0.0
        trampa = int(bool(a.intersection(q["nodos_trampa_revocados_prohibidos"])))
        esc = str(q["escena"])
        por_fam[str(q["familia"])].append((exact, f1, est_ok, trampa, esc))
        por_escena[esc].append(exact)

    desglose = {}
    tot_n = 0
    tot_ex = 0
    tot_est = 0
    tot_tr = 0
    all_f1: list[float] = []
    for fam in sorted(por_fam):
        v = por_fam[fam]
        desglose[fam] = {
            "n": len(v),
            "exactas": sum(i[0] for i in v),
            "f1_medio": round(statistics.mean(i[1] for i in v), 6),
            "estado": sum(i[2] for i in v),
            "trampas": sum(i[3] for i in v),
            "escenas": len({i[4] for i in v}),
        }
        tot_n += len(v)
        tot_ex += sum(i[0] for i in v)
        tot_est += sum(i[2] for i in v)
        tot_tr += sum(i[3] for i in v)
        all_f1.extend(i[1] for i in v)

    tasas_escena = [statistics.mean(vals) for vals in por_escena.values()]
    se_escenas = (
        statistics.stdev(tasas_escena) / math.sqrt(len(tasas_escena))
        if len(tasas_escena) > 1
        else 0.0
    )
    return {
        "total_n": tot_n,
        "exactas": tot_ex,
        "exactitud": round(tot_ex / max(1, tot_n), 6),
        "f1_medio": round(statistics.mean(all_f1) if all_f1 else 0.0, 6),
        "estado_ok": tot_est,
        "trampas": tot_tr,
        "se_cluster_20_escenas": round(se_escenas, 6),
        "por_familia": desglose,
    }


def resumir_operativa_episodios(episodios: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    n = max(1, len(episodios))
    return {
        "pasos_medios": round(sum(float(e["steps_taken"]) for e in episodios) / n, 4),
        "nodos_observados_medios": round(sum(float(e["visited_count"]) for e in episodios) / n, 4),
        "tokens_memoria_medios": round(sum(float(e["memory_tokens"]) for e in episodios) / n, 2),
        "llamadas_guia_medias": round(sum(float(e["total_guidance_calls"]) for e in episodios) / n, 4),
        "tasa_consultas_autonomas_sin_guia": round(1.0 - (sum(int(e["any_guidance_used"]) for e in episodios) / n), 4),
    }


def correr_suite_factorial(
    *,
    nombre_suite: str,
    tronco_a_nodos: Sequence[Mapping[str, Any]],
    tronco_a_aristas: Sequence[Mapping[str, Any]],
    train_a_escenas: Sequence[Mapping[str, Any]],
    train_a_preguntas: Sequence[Mapping[str, Any]],
    gt_train_a: Mapping[str, tuple[set[str], str]],
    holdout_a_escenas: Sequence[Mapping[str, Any]],
    holdout_a_preguntas: Sequence[Mapping[str, Any]],
    calificador_holdout_a,
    tree_b_nodos: Sequence[Mapping[str, Any]],
    tree_b_aristas: Sequence[Mapping[str, Any]],
    tree_b_preguntas: Sequence[Mapping[str, Any]],
    tree_b_oraculo: Sequence[Mapping[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t_suite0 = time.perf_counter()

    # Verificar el numero exacto de parametros de PoliticaArbolPyTorchFP32
    _m_probe = PoliticaArbolPyTorchFP32(d_model=64)
    n_params = sum(p.numel() for p in _m_probe.parameters() if p.requires_grad)
    del _m_probe

    corridas_por_condicion_semilla: list[dict[str, Any]] = []

    for cond in mm.CONDICIONES_EXPERIMENTO:
        print(f"[{nombre_suite}] Montando entornos para condicion {cond}...", flush=True)
        env_train_a = mm.EntornoMemoriaArbol(
            list(tronco_a_nodos) + list(train_a_escenas),
            tronco_a_aristas,
            condicion=cond,
            k_cap=K_CAP,
        )
        env_hold_a = mm.EntornoMemoriaArbol(
            list(tronco_a_nodos) + list(holdout_a_escenas),
            tronco_a_aristas,
            condicion=cond,
            k_cap=K_CAP,
        )
        env_tree_b = mm.EntornoMemoriaArbol(
            tree_b_nodos,
            tree_b_aristas,
            condicion=cond,
            k_cap=K_CAP,
        )

        try:
            for seed in SEEDS:
                t0 = time.perf_counter()
                torch.manual_seed(seed)
                random.seed(seed)
                model = PoliticaArbolPyTorchFP32(d_model=64)

                # Congelar los 4 snapshots X in {0, 40, 120, 240} en orden causal estricto
                snapshots_state: dict[int, dict[str, torch.Tensor]] = {
                    0: {k: v.detach().clone() for k, v in model.state_dict().items()}
                }
                train_logs: dict[int, dict[str, float]] = {
                    0: {"episodios_presupuesto_x": 0.0, "tasa_cobertura_gt_en_visita": 0.0, "loss_final": 0.0}
                }

                episodios_train_acumulados: list[dict[str, Any]] = []
                cursor_q = 0
                for x_target in (40, 120, 240):
                    while cursor_q < x_target:
                        ep_tr = ejecutar_episodio(
                            model,
                            env_train_a,
                            train_a_preguntas[cursor_q],
                            asistido_pi_k=True,
                            registrar_traza_train=True,
                        )
                        episodios_train_acumulados.append(ep_tr)
                        cursor_q += 1

                    epochs_stage = 18 if x_target == 40 else (12 if x_target == 120 else 10)
                    log_tr = entrenar_sobre_presupuesto_on_policy(
                        model,
                        episodios_train_acumulados,
                        gt_train_a,
                        seed=seed,
                        n_epochs=epochs_stage,
                    )
                    train_logs[x_target] = log_tr
                    snapshots_state[x_target] = {k: v.detach().clone() for k, v in model.state_dict().items()}

                # Con los 4 modelos ya congelados, evaluar Holdout-A y Transferencia Zero-Shot en Tree-B
                eval_por_x: dict[str, Any] = {}
                for x_val in BUDGETS_X:
                    model.load_state_dict(snapshots_state[x_val])
                    model.eval()

                    # 1. Holdout Arbol-A (Autonomo y Asistido)
                    preds_a_auto = [
                        ejecutar_episodio(model, env_hold_a, q, asistido_pi_k=False)
                        for q in holdout_a_preguntas
                    ]
                    preds_a_asist = [
                        ejecutar_episodio(model, env_hold_a, q, asistido_pi_k=True)
                        for q in holdout_a_preguntas
                    ]
                    score_a_auto = calificador_holdout_a(
                        preds_a_auto,
                        out_dir / "predicciones_holdout_a" / f"{cond}_s{seed}_X{x_val}_auto.jsonl",
                    )
                    score_a_asist = calificador_holdout_a(
                        preds_a_asist,
                        out_dir / "predicciones_holdout_a" / f"{cond}_s{seed}_X{x_val}_asist.jsonl",
                    )

                    # 2. Transferencia Zero-Shot Arbol-A -> Arbol-B (0 entrenamiento en Arbol-B)
                    preds_b_auto = [
                        ejecutar_episodio(model, env_tree_b, q, asistido_pi_k=False)
                        for q in tree_b_preguntas
                    ]
                    preds_b_asist = [
                        ejecutar_episodio(model, env_tree_b, q, asistido_pi_k=True)
                        for q in tree_b_preguntas
                    ]
                    score_b_auto = calificar_contra_oraculo_propio(preds_b_auto, tree_b_oraculo)
                    score_b_asist = calificar_contra_oraculo_propio(preds_b_asist, tree_b_oraculo)

                    eval_por_x[str(x_val)] = {
                        "train_stats": train_logs[x_val],
                        "holdout_arbol_a_autonomo": {
                            "metricas": score_a_auto,
                            "operativa": resumir_operativa_episodios(preds_a_auto),
                        },
                        "holdout_arbol_a_asistido": {
                            "metricas": score_a_asist,
                            "operativa": resumir_operativa_episodios(preds_a_asist),
                        },
                        "transfer_zeroshot_arbol_b_autonomo": {
                            "metricas": score_b_auto,
                            "operativa": resumir_operativa_episodios(preds_b_auto),
                        },
                        "transfer_zeroshot_arbol_b_asistido": {
                            "metricas": score_b_asist,
                            "operativa": resumir_operativa_episodios(preds_b_asist),
                        },
                    }

                dt = round(time.perf_counter() - t0, 2)
                acc_a0_as = eval_por_x["0"]["holdout_arbol_a_asistido"]["metricas"]["exactitud"]
                acc_a40_au = eval_por_x["40"]["holdout_arbol_a_autonomo"]["metricas"]["exactitud"]
                acc_a240_au = eval_por_x["240"]["holdout_arbol_a_autonomo"]["metricas"]["exactitud"]
                acc_b240_au = eval_por_x["240"]["transfer_zeroshot_arbol_b_autonomo"]["metricas"]["exactitud"]
                print(
                    f"  -> {cond} | seed={seed} ({dt}s) | A_Asist(X=0)={acc_a0_as:.3f} | "
                    f"A_Auto(X=40)={acc_a40_au:.3f} -> A_Auto(X=240)={acc_a240_au:.3f} | "
                    f"Transfer_B_Auto(X=240)={acc_b240_au:.3f}",
                    flush=True,
                )
                corridas_por_condicion_semilla.append({
                    "condicion": cond,
                    "seed": seed,
                    "duracion_s": dt,
                    "evaluaciones_por_x": eval_por_x,
                })
        finally:
            env_train_a.close()
            env_hold_a.close()
            env_tree_b.close()

    # Agregacion estadistica sobre las 3 semillas emparejadas por condicion y presupuesto X
    agregado_condiciones: dict[str, Any] = {}
    for cond in mm.CONDICIONES_EXPERIMENTO:
        runs_c = [r for r in corridas_por_condicion_semilla if r["condicion"] == cond]
        curva_x: dict[str, Any] = {}
        for x_val in BUDGETS_X:
            xk = str(x_val)
            bloques_resumen = {}
            for clave_bloque in (
                "holdout_arbol_a_autonomo",
                "holdout_arbol_a_asistido",
                "transfer_zeroshot_arbol_b_autonomo",
                "transfer_zeroshot_arbol_b_asistido",
            ):
                accs = [float(r["evaluaciones_por_x"][xk][clave_bloque]["metricas"]["exactitud"]) for r in runs_c]
                f1s = [float(r["evaluaciones_por_x"][xk][clave_bloque]["metricas"]["f1_medio"]) for r in runs_c]
                trampas = [int(r["evaluaciones_por_x"][xk][clave_bloque]["metricas"]["trampas"]) for r in runs_c]
                pasos = [float(r["evaluaciones_por_x"][xk][clave_bloque]["operativa"]["pasos_medios"]) for r in runs_c]
                toks = [float(r["evaluaciones_por_x"][xk][clave_bloque]["operativa"]["tokens_memoria_medios"]) for r in runs_c]
                guias = [float(r["evaluaciones_por_x"][xk][clave_bloque]["operativa"]["llamadas_guia_medias"]) for r in runs_c]
                auton = [float(r["evaluaciones_por_x"][xk][clave_bloque]["operativa"]["tasa_consultas_autonomas_sin_guia"]) for r in runs_c]

                # Desglose medio por familia Q1..Q4
                fams_keys = sorted(runs_c[0]["evaluaciones_por_x"][xk][clave_bloque]["metricas"]["por_familia"].keys())
                por_fam_media = {}
                for fk in fams_keys:
                    ex_f = [
                        int(r["evaluaciones_por_x"][xk][clave_bloque]["metricas"]["por_familia"][fk]["exactas"])
                        / max(1, int(r["evaluaciones_por_x"][xk][clave_bloque]["metricas"]["por_familia"][fk]["n"]))
                        for r in runs_c
                    ]
                    f1_f = [
                        float(r["evaluaciones_por_x"][xk][clave_bloque]["metricas"]["por_familia"][fk]["f1_medio"])
                        for r in runs_c
                    ]
                    por_fam_media[fk] = {
                        "exactitud_media": round(statistics.mean(ex_f), 4),
                        "f1_medio": round(statistics.mean(f1_f), 4),
                    }

                bloques_resumen[clave_bloque] = {
                    "exactitud_media": round(statistics.mean(accs), 4),
                    "exactitud_sd_semillas": round(statistics.stdev(accs) if len(accs) > 1 else 0.0, 4),
                    "f1_medio": round(statistics.mean(f1s), 4),
                    "trampas_medias": round(statistics.mean(trampas), 2),
                    "pasos_medios": round(statistics.mean(pasos), 3),
                    "tokens_memoria_medios": round(statistics.mean(toks), 1),
                    "llamadas_guia_medias": round(statistics.mean(guias), 3),
                    "tasa_consultas_autonomas": round(statistics.mean(auton), 4),
                    "por_familia": por_fam_media,
                }
            covs = [float(r["evaluaciones_por_x"][xk]["train_stats"]["tasa_cobertura_gt_en_visita"]) for r in runs_c]
            bloques_resumen["cobertura_gt_train_media"] = round(statistics.mean(covs), 4)
            curva_x[xk] = bloques_resumen

        # AUC normalizada de velocidad de aprendizaje autonomo sobre X in [0, 240] (regla del trapecio / 240)
        xs = [0.0, 40.0, 120.0, 240.0]
        ys_a = [curva_x[str(int(x))]["holdout_arbol_a_autonomo"]["exactitud_media"] for x in xs]
        ys_b = [curva_x[str(int(x))]["transfer_zeroshot_arbol_b_autonomo"]["exactitud_media"] for x in xs]
        auc_a = sum(0.5 * (ys_a[i] + ys_a[i + 1]) * (xs[i + 1] - xs[i]) for i in range(3)) / 240.0
        auc_b = sum(0.5 * (ys_b[i] + ys_b[i + 1]) * (xs[i + 1] - xs[i]) for i in range(3)) / 240.0

        g0 = curva_x["0"]["holdout_arbol_a_asistido"]["llamadas_guia_medias"]
        g240 = curva_x["240"]["holdout_arbol_a_asistido"]["llamadas_guia_medias"]
        red_guia_pct = ((g0 - g240) / g0 * 100.0) if g0 > 0 else 0.0

        agregado_condiciones[cond] = {
            "auc_aprendizaje_autonomo_arbol_a": round(auc_a, 4),
            "auc_transferencia_autonoma_arbol_b": round(auc_b, 4),
            "pendiente_inicial_x0_a_x40_pp": round((ys_a[1] - ys_a[0]) * 100.0, 2),
            "reduccion_llamadas_guia_x0_a_x240_pct": round(red_guia_pct, 2),
            "curva_por_presupuesto_x": curva_x,
        }

    resultado_final = {
        "suite": nombre_suite,
        "pytorch_version": torch.__version__,
        "parametros_entrenables_modelo_id_paridad": n_params,
        "semillas": list(SEEDS),
        "presupuestos_x": list(BUDGETS_X),
        "k_cap_por_operador": K_CAP,
        "max_steps": MAX_STEPS,
        "max_nav_guidance": MAX_NAV_GUIDANCE,
        "duracion_total_s": round(time.perf_counter() - t_suite0, 2),
        "agregado_por_condicion": agregado_condiciones,
        "corridas_detalladas": corridas_por_condicion_semilla,
    }
    out_json = out_dir / f"RESULTADOS_{nombre_suite}.json"
    out_json.write_text(json.dumps(resultado_final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return resultado_final



def main() -> int:
    tb_payload = json.loads((DATA_DIR / "tree_b_openscience_2880.json").read_text(encoding="utf-8"))
    tb_oraculo = [
        json.loads(line)
        for line in (DATA_DIR / "tree_b_oraculo_eval_80.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pa_payload = json.loads((DATA_DIR / "tree_a_escaparate_poesia_5200.json").read_text(encoding="utf-8"))
    pa_ora_train = [
        json.loads(l)
        for l in (DATA_DIR / "tree_a_oraculo_train_240.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    pa_ora_hold = [
        json.loads(l)
        for l in (DATA_DIR / "tree_a_oraculo_holdout_80.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    gt_train_pub = {
        str(q["query_id"]): (set(q["ground_truth_node_ids"]), str(q["ground_truth_estado_vigencia"]))
        for q in pa_ora_train
    }

    def _score_holdout(preds: Sequence[Mapping[str, Any]], _unused_path: Path) -> dict[str, Any]:
        return calificar_contra_oraculo_propio(preds, pa_ora_hold)

    res = correr_suite_factorial(
        nombre_suite="MEMORIA_ARBOL_ESPACIAL_BENCH_V1",
        tronco_a_nodos=pa_payload["tronco_nodos"],
        tronco_a_aristas=pa_payload["tronco_aristas"],
        train_a_escenas=pa_payload["train_escenas_nodos"],
        train_a_preguntas=pa_payload["train_preguntas"],
        gt_train_a=gt_train_pub,
        holdout_a_escenas=pa_payload["holdout_escenas_nodos"],
        holdout_a_preguntas=pa_payload["holdout_preguntas"],
        calificador_holdout_a=_score_holdout,
        tree_b_nodos=tb_payload["nodos"],
        tree_b_aristas=tb_payload["aristas"],
        tree_b_preguntas=tb_payload["preguntas_eval"],
        tree_b_oraculo=tb_oraculo,
        out_dir=OUT_PUBLIC_DIR,
    )
    for cond, d in res["agregado_por_condicion"].items():
        c = d["curva_por_presupuesto_x"]
        print(
            f"{cond:14s} | AUC_A={d['auc_aprendizaje_autonomo_arbol_a']:.4f} | "
            f"A_Auto(0/40/120/240)="
            f"{c['0']['holdout_arbol_a_autonomo']['exactitud_media']:.3f}/"
            f"{c['40']['holdout_arbol_a_autonomo']['exactitud_media']:.3f}/"
            f"{c['120']['holdout_arbol_a_autonomo']['exactitud_media']:.3f}/"
            f"{c['240']['holdout_arbol_a_autonomo']['exactitud_media']:.3f} | "
            f"Transfer_B_Auto(240)={c['240']['transfer_zeroshot_arbol_b_autonomo']['exactitud_media']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
