"""Recuperação: BM25 (palavras), densa (embeddings), híbrida (RRF) e reordenação (cross-encoder)."""

from __future__ import annotations

import re

import numpy as np

from ragpratica import config
from ragpratica.dados import Trecho

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an the of in on at to for and or is are was were be been by with as from that this it its "
    "what which who whom whose when where why how did do does many much".split()
)


def tokenizar(texto: str) -> list[str]:
    return [t for t in _TOKEN.findall(texto.lower()) if t not in _STOP]


class BuscaBM25:
    """Busca por palavras-chave: acha trechos que repetem os termos da pergunta."""

    def __init__(self, trechos: list[Trecho]):
        from rank_bm25 import BM25Okapi

        self.trechos = trechos
        self.bm25 = BM25Okapi([tokenizar(t.artigo + " " + t.texto) for t in trechos])

    def buscar(self, pergunta: str, k: int) -> list[tuple[int, float]]:
        s = self.bm25.get_scores(tokenizar(pergunta))
        ordem = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in ordem]


class BuscaDensa:
    """Busca por significado: pergunta e trechos viram vetores; vence o mais próximo (cosseno)."""

    def __init__(self, trechos: list[Trecho], modelo: str = config.MODELO_EMBEDDING, dispositivo: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.trechos = trechos
        self.modelo = SentenceTransformer(modelo, device=dispositivo)
        self.e5 = "e5" in modelo.lower()
        textos = [("passage: " if self.e5 else "") + f"{t.artigo}. {t.texto}" for t in trechos]
        # Os vetores dos trechos são caros de calcular na CPU: guardamos em cache.
        import hashlib

        chave = hashlib.sha1((modelo + "\n".join(textos)).encode("utf-8")).hexdigest()[:12]
        cache = config.DADOS / "cache" / f"embeddings_{chave}.npy"
        if cache.exists():
            self.matriz = np.load(cache)
        else:
            self.matriz = self.modelo.encode(textos, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.matriz)

    def codificar(self, perguntas: list[str]) -> np.ndarray:
        textos = [("query: " if self.e5 else "") + p for p in perguntas]
        return self.modelo.encode(textos, batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    def buscar_vetor(self, vetor: np.ndarray, k: int) -> list[tuple[int, float]]:
        s = self.matriz @ vetor
        ordem = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in ordem]

    def buscar(self, pergunta: str, k: int) -> list[tuple[int, float]]:
        return self.buscar_vetor(self.codificar([pergunta])[0], k)


def fusao_rrf(listas: list[list[tuple[int, float]]], k: int, rrf_k: int = config.RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: soma 1/(rrf_k + posição) de cada lista. Não depende da escala
    dos scores, por isso combina bem BM25 (sem teto) com cosseno (entre -1 e 1)."""
    pontos: dict[int, float] = {}
    for lista in listas:
        for pos, (i, _) in enumerate(lista, start=1):
            pontos[i] = pontos.get(i, 0.0) + 1.0 / (rrf_k + pos)
    return sorted(pontos.items(), key=lambda x: -x[1])[:k]


class Reranker:
    """Cross-encoder: lê pergunta e trecho JUNTOS e dá uma nota de relevância. Mais caro e mais
    preciso que comparar vetores, então só reordena os poucos candidatos da busca."""

    def __init__(self, modelo: str = config.MODELO_RERANKER, dispositivo: str | None = None):
        from sentence_transformers import CrossEncoder

        self.modelo = CrossEncoder(modelo, device=dispositivo)

    def reordenar(self, pergunta: str, candidatos: list[int], trechos: list[Trecho], k: int) -> list[tuple[int, float]]:
        if not candidatos:
            return []
        notas = self.modelo.predict([(pergunta, f"{trechos[i].artigo}. {trechos[i].texto}") for i in candidatos])
        ordem = np.argsort(-np.asarray(notas))[:k]
        return [(candidatos[j], float(notas[j])) for j in ordem]


class Recuperador:
    """Junta as estratégias para o experimento."""

    def __init__(self, trechos: list[Trecho], dispositivo: str | None = None):
        self.trechos = trechos
        self.bm25 = BuscaBM25(trechos)
        self.densa = BuscaDensa(trechos, dispositivo=dispositivo)
        self.reranker = Reranker(dispositivo=dispositivo)

    def todas(self, pergunta: str, vetor: np.ndarray | None = None, k: int = config.TOP_K) -> dict:
        n = config.CANDIDATOS_RERANK
        bm25 = self.bm25.buscar(pergunta, n)
        densa = self.densa.buscar_vetor(vetor, n) if vetor is not None else self.densa.buscar(pergunta, n)
        hibrida = fusao_rrf([bm25, densa], n)
        rerank = self.reranker.reordenar(pergunta, [i for i, _ in hibrida], self.trechos, k)
        return {
            "bm25": bm25[:k],
            "densa": densa[:k],
            "hibrida": hibrida[:k],
            "hibrida_rerank": rerank,
            "_bm25_n": bm25,
            "_densa_n": densa,
            "_hibrida_n": hibrida,
        }
