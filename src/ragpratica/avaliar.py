"""Métricas: acerto da resposta (EM e F1 da SQuAD), recusa correta, citação e qualidade da busca."""

from __future__ import annotations

import re
import string
from collections import Counter

from ragpratica import config

_ARTIGOS = re.compile(r"\b(a|an|the)\b")
_CITACAO = re.compile(r"\[(\d+)\]")
_RECUSAS = (
    "not in documents",
    "not in the documents",
    "i don't know",
    "i do not know",
    "unknown",
    "cannot be determined",
    "not mentioned",
    "no information",
)


def normalizar(texto: str) -> str:
    """Normalização oficial da SQuAD: minúsculas, sem pontuação, sem artigos, espaços simples."""
    texto = texto.lower()
    texto = "".join(c for c in texto if c not in set(string.punctuation))
    texto = _ARTIGOS.sub(" ", texto)
    return " ".join(texto.split())


def limpar_resposta(resposta: str) -> str:
    return _CITACAO.sub("", resposta).strip().strip(".").strip()


def recusou(resposta: str) -> bool:
    r = resposta.lower()
    return any(x in r for x in _RECUSAS) or config.RESPOSTA_SEM_INFO.lower() in r


def exato(previsto: str, referencias: list[str]) -> float:
    p = normalizar(limpar_resposta(previsto))
    return float(any(p == normalizar(r) for r in referencias))


def f1(previsto: str, referencias: list[str]) -> float:
    p = normalizar(limpar_resposta(previsto)).split()
    melhor = 0.0
    for r in referencias:
        g = normalizar(r).split()
        comuns = Counter(p) & Counter(g)
        n = sum(comuns.values())
        if n == 0:
            continue
        prec, rec = n / len(p), n / len(g)
        melhor = max(melhor, 2 * prec * rec / (prec + rec))
    return melhor


def contem(previsto: str, referencias: list[str]) -> float:
    """Leniente: a resposta contém alguma referência (útil para respostas um pouco mais longas)."""
    p = normalizar(limpar_resposta(previsto))
    return float(any(normalizar(r) and normalizar(r) in p for r in referencias))


def citacoes(resposta: str) -> list[int]:
    return [int(x) for x in _CITACAO.findall(resposta)]


def numero(resposta: str) -> int | None:
    m = re.search(r"\d+", resposta)
    return int(m.group()) if m else None


def avaliar_resposta(pergunta: dict, resposta: str) -> dict:
    """Uma única regra de "acerto" por tipo de pergunta:
    - na base: acertou se F1 >= 0,5 com alguma resposta de referência (e não recusou);
    - fora da base: acertou se RECUSOU (não há resposta nos documentos);
    - contagem: acertou se o número dito é exatamente o número real."""
    tipo = pergunta["tipo"]
    rec = recusou(resposta)
    if tipo == "na_base":
        f = 0.0 if rec else f1(resposta, pergunta["respostas"])
        em = 0.0 if rec else exato(resposta, pergunta["respostas"])
        return {"acerto": float(f >= 0.5), "f1": f, "em": em, "recusou": rec}
    if tipo == "fora_da_base":
        return {"acerto": float(rec), "f1": None, "em": None, "recusou": rec}
    n = numero(resposta)
    return {
        "acerto": float(n is not None and str(n) == pergunta["respostas"][0]),
        "f1": None,
        "em": None,
        "recusou": rec,
        "numero": n,
    }


def metricas_busca(ranking: list[int], ouro: int, ks=(1, 3, 5, 10, 20)) -> dict:
    """Recall@k (o trecho certo está entre os k primeiros?) e posição recíproca (MRR)."""
    pos = ranking.index(ouro) + 1 if ouro in ranking else None
    out = {f"recall@{k}": float(pos is not None and pos <= k) for k in ks}
    out["rr"] = 1.0 / pos if pos else 0.0
    return out
