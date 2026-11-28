"""Carrega a SQuAD do Kaggle e monta a base de documentos e as perguntas do experimento."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ragpratica import config


@dataclass
class Trecho:
    id: str
    artigo: str
    texto: str


@dataclass
class Pergunta:
    id: str
    tipo: str  # "na_base" | "fora_da_base" | "contagem"
    pergunta: str
    respostas: list[str]
    artigo: str
    trecho_ouro: str | None = None  # id do trecho que contém a resposta
    extra: dict = field(default_factory=dict)


def baixar_squad() -> Path:
    """Baixa a base pública do Kaggle (não exige login) e devolve o caminho do JSON."""
    import kagglehub

    pasta = Path(kagglehub.dataset_download(config.KAGGLE_DATASET))
    return pasta / config.ARQUIVO


def titulo_legivel(titulo: str) -> str:
    return titulo.replace("_", " ")


def carregar_artigos(caminho: Path) -> list[dict]:
    return json.loads(caminho.read_text(encoding="utf-8"))["data"]


def dividir_artigos(artigos: list[dict], n_fora: int, semente: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(semente)
    idx = list(range(len(artigos)))
    rng.shuffle(idx)
    fora = sorted(idx[:n_fora])
    return [a for i, a in enumerate(artigos) if i not in fora], [artigos[i] for i in fora]


def montar_trechos(artigos: list[dict]) -> list[Trecho]:
    trechos = []
    for a in artigos:
        nome = titulo_legivel(a["title"])
        for j, p in enumerate(a["paragraphs"]):
            trechos.append(Trecho(id=f"{a['title']}#{j}", artigo=nome, texto=p["context"].strip()))
    return trechos


def perguntas_de(artigos: list[dict], tipo: str, n: int, semente: int) -> list[Pergunta]:
    todas = []
    for a in artigos:
        for j, p in enumerate(a["paragraphs"]):
            for q in p["qas"]:
                todas.append(
                    Pergunta(
                        id=q["id"],
                        tipo=tipo,
                        pergunta=q["question"].strip(),
                        respostas=sorted({x["text"].strip() for x in q["answers"]}),
                        artigo=titulo_legivel(a["title"]),
                        trecho_ouro=f"{a['title']}#{j}" if tipo == "na_base" else None,
                    )
                )
    rng = random.Random(semente)
    return sorted(rng.sample(todas, min(n, len(todas))), key=lambda q: q.id)


_PALAVRA = re.compile(r"[A-Za-z][A-Za-z\-]{3,}")


def perguntas_de_contagem(trechos: list[Trecho], n: int, semente: int) -> list[Pergunta]:
    """Perguntas de agregação ("em quantos trechos aparece X?"), cuja resposta exige olhar a
    base INTEIRA. Um RAG que entrega 3 trechos não tem como acertar; uma contagem direta tem."""
    freq = Counter()
    for t in trechos:
        freq.update({w.lower() for w in _PALAVRA.findall(t.texto)})
    # termos que aparecem num número intermediário de trechos (nem raros nem onipresentes)
    candidatos = sorted(w for w, c in freq.items() if 8 <= c <= 60 and w.isalpha())
    rng = random.Random(semente)
    escolhidos = sorted(rng.sample(candidatos, min(n, len(candidatos))))
    saida = []
    for w in escolhidos:
        padrao = re.compile(rf"\b{re.escape(w)}\b", re.IGNORECASE)
        n_trechos = sum(1 for t in trechos if padrao.search(t.texto))
        saida.append(
            Pergunta(
                id=f"contagem-{w}",
                tipo="contagem",
                pergunta=f'In how many passages of the collection does the word "{w}" appear?',
                respostas=[str(n_trechos)],
                artigo="(coleção inteira)",
                extra={"termo": w},
            )
        )
    return saida


def contar_trechos(trechos: list[Trecho], termo: str) -> int:
    """A 'consulta estruturada' que resolve a pergunta de contagem sem LLM."""
    padrao = re.compile(rf"\b{re.escape(termo)}\b", re.IGNORECASE)
    return sum(1 for t in trechos if padrao.search(t.texto))


def preparar(caminho: Path | None = None):
    caminho = caminho or baixar_squad()
    artigos = carregar_artigos(caminho)
    na_base, fora = dividir_artigos(artigos, config.N_ARTIGOS_FORA, config.SEMENTE)
    trechos = montar_trechos(na_base)
    perguntas = (
        perguntas_de(na_base, "na_base", config.N_PERGUNTAS_NA_BASE, config.SEMENTE)
        + perguntas_de(fora, "fora_da_base", config.N_PERGUNTAS_FORA, config.SEMENTE)
        + perguntas_de_contagem(trechos, config.N_PERGUNTAS_CONTAGEM, config.SEMENTE)
    )
    resumo = {
        "artigos_total": len(artigos),
        "artigos_na_base": len(na_base),
        "artigos_fora": [titulo_legivel(a["title"]) for a in fora],
        "trechos": len(trechos),
        "perguntas_disponiveis_na_base": sum(len(q["qas"]) for a in na_base for q in a["paragraphs"]),
    }
    return trechos, perguntas, resumo, na_base


def salvar_json(objetos, caminho: Path) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    dados = [asdict(o) if hasattr(o, "__dataclass_fields__") else o for o in objetos]
    caminho.write_text(json.dumps(dados, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
