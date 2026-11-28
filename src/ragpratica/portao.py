"""Portão de relevância: o SISTEMA decide quando não há trecho relevante, em vez de confiar
que o modelo vai dizer "não sei".

Achado do experimento: com trechos irrelevantes no prompt, o modelo pequeno quase nunca recusa;
ele extrai uma resposta do texto que recebeu. A correção testada aqui é simples: se a nota do
reranker para o melhor trecho for baixa, o sistema responde "não encontrei nos documentos" sem
chamar o modelo.

O limiar é escolhido numa metade das perguntas (ajuste) e avaliado na outra (teste), para não
escolher o número olhando a resposta.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from ragpratica import config
from ragpratica.avaliar import avaliar_resposta


def metade(qid: str) -> str:
    return "ajuste" if int(hashlib.md5(qid.encode()).hexdigest(), 16) % 2 == 0 else "teste"


def notas_reranker(linhas: list[dict], trechos: dict[str, dict]) -> dict[str, float]:
    """Nota do reranker para o melhor dos 3 trechos que o RAG híbrido entregou."""
    from sentence_transformers import CrossEncoder

    modelo = CrossEncoder(config.MODELO_RERANKER, device="cpu")
    pares, donos = [], []
    for r in linhas:
        for tid in r["trechos"]:
            t = trechos[tid]
            pares.append((r["pergunta"], f"{t['artigo']}. {t['texto']}"))
            donos.append(r["id"])
    notas = modelo.predict(pares, batch_size=32)
    melhor: dict[str, float] = {}
    for qid, n in zip(donos, notas):
        melhor[qid] = max(melhor.get(qid, -1e9), float(n))
    return melhor


def aplicar(linha: dict, nota: float, limiar: float) -> dict:
    if nota < limiar:
        resposta = config.RESPOSTA_SEM_INFO
        nova = {**linha, "resposta": resposta, "citacao": None, "condicao": "rag_portao", "portao": True}
    else:
        nova = {**linha, "condicao": "rag_portao", "portao": False}
    return nova | avaliar_resposta({"tipo": linha["tipo"], "respostas": linha["respostas"]}, nova["resposta"])


def escolher_limiar(linhas: list[dict], notas: dict[str, float]) -> float:
    """Maximiza a média do acerto nas perguntas da base e fora da base (só na metade de ajuste)."""
    candidatos = np.quantile(list(notas.values()), np.linspace(0, 1, 101))
    melhor, melhor_v = candidatos[0], -1.0
    for lim in candidatos:
        por_tipo = {}
        for r in linhas:
            if metade(r["id"]) != "ajuste" or r["tipo"] == "contagem":
                continue
            por_tipo.setdefault(r["tipo"], []).append(aplicar(r, notas[r["id"]], lim)["acerto"])
        v = np.mean([np.mean(x) for x in por_tipo.values()])
        if v > melhor_v:
            melhor, melhor_v = float(lim), v
    return melhor


def main() -> None:
    linhas = [json.loads(x) for x in (config.REPORTS / "respostas.jsonl").read_text(encoding="utf-8").splitlines()]
    hib = [r for r in linhas if r["condicao"] == "rag_hibrida"]
    trechos = {t["id"]: t for t in json.loads((config.DADOS / "trechos.json").read_text(encoding="utf-8"))}
    notas = notas_reranker(hib, trechos)
    limiar = escolher_limiar(hib, notas)
    saida = [aplicar(r, notas[r["id"]], limiar) | {"nota_reranker": notas[r["id"]], "metade": metade(r["id"])} for r in hib]
    (config.REPORTS / "portao.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in saida) + "\n", encoding="utf-8"
    )
    resumo = {"limiar": limiar, "teste": {}, "ajuste": {}}
    for parte in ("ajuste", "teste"):
        for tipo in ("na_base", "fora_da_base", "contagem"):
            sel = [r for r in saida if r["metade"] == parte and r["tipo"] == tipo]
            base = [r for r in hib if metade(r["id"]) == parte and r["tipo"] == tipo]
            resumo[parte][tipo] = {
                "n": len(sel),
                "rag_hibrida": float(np.mean([r["acerto"] for r in base])) if base else None,
                "rag_portao": float(np.mean([r["acerto"] for r in sel])) if sel else None,
            }
    (config.REPORTS / "portao.json").write_text(json.dumps(resumo, indent=2), encoding="utf-8")
    print(json.dumps(resumo, indent=1))


if __name__ == "__main__":
    main()
