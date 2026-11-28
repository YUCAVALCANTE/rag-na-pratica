"""Experimento principal: as mesmas perguntas com e sem RAG, em cinco condições.

Condições
---------
sem_rag          o modelo responde só com o que "lembra" do treino
rag_bm25         recebe os 3 trechos mais parecidos por palavra-chave
rag_densa        recebe os 3 trechos mais parecidos por significado (embeddings)
rag_hibrida      BM25 + densa combinados (RRF) e reordenados por um cross-encoder
oraculo          recebe o trecho certo (o teto: separa erro de busca de erro de leitura)
consulta         (só contagem) uma contagem direta na base, sem modelo de linguagem

Os resultados são gravados linha a linha em `reports/respostas.jsonl`, então uma execução
interrompida continua de onde parou.
"""

from __future__ import annotations

import json
import time

import numpy as np

from ragpratica import config
from ragpratica.avaliar import avaliar_resposta, metricas_busca
from ragpratica.busca import Recuperador, fusao_rrf
from ragpratica.dados import contar_trechos, preparar, salvar_json
from ragpratica.gerar import Gerador

SAIDA = config.REPORTS / "respostas.jsonl"
CONDICOES_LLM = {"sem_rag": None, "rag_bm25": "bm25", "rag_densa": "densa", "rag_hibrida": "hibrida_rerank"}


def avaliar_busca_completa(rec: Recuperador, na_base: list[dict]) -> dict:
    """Qualidade da busca em TODAS as perguntas da base (sem LLM, é barato)."""
    ids = {t.id: i for i, t in enumerate(rec.trechos)}
    perguntas = [(q["question"], f"{a['title']}#{j}") for a in na_base for j, p in enumerate(a["paragraphs"]) for q in p["qas"]]
    vetores = rec.densa.codificar([p for p, _ in perguntas])
    acum: dict[str, list[dict]] = {"bm25": [], "densa": [], "hibrida": []}
    for (texto, ouro), v in zip(perguntas, vetores):
        bm = rec.bm25.buscar(texto, 20)
        de = rec.densa.buscar_vetor(v, 20)
        hi = [i for i, _ in fusao_rrf([bm, de], 20)]
        for nome, ranking in (("bm25", [i for i, _ in bm]), ("densa", [i for i, _ in de]), ("hibrida", hi)):
            acum[nome].append(metricas_busca(ranking, ids[ouro]))
    return {nome: {k: float(np.mean([m[k] for m in ms])) for k in ms[0]} | {"n": len(ms)} for nome, ms in acum.items()}


def main() -> None:
    t0 = time.time()
    trechos, perguntas, resumo, na_base = preparar()
    # As perguntas da base vêm em ordem de id (um hash), o que equivale a uma ordem aleatória:
    # usar as primeiras LIMITE_NA_BASE mantém a amostra aleatória e reduz o tempo de execução.
    dentro = [q for q in perguntas if q.tipo == "na_base"][: config.LIMITE_NA_BASE]
    perguntas = dentro + [q for q in perguntas if q.tipo != "na_base"]
    resumo["perguntas_usadas"] = {t: sum(q.tipo == t for q in perguntas) for t in ("na_base", "fora_da_base", "contagem")}
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    (config.REPORTS / "resumo_dados.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    salvar_json(trechos, config.DADOS / "trechos.json")
    salvar_json(perguntas, config.DADOS / "perguntas.json")
    print(f"{resumo['trechos']} trechos de {resumo['artigos_na_base']} artigos; {len(perguntas)} perguntas", flush=True)

    rec = Recuperador(trechos, dispositivo="cpu")
    print(f"índices prontos em {time.time() - t0:.0f}s", flush=True)

    busca_path = config.REPORTS / "busca_completa.json"
    if not busca_path.exists():
        busca = avaliar_busca_completa(rec, na_base)
        busca_path.write_text(json.dumps(busca, indent=2), encoding="utf-8")
        print("busca completa:", {k: round(v["recall@3"], 3) for k, v in busca.items()}, flush=True)

    feitos = set()
    if SAIDA.exists():
        for linha in SAIDA.read_text(encoding="utf-8").splitlines():
            r = json.loads(linha)
            feitos.add((r["id"], r["condicao"]))

    ger = Gerador(dispositivo="cuda" if __import__("torch").cuda.is_available() else "cpu")
    ids = {t.id: i for i, t in enumerate(trechos)}
    with SAIDA.open("a", encoding="utf-8") as f:
        for n, q in enumerate(perguntas, start=1):
            qd = q.__dict__
            rec_q = rec.todas(q.pergunta)
            ouro = ids.get(q.trecho_ouro) if q.trecho_ouro else None
            condicoes = dict(CONDICOES_LLM)
            if ouro is not None:
                condicoes["oraculo"] = "oraculo"
            for cond, fonte in condicoes.items():
                if (q.id, cond) in feitos:
                    continue
                if fonte is None:
                    idx = None
                elif fonte == "oraculo":
                    idx = [ouro]
                else:
                    idx = [i for i, _ in rec_q[fonte]]
                ctx = None if idx is None else [trechos[i] for i in idx]
                g = ger.responder(q.pergunta, ctx)
                linha = {
                    "id": q.id,
                    "tipo": q.tipo,
                    "condicao": cond,
                    "pergunta": q.pergunta,
                    "respostas": q.respostas,
                    "artigo": q.artigo,
                    "trechos": [trechos[i].id for i in idx] if idx else [],
                    "ouro_recuperado": (ouro in idx) if (idx and ouro is not None) else None,
                    **g,
                    **avaliar_resposta(qd, g["resposta"]),
                }
                f.write(json.dumps(linha, ensure_ascii=False) + "\n")
            if q.tipo == "contagem" and (q.id, "consulta") not in feitos:
                n_real = contar_trechos(trechos, q.extra["termo"])
                linha = {
                    "id": q.id,
                    "tipo": q.tipo,
                    "condicao": "consulta",
                    "pergunta": q.pergunta,
                    "respostas": q.respostas,
                    "artigo": q.artigo,
                    "trechos": [],
                    "ouro_recuperado": None,
                    "resposta": str(n_real),
                    "tokens_entrada": 0,
                    "tokens_saida": 0,
                    "segundos": 0.0,
                    **avaliar_resposta(qd, str(n_real)),
                }
                f.write(json.dumps(linha, ensure_ascii=False) + "\n")
            f.flush()
            if n % 20 == 0:
                print(f"{n}/{len(perguntas)} perguntas · {time.time() - t0:.0f}s", flush=True)
    (config.REPORTS / "resumo_dados.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"fim em {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
