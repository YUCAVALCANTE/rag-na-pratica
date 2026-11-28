"""Resume o experimento: métricas, gráficos do README e dados da demo (docs/dados)."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from ragpratica import config

NOMES = {
    "sem_rag": "Sem RAG",
    "rag_bm25": "RAG · BM25",
    "rag_densa": "RAG · densa",
    "rag_hibrida": "RAG · híbrida + reranker",
    "rag_portao": "RAG · híbrida + portão",
    "oraculo": "Oráculo (trecho certo)",
    "consulta": "Consulta estruturada",
}
TIPOS = {"na_base": "Pergunta coberta pela base", "fora_da_base": "Pergunta fora da base", "contagem": "Pergunta de contagem"}
ORDEM = ["sem_rag", "rag_bm25", "rag_densa", "rag_hibrida", "rag_portao", "oraculo", "consulta"]

AZUL, LARANJA, VERDE, CINZA, ROXO, VERMELHO = "#007aff", "#ff9500", "#34c759", "#8e8e93", "#af52de", "#ff3b30"
CORES = {
    "sem_rag": CINZA,
    "rag_bm25": "#5ac8fa",
    "rag_densa": ROXO,
    "rag_hibrida": AZUL,
    "rag_portao": "#5856d6",
    "oraculo": VERDE,
    "consulta": LARANJA,
}
TINTA, TINTA2, GRADE, FUNDO = "#000000", "#6c6c70", "#e5e5ea", "#ffffff"

plt.rcParams.update(
    {
        "figure.facecolor": FUNDO,
        "axes.facecolor": FUNDO,
        "savefig.facecolor": FUNDO,
        "font.family": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.edgecolor": GRADE,
        "axes.labelcolor": TINTA2,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRADE,
        "grid.linewidth": 0.7,
        "xtick.color": TINTA2,
        "ytick.color": TINTA2,
        "legend.frameon": False,
    }
)


def carregar() -> pd.DataFrame:
    linhas = [json.loads(x) for x in (config.REPORTS / "respostas.jsonl").read_text(encoding="utf-8").splitlines()]
    portao = config.REPORTS / "portao.jsonl"
    if portao.exists():
        # Só a metade de TESTE: o limiar do portão foi escolhido na outra metade.
        linhas += [r for r in map(json.loads, portao.read_text(encoding="utf-8").splitlines()) if r["metade"] == "teste"]
    return pd.DataFrame(linhas)


def salvar(fig, nome: str) -> None:
    config.FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURAS / nome, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {nome}")


def resumo(df: pd.DataFrame) -> dict:
    out: dict = {"por_tipo": {}, "custo": {}, "decomposicao": {}}
    for tipo, d in df.groupby("tipo"):
        out["por_tipo"][tipo] = {
            c: {
                "acerto": float(g["acerto"].mean()),
                "recusou": float(g["recusou"].mean()),
                "f1": float(g["f1"].dropna().mean()) if g["f1"].notna().any() else None,
                "n": int(len(g)),
            }
            for c, g in d.groupby("condicao")
        }
    llm = df[~df["condicao"].isin(["consulta", "rag_portao"])]
    for c, g in llm.groupby("condicao"):
        out["custo"][c] = {"tokens_entrada": float(g["tokens_entrada"].mean()), "segundos": float(g["segundos"].mean())}
    nb = df[(df["tipo"] == "na_base") & (df["condicao"].isin(["rag_bm25", "rag_densa", "rag_hibrida"]))]
    for c, g in nb.groupby("condicao"):
        rec = g["ouro_recuperado"].astype(bool)
        ac = g["acerto"].astype(bool)
        out["decomposicao"][c] = {
            "achou_e_acertou": float((rec & ac).mean()),
            "achou_e_errou": float((rec & ~ac).mean()),
            "nao_achou_e_acertou": float((~rec & ac).mean()),
            "nao_achou_e_errou": float((~rec & ~ac).mean()),
        }
    busca = config.REPORTS / "busca_completa.json"
    if busca.exists():
        out["busca"] = json.loads(busca.read_text(encoding="utf-8"))
    portao = config.REPORTS / "portao.json"
    if portao.exists():
        out["portao"] = json.loads(portao.read_text(encoding="utf-8"))
    return out


def fig_acerto(r: dict) -> None:
    tipos = ["na_base", "fora_da_base", "contagem"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, tipo in zip(axs, tipos):
        d = r["por_tipo"].get(tipo, {})
        # Mesma lista de condições em todos os painéis (posições fixas); "n/a" onde não se aplica.
        for pos, c in enumerate(ORDEM[::-1]):
            if c in d:
                v = d[c]["acerto"]
                ax.barh(pos, v, color=CORES[c], height=0.62)
                ax.text(min(v + 0.02, 0.9), pos, f"{v:.0%}", va="center", fontsize=9, color=TINTA)
            else:
                ax.text(0.02, pos, "não se aplica", va="center", fontsize=8, color=TINTA2)
        ax.set_yticks(range(len(ORDEM)), [NOMES[c] for c in ORDEM[::-1]])
        ax.set_xlim(0, 1.08)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(TIPOS[tipo])
        ax.grid(axis="y", visible=False)
    axs[0].set_xlabel("Acertos")
    fig.suptitle("Mesmas perguntas, mesmo modelo: com e sem RAG", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    salvar(fig, "acerto_por_condicao.png")


def fig_alucinacao(df: pd.DataFrame) -> None:
    fora = df[df["tipo"] == "fora_da_base"]
    conds = [c for c in ORDEM if c in set(fora["condicao"])]
    rec = [fora[fora["condicao"] == c]["recusou"].mean() for c in conds]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    nomes = [NOMES[c] for c in conds][::-1]
    ax.barh(nomes, rec[::-1], color=VERDE, height=0.6, label="Disse que não sabe (correto)")
    ax.barh(nomes, [1 - x for x in rec[::-1]], left=rec[::-1], color=VERMELHO, height=0.6, label="Inventou uma resposta")
    for i, v in enumerate(rec[::-1]):
        ax.text(v / 2, i, f"{v:.0%}", va="center", ha="center", color="white", fontsize=9, fontweight="bold")
        ax.text(v + (1 - v) / 2, i, f"{1 - v:.0%}", va="center", ha="center", color="white", fontsize=9, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title("Pergunta sobre algo que não está nos documentos")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2)
    ax.grid(axis="y", visible=False)
    salvar(fig, "fora_da_base.png")


def fig_busca(r: dict) -> None:
    if "busca" not in r:
        return
    ks = [1, 3, 5, 10, 20]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for nome, cor, rot in (
        ("bm25", "#5ac8fa", "BM25 (palavras)"),
        ("densa", ROXO, "Densa (embeddings)"),
        ("hibrida", AZUL, "Híbrida (RRF)"),
    ):
        ys = [r["busca"][nome][f"recall@{k}"] for k in ks]
        ax.plot(ks, ys, marker="o", color=cor, lw=2, label=rot)
        ax.annotate(
            f"{ys[1]:.0%}",
            (3, ys[1]),
            xytext=(6, -10 if nome == "bm25" else 4),
            textcoords="offset points",
            fontsize=8,
            color=cor,
        )
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("k (quantos trechos a busca devolve)")
    ax.set_ylabel("Trecho certo entre os k primeiros")
    ax.set_title(f"Qualidade da busca em {r['busca']['bm25']['n']:,} perguntas".replace(",", "."))
    ax.legend(loc="lower right")
    salvar(fig, "busca_recall.png")


def fig_custo(r: dict) -> None:
    conds = [c for c in ORDEM if c in r["custo"]]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, chave, titulo, fmt in (
        (axs[0], "tokens_entrada", "Tokens de entrada por pergunta", "{:.0f}"),
        (axs[1], "segundos", "Tempo de geração por pergunta (s)", "{:.2f}"),
    ):
        vals = [r["custo"][c][chave] for c in conds]
        ax.barh([NOMES[c] for c in conds][::-1], vals[::-1], color=[CORES[c] for c in conds][::-1], height=0.6)
        for i, v in enumerate(vals[::-1]):
            ax.text(v * 1.01, i, " " + fmt.format(v).replace(".", ","), va="center", fontsize=9)
        ax.set_title(titulo)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.2)
    fig.tight_layout()
    salvar(fig, "custo.png")


def fig_decomposicao(r: dict) -> None:
    conds = [c for c in ["rag_bm25", "rag_densa", "rag_hibrida"] if c in r["decomposicao"]]
    partes = [
        ("achou_e_acertou", "Achou o trecho e acertou", VERDE),
        ("achou_e_errou", "Achou o trecho, mas leu errado", LARANJA),
        ("nao_achou_e_errou", "Não achou o trecho e errou", VERMELHO),
        ("nao_achou_e_acertou", "Não achou o trecho, mas acertou", CINZA),
    ]
    fig, ax = plt.subplots(figsize=(9, 2.8))
    esquerda = np.zeros(len(conds))
    for chave, rot, cor in partes:
        v = np.array([r["decomposicao"][c][chave] for c in conds])
        ax.barh([NOMES[c] for c in conds], v, left=esquerda, color=cor, height=0.6, label=rot)
        for i, (x, ini) in enumerate(zip(v, esquerda)):
            if x >= 0.06:
                ax.text(ini + x / 2, i, f"{x:.0%}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        esquerda += v
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title("Onde o RAG erra: na busca ou na leitura?")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.55), ncol=2)
    ax.grid(axis="y", visible=False)
    salvar(fig, "decomposicao_erros.png")


def exportar_demo(df: pd.DataFrame, r: dict) -> None:
    config.DOCS_DADOS.mkdir(parents=True, exist_ok=True)
    trechos = json.loads((config.DADOS / "trechos.json").read_text(encoding="utf-8"))
    exemplos = {}
    for (qid, tipo), g in df.groupby(["id", "tipo"]):
        base = g.iloc[0]
        exemplos[qid] = {
            "id": qid,
            "tipo": tipo,
            "pergunta": base["pergunta"],
            "respostas": base["respostas"],
            "artigo": base["artigo"],
            "condicoes": {
                row["condicao"]: {
                    "resposta": row["resposta"],
                    "acerto": bool(row["acerto"]),
                    "recusou": bool(row["recusou"]),
                    "trechos": row["trechos"],
                    "citacao": None if pd.isna(row.get("citacao")) else int(row.get("citacao")),
                    "tokens": int(row["tokens_entrada"]),
                    "ouro": None
                    if row["ouro_recuperado"] is None or pd.isna(row["ouro_recuperado"])
                    else bool(row["ouro_recuperado"]),
                }
                for _, row in g.iterrows()
            },
        }
    perguntas = json.loads((config.DADOS / "perguntas.json").read_text(encoding="utf-8"))
    ouros = {p["id"]: p["trecho_ouro"] for p in perguntas}
    for qid, e in exemplos.items():
        e["trecho_ouro"] = ouros.get(qid)
    escrever = lambda nome, obj: (config.DOCS_DADOS / nome).write_text(  # noqa: E731
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8"
    )
    escrever("exemplos.json", sorted(exemplos.values(), key=lambda e: (e["tipo"], e["id"])))
    escrever("trechos.json", trechos)
    escrever("metricas.json", r | {"dados": json.loads((config.REPORTS / "resumo_dados.json").read_text(encoding="utf-8"))})
    print(f"[demo] {len(exemplos)} perguntas, {len(trechos)} trechos")


def limpar_nan(obj):
    if isinstance(obj, dict):
        return {k: limpar_nan(v) for k, v in obj.items()}
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


def main() -> None:
    df = carregar()
    r = limpar_nan(resumo(df))
    (config.REPORTS / "metricas.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    fig_acerto(r)
    fig_alucinacao(df)
    fig_busca(r)
    fig_custo(r)
    fig_decomposicao(r)
    exportar_demo(df, r)
    for tipo, d in r["por_tipo"].items():
        print(tipo, {c: f"{v['acerto']:.0%}" for c, v in d.items()})


if __name__ == "__main__":
    main()
