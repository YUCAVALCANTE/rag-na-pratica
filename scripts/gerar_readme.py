"""Gera o README.md a partir dos resultados do experimento (reports/metricas.json).

Uso: python scripts/gerar_readme.py
"""

from __future__ import annotations

import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
M = json.loads((RAIZ / "reports" / "metricas.json").read_text(encoding="utf-8"))
D = json.loads((RAIZ / "reports" / "resumo_dados.json").read_text(encoding="utf-8"))
T = M["por_tipo"]


def p(v):
    return "—" if v is None else f"{v * 100:.0f}%"


def a(tipo, cond, campo="acerto"):
    return T.get(tipo, {}).get(cond, {}).get(campo)


NOMES = {
    "sem_rag": "Sem RAG",
    "rag_bm25": "RAG · BM25 (palavras)",
    "rag_densa": "RAG · densa (embeddings)",
    "rag_hibrida": "RAG · híbrida + reranker",
    "rag_portao": "**RAG · híbrida + portão de relevância** ¹",
    "oraculo": "Oráculo (recebe o trecho certo)",
    "consulta": "Consulta estruturada (sem LLM)",
}
ORDEM = ["sem_rag", "rag_bm25", "rag_densa", "rag_hibrida", "rag_portao", "oraculo", "consulta"]
n_base = D["perguntas_usadas"]["na_base"]
n_fora = D["perguntas_usadas"]["fora_da_base"]
n_cont = D["perguntas_usadas"]["contagem"]
custo = M["custo"]
mult = custo["rag_hibrida"]["tokens_entrada"] / custo["sem_rag"]["tokens_entrada"]
dec = M["decomposicao"]["rag_hibrida"]
PT = M["portao"]["teste"]
b = M["busca"]

linhas = []
for c in ORDEM:
    na, fo, co = a("na_base", c), a("fora_da_base", c), a("contagem", c)
    tk = custo.get(c, {}).get("tokens_entrada")
    linhas.append(f"| {NOMES[c]} | {p(na)} | {p(fo)} | {p(co)} | {'—' if tk is None else f'{tk:.0f}'} |")
tabela = "\n".join(linhas)

texto = f"""# RAG na prática

[![CI](https://github.com/YUCAVALCANTE/rag-na-pratica/actions/workflows/ci.yml/badge.svg)](https://github.com/YUCAVALCANTE/rag-na-pratica/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Kaggle](https://img.shields.io/badge/dados-Kaggle%20SQuAD-20BEFF?logo=kaggle&logoColor=white)

**O que muda quando o modelo pode consultar os documentos antes de responder?** Um projeto explicativo e prático: o que é RAG, passo a passo, e um experimento em que as mesmas perguntas são respondidas **com e sem RAG**, para mostrar quando a recuperação ajuda, quando atrapalha e quanto custa.

**[Abrir a demo interativa](https://yucavalcante.com/rag-na-pratica/)**: o passo a passo com um exemplo real, um explorador com todas as perguntas do experimento e uma busca BM25 rodando no seu navegador.

## Resumo

Mesmo modelo de linguagem (Qwen2.5-0.5B-Instruct, rodando localmente), mesmas perguntas, cinco formas de responder:

| Condição | Pergunta coberta pela base ({n_base}) | Pergunta fora da base ({n_fora}) | Contagem ({n_cont}) | Tokens de entrada |
|---|---|---|---|---|
{tabela}

*Acerto: na base, F1 ≥ 0,5 com a resposta de referência; fora da base, reconhecer que a informação não está disponível; contagem, o número exato.*
*¹ Portão de relevância: o limiar foi escolhido em metade das perguntas e os números são da outra metade ({PT["na_base"]["n"]} + {PT["fora_da_base"]["n"]} + {PT["contagem"]["n"]} perguntas). Nessa mesma metade, o RAG híbrido sem portão acerta {p(PT["na_base"]["rag_hibrida"])} na base e {p(PT["fora_da_base"]["rag_hibrida"])} fora dela.*

1. **Quando a resposta está nos documentos, o RAG transforma o modelo.** Sem RAG ele acerta {p(a("na_base", "sem_rag"))}; com RAG híbrido, {p(a("na_base", "rag_hibrida"))}. O modelo não sabe esses detalhes de memória e, sem documentos, inventa com confiança (ex.: "Mike Meltzer" no lugar de Roger Goodell, comissário da NFL).
2. **RAG sozinho não impede o modelo de inventar.** Nas perguntas que a base não cobre, mesmo com a instrução "se não estiver nos documentos, diga", o modelo recusou só {p(a("fora_da_base", "rag_hibrida"))} das vezes, igual a sem RAG ({p(a("fora_da_base", "sem_rag"))}): ele tira uma resposta de trechos sobre outro assunto, agora "com fonte". A correção é o **sistema** decidir: um **portão de relevância** (se a nota do reranker para o melhor trecho é baixa, responde "não encontrei" sem chamar o modelo) subiu a recusa correta para {p(PT["fora_da_base"]["rag_portao"])}, ao custo de {p(PT["na_base"]["rag_hibrida"] - PT["na_base"]["rag_portao"])} de acerto nas perguntas da base.
3. **Para contar, RAG é a ferramenta errada.** "Em quantos trechos aparece a palavra X?" exige olhar a base inteira, e o RAG entrega 3 trechos: acertou {p(a("contagem", "rag_hibrida"))}. Uma consulta direta acerta {p(a("contagem", "consulta"))}.
4. **A busca não é mais o gargalo; a leitura é.** A busca híbrida coloca o trecho certo entre os 3 primeiros em {p(b["hibrida"]["recall@3"])} das {b["hibrida"]["n"]:,} perguntas da base. Nos erros, a busca falhou em {p(dec["nao_achou_e_errou"])} das perguntas, e o modelo leu errado o trecho certo em {p(dec["achou_e_errou"])}. Mesmo recebendo o trecho certo (oráculo), o modelo de 0,5B acerta {p(a("na_base", "oraculo"))}: o próximo ganho vem de um modelo maior, não de outra busca.
5. **RAG custa.** Cada pergunta passa a carregar os trechos: {mult:.0f}× mais tokens de entrada ({custo["rag_hibrida"]["tokens_entrada"]:.0f} contra {custo["sem_rag"]["tokens_entrada"]:.0f}).

---

## 1. O que é RAG, passo a passo

RAG (*Retrieval-Augmented Generation*) é **buscar** os trechos relevantes numa base de documentos e **entregá-los ao modelo junto com a pergunta**, para que ele responda com base neles e não só na memória do treino.

```mermaid
flowchart LR
    P[Pergunta] --> B1[BM25<br/>palavras em comum]
    P --> B2[Busca densa<br/>embeddings]
    B1 --> F[Fusão RRF]
    B2 --> F
    F --> R[Reranker<br/>cross-encoder]
    R --> K[3 trechos]
    K --> PR[Prompt:<br/>documentos + pergunta]
    P --> PR
    PR --> L[LLM]
    L --> A[Resposta + fonte]
```

Um exemplo real do experimento:

| Etapa | O que acontece |
|---|---|
| Pergunta | *Who was the NFL Commissioner in early 2012?* |
| Sem RAG | O modelo responde de memória: **"Mike Meltzer"** ❌ |
| Recuperação | BM25 e embeddings comparam a pergunta com os {D["trechos"]:,} trechos; os candidatos são fundidos e reordenados por um reranker. O trecho sobre Roger Goodell vem em 1º. |
| Aumento | O prompt leva os 3 trechos e a instrução: responda só com o que está nos documentos, ou escreva `NOT IN DOCUMENTS`. |
| Geração | **"Roger Goodell"** ✅, fonte: trecho [1] |

### As peças

* **Trechos (chunks).** Cada parágrafo da Wikipédia é um trecho ({D["trechos"]:,} de {D["artigos_na_base"]} artigos). Parágrafos já são unidades de sentido; em documentos longos, dividir bem é metade do trabalho.
* **BM25.** Busca por palavras em comum, ponderadas pela raridade. Rápida, explicável e ótima para nomes, siglas e números.
* **Busca densa.** Pergunta e trechos viram vetores (`multilingual-e5-small`); vence o mais próximo. Pega sinônimos e paráfrases que o BM25 perde.
* **Fusão RRF.** Soma 1/(60 + posição) de cada lista. Combina as duas buscas sem precisar calibrar escalas.
* **Reranker.** Um *cross-encoder* (`ms-marco-MiniLM-L-6-v2`) lê pergunta e trecho juntos e reordena os 20 melhores. Mais caro e mais preciso, por isso só nos candidatos.
* **Prompt e fonte.** O modelo responde com poucas palavras copiadas dos documentos. A fonte [n] é calculada depois, procurando a resposta nos trechos: mais confiável do que pedir ao modelo (ver a seção 5).

## 2. A base e o experimento

* **Base:** [Stanford Question Answering Dataset (SQuAD v1.1)](https://www.kaggle.com/datasets/stanfordu/stanford-question-answering-dataset), conjunto de validação, baixado do Kaggle (`kagglehub`, sem login): {D["artigos_total"]} artigos da Wikipédia, com perguntas e respostas de referência escritas por pessoas.
* **Base de documentos:** {D["artigos_na_base"]} artigos ({D["trechos"]:,} trechos). Os outros {len(D["artigos_fora"])} artigos ficaram **fora** de propósito ({", ".join(D["artigos_fora"])}): as perguntas sobre eles simulam o usuário perguntando algo que os documentos não cobrem.
* **Três tipos de pergunta,** sorteados com semente fixa:
  * **cobertas pela base** ({n_base}): a resposta está em algum trecho;
  * **fora da base** ({n_fora}): o certo é dizer que não sabe;
  * **contagem** ({n_cont}): "em quantos trechos aparece a palavra X?", com a resposta calculada por contagem exata.
* **Cinco condições:** sem RAG, RAG com BM25, densa, híbrida + reranker e o **oráculo** (o trecho certo é entregue). O oráculo separa erro de busca de erro de leitura. Na contagem, entra também uma **consulta estruturada** sem LLM.
* **A busca foi medida à parte** nas {b["hibrida"]["n"]:,} perguntas da base (recall@k), porque não depende do LLM.

## 3. Resultados

<p align="center"><img src="reports/figures/acerto_por_condicao.png" width="100%"></p>

### Fora da base: inventar ou admitir?

<p align="center"><img src="reports/figures/fora_da_base.png" width="70%"></p>

Este foi o resultado que contrariou a expectativa. A instrução "se a resposta não estiver nos documentos, escreva NOT IN DOCUMENTS" não bastou: diante de três trechos sobre outro assunto, o modelo de 0,5B quase sempre extraiu *alguma* resposta deles. É pior do que inventar sem RAG, porque a resposta errada vem acompanhada de uma fonte e parece verificada.

A correção não está no prompt, e sim no sistema. O **portão de relevância** usa a nota que o reranker já calcula: se o melhor trecho tem nota abaixo de um limiar, o sistema responde "não encontrei nos documentos" sem chamar o modelo. O limiar (nota {M["portao"]["limiar"]:.2f} do cross-encoder) foi escolhido na metade das perguntas e avaliado na outra metade:

| Metade de teste | RAG híbrido | RAG híbrido + portão |
|---|---|---|
| Pergunta fora da base (recusar) | {p(PT["fora_da_base"]["rag_hibrida"])} | **{p(PT["fora_da_base"]["rag_portao"])}** |
| Pergunta coberta pela base (acertar) | {p(PT["na_base"]["rag_hibrida"])} | {p(PT["na_base"]["rag_portao"])} |

Algumas perguntas legítimas também são barradas, por isso o limiar é uma escolha de negócio: quanto custa um "não sei" a mais, e quanto custa uma resposta inventada?

### A busca

<p align="center"><img src="reports/figures/busca_recall.png" width="65%"></p>

| Busca | Trecho certo em 1º | Entre os 3 primeiros | Entre os 10 primeiros |
|---|---|---|---|
| BM25 (palavras) | {p(b["bm25"]["recall@1"])} | {p(b["bm25"]["recall@3"])} | {p(b["bm25"]["recall@10"])} |
| Densa (embeddings) | {p(b["densa"]["recall@1"])} | {p(b["densa"]["recall@3"])} | {p(b["densa"]["recall@10"])} |
| **Híbrida (RRF)** | **{p(b["hibrida"]["recall@1"])}** | **{p(b["hibrida"]["recall@3"])}** | **{p(b["hibrida"]["recall@10"])}** |

Nem BM25 nem busca densa vencem sozinhas: cada uma acerta onde a outra erra, e a fusão fica acima das duas. Nesta base (Wikipédia, perguntas com os nomes do texto) o BM25 é forte; em documentos com vocabulário variado, a busca densa ganha peso.

### Onde o RAG erra

<p align="center"><img src="reports/figures/decomposicao_erros.png" width="80%"></p>

Com a busca híbrida, o trecho certo chegou ao modelo em quase todas as perguntas, mas o modelo de 0,5B leu errado em {p(dec["achou_e_errou"])} delas. É o mesmo teto que o oráculo mostra. Antes de trocar a busca, meça onde está o erro.

### Custo

<p align="center"><img src="reports/figures/custo.png" width="100%"></p>

## 4. Quando usar e quando não usar RAG

**Use RAG quando**

* **a resposta está nos seus documentos, e não na memória do modelo:** detalhes específicos, dados internos, informação recente. Aqui: de {p(a("na_base", "sem_rag"))} para {p(a("na_base", "rag_hibrida"))} de acerto;
* **inventar é pior do que dizer "não sei"**, desde que o sistema tenha um portão de relevância: com ele, recusou corretamente {p(PT["fora_da_base"]["rag_portao"])} das perguntas fora da base (sem portão, {p(PT["fora_da_base"]["rag_hibrida"])});
* **você precisa mostrar a fonte:** cada resposta aponta o trecho de onde veio.

**Não use RAG quando**

* **a pergunta exige olhar a base inteira** (contar, somar, ranquear): RAG acertou {p(a("contagem", "rag_hibrida"))}, a consulta direta {p(a("contagem", "consulta"))}. Use SQL, uma planilha, ou um agente que gera a consulta;
* **o modelo já sabe ou a tarefa é de raciocínio** (conhecimento geral, escrever, resumir um texto já colado): buscar trechos só soma custo e ruído;
* **tudo cabe no contexto:** com poucos documentos curtos, colar o texto inteiro pode ser mais simples que montar busca, índice e reranker;
* **o custo não compensa:** aqui, {mult:.0f}× mais tokens por pergunta.

**Roteiro de decisão**

1. A resposta depende de informação específica, privada ou recente? Se não, um modelo sem RAG pode bastar.
2. A pergunta pede agregação? Se sim, consulta estruturada.
3. Cabe tudo no contexto? Se sim, talvez nem precise de busca.
4. Se chegou aqui: monte o RAG e **meça a busca primeiro** (recall@k), depois a resposta (acerto, recusa correta, fonte) e o custo.

## 5. Lições de engenharia

* **O formato do prompt pesa muito em modelos pequenos.** A primeira versão pedia "responda e cite, como: Paris [2]". O modelo de 0,5B passou a responder "Paris [2]" para perguntas sobre a NFL. Tirar o exemplo e calcular a fonte depois subiu o acerto com RAG de 42% para 64% num teste com 50 perguntas.
* **Não confie no modelo para dizer "não sei".** Um modelo pequeno com trechos irrelevantes no prompt quase nunca recusa. Quem decide se há evidência suficiente é o sistema (portão de relevância), não a instrução.
* **Calcule a fonte, não peça.** Procurar a resposta nos trechos é verificável; pedir ao modelo para numerar a fonte é mais um ponto de falha.
* **Meça a busca separada da geração.** O recall@k mostrou que a busca já entrega o trecho certo; o oráculo mostrou que o limite é a leitura do modelo.
* **Hardware pequeno é um requisito, não um detalhe.** Tudo roda numa GPU de 2 GB: busca na CPU, modelo de linguagem na GPU, e perguntas com prompt longo demais caem automaticamente para a CPU.

## 6. Limitações

* **Modelo pequeno de propósito.** Com 0,5B de parâmetros, o efeito do RAG fica nítido, mas os números absolutos de acerto não representam modelos grandes, que leem melhor e sabem mais de memória.
* **Base em inglês e "limpa".** A SQuAD tem perguntas escritas a partir dos próprios parágrafos, o que favorece a busca por palavras. Documentos reais (PDFs, tabelas, jargão interno) exigem mais trabalho de divisão e limpeza.
* **Amostra pequena.** {n_base} + {n_fora} + {n_cont} perguntas por condição dão uma margem de erro de alguns pontos percentuais. A busca foi medida em todas as {b["hibrida"]["n"]:,} perguntas.
* **"Fora da base" simulado.** Os artigos excluídos são da mesma Wikipédia; o modelo pode conhecer parte do assunto de memória.
* **Portão ajustado em poucas perguntas.** O limiar saiu de metade da amostra; em produção, ele deve ser recalibrado com perguntas reais dos usuários e revisado quando os documentos mudarem.
* **Métrica automática.** F1 ≥ 0,5 aceita respostas parciais e rejeita paráfrases corretas. As respostas completas estão em `reports/respostas.jsonl` e no explorador da demo.

## 7. Como reproduzir

```bash
git clone https://github.com/YUCAVALCANTE/rag-na-pratica && cd rag-na-pratica
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -e ".[experimento,dev]"

python -m ragpratica.experimento   # baixa a SQuAD do Kaggle, indexa, roda as 5 condições (retoma se interromper)
python -m ragpratica.portao        # portão de relevância
python -m ragpratica.analise       # métricas, gráficos e dados da demo
python scripts/gerar_readme.py     # este README
pytest -q
```

GPU é opcional (o modelo de 0,5B roda na CPU, mais devagar). Variáveis `RAG_LLM`, `RAG_EMBEDDING` e `RAG_RERANKER` trocam os modelos.

## Estrutura

```
src/ragpratica/
├── dados.py        # SQuAD do Kaggle, trechos, perguntas (na base, fora, contagem)
├── busca.py        # BM25, densa (e5), fusão RRF, reranker (cross-encoder)
├── gerar.py        # prompts com e sem RAG, LLM local, fonte por atribuição
├── avaliar.py      # EM/F1 da SQuAD, recusa, recall@k, regras de acerto
├── experimento.py  # as 5 condições, retomável
├── portao.py       # portão de relevância (limiar escolhido numa metade, avaliado na outra)
└── analise.py      # métricas, gráficos e dados da demo
docs/               # demo estática (GitHub Pages): passo a passo, explorador, resultados, quando usar
tests/              # métricas, fusão, BM25, contagem, prompt, fonte
```

---

Parte da série **IA sem mágica** · Autor: **Yury Cavalcante** · [Portfólio](https://yucavalcante.com) · [LinkedIn](https://www.linkedin.com/in/yucavalcante/) · Dados: SQuAD (CC BY-SA 4.0), via Kaggle.
"""
(RAIZ / "README.md").write_text(texto, encoding="utf-8", newline="\n")
print("README.md gerado")
