"""Configuração do experimento: caminhos, tamanhos e modelos."""

from __future__ import annotations

import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
DADOS = RAIZ / "dados"
REPORTS = RAIZ / "reports"
FIGURAS = REPORTS / "figures"
DOCS = RAIZ / "docs"  # demo publicada no GitHub Pages
DOCS_DADOS = DOCS / "dados"

# Base do Kaggle: Stanford Question Answering Dataset (SQuAD v1.1), conjunto de validação.
KAGGLE_DATASET = "stanfordu/stanford-question-answering-dataset"
ARQUIVO = "dev-v1.1.json"

SEMENTE = 42
# Artigos deixados FORA da base de documentos: as perguntas sobre eles simulam
# "o usuário perguntou algo que os documentos não cobrem".
N_ARTIGOS_FORA = 8
N_PERGUNTAS_NA_BASE = 200  # amostra sorteada; o experimento usa as primeiras LIMITE_NA_BASE
LIMITE_NA_BASE = 100
N_PERGUNTAS_FORA = 60
N_PERGUNTAS_CONTAGEM = 16

TOP_K = 3  # trechos entregues ao modelo
CANDIDATOS_RERANK = 20  # trechos que o reranker reordena
RRF_K = 60  # constante da fusão por ranking recíproco

MODELO_EMBEDDING = os.environ.get("RAG_EMBEDDING", "intfloat/multilingual-e5-small")
MODELO_RERANKER = os.environ.get("RAG_RERANKER", "cross-encoder/ms-marco-MiniLM-L-6-v2")
MODELO_LLM = os.environ.get("RAG_LLM", "Qwen/Qwen2.5-0.5B-Instruct")
MAX_TOKENS_RESPOSTA = 24

RESPOSTA_SEM_INFO = "NOT IN DOCUMENTS"
RESPOSTA_NAO_SEI = "I DON'T KNOW"
