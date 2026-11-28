"""Testes da lógica do experimento (sem baixar modelos)."""

import pytest

from ragpratica import avaliar, config
from ragpratica.busca import BuscaBM25, fusao_rrf, tokenizar
from ragpratica.dados import Trecho, contar_trechos, dividir_artigos, perguntas_de_contagem
from ragpratica.gerar import mensagens


def test_normalizacao_squad():
    assert avaliar.normalizar("The  Denver Broncos!") == "denver broncos"
    assert avaliar.exato("Denver Broncos [2]", ["the Denver Broncos"]) == 1.0


def test_f1_parcial_e_citacao_ignorada():
    assert avaliar.f1("Roger Goodell [1]", ["Goodell"]) == pytest.approx(2 * 0.5 * 1 / 1.5)
    assert avaliar.f1("nada a ver", ["Goodell"]) == 0.0


def test_recusa_detectada():
    assert avaliar.recusou("NOT IN DOCUMENTS")
    assert avaliar.recusou("Not IN DOCUMENTS")
    assert avaliar.recusou("I DON'T KNOW")
    assert not avaliar.recusou("Roger Goodell")


def test_regra_de_acerto_por_tipo():
    na_base = {"tipo": "na_base", "respostas": ["Arizona Cardinals"]}
    assert avaliar.avaliar_resposta(na_base, "the Arizona Cardinals [1]")["acerto"] == 1.0
    assert avaliar.avaliar_resposta(na_base, "NOT IN DOCUMENTS")["acerto"] == 0.0
    fora = {"tipo": "fora_da_base", "respostas": ["four years"]}
    assert avaliar.avaliar_resposta(fora, "NOT IN DOCUMENTS")["acerto"] == 1.0
    assert avaliar.avaliar_resposta(fora, "four years")["acerto"] == 0.0  # inventou: não há documento
    contagem = {"tipo": "contagem", "respostas": ["23"]}
    assert avaliar.avaliar_resposta(contagem, "23 passages")["acerto"] == 1.0
    assert avaliar.avaliar_resposta(contagem, "3")["acerto"] == 0.0


def test_metricas_busca():
    m = avaliar.metricas_busca([5, 9, 2], ouro=9, ks=(1, 3))
    assert m == {"recall@1": 0.0, "recall@3": 1.0, "rr": 0.5}
    assert avaliar.metricas_busca([1, 2], ouro=7, ks=(1,))["rr"] == 0.0


def test_rrf_premia_quem_aparece_bem_nas_duas_listas():
    bm25 = [(1, 30.0), (2, 20.0), (3, 10.0)]
    densa = [(4, 0.9), (2, 0.8), (3, 0.7)]
    ordem = [i for i, _ in fusao_rrf([bm25, densa], k=4)]
    assert ordem[0] == 2  # 2º nas duas listas vence quem é 1º numa lista e some (ou cai) na outra
    assert set(ordem) == {1, 2, 3, 4}


def test_bm25_acha_o_trecho_com_os_termos():
    trechos = [
        Trecho("a#0", "Rio", "The Amazon river flows into the Atlantic."),
        Trecho("b#0", "Banco", "The central bank sets interest rates."),
    ]
    b = BuscaBM25(trechos)
    assert b.buscar("Which river flows into the Atlantic?", 1)[0][0] == 0
    assert "the" not in tokenizar("The bank")


def test_contagem_e_a_consulta_estruturada():
    trechos = [
        Trecho(f"x#{i}", "X", t)
        for i, t in enumerate(["Approximately ten.", "approximately twenty", "nothing here", "Approximately-ish"])
    ]
    assert contar_trechos(trechos, "approximately") == 3  # palavra inteira, sem diferenciar maiúsculas


def test_perguntas_de_contagem_tem_resposta_verdadeira():
    textos = [f"word{i % 3} common token alpha{i}" for i in range(40)]
    trechos = [Trecho(f"t#{i}", "T", t) for i, t in enumerate(textos)]
    qs = perguntas_de_contagem(trechos, n=2, semente=1)
    for q in qs:
        assert int(q.respostas[0]) == contar_trechos(trechos, q.extra["termo"])


def test_divisao_de_artigos_deterministica():
    artigos = [{"title": f"A{i}", "paragraphs": []} for i in range(20)]
    a1, f1 = dividir_artigos(artigos, 4, semente=7)
    a2, f2 = dividir_artigos(artigos, 4, semente=7)
    assert [x["title"] for x in f1] == [x["title"] for x in f2]
    assert len(a1) == 16 and not set(x["title"] for x in a1) & set(x["title"] for x in f1)


def test_prompt_com_rag_numera_documentos():
    msgs = mensagens("Q?", [Trecho("a#0", "Rio", "texto um"), Trecho("b#0", "Banco", "texto dois")])
    assert "[1] (Rio) texto um" in msgs[1]["content"] and "[2] (Banco) texto dois" in msgs[1]["content"]
    assert config.RESPOSTA_SEM_INFO in msgs[0]["content"]
    assert "Paris" not in msgs[0]["content"]  # sem exemplo de formato (modelos pequenos o copiam)
    assert len(mensagens("Q?", None)) == 2


def test_citacao_por_atribuicao():
    from ragpratica.gerar import citar

    ctx = [Trecho("a#0", "A", "The game was played in Santa Clara."), Trecho("b#0", "B", "Denver won the title.")]
    assert citar("Denver", ctx) == 2
    assert citar("Santa Clara", ctx) == 1
    assert citar("Paris", ctx) is None


def test_portao_recusa_abaixo_do_limiar():
    from ragpratica import config
    from ragpratica.portao import aplicar, metade

    linha = {"id": "q1", "tipo": "fora_da_base", "respostas": [], "resposta": "Paris", "citacao": 1, "condicao": "rag_hibrida"}
    barrada = aplicar(linha, nota=-5.0, limiar=-1.0)
    assert barrada["resposta"] == config.RESPOSTA_SEM_INFO and barrada["portao"] and barrada["acerto"]
    passou = aplicar(linha, nota=2.0, limiar=-1.0)
    assert passou["resposta"] == "Paris" and not passou["portao"] and not passou["acerto"]
    assert metade("q1") == metade("q1") and metade("q1") in {"ajuste", "teste"}
