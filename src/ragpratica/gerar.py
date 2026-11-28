"""Geração com um modelo de linguagem pequeno e aberto, com e sem os trechos recuperados."""

from __future__ import annotations

import time

from ragpratica import config
from ragpratica.avaliar import normalizar
from ragpratica.dados import Trecho

SISTEMA_SEM_RAG = (
    "You answer questions with a short phrase (a few words), no explanation. "
    f"If you do not know the answer, reply exactly: {config.RESPOSTA_NAO_SEI}"
)

# Sem exemplo de formato: modelos pequenos copiam o exemplo ao pé da letra (a primeira versão
# pedia "Paris [2]" e o modelo respondia "Paris [2]"). A citação é calculada depois (ver `citar`).
SISTEMA_RAG = (
    "Answer the question using ONLY the documents below. Write only the answer: a few words copied "
    f"from the documents, nothing else. If the documents do not contain the answer, write exactly: {config.RESPOSTA_SEM_INFO}"
)


def montar_contexto(trechos: list[Trecho]) -> str:
    return "\n\n".join(f"[{n}] ({t.artigo}) {t.texto}" for n, t in enumerate(trechos, start=1))


def mensagens(pergunta: str, trechos: list[Trecho] | None) -> list[dict]:
    if trechos is None:
        return [{"role": "system", "content": SISTEMA_SEM_RAG}, {"role": "user", "content": pergunta}]
    usuario = f"Documents:\n{montar_contexto(trechos)}\n\nQuestion: {pergunta}\nAnswer:"
    return [{"role": "system", "content": SISTEMA_RAG}, {"role": "user", "content": usuario}]


def citar(resposta: str, trechos: list[Trecho]) -> int | None:
    """Citação por atribuição: o primeiro trecho (1, 2, 3...) que contém a resposta. Em vez de
    confiar no modelo para numerar a fonte, verificamos no texto, que é mais confiável."""
    alvo = normalizar(resposta)
    if not alvo:
        return None
    for n, t in enumerate(trechos, start=1):
        if alvo in normalizar(t.texto):
            return n
    return None


class Gerador:
    def __init__(self, modelo: str = config.MODELO_LLM, dispositivo: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.nome = modelo
        self.modelo_cpu = None
        self.dispositivo = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(modelo)
        dtype = torch.float16 if self.dispositivo == "cuda" else torch.float32
        self.modelo = AutoModelForCausalLM.from_pretrained(modelo, dtype=dtype).to(self.dispositivo).eval()

    def _gerar(self, entrada):
        with self.torch.no_grad():
            return self.modelo.generate(
                **entrada,
                max_new_tokens=config.MAX_TOKENS_RESPOSTA,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
            )

    def responder(self, pergunta: str, trechos: list[Trecho] | None) -> dict:
        prompt = self.tok.apply_chat_template(mensagens(pergunta, trechos), tokenize=False, add_generation_prompt=True)
        entrada = self.tok(prompt, return_tensors="pt").to(self.dispositivo)
        t0 = time.perf_counter()
        try:
            saida = self._gerar(entrada)
        except self.torch.OutOfMemoryError:
            # GPU pequena (2 GB): prompts muito longos não cabem. Essa pergunta roda numa cópia
            # do modelo na CPU (criada uma vez); as demais continuam na GPU.
            self.torch.cuda.empty_cache()
            if getattr(self, "modelo_cpu", None) is None:
                from transformers import AutoModelForCausalLM

                self.modelo_cpu = AutoModelForCausalLM.from_pretrained(self.nome, dtype=self.torch.float32).eval()
            entrada = entrada.to("cpu")
            with self.torch.no_grad():
                saida = self.modelo_cpu.generate(
                    **entrada, max_new_tokens=config.MAX_TOKENS_RESPOSTA, do_sample=False, pad_token_id=self.tok.eos_token_id
                )
        if self.dispositivo == "cuda":
            self.torch.cuda.empty_cache()
        novos = saida[0, entrada["input_ids"].shape[1] :]
        resposta = self.tok.decode(novos, skip_special_tokens=True).strip().split("\n")[0].strip()
        return {
            "resposta": resposta,
            "citacao": citar(resposta, trechos) if trechos else None,
            "tokens_entrada": int(entrada["input_ids"].shape[1]),
            "tokens_saida": int(len(novos)),
            "segundos": time.perf_counter() - t0,
        }
