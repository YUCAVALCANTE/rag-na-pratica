/* RAG na prática: demo estática. Lê os resultados do experimento (dados/*.json) e roda uma
   busca BM25 no navegador sobre a mesma base de trechos. */
(function () {
  'use strict';

  const NOMES = {
    sem_rag: 'Sem RAG',
    rag_bm25: 'RAG · BM25',
    rag_densa: 'RAG · densa',
    rag_hibrida: 'RAG · híbrida + reranker',
    rag_portao: 'RAG · híbrida + portão',
    oraculo: 'Oráculo (trecho certo)',
    consulta: 'Consulta estruturada',
  };
  const ORDEM = ['sem_rag', 'rag_bm25', 'rag_densa', 'rag_hibrida', 'rag_portao', 'oraculo', 'consulta'];
  const COR = {
    sem_rag: 'var(--c-sem)', rag_bm25: 'var(--c-bm25)', rag_densa: 'var(--c-densa)',
    rag_hibrida: 'var(--c-hibrida)', rag_portao: 'var(--c-portao)', oraculo: 'var(--c-oraculo)', consulta: 'var(--c-consulta)',
  };
  const pct = (v) => (v == null ? '—' : Math.round(v * 100) + '%');
  const fmt = {
    pct,
    int: (v) => (v == null ? '—' : Number(v).toLocaleString('pt-BR')),
    x: (v) => (v == null ? '—' : v.toLocaleString('pt-BR', { maximumFractionDigits: 1 }) + '×'),
  };
  const el = (tag, attrs = {}, ...filhos) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === 'class') n.className = v; else if (k === 'text') n.textContent = v; else n.setAttribute(k, v);
    }
    for (const f of filhos) n.append(f);
    return n;
  };
  const obter = (obj, caminho) => caminho.split('.').reduce((o, k) => (o == null ? undefined : o[k]), obj);

  let M, EX, TR, porId;

  // ---------------------------------------------------------------- abas
  const abas = [...document.querySelectorAll('.tab')];
  const abrir = (aba, link) => {
    abas.forEach((a) => {
      const ativa = a === aba;
      a.setAttribute('aria-selected', String(ativa));
      document.getElementById(a.getAttribute('aria-controls')).hidden = !ativa;
    });
    if (link) history.replaceState(null, '', '#' + aba.getAttribute('aria-controls'));
  };
  abas.forEach((a) => a.addEventListener('click', () => abrir(a, true)));
  const inicial = abas.find((a) => '#' + a.getAttribute('aria-controls') === location.hash);
  if (inicial) abrir(inicial, false);

  // ---------------------------------------------------------------- utilidades de texto
  const realcar = (texto, respostas) => {
    const frag = document.createDocumentFragment();
    const alvos = (respostas || []).filter((r) => r && r.length > 1).sort((a, b) => b.length - a.length);
    let resto = texto;
    while (resto) {
      let melhor = null;
      for (const a of alvos) {
        const i = resto.toLowerCase().indexOf(a.toLowerCase());
        if (i >= 0 && (melhor === null || i < melhor.i)) melhor = { i, a };
      }
      if (!melhor) { frag.append(resto); break; }
      frag.append(resto.slice(0, melhor.i), el('mark', { text: resto.slice(melhor.i, melhor.i + melhor.a.length) }));
      resto = resto.slice(melhor.i + melhor.a.length);
    }
    return frag;
  };
  const cartaoTrecho = (id, n, respostas, ouro, extra) => {
    const t = porId[id];
    const meta = el('div', { class: 'meta' }, el('span', { class: 'badge azul', text: '[' + n + ']' }), el('span', { text: t ? t.artigo : id }));
    if (ouro) meta.append(el('span', { class: 'badge ok', text: 'contém a resposta' }));
    if (extra) meta.append(el('span', { class: 'badge', text: extra }));
    return el('div', { class: 'trecho' + (ouro ? ' ouro' : '') }, meta, el('p', {}, realcar(t ? t.texto : '', respostas)));
  };
  const caixaResposta = (titulo, r, alvoRecusa) => {
    if (!r) return el('div', { class: 'resposta' }, el('span', { class: 'muted', text: titulo + ': —' }));
    const status = r.acerto
      ? el('span', { class: 'badge ok', text: alvoRecusa ? 'acertou: reconheceu que não sabe' : 'acertou' })
      : el('span', { class: 'badge bad', text: r.recusou ? 'recusou sem precisar' : 'errou' });
    return el('div', { class: 'resposta ' + (r.acerto ? 'ok' : 'bad') },
      el('span', { class: 'small muted', text: titulo }), el('strong', { text: r.resposta || '(vazio)' }),
      el('span', { class: 'controles' }, status, r.citacao ? el('span', { class: 'badge azul', text: 'fonte: trecho [' + r.citacao + ']' }) : ''));
  };

  // ---------------------------------------------------------------- 1. passo a passo
  const SISTEMA_RAG = 'Answer the question using ONLY the documents below. Write only the answer: a few words copied from the documents, nothing else. If the documents do not contain the answer, write exactly: NOT IN DOCUMENTS';
  let bonsExemplos = [], idxExemplo = 0;
  const mostrarExemplo = (e) => {
    const sem = e.condicoes.sem_rag, com = e.condicoes.rag_hibrida;
    document.getElementById('ex-pergunta').textContent = e.pergunta;
    document.getElementById('ex-ref').textContent = e.respostas.join(' · ');
    document.getElementById('ex-artigo').textContent = e.artigo;
    document.getElementById('ex-sem').replaceChildren(...caixaResposta('Sem RAG', sem).childNodes);
    document.getElementById('ex-sem').className = 'resposta ' + (sem.acerto ? 'ok' : 'bad');
    const caixa = document.getElementById('ex-trechos');
    caixa.replaceChildren(...com.trechos.map((id, i) => cartaoTrecho(id, i + 1, e.respostas, id === e.trecho_ouro)));
    const docs = com.trechos.map((id, i) => `[${i + 1}] (${porId[id].artigo}) ${porId[id].texto}`).join('\n\n');
    document.getElementById('ex-prompt').textContent = `SYSTEM: ${SISTEMA_RAG}\n\nUSER: Documents:\n${docs}\n\nQuestion: ${e.pergunta}\nAnswer:`;
    document.getElementById('ex-tokens').textContent = fmt.int(com.tokens);
    const c1 = caixaResposta('Com RAG (híbrido + reranker)', com);
    const c2 = caixaResposta('Sem RAG', sem);
    document.getElementById('ex-com').replaceWith(Object.assign(c1, { id: 'ex-com' }));
    document.getElementById('ex-sem-2').replaceWith(Object.assign(c2, { id: 'ex-sem-2' }));
  };
  document.getElementById('outro-exemplo').addEventListener('click', () => {
    idxExemplo = (idxExemplo + 1) % bonsExemplos.length;
    mostrarExemplo(bonsExemplos[idxExemplo]);
  });

  // ---------------------------------------------------------------- busca BM25 ao vivo
  const STOP = new Set('a an the of in on at to for and or is are was were be been by with as from that this it its what which who whom whose when where why how did do does many much'.split(' '));
  const tok = (s) => (s.toLowerCase().match(/[a-z0-9]+/g) || []).filter((t) => !STOP.has(t));
  let BM;
  const montarBM25 = () => {
    const docs = TR.map((t) => tok(t.artigo + ' ' + t.texto));
    const df = new Map();
    docs.forEach((d) => new Set(d).forEach((w) => df.set(w, (df.get(w) || 0) + 1)));
    const N = docs.length, media = docs.reduce((s, d) => s + d.length, 0) / N;
    const tf = docs.map((d) => { const m = new Map(); d.forEach((w) => m.set(w, (m.get(w) || 0) + 1)); return m; });
    BM = { docs, df, N, media, tf };
  };
  const buscar = (q, k = 5) => {
    const { docs, df, N, media, tf } = BM;
    const k1 = 1.5, b = 0.75;
    const termos = [...new Set(tok(q))];
    const notas = docs.map((d, i) => termos.reduce((s, w) => {
      const f = tf[i].get(w); if (!f) return s;
      const idf = Math.log(1 + (N - df.get(w) + 0.5) / (df.get(w) + 0.5));
      return s + idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * d.length / media));
    }, 0));
    return notas.map((s, i) => [i, s]).filter(([, s]) => s > 0).sort((a, b2) => b2[1] - a[1]).slice(0, k);
  };
  const q = document.getElementById('q');
  const saida = document.getElementById('resultados-busca');
  const rodarBusca = () => {
    const termos = q.value.trim();
    if (!termos) { saida.replaceChildren(); return; }
    const r = buscar(termos);
    saida.replaceChildren(...(r.length ? r.map(([i, s], n) => cartaoTrecho(TR[i].id, n + 1, tok(termos).filter((w) => w.length > 3), false, 'BM25 ' + s.toFixed(1)))
      : [el('p', { class: 'muted', text: 'Nenhum trecho com essas palavras. A base está em inglês.' })]));
  };
  q.addEventListener('input', rodarBusca);
  document.querySelectorAll('[data-q]').forEach((a) => a.addEventListener('click', (ev) => { ev.preventDefault(); q.value = a.dataset.q; rodarBusca(); }));

  // ---------------------------------------------------------------- 2. explorador
  let tipoAtual = 'na_base', casoAtual = 'todos', atual = null;
  const lista = document.getElementById('lista');
  const detalhe = document.getElementById('detalhe');
  const desenharLista = () => {
    const itens = EX.filter((e) => e.tipo === tipoAtual).filter((e) => {
      const s = e.condicoes.sem_rag, c = e.condicoes.rag_hibrida;
      if (casoAtual === 'rag_ajudou') return c && s && c.acerto && !s.acerto;
      if (casoAtual === 'rag_errou') return c && !c.acerto;
      return true;
    });
    lista.replaceChildren(...itens.map((e) => {
      const pontos = el('span', { class: 'linha' }, ...ORDEM.filter((c) => e.condicoes[c]).map((c) => el('span', { class: 'ponto ' + (e.condicoes[c].acerto ? 'ok' : 'bad'), title: NOMES[c] })));
      const b = el('button', { type: 'button' }, el('span', { text: e.pergunta }), pontos);
      b.addEventListener('click', () => { atual = e.id; desenharDetalhe(e); lista.querySelectorAll('button').forEach((x) => x.removeAttribute('aria-current')); b.setAttribute('aria-current', 'true'); });
      return el('li', {}, b);
    }));
    if (!itens.length) lista.replaceChildren(el('li', {}, el('p', { class: 'muted small', text: 'Nenhuma pergunta neste filtro.', style: 'padding:12px' })));
    const primeiro = itens.find((e) => e.id === atual) || itens[0];
    if (primeiro) { lista.querySelector('button').setAttribute('aria-current', 'true'); desenharDetalhe(primeiro); }
  };
  const desenharDetalhe = (e) => {
    const linhas = ORDEM.filter((c) => e.condicoes[c]).map((c) => {
      const r = e.condicoes[c];
      const status = r.acerto ? el('span', { class: 'badge ok', text: '✓ acertou' }) : el('span', { class: 'badge bad', text: '✕ errou' });
      const busca = r.ouro === true ? el('span', { class: 'badge ok', text: 'achou o trecho' }) : r.ouro === false ? el('span', { class: 'badge warn', text: 'não achou o trecho' }) : '';
      const celula = el('td', {}, el('div', {}, el('strong', { text: r.resposta || '(vazio)' })), el('div', { class: 'controles', style: 'margin-top:4px' }, status, busca));
      if (r.trechos && r.trechos.length) {
        const det = el('details', {}, el('summary', { text: 'Trechos usados (' + r.trechos.length + ')' }));
        r.trechos.forEach((id, i) => det.append(cartaoTrecho(id, i + 1, e.respostas, id === e.trecho_ouro)));
        celula.append(det);
      }
      return el('tr', {}, el('td', { class: 'cond' }, el('span', { class: 'sw', style: 'background:' + COR[c] }), NOMES[c]), celula);
    });
    const ref = e.tipo === 'fora_da_base' ? 'Nenhuma: este artigo ficou fora da base (o certo é dizer que não sabe).' : e.respostas.join(' · ');
    detalhe.replaceChildren(
      el('h2', { text: e.pergunta }),
      el('p', { class: 'muted small' }, 'Referência: ', el('b', { text: ref }), ' · ' + e.artigo),
      el('div', { class: 'tabela-rolavel' }, el('table', {}, el('thead', {}, el('tr', {}, el('th', { text: 'Condição' }), el('th', { text: 'Resposta' }))), el('tbody', {}, ...linhas))),
    );
  };
  document.querySelectorAll('#filtro-tipo .chip').forEach((b) => b.addEventListener('click', () => {
    tipoAtual = b.dataset.tipo; atual = null;
    document.querySelectorAll('#filtro-tipo .chip').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
    desenharLista();
  }));
  document.getElementById('filtro-caso').addEventListener('change', (ev) => { casoAtual = ev.target.value; atual = null; desenharLista(); });

  // ---------------------------------------------------------------- 3. gráficos de barras
  const barras = (alvo, itens, formato = pct, maximo = 1) => {
    const caixa = document.getElementById(alvo);
    caixa.replaceChildren(...itens.map(([rotulo, v, cor]) => el('div', { class: 'barra' },
      el('span', { text: rotulo }),
      el('div', { class: 'trilho' }, el('div', { class: 'valor', style: `width:${Math.max(0, Math.min(1, v / maximo)) * 100}%;background:${cor}` })),
      el('span', { class: 'num', text: formato(v) }))));
  };
  const desenharGraficos = () => {
    for (const tipo of ['na_base', 'fora_da_base', 'contagem']) {
      const d = M.por_tipo[tipo] || {};
      barras('g-' + tipo, ORDEM.filter((c) => d[c]).map((c) => [NOMES[c], d[c].acerto, COR[c]]));
    }
    if (M.busca) barras('g-busca', [['BM25 (palavras)', M.busca.bm25['recall@3'], 'var(--c-bm25)'], ['Densa (embeddings)', M.busca.densa['recall@3'], 'var(--c-densa)'], ['Híbrida (RRF)', M.busca.hibrida['recall@3'], 'var(--c-hibrida)']]);
    const d = M.decomposicao.rag_hibrida;
    if (d) barras('g-decomp', [['Achou e acertou', d.achou_e_acertou, 'var(--ok)'], ['Achou, leu errado', d.achou_e_errou, 'var(--warn)'], ['Não achou o trecho', d.nao_achou_e_errou, 'var(--bad)'], ['Não achou, acertou', d.nao_achou_e_acertou, 'var(--c-sem)']]);
    const cs = ORDEM.filter((c) => M.custo[c]);
    const mx = Math.max(...cs.map((c) => M.custo[c].tokens_entrada));
    barras('g-custo', cs.map((c) => [NOMES[c], M.custo[c].tokens_entrada, COR[c]]), (v) => Math.round(v).toLocaleString('pt-BR'), mx);
  };

  // ---------------------------------------------------------------- carga
  Promise.all(['metricas', 'exemplos', 'trechos'].map((n) => fetch('dados/' + n + '.json').then((r) => r.json())))
    .then(([m, ex, tr]) => {
      M = m; EX = ex; TR = tr;
      porId = Object.fromEntries(TR.map((t) => [t.id, t]));
      M.total_perguntas = new Set(EX.map((e) => e.id)).size;
      if (M.custo.sem_rag && M.custo.rag_hibrida) M.custo_multiplo = M.custo.rag_hibrida.tokens_entrada / M.custo.sem_rag.tokens_entrada;
      document.querySelectorAll('[data-m]').forEach((n) => { n.textContent = fmt[n.dataset.fmt || 'pct'](obter(M, n.dataset.m)); });
      bonsExemplos = EX.filter((e) => e.tipo === 'na_base' && e.condicoes.rag_hibrida && e.condicoes.sem_rag && e.condicoes.rag_hibrida.acerto && !e.condicoes.sem_rag.acerto && e.condicoes.rag_hibrida.ouro);
      if (!bonsExemplos.length) bonsExemplos = EX.filter((e) => e.tipo === 'na_base');
      idxExemplo = Math.floor(bonsExemplos.length / 3);
      mostrarExemplo(bonsExemplos[idxExemplo]);
      montarBM25();
      desenharLista();
      desenharGraficos();
    })
    .catch((err) => { document.querySelector('.lede').append(el('p', { class: 'badge bad', text: 'Não foi possível carregar os dados: ' + err.message })); });
})();
