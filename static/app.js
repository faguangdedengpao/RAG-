/* ============================================================
   知识库控制台 · 前端逻辑（零依赖，原生 JS）
   ============================================================ */
'use strict';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const state = {
  view: 'ask',
  status: null,
  history: [],          // 最近几轮对话，只用于指代消解
  // 会话 id：服务端靠它记住上下文，刷新页面就是新会话
  sessionId: (self.crypto && crypto.randomUUID) ? crypto.randomUUID() : 's' + Date.now(),
  sources: [],
  srcFilter: '',
  chunkOffset: 0,
  chunkTotal: 0,
  importSeq: 0,
  wasRunning: false,
  streaming: false,
  fsPath: '',
};

/* ---------------------------------------------------------- 基础工具 */
async function api(path, opts = {}) {
  const cfg = { headers: { 'Content-Type': 'application/json' }, ...opts };
  if (cfg.body && typeof cfg.body !== 'string') cfg.body = JSON.stringify(cfg.body);
  let res;
  try {
    res = await fetch(path, cfg);
  } catch (e) {
    throw new Error('连不上本地服务（127.0.0.1:8770）—— 它可能正在启动或已经关闭，等两秒再点一次');
  }
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = { detail: text }; }
  if (!res.ok) throw new Error((data && (data.detail || data.message)) || `HTTP ${res.status}`);
  return data;
}

let toastTimer = null;
function toast(msg, isErr = false) {
  const el = $('#toast');
  el.textContent = msg;
  el.className = 'toast' + (isErr ? ' err' : '');
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, isErr ? 4600 : 2400);
}

function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));
}

function fmtSize(kb) {
  if (kb < 1024) return kb + ' KB';
  return (kb / 1024).toFixed(1) + ' MB';
}

/* 极简 Markdown → HTML（够用即可，全部先转义防注入） */
function mdToHtml(md) {
  let t = esc(md || '');
  const codes = [];
  t = t.replace(/```[^\n]*\n?([\s\S]*?)```/g, (m, code) => {
    codes.push(code.replace(/\n$/, ''));
    return `\u0000CODE${codes.length - 1}\u0000`;
  });
  t = t.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  t = t.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
  t = t.replace(/\[(\d{1,2})\]/g, '<span class="cite" data-n="$1">$1</span>');

  const out = [];
  let list = null, items = [], paras = [];
  const flushP = () => { if (paras.length) { out.push('<p>' + paras.join('<br>') + '</p>'); paras = []; } };
  const flushL = () => {
    if (list) { out.push(`<${list}>` + items.map(x => `<li>${x}</li>`).join('') + `</${list}>`); list = null; items = []; }
  };

  for (const raw of t.split('\n')) {
    const line = raw.trimEnd();
    if (!line.trim()) { flushP(); flushL(); continue; }
    const ul = line.match(/^\s*[-*·]\s+(.*)$/);
    const ol = line.match(/^\s*(\d+)[.、)]\s+(.*)$/);
    const h = line.match(/^(#{1,4})\s+(.*)$/);
    if (ul) { flushP(); if (list !== 'ul') { flushL(); list = 'ul'; } items.push(ul[1]); continue; }
    if (ol) { flushP(); if (list !== 'ol') { flushL(); list = 'ol'; } items.push(ol[2]); continue; }
    if (h) { flushP(); flushL(); out.push(`<h4>${h[2]}</h4>`); continue; }
    flushL();
    paras.push(line);
  }
  flushP(); flushL();

  let html = out.join('');
  html = html.replace(/\u0000CODE(\d+)\u0000/g, (m, i) => `<pre><code>${codes[+i]}</code></pre>`);
  return html;
}

/* ---------------------------------------------------------- 视图切换 */
function switchView(name) {
  state.view = name;
  $$('.nav-item').forEach(b => b.classList.toggle('active', b.dataset.view === name));
  $$('.view').forEach(v => v.classList.toggle('active', v.id === 'view-' + name));
  if (name === 'kb') loadChunks(true);
  if (name === 'settings') loadSettings();
  if (name === 'import') loadImportState(true);
  if (name === 'kg') { loadKGStats(); loadKGEntities($('#kgQuery').value.trim()).then(() => autoSelectKG()); }
}

/* ---------------------------------------------------------- 状态栏 */
async function loadStatus() {
  try {
    const s = await api('/api/status');
    state.status = s;
    const kb = s.kb || {};
    const dot = $('#dbDot'), st = $('#dbState');
    if (kb.connected) {
      dot.className = 'dot ok'; st.textContent = '知识库已连接';
      $('#sideCounts').textContent = `${kb.total || 0} 块 · ${kb.sources || 0} 个来源`;
      const emptyTotal = $('#emptyTotal');
    if (emptyTotal) emptyTotal.textContent = kb.total || 0;
    } else {
      dot.className = 'dot bad'; st.textContent = '知识库未连接';
      const sideErr = $('#sideCounts');
      if (sideErr) sideErr.textContent = kb.error || '无法打开库文件';
    }
    const llm = s.llm || {};
    const warm = s.warm || {};
    const embedReady = !warm.embedding || warm.embedding.ready;
    $('#sideModel').textContent = !llm.available
      ? `模型 ${llm.model || '—'} 不可用`
      : embedReady
        ? `模型 ${llm.model} ${llm.loaded ? '已就绪' : '装载中'}`
        : '向量模型加载中…';
    $('#sideModel').style.color = (llm.available && embedReady) ? '' : '#f0a5a5';

    // 预热提示条
    const hintEl = $('#warmHint');
    let hint = '';
    if (!embedReady) {
      hint = `正在加载向量模型 ${(warm.embedding || {}).model || ''}（首次启动约需 1-2 分钟，之后就秒开了）…`;
    } else if (!llm.available) {
      hint = `本地模型不可用：${llm.hint || '请检查 Ollama'}`;
    } else if (!llm.loaded) {
      hint = `本地模型 ${llm.model} 正在装载进显存（约 50 秒），装好后提问就能立刻出字`;
    }
    if (hintEl) {
      hintEl.hidden = !hint;
      hintEl.textContent = hint;
    }
    renderSysInfo(s);
    return s;
  } catch (e) {
    $('#dbDot').className = 'dot bad';
    $('#dbState').textContent = '服务未响应';
    const side = $('#sideCounts');
    if (side) side.textContent = String(e.message || e);
    return null;
  }
}

function renderSysInfo(s) {
  const kb = s.kb || {}, llm = s.llm || {}, warm = s.warm || {};
  const emb = warm.embedding || {};
  const lines = [
    `库文件    ${kb.db_path || '—'}`,
    `知识块    ${kb.total ?? '—'} 条 / 来源 ${kb.sources ?? '—'} 个`,
    `关键词索引 ${kb.bm25_ready ? '已建立（' + kb.bm25_docs + ' 块）' : '未建立'}`,
    `向量模型  ${emb.model || '—'} ${emb.ready ? '已加载' : emb.error ? '加载失败：' + emb.error : '加载中…'}`,
    `模型服务  ${llm.provider || '—'} @ ${llm.base_url || '—'}`,
    `模型      ${llm.model || '—'} ${llm.available ? (llm.loaded ? '（可用·已在显存）' : '（可用·未加载）') : '（不可用）'}`,
    `思维链    ${llm.think ? '开启' : '关闭'}`,
    `可用模型  ${(llm.models || []).join('、') || '无'}`,
    `Python    ${s.python || '—'}`,
  ];
  const el = $('#sysInfo');
  if (el) el.textContent = lines.join('\n');
}

/* ============================================================
   一、问答
   ============================================================ */
function bindAsk() {
  const ta = $('#question');
  ta.addEventListener('input', () => {
    ta.style.height = 'auto';
    ta.style.height = Math.min(ta.scrollHeight, 160) + 'px';
  });
  ta.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); sendQuestion(); }
  });
  $('#sendBtn').addEventListener('click', sendQuestion);
  $$('.chip[data-q]').forEach(b => b.addEventListener('click', () => {
    $('#question').value = b.dataset.q;
    sendQuestion();
  }));
  // 引用点击 → 跳到对应来源卡片
  $('#chat').addEventListener('click', e => {
    const cite = e.target.closest('.cite');
    if (cite) {
      const n = cite.dataset.n;
      const box = cite.closest('.msg').querySelector(`.source-item[data-n="${n}"]`);
      if (box) {
        box.classList.add('open');
        box.scrollIntoView({ block: 'center', behavior: 'smooth' });
        box.classList.remove('flash');
        void box.offsetWidth;
        box.classList.add('flash');
      }
      return;
    }
    const toggle = e.target.closest('.toggle');
    if (toggle) {
      const item = toggle.closest('.source-item');
      item.classList.toggle('open');
      toggle.textContent = item.classList.contains('open') ? '收起' : '展开原文';
      return;
    }
    const head = e.target.closest('.sources-head');
    if (head) head.closest('.sources').classList.toggle('collapsed');
  });
}

function hideEmpty() {
  const e = $('#chatEmpty');
  if (e) e.remove();
}

function addUserMsg(text) {
  hideEmpty();
  const el = document.createElement('div');
  el.className = 'msg user';
  el.innerHTML = `<div class="bubble">${esc(text)}</div>`;
  $('#chat').appendChild(el);
  scrollChat();
}

function addAiMsg() {
  const el = document.createElement('div');
  el.className = 'msg ai';
  el.innerHTML = `
    <div class="avatar">✳</div>
    <div class="msg-body">
      <div class="answer"><div class="thinking"><span class="dots"><span></span><span></span><span></span></span><span class="stage">检索知识库…</span></div><div class="content"></div></div>
      <div class="sources" hidden>
        <div class="sources-head"><span class="caret">▾</span><span class="src-title">引用来源</span><span class="src-ms muted"></span></div>
        <div class="source-list"></div>
      </div>
    </div>`;
  $('#chat').appendChild(el);
  scrollChat();
  return el;
}

function scrollChat() {
  const c = $('#chat');
  c.scrollTop = c.scrollHeight;
}

function renderSources(msgEl, hits, ms, expanded, meta) {
  const wrap = msgEl.querySelector('.sources');
  const list = wrap.querySelector('.source-list');
  let title = `引用来源（${hits.length} 条${ms ? ' · 检索 ' + ms + 'ms' : ''}）`;
  if (expanded) title += ' · 已自动扩展检索词';
  if (meta && meta.condensed) title += ' · 已结合上文改写问题';
  wrap.querySelector('.src-title').textContent = title;
  const tip = [];
  if (expanded) tip.push('实际用于检索的查询：' + expanded);
  if (meta && meta.condensed) tip.push('结合上文改写为：' + meta.condensed);
  if (meta && meta.variants && meta.variants.length) {
    tip.push('多查询改写生成的检索式：\n' + meta.variants.join('\n'));
  }
  if (tip.length) wrap.querySelector('.src-title').title = tip.join('\n\n');
  list.innerHTML = hits.map((h, i) => {
    const tags = [];
    if (h.vec_rank) tags.push(`<span class="pill vec">向量 #${h.vec_rank}</span>`);
    if (h.lex_rank) tags.push(`<span class="pill lex">关键词 #${h.lex_rank}</span>`);
    if (h.graph_rank) tags.push(
      `<span class="pill" style="background:#f3e8ff;color:#7048e8">图谱 ${esc(h.graph_entity || '')}</span>`);
    if (typeof h.rerank === 'number') {
      tags.push(`<span class="pill" style="background:#e6fcf5;color:#0b7285" title="多特征融合重排分：语义/关键词/覆盖度/结构">重排 ${h.rerank.toFixed(2)}</span>`);
    }
    const sim = typeof h.sim === 'number' ? `相似度 ${h.sim.toFixed(3)}` : '';
    return `<div class="source-item" data-n="${i + 1}">
      <div class="meta">
        <span class="pill">[${i + 1}]</span>
        <span class="name">${esc(h.source_name || h.source || '未知来源')}</span>
        ${sim ? `<span>${sim}</span>` : ''}
        ${tags.join('')}
        <span class="toggle">展开原文</span>
      </div>
      <div class="text">${esc(h.text || '')}</div>
    </div>`;
  }).join('');
  wrap.hidden = false;
}

async function sendQuestion() {
  if (state.streaming) return;
  const q = $('#question').value.trim();
  if (!q) return;
  const s = state.status;
  if (s && s.kb && !s.kb.connected) {
    toast(s.kb.error || '知识库未连接', true);
    return;
  }
  $('#question').value = '';
  $('#question').style.height = 'auto';
  addUserMsg(q);
  const msgEl = addAiMsg();
  const stageEl = msgEl.querySelector('.stage');
  const contentEl = msgEl.querySelector('.content');
  const thinkingEl = msgEl.querySelector('.thinking');
  state.streaming = true;
  $('#sendBtn').disabled = true;

  let answer = '';
  let pending = null;
  const paint = () => {
    if (pending) return;
    pending = requestAnimationFrame(() => {
      pending = null;
      contentEl.innerHTML = mdToHtml(answer);
      scrollChat();
    });
  };

  try {
    const res = await fetch('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: q,
        top_k: Number($('#askTopK').value) || 5,
        mode: $('#askMode').value,
        generate: !$('#askNoGen').checked,
        history: state.history.slice(-6),
        session_id: state.sessionId,
      }),
    });
    if (!res.ok || !res.body) {
      const txt = await res.text();
      throw new Error(txt || `HTTP ${res.status}`);
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    let doneFlag = false;
    while (!doneFlag) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const raw = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 2);
        if (!raw.startsWith('data:')) continue;
        let ev;
        try { ev = JSON.parse(raw.slice(5).trim()); } catch { continue; }
        if (ev.type === 'stage') {
          stageEl.textContent = ev.stage;
        } else if (ev.type === 'hits') {
          renderSources(msgEl, ev.hits || [], ev.ms, ev.expanded, ev);
          if (!ev.hits || !ev.hits.length) thinkingEl.style.display = 'none';
        } else if (ev.type === 'delta') {
          if (thinkingEl.parentNode) thinkingEl.remove();
          answer += ev.text || '';
          paint();
        } else if (ev.type === 'final') {
          // 服务端清洗过一遍（去掉模型自己抄的参考资料清单），按最终版本重绘
          answer = ev.text || answer;
          contentEl.innerHTML = mdToHtml(answer);
          scrollChat();
        } else if (ev.type === 'done') {
          doneFlag = true;
        } else if (ev.type === 'error') {
          throw new Error(ev.message || '生成失败');
        }
      }
    }
    if (!answer) answer = '（没有返回内容）';
    contentEl.innerHTML = mdToHtml(answer);
    state.history.push({ role: 'user', content: q }, { role: 'assistant', content: answer });
  } catch (e) {
    if (thinkingEl.parentNode) thinkingEl.remove();
    contentEl.innerHTML = `<p style="color:var(--danger)">出错了：${esc(e.message || e)}</p>`;
  } finally {
    state.streaming = false;
    $('#sendBtn').disabled = false;
    if (thinkingEl.parentNode) thinkingEl.remove();
    scrollChat();
    loadStatus();
  }
}

/* ============================================================
   二、知识块
   ============================================================ */
async function loadSources() {
  try {
    const data = await api('/api/sources');
    state.sources = data.items || [];
    const list = $('#srcList');
    const total = state.sources.reduce((a, b) => a + b.chunks, 0);
    $('#srcCount').textContent = `(${state.sources.length})`;
    list.innerHTML =
      `<div class="src-item ${state.srcFilter ? '' : 'active'}" data-src="">
         <span class="nm">全部来源</span><span class="n">${total}</span></div>` +
      state.sources.map(s => `
        <div class="src-item ${state.srcFilter === s.source ? 'active' : ''}" data-src="${esc(s.source)}" title="${esc(s.source)}">
          <span class="nm">${esc(s.name)}</span><span class="n">${s.chunks}</span>
        </div>`).join('');
  } catch (e) {
    toast('读取来源失败：' + e.message, true);
  }
}

function bindKB() {
  $('#srcList').addEventListener('click', e => {
    const item = e.target.closest('.src-item');
    if (!item) return;
    state.srcFilter = item.dataset.src || '';
    $$('#srcList .src-item').forEach(x => x.classList.toggle('active', x === item));
    loadChunks(true);
  });
  $('#kbQuery').addEventListener('input', debounce(() => loadChunks(true), 280));
  $('#kbRefresh').addEventListener('click', () => { loadSources(); loadChunks(true); });
  $('#loadMore').addEventListener('click', () => loadChunks(false));
  $('#chunkList').addEventListener('click', async e => {
    const t = e.target.closest('.link');
    if (!t) return;
    const card = t.closest('.chunk');
    if (t.classList.contains('more')) {
      card.classList.toggle('open');
      t.textContent = card.classList.contains('open') ? '收起' : '展开全文';
    } else if (t.classList.contains('del')) {
      const id = card.dataset.id;
      if (!confirm(`删除这个知识块（#${id}）？\n删除后无法恢复。`)) return;
      try {
        await api('/api/chunks/' + id, { method: 'DELETE' });
        toast('已删除');
        loadChunks(true);
        loadStatus();
      } catch (err) { toast('删除失败：' + err.message, true); }
    }
  });
}

function debounce(fn, ms) {
  let t;
  return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
}

async function loadChunks(reset) {
  if (reset) { state.chunkOffset = 0; $('#chunkList').innerHTML = ''; }
  const limit = 40;
  const q = $('#kbQuery').value.trim();
  const src = state.srcFilter;
  $('#chunkHead').textContent = src ? src.split(/[\\/]/).pop() : '全部知识块';
  try {
    const data = await api(`/api/chunks?q=${encodeURIComponent(q)}&source=${encodeURIComponent(src)}&limit=${limit}&offset=${state.chunkOffset}`);
    state.chunkTotal = data.total;
    $('#chunkTotal').textContent = `共 ${data.total} 块`;
    const box = $('#chunkList');
    if (!data.items.length && state.chunkOffset === 0) {
      box.innerHTML = '<div class="empty-mini">没有匹配的知识块</div>';
    }
    for (const it of data.items) {
      const el = document.createElement('div');
      el.className = 'chunk';
      el.dataset.id = it.id;
      el.innerHTML = `
        <div class="chunk-head">
          <span class="pill">${esc(it.name)}</span>
          <span class="sp"></span>
          <span class="id">#${it.id}</span>
          <span class="link more">展开全文</span>
          <span class="link danger del">删除</span>
        </div>
        <div class="chunk-text">${esc(it.text)}</div>`;
      box.appendChild(el);
    }
    state.chunkOffset += data.items.length;
    $('#loadMore').hidden = state.chunkOffset >= data.total;
  } catch (e) {
    toast('读取知识块失败：' + e.message, true);
  }
}

/* ============================================================
   三、导入
   ============================================================ */
function bindImport() {
  const saved = localStorage.getItem('kbweb.dir');
  if (saved) $('#importDir').value = saved;
  const savedRec = localStorage.getItem('kbweb.recursive');
  if (savedRec !== null) $('#scanRecursive').checked = savedRec === '1';

  $('#scanRecursive').addEventListener('change', () => {
    localStorage.setItem('kbweb.recursive', $('#scanRecursive').checked ? '1' : '0');
    scanCache = null;              // 递归方式变了，旧的扫描结果作废
    $('#scanBtn').disabled = false;
  });

  $('#browseBtn').addEventListener('click', () => openFs($('#importDir').value.trim()));
  $('#scanBtn').addEventListener('click', scanDir);
  $('#startImport').addEventListener('click', startImport);
  $('#pauseImport').addEventListener('click', async () => {
    await api('/api/import/pause', { method: 'POST' }); loadImportState(true);
  });
  $('#resumeImport').addEventListener('click', async () => {
    await api('/api/import/resume', { method: 'POST' }); loadImportState(true);
  });
  $('#stopImport').addEventListener('click', async () => {
    await api('/api/import/stop', { method: 'POST' }); loadImportState(true);
  });
  $('#importDir').addEventListener('change', () => {
    localStorage.setItem('kbweb.dir', $('#importDir').value.trim());
  });

  $('#fsClose').addEventListener('click', () => { $('#fsModal').hidden = true; });
  $('#fsModal').addEventListener('click', e => { if (e.target.id === 'fsModal') $('#fsModal').hidden = true; });
  $('#fsUseHere').addEventListener('click', () => {
    if (!state.fsPath) { toast('先进入一个目录'); return; }
    $('#importDir').value = state.fsPath;
    localStorage.setItem('kbweb.dir', state.fsPath);
    $('#fsModal').hidden = true;
    scanDir();
  });
  $('#fsList').addEventListener('click', e => {
    const item = e.target.closest('.fs-item');
    if (!item) return;
    const p = item.dataset.path;
    if (p) loadFs(p);
  });
  $('#fsHints').addEventListener('click', e => {
    const chip = e.target.closest('.fs-hint-chip');
    if (chip && chip.dataset.path) loadFs(chip.dataset.path);
  });
  // Esc 关掉弹窗
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && !$('#fsModal').hidden) $('#fsModal').hidden = true;
  });
}

/* 「常用目录」快捷入口：从导入历史里推出文档实际放在哪 */
async function loadFsHints() {
  const box = $('#fsHints');
  try {
    const data = await api('/api/fs/hints');
    const items = data.items || [];
    if (!items.length) { box.hidden = true; return; }
    box.hidden = false;
    box.innerHTML = items.map(d => `
      <span class="fs-hint-chip" data-path="${esc(d.path)}" title="${esc(d.path)}">
        ${esc(d.name)}<span class="n">${d.docs} 个文件 · ${esc(d.kind || '')}</span>
      </span>`).join('');
  } catch {
    box.hidden = true;
  }
}

async function openFs(path) {
  $('#fsModal').hidden = false;
  $('#fsList').innerHTML = '<div class="empty-mini">读取目录中…</div>';
  $('#fsHint').textContent = '';
  loadFsHints();
  await loadFs(path || '');
}

async function loadFs(path) {
  const listEl = $('#fsList');
  const hintEl = $('#fsHint');
  const started = Date.now();
  hintEl.textContent = '读取目录中…';

  // 慢盘（掉线的网络盘、冷启动的机械盘）会卡好几秒，给出秒数反馈，别让人以为死机
  const tick = setInterval(() => {
    const s = Math.round((Date.now() - started) / 1000);
    if (s >= 2) hintEl.textContent = `正在读取…已 ${s} 秒（慢盘或大目录会久一些）`;
  }, 1000);
  const ctrl = new AbortController();
  const timeout = setTimeout(() => ctrl.abort(), 25000);

  try {
    const data = await api('/api/fs?path=' + encodeURIComponent(path), { signal: ctrl.signal });
    state.fsPath = data.path || '';
    $('#fsPath').textContent = data.path || '此电脑';
    const rows = [];
    if (!data.path) {
      (data.drives || []).forEach(d => {
        const p = typeof d === 'string' ? d : d.path;
        const kind = typeof d === 'string' ? '' : (d.kind || '');
        rows.push(`<div class="fs-item" data-path="${esc(p)}">
          <span class="ico">▣</span><span>${esc(p)}</span>
          <span class="muted" style="margin-left:auto">${esc(kind)}</span></div>`);
      });
    } else {
      if (data.parent) rows.push(
        `<div class="fs-item" data-path="${esc(data.parent)}"><span class="ico">↰</span>返回上级</div>`);
      (data.dirs || []).forEach(d => rows.push(
        `<div class="fs-item" data-path="${esc(d.path)}"><span class="ico">▸</span>${esc(d.name)}</div>`));
    }
    hintEl.textContent = data.path
      ? `当前目录直接含 ${data.doc_count} 个可导入文件；点「扫描」会连子目录一起递归查找`
      : '选择一个磁盘、直接点上面的常用目录，或在输入框里粘路径';
    listEl.innerHTML = rows.join('') || '<div class="empty-mini">没有子目录</div>';
  } catch (e) {
    const msg = (e && e.name === 'AbortError')
      ? '这个目录读取超过 25 秒，先换一个目录试试'
      : (e.message || String(e));
    listEl.innerHTML = `<div class="empty-mini">${esc(msg)}</div>`;
    hintEl.textContent = '读取失败';
  } finally {
    clearInterval(tick);
    clearTimeout(timeout);
  }
}

let scanCache = null;
async function scanDir() {
  const dir = $('#importDir').value.trim();
  const recursive = $('#scanRecursive').checked;
  if (!dir) { toast('先选择或填写文档目录'); return; }
  localStorage.setItem('kbweb.dir', dir);
  $('#scanBtn').disabled = true;
  $('#importHint').textContent = '扫描中（要逐个算 sha256 判断有没有变过）…';
  const t0 = Date.now();
  try {
    const data = await api('/api/import/scan', { method: 'POST', body: { dir, recursive } });
    scanCache = data;
    renderScan(data);
    const sec = ((Date.now() - t0) / 1000).toFixed(1);
    let msg = `扫描完成（${sec}s）：待处理 ${data.pending_count} 个，已处理 ${data.done_count} 个`;
    if (data.truncated) msg += ' ｜ 文件太多，只扫了前 2000 个，建议选更具体的子目录';
    toast(msg);
    if (!data.pending_count && !data.done_count) {
      $('#importHint').textContent = recursive
        ? '这个目录（含子目录）里没有 txt / md / pdf / docx / pptx'
        : '这个目录本层没有 txt / md / pdf / docx / pptx，可以勾上「包含子目录」再扫';
    } else if (data.truncated) {
      $('#importHint').textContent = '文件太多已截断，建议选更具体的子目录再扫';
    } else {
      $('#importHint').textContent = `扫描完成：待处理 ${data.pending_count} / 已处理 ${data.done_count}`;
    }
  } catch (e) {
    toast('扫描失败：' + e.message, true);
    $('#importHint').textContent = '扫描失败';
  } finally {
    $('#scanBtn').disabled = false;
  }
}

function renderScan(data) {
  $('#pendingCount').textContent = `(${data.pending_count})`;
  $('#doneCount').textContent = `(${data.done_count})`;
  $('#pendingList').innerHTML = data.pending.length
    ? data.pending.map(f => `<div class="file-item changed" title="${esc(f.path)}">
        <span class="nm">${esc(f.name)}</span><span class="sz">${fmtSize(f.size_kb)}</span></div>`).join('')
    : '<div class="empty-mini">没有待导入的新文件</div>';
  $('#doneList').innerHTML = data.done.length
    ? data.done.map(f => `<div class="file-item" title="${esc(f.path)}">
        <span class="nm">${esc(f.name)}</span><span class="sz">${f.chunks} 块</span></div>`).join('')
    : '<div class="empty-mini">还没有导入过的文件</div>';
}

async function startImport() {
  const dir = $('#importDir').value.trim();
  if (!dir) { toast('先选择或填写文档目录', true); return; }

  // 必须先扫描看一眼：否则「点一下开始导入」就会把整个目录递归灌进库
  if (!scanCache || scanCache.dir !== dir) {
    await scanDir();
    if (scanCache && scanCache.dir === dir && scanCache.pending_count) {
      toast(`已扫描到 ${scanCache.pending_count} 个待导入文件，确认无误后再点一次「开始导入」`);
    }
    return;
  }

  const paths = scanCache.pending.map(x => x.path);
  if (!paths.length) { toast('没有待导入的新文件'); return; }

  if (paths.length > 20) {
    const ok = confirm(
      `即将导入 ${paths.length} 个文件。\n\n` +
      `每个文件都要切块 + 向量化，文件多时会比较久，期间可以随时点「停止」。\n\n确定继续？`
    );
    if (!ok) return;
  }

  try {
    const body = { dir, paths, recursive: $('#scanRecursive').checked };
    if (paths.length > 300) body.force = true;   // 已在上面确认过
    const r = await api('/api/import/start', { method: 'POST', body });
    if (!r.started) {
      toast(r.message || '没有需要导入的新文件', !!r.need_confirm);
      return;
    }
    toast(`开始导入 ${r.pending_count} 个文件`);
    state.importSeq = 0;
    $('#importLog').textContent = '';
    loadImportState(true);
  } catch (e) {
    toast('启动失败：' + e.message, true);
  }
}

let importTimer = null;
async function loadImportState(once) {
  try {
    const st = await api('/api/import/state?since=' + state.importSeq);
    renderImport(st);
    state.importSeq = st.seq;
    if (st.running && !state.wasRunning) state.wasRunning = true;
    if (!st.running && state.wasRunning) {
      state.wasRunning = false;
      toast('导入结束');
      loadStatus(); loadSources(); loadChunks(true);
      scanDir();
    }
  } catch { /* 忽略轮询错误 */ }
  if (!importTimer) importTimer = setInterval(() => loadImportState(false), 1200);
}

function renderImport(st) {
  const running = st.running;
  $('#startImport').disabled = running;
  $('#pauseImport').disabled = !running || st.paused;
  $('#resumeImport').disabled = !running || !st.paused;
  $('#stopImport').disabled = !running;

  const bar = $('#importBar');
  if (running) {
    const filePct = st.total_chunks ? st.done_chunks / st.total_chunks : 0;
    const overall = st.files_total ? (st.files_done + filePct) / st.files_total : 0;
    bar.style.width = Math.min(100, overall * 100).toFixed(1) + '%';
    $('#importText').textContent = st.current
      ? `正在处理 ${st.current}　${st.done_chunks}/${st.total_chunks || '?'} 块　·　第 ${st.files_done + 1}/${st.files_total} 个文件`
      : '准备中…';
    $('#importHint').textContent = st.paused ? '已暂停' : '导入中…';
  } else if (st.files_total) {
    bar.style.width = '100%';
    $('#importText').textContent = `完成：成功 ${st.ok} / 跳过 ${st.skip} / 失败 ${st.fail}，新增 ${st.chunks} 块`;
    $('#importHint').textContent = '已结束';
  } else {
    bar.style.width = '0';
    $('#importText').textContent = '空闲';
  }

  if (st.logs && st.logs.length) {
    const box = $('#importLog');
    const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
    box.textContent += st.logs.map(l => `[${l.t}] ${l.msg}`).join('\n') + '\n';
    if (nearBottom) box.scrollTop = box.scrollHeight;
  }
}

/* ============================================================
   四、设置
   ============================================================ */
async function loadSettings() {
  try {
    const s = await api('/api/settings');
    $('#setProvider').value = (s.llm.provider || 'ollama');
    $('#setBaseUrl').value = s.llm.base_url || '';
    $('#setModel').value = s.llm.model || '';
    $('#setTemp').value = s.llm.temperature ?? 0.2;
    $('#setCtx').value = s.llm.num_ctx ?? 8192;
    $('#setThink').checked = !s.llm.think;
    $('#setTopK').value = s.retrieval.top_k ?? 5;
    $('#setMode').value = s.retrieval.mode || 'hybrid';
    $('#setCand').value = s.retrieval.candidates ?? 30;
  } catch (e) {
    toast('读取设置失败：' + e.message, true);
  }
}

function bindSettings() {
  $('#saveSettings').addEventListener('click', async () => {
    const patch = {
      llm: {
        provider: $('#setProvider').value,
        base_url: $('#setBaseUrl').value.trim(),
        model: $('#setModel').value.trim(),
        temperature: Number($('#setTemp').value) || 0,
        num_ctx: Number($('#setCtx').value) || 8192,
        think: !$('#setThink').checked,
      },
      retrieval: {
        top_k: Number($('#setTopK').value) || 5,
        mode: $('#setMode').value,
        candidates: Number($('#setCand').value) || 30,
      },
    };
    try {
      await api('/api/settings', { method: 'PUT', body: patch });
      toast('设置已保存');
      loadStatus();
    } catch (e) { toast('保存失败：' + e.message, true); }
  });

  $('#checkLlm').addEventListener('click', async () => {
    const el = $('#llmCheckResult');
    el.textContent = '检测中…';
    try {
      const s = await api('/api/status');
      const llm = s.llm;
      el.textContent = llm.available
        ? `可用：${llm.model}（共 ${llm.models.length} 个模型）`
        : (llm.hint || '不可用');
      el.style.color = llm.available ? 'var(--ok)' : 'var(--warn)';
    } catch (e) { el.textContent = '检测失败：' + e.message; }
  });

  $('#reindexBtn').addEventListener('click', async () => {
    const el = $('#reindexResult');
    el.textContent = '重建中…';
    try {
      const r = await api('/api/admin/reindex', { method: 'POST' });
      el.textContent = `完成：${r.rows} 块，索引 ${r.bm25_docs} 块`;
    } catch (e) { el.textContent = '失败：' + e.message; }
  });

  $('#clearBtn').addEventListener('click', async () => {
    if (!confirm('确定清空整个知识库？\n所有知识块与导入记录都会被删除，无法恢复。')) return;
    if (!confirm('再确认一次：真的要清空吗？')) return;
    try {
      await api('/api/admin/clear', { method: 'POST' });
      toast('知识库已清空');
      loadStatus(); loadSources(); loadChunks(true);
    } catch (e) { toast('清空失败：' + e.message, true); }
  });
}

/* ============================================================
   启动
   ============================================================ */
async function init() {
  $$('.nav-item').forEach(b => b.addEventListener('click', () => switchView(b.dataset.view)));
  bindAsk(); bindKB(); bindImport(); bindSettings(); bindKG();

  const params = new URLSearchParams(location.search);
  const presetQ = params.get('q');
  if (presetQ) {
    $('#question').value = presetQ;
    setTimeout(() => sendQuestion(), 700);
  }

  const hash = (location.hash || '').replace('#', '');
  if (hash && document.getElementById('view-' + hash)) switchView(hash);

  await loadStatus();
  loadSources();
  loadChunks(true);
  loadImportState(true);

  // 每 15 秒刷新一次状态（模型/库是否可用）
  setInterval(loadStatus, 15000);
}

document.addEventListener('DOMContentLoaded', init);

/* ============================================================
   五、知识图谱
   ============================================================ */
const KG_TYPES = { '技术': '#2F6BFF', '机构': '#128A62', '人物': '#D9480F', '概念': '#7048E8', '文档': '#7B8494' };

function bindKG() {
  $('#kgQuery').addEventListener('input', debounce(() => loadKGEntities($('#kgQuery').value.trim()), 260));
  $('#kgRebuild').addEventListener('click', async () => {
    if (!confirm('重建图谱会重新扫描全部知识块，约需几秒。继续？')) return;
    try {
      const r = await api('/api/kg/build', { method: 'POST' });
      if (!r.started) { toast(r.message || '正在构建中'); return; }
      toast('开始构建图谱…');
      const timer = setInterval(async () => {
        const s = await api('/api/kg/stats');
        loadKGStats();
        if (!s.running) {
          clearInterval(timer);
          toast('图谱构建完成：' + (s.nodes || 0) + ' 个实体 / ' + (s.edges || 0) + ' 条关系');
          loadKGEntities('');
        }
      }, 1200);
    } catch (e) { toast('构建失败：' + e.message, true); }
  });
  $('#kgEntList').addEventListener('click', e => {
    const item = e.target.closest('.src-item');
    if (!item) return;
    $$('#kgEntList .src-item').forEach(x => x.classList.toggle('active', x === item));
    selectKGEntity(item.dataset.name, item.dataset.type);
  });
}

async function loadKGStats() {
  try {
    const s = await api('/api/kg/stats');
    const box = $('#kgStats');
    if (!s.nodes) {
      box.innerHTML = '<div class="kg-stat"><b>0</b><span>图谱还没建，点右上「重建图谱」</span></div>';
      return;
    }
    const types = s.types || {};
    const typeTxt = Object.keys(types).map(k => k + ' ' + types[k]).join(' · ') || '—';
    box.innerHTML =
      '<div class="kg-stat"><b>' + s.nodes + '</b><span>实体</span></div>' +
      '<div class="kg-stat"><b>' + s.edges + '</b><span>关系</span></div>' +
      '<div class="kg-stat"><b>' + (s.source_chunks || 0) + '</b><span>来源块</span></div>' +
      '<div class="kg-stat"><b style="font-size:12.5px">' + typeTxt + '</b><span>类型分布</span></div>' +
      '<div class="kg-stat"><b>' + String(s.built_at || '—').slice(5) + '</b><span>构建时间</span></div>' +
      (s.running ? '<div class="kg-stat"><b>构建中…</b><span>稍等</span></div>' : '');
  } catch (e) {
    $('#kgStats').innerHTML = '<div class="kg-stat"><b>—</b><span>' + esc(e.message) + '</span></div>';
  }
}

async function loadKGEntities(q) {
  try {
    const data = await api('/api/kg/entities?limit=60&q=' + encodeURIComponent(q || ''));
    const items = data.items || [];
    $('#kgEntCount').textContent = '(' + items.length + ')';
    if (!items.length) {
      $('#kgEntList').innerHTML = '<div class="empty-mini">没找到实体，换个词试试</div>';
      return;
    }
    $('#kgEntList').innerHTML = items.map(x =>
      '<div class="src-item" data-name="' + esc(x.name) + '" data-type="' + esc(x.type) + '" title="' + esc(x.name) + '">' +
        '<span class="nm"><i class="kg-dot" style="background:' + (KG_TYPES[x.type] || '#2F6BFF') + '"></i>' + esc(x.name) + '</span>' +
        '<span class="n">' + x.degree + '</span>' +
      '</div>').join('');
  } catch (e) {
    $('#kgEntList').innerHTML = '<div class="empty-mini">' + esc(e.message) + '</div>';
  }
}

async function selectKGEntity(name, type) {
  try {
    const g = await api('/api/kg/graph?entity=' + encodeURIComponent(name) + '&depth=1');
    kgRenderGraph(g);
    const c = await api('/api/kg/chunks?entity=' + encodeURIComponent(name));
    const box = $('#kgChunks');
    const items = c.items || [];
    box.innerHTML = items.length ? items.map(it =>
      '<div class="chunk" style="padding:9px 12px">' +
        '<div class="chunk-head"><span class="pill">' + esc(it.name) + '</span>' +
        '<span class="sp"></span><span class="id">#' + it.id + '</span></div>' +
        '<div class="chunk-text" style="font-size:12.5px">' + esc(it.text) + '</div>' +
      '</div>').join('') : '<div class="empty-mini">这个实体没有落到具体块上</div>';
  } catch (e) { toast('加载失败：' + e.message, true); }
}

function kgRenderGraph(data) {
  const cv = $('#kgCanvas');
  const nodes = data.nodes || [], edges = data.edges || [];
  if (!nodes.length) { cv.innerHTML = '<div class="empty-mini">没有数据</div>'; return; }
  const W = cv.clientWidth || 900, H = 340, cx = W / 2, cy = H / 2;
  const others = nodes.filter(n => n.name !== data.center);
  const pos = new Map();
  pos.set(data.center, { x: cx, y: cy });
  const n = Math.max(1, others.length);
  others.forEach((it, i) => {
    const ang = (Math.PI * 2 * i) / n - Math.PI / 2;
    const rad = Math.min(120, 62 + n * 2);
    pos.set(it.name, { x: cx + Math.cos(ang) * rad * 1.55, y: cy + Math.sin(ang) * rad });
  });
  let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '">';
  for (const e of edges) {
    const a = pos.get(e.src), b = pos.get(e.dst);
    if (!a || !b) continue;
    const w = Math.min(3.5, 1 + Math.log2(e.weight || 1));
    svg += '<line x1="' + a.x.toFixed(1) + '" y1="' + a.y.toFixed(1) + '" x2="' + b.x.toFixed(1) + '" y2="' + b.y.toFixed(1) +
           '" stroke="#d9e0ec" stroke-width="' + w.toFixed(1) + '"/>';
  }
  for (const [nm, p] of pos) {
    const it = nodes.find(x => x.name === nm);
    if (!it) continue;
    const isC = nm === data.center;
    const r = isC ? 24 : 13;
    const color = KG_TYPES[it.type] || '#2F6BFF';
    svg += '<circle cx="' + p.x.toFixed(1) + '" cy="' + p.y.toFixed(1) + '" r="' + r + '" fill="' + color + '" opacity="' + (isC ? 1 : 0.82) + '"/>';
    const label = nm.length > 11 ? nm.slice(0, 11) + '…' : nm;
    svg += '<text class="' + (isC ? 'kg-center-label' : 'kg-node-label') + '" x="' + p.x.toFixed(1) + '" y="' + (p.y + r + 14).toFixed(1) +
           '" text-anchor="middle">' + esc(label) + '</text>';
  }
  svg += '</svg>';
  cv.innerHTML = svg;
  $('#kgCenter').textContent = '中心：' + data.center + ' · ' + others.length + ' 个邻居';
}

/* 进图谱页时自动选中第一个实体，省一次点击 */
function autoSelectKG() {
  const first = document.querySelector('#kgEntList .src-item');
  if (!first || $('#kgCanvas').dataset.loaded === '1') return;
  first.classList.add('active');
  $('#kgCanvas').dataset.loaded = '1';
  selectKGEntity(first.dataset.name, first.dataset.type);
}
