/* =========================================================================
   M22 · Instruction Tuning & Format Chat — lab interaktif + selftest.
   Sumber angka: aset template-chat (render resmi 6 template, tokenizer SmolLM2, label mask, rekaman 3 giliran),
   aset base-vs-chat (keluaran inferensi CPU praterhitung + selisih bobot), aset tok-modern (o200k_base, milik M06),
   dan TXT.mini.qa (Bahasa Mini, dihitung di browser). Vektor uji: research/R22-instruction-tuning.md §7.
   Perender template ditulis ulang di JavaScript per keluarga template (bukan mesin Jinja) dan diuji byte demi byte
   terhadap semua render resmi di aset (selftest lab-perender-template).
   ========================================================================= */
(function () {
  'use strict';
  const M22 = (VAI.m22 = VAI.m22 || {});
  const TC = (VAI.assets || {})['template-chat'], BVC = (VAI.assets || {})['base-vs-chat'];
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const idn = (v, d = 0) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: d });
  const pct = (v, d = 1) => idn(v * 100, d) + '%';
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const escRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const clone = (x) => JSON.parse(JSON.stringify(x));
  const ROLE_COL = { system: 'muted', user: 'cyan', assistant: 'green', thinking: 'violet', tool: 'orange', tpl: 'yellow', penanda: 'yellow', asisten: 'green', akhir: 'green' };
  const colOf = (theme, role) => theme[ROLE_COL[role] || 'ink2'];

  /* =====================================================================
     1. PERENDER TEMPLATE (kembar JavaScript template Jinja resmi)
     Keluaran: segmen [{t, r, inj}] — r: system|user|assistant|thinking|tool|tpl; inj = ditulis template, bukan pesan
     ===================================================================== */
  const pyjson = (v) => { // json.dumps(ensure_ascii=False) dengan pemisah ", " dan ": " (filter tojson Jinja HF)
    if (v === null || v === undefined) return 'null';
    if (typeof v === 'string') return JSON.stringify(v);
    if (typeof v === 'number' || typeof v === 'boolean') return String(v);
    if (Array.isArray(v)) return '[' + v.map(pyjson).join(', ') + ']';
    return '{' + Object.keys(v).map((k) => JSON.stringify(k) + ': ' + pyjson(v[k])).join(', ') + '}';
  };
  const roleOf = (m) => ({ system: 'system', developer: 'system', user: 'user', assistant: 'assistant', tool: 'tool' })[m.role] || 'user';
  const hasTC = (m) => Array.isArray(m.tool_calls) && m.tool_calls.length > 0;
  const hasThink = (m) => typeof m.thinking === 'string' && m.thinking.length > 0;
  function Out() { this.segs = []; this.warn = []; }
  Out.prototype.add = function (t, r, inj) { if (t !== '' && t != null) this.segs.push({ t: String(t), r, inj: !!inj }); };
  Out.prototype.w = function (lvl, txt) { if (!this.warn.some((x) => x[1] === txt)) this.warn.push([lvl, txt]); };
  const dropWarn = (out, ms, o, name) => {
    if (ms.some(hasThink)) out.w('y', `${name} tidak mengenal thinking: field reasoning_content dibuang tanpa peringatan.`);
    if (ms.some(hasTC)) out.w('y', `${name}: tool_calls dibuang tanpa peringatan; giliran asisten tampak kosong.`);
    if (o.tools) out.w('y', `${name}: deklarasi tools= diabaikan diam-diam.`);
  };
  const TPL = {};
  const SMOL_SYS = 'You are a helpful AI assistant named SmolLM, trained by Hugging Face';
  TPL.smollm2 = (ms, o) => {
    const out = new Out();
    ms.forEach((m, i) => {
      if (i === 0 && ms[0].role !== 'system') { out.add('<|im_start|>', 'tpl', 1); out.add('system\n', 'tpl', 1); out.add(SMOL_SYS, 'system', 1); out.add('<|im_end|>', 'tpl', 1); out.add('\n', 'tpl', 1); out.w('y', 'Pesan pertama bukan system: template menyisipkan system prompt bawaan SmolLM yang tidak kamu kirim.'); }
      out.add('<|im_start|>', 'tpl', 1); out.add(m.role + '\n', 'tpl', 1); out.add(m.content, roleOf(m)); out.add('<|im_end|>', 'tpl', 1); out.add('\n', 'tpl', 1);
    });
    if (o.addGen) { out.add('<|im_start|>', 'tpl', 1); out.add('assistant\n', 'tpl', 1); }
    dropWarn(out, ms, o, 'SmolLM2');
    return out;
  };
  const stripNL = (s) => s.replace(/^\n+|\n+$/g, '');
  TPL.qwen3 = (ms, o) => {
    const out = new Out();
    if (o.tools) {
      out.add('<|im_start|>', 'tpl', 1); out.add('system\n', 'tpl', 1);
      if (ms[0] && ms[0].role === 'system') { out.add(ms[0].content, 'system'); out.add('\n\n', 'tpl', 1); }
      out.add('# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>', 'tpl', 1);
      o.tools.forEach((t) => { out.add('\n', 'tpl', 1); out.add(pyjson(t), 'tool'); });
      out.add('\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>', 'tpl', 1);
      out.add('<|im_end|>', 'tpl', 1); out.add('\n', 'tpl', 1);
    } else if (ms[0] && ms[0].role === 'system') { out.add('<|im_start|>', 'tpl', 1); out.add('system\n', 'tpl', 1); out.add(ms[0].content, 'system'); out.add('<|im_end|>', 'tpl', 1); out.add('\n', 'tpl', 1); }
    let multi = true, lastQ = ms.length - 1;
    for (let i = ms.length - 1; i >= 0; i--) { const m = ms[i], c = m.content; if (multi && m.role === 'user' && typeof c === 'string' && !(c.startsWith('<tool_response>') && c.endsWith('</tool_response>'))) { multi = false; lastQ = i; } }
    ms.forEach((m, i) => {
      let content = typeof m.content === 'string' ? m.content : '';
      const last = i === ms.length - 1;
      if (m.role === 'user' || (m.role === 'system' && i !== 0)) { out.add('<|im_start|>', 'tpl', 1); out.add(m.role + '\n', 'tpl', 1); out.add(content, roleOf(m)); out.add('<|im_end|>', 'tpl', 1); out.add('\n', 'tpl', 1); }
      else if (m.role === 'assistant') {
        let reasoning = '';
        if (typeof m.thinking === 'string') reasoning = m.thinking;
        else if (content.includes('</think>')) { reasoning = content.split('</think>')[0].replace(/\n+$/, '').split('<think>').pop().replace(/^\n+/, ''); content = content.split('</think>').pop().replace(/^\n+/, ''); }
        out.add('<|im_start|>', 'tpl', 1); out.add('assistant\n', 'tpl', 1);
        if (i > lastQ && (last || reasoning)) { out.add('<think>', 'tpl', 1); out.add('\n', 'tpl', 1); out.add(stripNL(reasoning), 'thinking'); out.add('\n', 'tpl', 1); out.add('</think>', 'tpl', 1); out.add('\n\n', 'tpl', 1); out.add(content.replace(/^\n+/, ''), 'assistant'); }
        else { out.add(content, 'assistant'); if (reasoning) out.w('y', 'Qwen3 hanya merender thinking sesudah pertanyaan user terakhir: thinking giliran lama dibuang.'); }
        if (hasTC(m)) m.tool_calls.forEach((tc, k) => { if ((k === 0 && content) || k > 0) out.add('\n', 'tpl', 1); const f = tc.function || tc; out.add('<tool_call>', 'tpl', 1); out.add('\n{"name": "', 'tpl', 1); out.add(f.name, 'assistant'); out.add('", "arguments": ', 'tpl', 1); out.add(typeof f.arguments === 'string' ? f.arguments : pyjson(f.arguments), 'assistant'); out.add('}\n', 'tpl', 1); out.add('</tool_call>', 'tpl', 1); });
        out.add('<|im_end|>', 'tpl', 1); out.add('\n', 'tpl', 1);
      } else if (m.role === 'tool') {
        if (i === 0 || ms[i - 1].role !== 'tool') { out.add('<|im_start|>', 'tpl', 1); out.add('user', 'tpl', 1); }
        out.add('\n', 'tpl', 1); out.add('<tool_response>', 'tpl', 1); out.add('\n', 'tpl', 1); out.add(content, 'tool'); out.add('\n', 'tpl', 1); out.add('</tool_response>', 'tpl', 1);
        if (last || ms[i + 1].role !== 'tool') { out.add('<|im_end|>', 'tpl', 1); out.add('\n', 'tpl', 1); }
      }
    });
    if (o.addGen) { out.add('<|im_start|>', 'tpl', 1); out.add('assistant\n', 'tpl', 1); if (o.think === false) { out.add('<think>', 'tpl', 1); out.add('\n\n', 'tpl', 1); out.add('</think>', 'tpl', 1); out.add('\n\n', 'tpl', 1); } }
    return out;
  };
  const GPTOSS_DATE = '2026-12-24'; // strftime_now dibekukan ke tanggal riset (sama dengan aset)
  const tsType = (p) => { if (p.type === 'string') return p.enum ? '"' + p.enum.join('" | "') + '"' : 'string' + (p.nullable ? ' | null' : ''); if (p.type === 'number' || p.type === 'integer') return 'number'; if (p.type === 'boolean') return 'boolean'; if (p.type === 'array') return 'any[]'; if (p.type === 'object') return 'object'; return 'any'; };
  const toolNamespace = (tools) => {
    let s = '## functions\n\nnamespace functions {\n\n';
    tools.forEach((t) => { const f = t.function; s += '// ' + f.description + '\n' + 'type ' + f.name + ' = '; const P = f.parameters; if (P && P.properties) { s += '(_: {\n'; const req = P.required || []; Object.keys(P.properties).forEach((pn) => { const ps = P.properties[pn]; if (ps.description) s += '// ' + ps.description + '\n'; s += pn + (req.includes(pn) ? '' : '?') + ': ' + tsType(ps) + ',\n'; }); s += '}) => any;\n\n'; } else s += '() => any;\n\n'; });
    return s + '} // namespace functions';
  };
  TPL.gptoss = (ms, o) => {
    const out = new Out(), H = (txt) => out.add(txt, 'tpl', 1);
    H('<|start|>'); H('system'); H('<|message|>');
    out.add('You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: ' + GPTOSS_DATE + '\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.' + (o.tools ? "\nCalls to these tools must go to the commentary channel: 'functions'." : ''), 'system', 1);
    H('<|end|>');
    out.w('y', `Template selalu menyuntikkan pesan system sendiri: identitas, "Knowledge cutoff: 2024-06", tanggal hari ini (di lab dibekukan ${GPTOSS_DATE}), dan daftar channel.`);
    let dev = '', loop = ms;
    if (ms[0] && (ms[0].role === 'developer' || ms[0].role === 'system')) { dev = ms[0].content; loop = ms.slice(1); }
    if (dev || o.tools) {
      H('<|start|>'); H('developer'); H('<|message|>');
      if (dev) { H('# Instructions\n\n'); out.add(dev, 'system'); H('\n\n'); }
      if (o.tools) { H('# Tools\n\n'); out.add(toolNamespace(o.tools), 'tool'); }
      H('<|end|>');
      if (dev) out.w('g', 'System prompt milikmu dipindah menjadi pesan developer berawalan "# Instructions".');
    }
    let lastTool = null;
    loop.forEach((m, i) => {
      const last = i === loop.length - 1;
      const analysis = (txt) => { H('<|start|>'); H('assistant'); H('<|channel|>'); H('analysis'); H('<|message|>'); out.add(txt, 'thinking'); H('<|end|>'); };
      if (m.role === 'assistant') {
        if (typeof m.content === 'string' && (m.content.includes('<|channel|>analysis<|message|>') || m.content.includes('<|channel|>final<|message|>'))) throw new Error('TemplateError: You have passed a message containing <|channel|> tags in the content field.');
        if (hasTC(m)) {
          const future = loop.slice(i + 1).some((f) => f.role === 'assistant' && !hasTC(f));
          const tc = m.tool_calls[0].function || m.tool_calls[0];
          if (m.content && hasThink(m)) throw new Error('TemplateError: Cannot pass both content and thinking in an assistant message with tool calls!');
          else if (m.content && !future) analysis(m.content);
          else if (hasThink(m) && !future) analysis(m.thinking);
          H('<|start|>'); H('assistant to=functions.' + tc.name); H('<|channel|>'); H('commentary json'); H('<|message|>'); out.add(pyjson(tc.arguments), 'assistant'); H('<|call|>');
          lastTool = tc.name;
        } else if (last && !o.addGen) {
          if (typeof m.thinking === 'string') analysis(m.thinking);
          H('<|start|>'); H('assistant'); H('<|channel|>'); H('final'); H('<|message|>'); out.add(m.content, 'assistant'); H('<|return|>');
        } else {
          H('<|start|>'); H('assistant'); H('<|channel|>'); H('final'); H('<|message|>'); out.add(m.content, 'assistant'); H('<|end|>');
          lastTool = null;
          if (hasThink(m)) out.w('y', 'gpt-oss: "CoT is dropped during all previous turns": thinking giliran lama tidak dirender.');
        }
      } else if (m.role === 'tool') {
        if (lastTool === null) throw new Error('TemplateError: Message has tool role, but there was no previous assistant message with a tool call!');
        H('<|start|>'); H('functions.' + lastTool + ' to=assistant'); H('<|channel|>'); H('commentary'); H('<|message|>'); out.add(JSON.stringify(m.content), 'tool'); H('<|end|>');
      } else if (m.role === 'user') { H('<|start|>'); H('user'); H('<|message|>'); out.add(m.content, 'user'); H('<|end|>'); }
      else out.w('r', `Pesan ${m.role} di tengah percakapan HILANG tanpa pesan error: template gpt-oss hanya memakai pesan pertama sebagai developer.`);
    });
    if (o.addGen) { H('<|start|>'); H('assistant'); }
    return out;
  };
  // ---- Gemma 4 ----
  const QQ = '<|"|>';
  const dictKeys = (o) => Object.keys(o).sort();
  const fmtArg = (v, escKeys = true) => {
    if (v === null || v === undefined) return 'null';
    if (typeof v === 'string') return QQ + v + QQ;
    if (typeof v === 'boolean') return v ? 'true' : 'false';
    if (Array.isArray(v)) return '[' + v.map((x) => fmtArg(x, escKeys)).join(',') + ']';
    if (typeof v === 'object') return '{' + dictKeys(v).map((k) => (escKeys ? QQ + k + QQ : k) + ':' + fmtArg(v[k], escKeys)).join(',') + '}';
    return String(v);
  };
  const fmtParams = (props) => dictKeys(props).map((k) => {
    const v = props[k], T = String(v.type || '').toUpperCase(); let s = k + ':{', comma = false;
    if (v.description) { s += 'description:' + QQ + v.description + QQ; comma = true; }
    if (T === 'STRING' && v.enum) { s += (comma ? ',' : '') + 'enum:' + fmtArg(v.enum); comma = true; }
    if (v.nullable) { s += (comma ? ',' : '') + 'nullable:true'; comma = true; }
    return s + (comma ? ',' : '') + 'type:' + QQ + T + QQ + '}';
  }).join(',');
  const fmtDecl = (tool) => {
    const f = tool.function, P = f.parameters; let s = 'declaration:' + f.name + '{description:' + QQ + f.description + QQ;
    if (P) { s += ',parameters:{'; if (P.properties) s += 'properties:{' + fmtParams(P.properties) + '},'; if (P.required) s += 'required:[' + P.required.map((x) => QQ + x + QQ).join(',') + '],'; if (P.type) s += 'type:' + QQ + String(P.type).toUpperCase() + QQ + '}'; }
    return (s + '}').trim();
  };
  const toolResp = (name, body) => '<|tool_response>' + (body && typeof body === 'object' ? 'response:' + name + '{' + dictKeys(body).map((k) => k + ':' + fmtArg(body[k], false)).join(',') + '}' : 'response:' + name + '{value:' + fmtArg(body, false) + '}') + '<tool_response|>';
  const stripThinking = (text) => text.split('<channel|>').map((p) => (p.includes('<|channel>') ? p.split('<|channel>')[0] : p)).join('').trim();
  TPL.gemma4 = (ms, o) => {
    const out = new Out(), H = (txt) => out.add(txt, 'tpl', 1); let prevType = null, prevNT = null, loop = ms;
    H('<bos>');
    if (o.think || o.tools || (ms.length && (ms[0].role === 'system' || ms[0].role === 'developer'))) {
      H('<|turn>'); H('system\n');
      if (o.think) { H('<|think|>'); H('\n'); prevType = 'think'; }
      if (ms.length && (ms[0].role === 'system' || ms[0].role === 'developer')) { out.add(String(ms[0].content).trim(), 'system'); loop = ms.slice(1); }
      if (o.tools) { o.tools.forEach((t) => { H('<|tool>'); out.add(fmtDecl(t), 'tool'); H('<tool|>'); }); prevType = 'tool'; }
      H('<turn|>'); H('\n');
      if (o.think && !(ms.length && ms[0].role === 'system')) out.w('g', 'enable_thinking: template membuat giliran system sendiri berisi token <|think|>.');
    }
    let lastUser = -1; loop.forEach((m, i) => { if (m.role === 'user') lastUser = i; });
    loop.forEach((m, i) => {
      if (m.role === 'tool') return;
      prevType = null;
      const role = m.role === 'assistant' ? 'model' : m.role;
      if (!(role === 'model' && prevNT === 'assistant')) { H('<|turn>'); H(role + '\n'); }
      if (hasThink(m) && i > lastUser) { H('<|channel>'); H('thought\n'); out.add(m.thinking, 'thinking'); H('\n'); H('<channel|>'); }
      else if (hasThink(m)) out.w('y', 'Gemma 4 (preserve_thinking=false): thinking sebelum pertanyaan user terakhir tidak dirender.');
      let trOut = false;
      if (hasTC(m)) {
        m.tool_calls.forEach((tc) => { const f = tc.function; H('<|tool_call>'); H('call:' + f.name + '{'); if (f.arguments && typeof f.arguments === 'object') out.add(dictKeys(f.arguments).map((k) => k + ':' + fmtArg(f.arguments[k], false)).join(','), 'assistant'); else if (typeof f.arguments === 'string') throw new Error('TemplateError: chat_template: tool_calls[].function.arguments must be a JSON object (mapping), not a string.'); H('}'); H('<tool_call|>'); });
        prevType = 'tool_call';
        for (let k = i + 1; k < loop.length; k++) {
          const f = loop[k]; if (f.role !== 'tool') break;
          let name = f.name || 'unknown'; m.tool_calls.forEach((tc) => { if (tc.id && tc.id === f.tool_call_id) name = tc.function.name; });
          out.add(toolResp(name, f.content), 'tool'); trOut = true; prevType = 'tool_response';
        }
      }
      const cap = role === 'model' ? stripThinking(String(m.content || '')) : String(m.content || '').trim();
      out.add(cap, roleOf(m));
      const has = cap.trim().length > 0;
      let nextRole = null, found = false; for (let j = i + 1; j < loop.length; j++) if (loop[j].role !== 'tool') { nextRole = loop[j].role; found = true; break; }
      const cont = role === 'model' && nextRole === 'assistant' && (!hasTC(m) || trOut);
      if (prevType === 'tool_call' && !trOut) H('<|tool_response>');
      else if (cont) { /* giliran model berlanjut */ }
      else if (!(trOut && !has && !found)) { H('<turn|>'); H('\n'); }
      prevNT = m.role;
    });
    if (o.addGen) { if (prevType !== 'tool_response' && prevType !== 'tool_call') { H('<|turn>'); H('model\n'); } else if (prevType === 'tool_response' && o.think) { H('<|channel>'); H('thought\n'); } }
    return out;
  };
  TPL.phi4mini = (ms, o) => {
    const out = new Out();
    ms.forEach((m) => { out.add('<|' + m.role + '|>', 'tpl', 1); out.add(m.content, roleOf(m)); out.add('<|end|>', 'tpl', 1); });
    if (o.addGen) out.add('<|assistant|>', 'tpl', 1); else out.add('<|endoftext|>', 'tpl', 1);
    dropWarn(out, ms, o, 'Phi-4-mini');
    if (o.tools) out.w('y', 'Phi-4-mini hanya membaca tool dari field "tools" di dalam pesan system, bukan dari parameter tools=.');
    return out;
  };
  TPL.olmo2 = (ms, o) => {
    const out = new Out();
    out.add('<|endoftext|>', 'tpl', 1);
    ms.forEach((m, i) => {
      const last = i === ms.length - 1;
      if (m.role === 'system') { out.add('<|system|>\n', 'tpl', 1); out.add(m.content, 'system'); out.add('\n', 'tpl', 1); }
      else if (m.role === 'user') { out.add('<|user|>\n', 'tpl', 1); out.add(m.content, 'user'); out.add('\n', 'tpl', 1); }
      else if (m.role === 'assistant') { out.add('<|assistant|>\n', 'tpl', 1); out.add(m.content, 'assistant'); out.add('<|endoftext|>', 'tpl', 1); if (!last) out.add('\n', 'tpl', 1); }
      else out.w('r', `Pesan ${m.role} tidak dirender template OLMo-2 (hilang tanpa pesan).`);
      if (last && o.addGen) out.add('<|assistant|>\n', 'tpl', 1);
    });
    out.w('y', 'Penanda <|user|>, <|assistant|>, <|system|> ditulis sebagai TEKS biasa: masing-masing pecah menjadi 5 token, dan pengguna bisa mengetiknya.');
    dropWarn(out, ms, o, 'OLMo-2');
    return out;
  };
  const CONT_TAG = 'CONTINUE_FINAL_MESSAGE_TAG ';
  /** render(tplKey, msgs, {addGen, cont, think, tools}) → {s, segs, warn} atau {err} — meniru apply_chat_template(tokenize=False) */
  const render = (key, msgs, o) => {
    if (o.addGen && o.cont) return { err: 'ValueError: continue_final_message and add_generation_prompt are not compatible.' };
    const ms = msgs.map((m) => { const x = Object.assign({}, m); if (!hasTC(x)) delete x.tool_calls; return x; });
    if (o.cont) { if (!ms.length) return { err: 'ValueError: continue_final_message is set but the conversation is empty!' }; ms[ms.length - 1].content = String(ms[ms.length - 1].content || '') + CONT_TAG; }
    let out; try { out = TPL[key](ms, o); } catch (e) { return { err: e.message }; }
    let segs = out.segs, s = segs.map((x) => x.t).join('');
    if (o.cont) {
      const fin = String(msgs[msgs.length - 1].content || '').trim(), tag = CONT_TAG.trim(), loc = s.lastIndexOf(tag);
      if (loc < 0 || !s.includes(fin)) return { err: 'ValueError: continue_final_message is set but the final message does not appear in the chat after applying the chat template!' };
      const keep = []; let pos = 0;
      for (const g of segs) { if (pos >= loc) break; const t = pos + g.t.length > loc ? g.t.slice(0, loc - pos) : g.t; if (t) keep.push({ t, r: g.r, inj: g.inj }); pos += g.t.length; }
      if (s.slice(loc, loc + CONT_TAG.length) !== CONT_TAG) { while (keep.length) { const g = keep[keep.length - 1]; g.t = g.t.replace(/\s+$/, ''); if (g.t) break; keep.pop(); } }
      segs = keep; s = segs.map((x) => x.t).join('');
      out.w('g', 'continue_final_message: pesan terakhir dibiarkan terbuka tanpa penutup giliran (prefill).');
    }
    return { s, segs, warn: out.warn };
  };
  M22.render = render; M22.pyjson = pyjson;

  /* ---- tokenisasi: eksak untuk SmolLM2 (aset tokenizer) dan gpt-oss / Phi-4-mini (o200k_base); perkiraan untuk lainnya ---- */
  const TOK = {};
  const tokSmol = () => (TOK.smol = TOK.smol || TXT.tok.load(Object.assign({}, TC.tokSmolLM2, { pattern: TC.tokSmolLM2.pat })));
  const tokO200k = () => (TOK.o200k = TOK.o200k || TXT.tok.load(VAI.assets['tok-modern']));
  const EXACT = { smollm2: 'SmolLM2 (tokenizer resmi dibundel)', gptoss: 'o200k_base = vocab teks gpt-oss', phi4mini: 'o200k_base (diuji pada semua render Phi-4-mini di aset)' };
  const enc8 = new TextEncoder();
  /** tokenize(key, s) → {ids, o, exact}; special token dikenali utuh dari tabel template (seperti default HF) */
  const tokenize = (key, s) => {
    const sp = (TC.templates[key] || {}).special || {}, keys = Object.keys(sp).sort((a, b) => b.length - a.length);
    const tk = key === 'smollm2' ? tokSmol() : tokO200k(), exact = !!EXACT[key], ids = [], o = [];
    const plain = (text, base) => {
      const cps = Array.from(text), b2c = []; let ci = 0;
      cps.forEach((ch) => { const n = enc8.encode(ch).length; for (let k = 0; k < n; k++) b2c.push(ci); ci += ch.length; });
      let bo = 0;
      for (const id of tk.encode(text)) { ids.push(id === undefined ? -1 : id); o.push(base + (b2c[bo] != null ? b2c[bo] : ci)); bo += id === undefined ? 1 : tk.bytesOf(id).length; }
    };
    let last = 0;
    if (keys.length) for (const m of s.matchAll(new RegExp(keys.map(escRe).join('|'), 'g'))) { if (m.index > last) plain(s.slice(last, m.index), last); ids.push(sp[m[0]]); o.push(m.index); last = m.index + m[0].length; }
    if (last < s.length) plain(s.slice(last), last);
    return { ids, o, exact };
  };
  M22.tokenize = tokenize;
  const tokText = (s, o, i) => s.slice(o[i], i + 1 < o.length ? o[i + 1] : s.length);
  const flagKey = (key, f) => { const th = key === 'qwen3' ? (f.think === false ? '0' : '') : key === 'gemma4' ? (f.think ? '1' : '') : ''; return `${f.addGen ? 1 : 0}${f.cont ? 1 : 0}|${th}`; };
  const presetFlags = (p) => ({ addGen: p === 'C3P' || p === 'CMIDSYS', cont: p === 'CPREFILL' });
  const presetMsgs = (p) => clone(TC.presets[p]).map((m) => { const x = { role: m.role, content: m.content }; if (m.reasoning_content) x.thinking = m.reasoning_content; ['tool_calls', 'name', 'tool_call_id'].forEach((k) => { if (m[k] !== undefined) x[k] = m[k]; }); return x; });
  /** semua kunci render resmi di aset → {key, preset, flags} untuk uji paritas */
  const parityCases = () => { const out = []; Object.keys(TC.renders).forEach((key) => { if (key === 'dsv4') return; Object.keys(TC.renders[key]).forEach((k) => { const [p, fl, th] = k.split('|'); out.push({ key, k, p, f: { addGen: fl[0] === '1', cont: fl[1] === '1', think: key === 'qwen3' ? (th === '0' ? false : undefined) : key === 'gemma4' ? th === '1' : undefined } }); }); }); return out; };
  M22.parity = () => { let ok = 0, n = 0, okTok = 0, nTok = 0; const bad = []; parityCases().forEach((c) => { const ref = TC.renders[c.key][c.k]; n++; const r = render(c.key, presetMsgs(c.p), Object.assign({ tools: c.p === 'CTOOL' ? TC.tools : null }, c.f)); if (ref.err ? !!r.err : r.s === ref.s) ok++; else bad.push(c.key + ' ' + c.k); if (EXACT[c.key] && ref.s) { nTok++; const t = tokenize(c.key, ref.s); if (t.ids.length === ref.ids.length && t.ids.every((v, i) => v === ref.ids[i])) okTok++; else bad.push('tok ' + c.key + ' ' + c.k); } }); return { ok, n, okTok, nTok, bad }; };
  const dsvSegs = (s) => { // peran per bagian vektor resmi DeepSeek-V4 (tanpa perender JS: encoder Python resmi)
    const segs = [], re = /<｜begin▁of▁sentence｜>|<｜User｜>|<｜Assistant｜>|<think>|<\/think>|<｜end▁of▁sentence｜>/g; let last = 0, role = 'system';
    for (const m of s.matchAll(re)) { if (m.index > last) segs.push({ t: s.slice(last, m.index), r: role, inj: false }); segs.push({ t: m[0], r: 'tpl', inj: true }); last = m.index + m[0].length; role = m[0] === '<｜User｜>' ? 'user' : m[0] === '<｜Assistant｜>' || m[0] === '</think>' ? 'assistant' : m[0] === '<think>' ? 'thinking' : role; }
    if (last < s.length) segs.push({ t: s.slice(last), r: role, inj: false });
    return segs;
  };

  /* =====================================================================
     HERO — C3: tiga pesan → string → 38 token; token yang dilatih disorot (data aset nyata)
     ===================================================================== */
  VAI.lab('hero-m22', (el) => {
    if (!TC) return;
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Animasi: percakapan C3 menjadi string lalu 38 token SmolLM2; 8 token jawaban dilatih');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'SmolLM2-135M-Instruct · token resmi · C3'; el.appendChild(cap);
    const ctx = cv.getContext('2d'), mc = TC.maskContoh[0];
    const toks = mc.ids.map((id, i) => ({ id, text: tokText(mc.s, mc.o, i), m: mc.mask[i] }));
    const roleAt = (i) => (i >= 3 && i <= 9 ? 'system' : i >= 15 && i <= 23 ? 'user' : i >= 30 && i <= 35 ? 'assistant' : 'tpl');
    let w = 300, h = 300, stage = 0, timer = 0, visible = true;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const draw = () => {
      const th = Plot.theme(), fs = w < 420 ? 11 : 12.5, x0 = 14; ctx.clearRect(0, 0, w, h);
      Plot.text(ctx, Plot.fitText(ctx, ['Percakapan = satu deret token', 'Satu deret token'], w - 28, { size: fs + 1.5, weight: 700, theme: th }), x0, 26, { theme: th, size: fs + 1.5, weight: 700, color: th.ink });
      const msgs = [['system', 'Jawab singkat.'], ['user', 'Apa warna bendera Indonesia?'], ['assistant', 'Merah dan putih.']];
      let y = 42; const bh = fs + 12;
      msgs.forEach(([r, t], k) => { const col = colOf(th, r === 'assistant' ? 'assistant' : r); ctx.save(); ctx.globalAlpha = stage === 0 ? 0.28 : 0.12; ctx.fillStyle = col; Plot.rrect(ctx, x0, y, w - 28, bh, 6); ctx.fill(); ctx.restore(); ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = stage === 0 ? 1.8 : 1; Plot.rrect(ctx, x0 + 0.5, y + 0.5, w - 29, bh - 1, 6); ctx.stroke(); ctx.restore(); Plot.text(ctx, Plot.fitText(ctx, [`{"role": "${r}", "content": "${t}"}`, `${r}: ${t}`], w - 44, { size: fs - 1, mono: true, theme: th }), x0 + 8, y + bh / 2 + 4, { theme: th, size: fs - 1, mono: true, color: th.ink }); y += bh + 4; });
      y += 6;
      Plot.text(ctx, stage >= 1 ? '↓ template SmolLM2 → 149 karakter → 38 token' : '↓ render + tokenisasi', x0, y + 8, { theme: th, size: fs - 1, color: stage >= 1 ? th.accent : th.muted });
      y += 18;
      const ids = stage >= 1;
      const chips = toks.map((t, i) => ({ text: t.text, id: stage === 2 ? (t.m ? t.id : '−100') : t.id, color: stage === 2 && !t.m ? th.line2 : colOf(th, roleAt(i)) }));
      const avail = h - y - 50; let size = 9;
      for (const sz of [14, 13, 12, 11, 10]) { if (Plot.tokensHeight(ctx, chips, w - 28, { theme: th, size: sz, pad: 3, gap: 3, rowGap: 5, showIds: ids }) <= avail) { size = sz; break; } }
      const res = Plot.tokens(ctx, chips, x0, y, w - 28, { theme: th, size, pad: 3, gap: 3, rowGap: 5, showIds: ids, alpha: stage >= 1 ? 0.28 : 0.1 });
      const chipH = size + 6;
      ctx.save(); res.boxes.forEach((b) => { if (toks[b.i].id === 1 || toks[b.i].id === 2) { ctx.strokeStyle = th.yellow; ctx.lineWidth = 2.2; Plot.rrect(ctx, b.x + 1, b.y + 1, b.w - 2, chipH - 2, 5); ctx.stroke(); } if (stage === 2 && toks[b.i].m) { ctx.strokeStyle = th.green; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.moveTo(b.x, b.y + chipH + 1.5); ctx.lineTo(b.x + b.w, b.y + chipH + 1.5); ctx.stroke(); } }); ctx.restore();
      const yb = Math.max(y + res.height + 18, h - 38);
      if (yb < h - 22) Plot.text(ctx, Plot.fitText(ctx, [stage === 2 ? 'SFT: hanya 8 dari 37 target menyumbang loss (21,6%)' : 'model tetap memprediksi token berikutnya', stage === 2 ? '8/37 target dilatih' : 'prediksi token berikutnya'], w - 28, { size: fs, theme: th }), x0, yb, { theme: th, size: fs, color: stage === 2 ? th.green : th.ink2, weight: 600 });
    };
    const loop = () => { clearTimeout(timer); if (!visible || reduced()) return; stage = (stage + 1) % 3; draw(); timer = setTimeout(loop, stage === 2 ? 3200 : 2000); };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible) { clearTimeout(timer); timer = setTimeout(loop, 1600); } }).observe(el);
    size(); stage = reduced() ? 2 : 0; draw();
  }, { eager: true });

  /* =====================================================================
     LAB — Base Model vs Chat Model (aset base-vs-chat)
     ===================================================================== */
  const CTL = /(<\|im_end\|>|<\|endoftext\|>|<\|im_start\|>|<\|turn>|<turn\|>|<\|turn\|>|<bos>)/g;
  const showOut = (txt, opt) => {
    const parts = String(txt).split(CTL);
    return parts.map((p, i) => {
      if (i % 2 === 0) return esc(p);
      if (!opt.ctl) return '';
      if (opt.input) return `<span class="ctl ctin">${esc(p)}</span>`;
      const cls = p === '<|im_end|>' ? 'ctl' : p === '<|endoftext|>' ? 'ctl eot' : opt.mark === false ? 'ctl eot' : 'ctl bad';
      return `<span class="${cls}">${esc(p)}</span>`;
    }).join('');
  };
  const pill = (txt, cls) => `<span class="m22-pill ${cls || ''}">${txt}</span>`;
  const outCard = (title, row, opt, extra) => `<div class="m22-card"><h5>${title} ${row.stop ? pill('berhenti sendiri', 'ok') : pill('terpotong di 64', 'no')} ${pill(row.n + ' token baru')}${extra || ''}</h5><pre>${showOut(row.out, opt) || '<span class="muted">(kosong)</span>'}</pre>${opt.inp && row.in ? `<div class="inp"><b>Masukan persis (${row.nin} token):</b><pre>${showOut(row.in, { ctl: true, input: true })}</pre></div>` : opt.inp ? `<div class="inp"><b>Masukan persis (${row.nin} token):</b> teks prompt mentah, tanpa template.</div>` : ''}</div>`;
  const bvcSummary = () => { const f = (rows) => ({ stop: rows.filter((r) => r.stop).length, avg: rows.reduce((a, r) => a + r.n, 0) / rows.length }); return { base: f(BVC.base), inst: f(BVC.inst), chatml: f(BVC.baseChatml) }; };
  VAI.lab('lab-base-vs-chat', (el) => {
    const { c, r } = kit(el);
    if (!BVC) { r('out').innerHTML = '<p class="muted">Aset base-vs-chat tidak termuat.</p>'; return; }
    let cur = 0;
    const tensors = BVC.bobot.tensor.slice().sort((a, b) => b[1] - a[1]);
    const hist = Plot.mount(r('hist'), ({ ctx, w, h, theme }) => {
      const a = Plot.area(w, h, { l: 48, r: 10, t: 22, b: 40 }), n = tensors.length, lo = 0.005, hi = 0.5;
      const { sy } = Plot.axes(ctx, a, { x: [0, n], y: [lo, hi], ylog: true, theme, xlabel: 'tensor (diurutkan, 272)', ylabel: '‖ΔW‖/‖W‖' });
      const bw = a.w / n;
      tensors.forEach((t, i) => { const y = sy(Math.max(lo, t[1])); ctx.fillStyle = i < 3 ? theme.accent : theme.violet; ctx.globalAlpha = 0.85; ctx.fillRect(a.x0 + i * bw, y, Math.max(1, bw - 0.4), a.y1 - y); });
      ctx.globalAlpha = 1;
      const gy = sy(BVC.bobot.global); ctx.save(); ctx.strokeStyle = theme.ink; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(a.x0, gy); ctx.lineTo(a.x1, gy); ctx.stroke(); ctx.restore();
      Plot.text(ctx, Plot.fitText(ctx, [`global ${idn(BVC.bobot.global * 100, 2)}%`, `${idn(BVC.bobot.global * 100, 1)}%`], 120, { size: 11, theme }), a.x1 - 4, gy - 5, { theme, size: 11, align: 'right', color: theme.ink });
      Plot.text(ctx, Plot.fitText(ctx, [`terbesar: ${tensors[0][0]} ${idn(tensors[0][1], 3)}`, `max ${idn(tensors[0][1], 3)}`], a.w - 140, { size: 11, mono: true, theme }), a.x0 + 6, a.y0 + 10, { theme, size: 11, mono: true, color: theme.accent });
    }, { height: 222 });
    const list = () => { const lang = c('lang').value; return BVC.prompts.map((p, i) => ({ p, i })).filter((x) => lang === 'all' || x.p.lang === lang); };
    const buildList = () => { const L = list(); if (!L.some((x) => x.i === cur)) cur = L[0].i; r('psel').innerHTML = L.map((x) => `<option value="${x.i}" ${x.i === cur ? 'selected' : ''}>${esc(x.p.p)}</option>`).join(''); r('plist').innerHTML = L.map((x) => `<button type="button" class="btn sm ${x.i === cur ? 'on' : ''}" data-i="${x.i}" title="${esc(x.p.p)}">${esc(x.p.p.length > 30 ? x.p.p.slice(0, 29) + '…' : x.p.p)}</button>`).join(''); };
    const draw = () => {
      const opt = { ctl: c('ctl').checked, inp: c('inp').checked }, i = cur;
      let html = outCard('Base · SmolLM2-135M', BVC.base[i], opt) + outCard('Instruct · SmolLM2-135M-Instruct', BVC.inst[i], opt);
      if (c('third').checked) html += outCard('Base + string ChatML', BVC.baseChatml[i], opt, ' ' + pill('format yang tidak pernah dilatih', 'mid'));
      r('cards').innerHTML = html;
      const S = bvcSummary();
      r('out').innerHTML = stat(`${S.base.stop}/20 · ${S.inst.stop}/20 · ${S.chatml.stop}/20`, 'berhenti sendiri: base · Instruct · base+ChatML', 'acc') + stat(`${idn(S.base.avg, 1)} · ${idn(S.inst.avg, 1)} · ${idn(S.chatml.avg, 1)}`, 'rata-rata token baru') + stat(idn(BVC.bobot.global * 100, 2) + '%', 'perubahan bobot global', 'cyan') + stat(idn(BVC.bobot.identikPersen, 2) + '%', 'elemen bobot identik');
      buildList();
    };
    const cfgRow = ([k, a, b]) => { const same = JSON.stringify(a) === JSON.stringify(b); return `<tr><td><code>${esc(k)}</code></td><td>${esc(JSON.stringify(a))}</td><td>${same ? '=' : `<b style="color:var(--accent)">${esc(JSON.stringify(b))}</b>`}</td></tr>`; };
    const KEY = ['num_hidden_layers', 'hidden_size', 'num_attention_heads', 'num_key_value_heads', 'vocab_size', 'tie_word_embeddings'];
    const cfgRows = BVC.config.filter(([k, a, b]) => KEY.includes(k) || JSON.stringify(a) !== JSON.stringify(b)).map(cfgRow).join('');
    const cfgAll = BVC.config.map(cfgRow).join(''), nSame = BVC.config.filter(([, a, b]) => JSON.stringify(a) === JSON.stringify(b)).length;
    r('wstat').innerHTML = `<h4>Selisih bobot</h4><table><tr><td>tensor</td><td>${BVC.model.tensor} (sama nama)</td></tr><tr><td>parameter</td><td>${idn(BVC.model.param)}</td></tr><tr><td>perubahan global</td><td>${idn(BVC.bobot.global * 100, 2)}%</td></tr><tr><td>elemen identik</td><td>${idn(BVC.bobot.identikPersen, 2)}%</td></tr><tr><td>kosinus terkecil</td><td>${idn(Math.min(...BVC.bobot.tensor.map((t) => t[2])), 3)}</td></tr><tr><td>&lt;|im_end|&gt; (baris 2)</td><td>berubah ${idn(BVC.bobot.kontrol['<|im_end|>'].rel * 100, 1)}%</td></tr></table>`;
    r('cfg').innerHTML = `<h4>config.json: base vs Instruct</h4><div class="table-wrap"><table><thead><tr><th>field</th><th>base</th><th>Instruct</th></tr></thead><tbody>${cfgRows}</tbody></table></div><details><summary class="small">Semua ${BVC.config.length} field (${nSame} identik)</summary><div class="table-wrap"><table><thead><tr><th>field</th><th>base</th><th>Instruct</th></tr></thead><tbody>${cfgAll}</tbody></table></div></details><p class="small muted mb0">Semua field arsitektur sama (=). Hanya ID token yang berbeda: eos pindah dari <code>&lt;|endoftext|&gt;</code> (0) ke <code>&lt;|im_end|&gt;</code> (2).</p>`;
    r('plist').addEventListener('click', (e) => { const b = e.target.closest('button[data-i]'); if (!b) return; cur = +b.dataset.i; draw(); });
    r('psel').addEventListener('change', () => { cur = +r('psel').value; });
    el.addEventListener('change', draw);
    draw(); hist.redraw();
  });

  /* =====================================================================
     LAB — Perender Template Chat
     ===================================================================== */
  VAI.lab('lab-perender-template', (el) => {
    const { c, r } = kit(el);
    if (!TC) { r('out').innerHTML = '<p class="muted">Aset template-chat tidak termuat.</p>'; return; }
    const PRESETS = Object.keys(TC.presets);
    const st = { preset: 'C3', msgs: presetMsgs('C3'), dirty: false };
    let last = null;
    const tokP = Plot.mount(r('tok'), ({ ctx, w, h, theme }) => {
      if (!last || !last.toks) return;
      const showIds = c('ids').checked && last.exact;
      const chips = last.toks.map((t) => ({ text: t.text, id: showIds ? t.id : null, color: colOf(theme, t.r) }));
      const res = Plot.tokens(ctx, chips, 4, 6, w - 8, { theme, size: w < 520 ? 11 : 12, showIds, alpha: 0.24 });
      ctx.save(); res.boxes.forEach((b) => { const t = last.toks[b.i]; if (t.sp) { ctx.strokeStyle = colOf(theme, t.r); ctx.lineWidth = 2.6; Plot.rrect(ctx, b.x + 1.2, b.y + 1.2, b.w - 2.4, (showIds ? b.h - 12 : b.h) - 2.4, 5); ctx.stroke(); } }); ctx.restore();
      const need = Math.max(48, Math.ceil(res.height) + 14); if (Math.abs(need - h) > 2) requestAnimationFrame(() => tokP.setHeight(need));
    }, { height: 120 });
    const rawHtml = (segs, key) => {
      const sp = Object.keys((TC.templates[key] || {}).special || {}).sort((a, b) => b.length - a.length), spRe = sp.length ? new RegExp('(' + sp.map(escRe).join('|') + ')', 'g') : null;
      return segs.map((g) => { const cls = g.r === 'tpl' ? 'r-tpl' : 'r-' + g.r; const parts = spRe ? g.t.split(spRe) : [g.t]; return `<span class="${cls}">${parts.map((p, i) => (i % 2 ? `<span class="sp">${esc(p)}</span>` : esc(p).replace(/\n/g, '<span class="nl">↵</span>\n'))).join('')}</span>`; }).join('');
    };
    const renderMsgs = () => {
      const key = c('tpl').value;
      if (key === 'dsv4') { r('msgs').innerHTML = `<div class="info-panel"><b>Masukan vektor uji resmi DeepSeek-V4</b> (encoder Python <code>encoding_dsv4.py</code>, tanpa Jinja; tidak bisa disunting di lab):<ol class="small mb0">${TC.templates.dsv4.input.map((m) => `<li><code>${esc(m.role)}</code>: ${esc(m.content)}${m.reasoning_content ? ` <span class="muted">(thinking: ${esc(m.reasoning_content)})</span>` : ''}</li>`).join('')}</ol></div>`; return; }
      r('msgs').innerHTML = st.msgs.map((m, i) => `<div class="m22-msg" data-role="${esc(m.role)}" data-i="${i}"><select aria-label="Peran pesan ${i + 1}" data-f="role">${['system', 'user', 'assistant', 'tool'].map((x) => `<option ${x === m.role ? 'selected' : ''}>${x}</option>`).join('')}</select><textarea rows="1" aria-label="Isi pesan ${i + 1}" data-f="content">${esc(m.content)}</textarea><button type="button" class="btn sm m22-del" data-f="del" aria-label="Hapus pesan ${i + 1}">×</button>${m.role === 'assistant' ? `<input class="m22-extra" type="text" data-f="thinking" placeholder="thinking / reasoning_content (opsional)" aria-label="Thinking pesan ${i + 1}" value="${esc(m.thinking || '')}">` : ''}${hasTC(m) ? `<div class="m22-extra small muted">tool_calls: <code>${esc(m.tool_calls.map((t) => t.function.name + '(' + JSON.stringify(t.function.arguments) + ')').join(', '))}</code> (tidak bisa disunting)</div>` : ''}</div>`).join('');
    };
    const syncToggles = () => {
      const key = c('tpl').value, dsv = key === 'dsv4';
      r('thinkwrap').style.display = key === 'qwen3' || key === 'gemma4' ? '' : 'none';
      ['gen', 'cont'].forEach((n) => { c(n).closest('div').style.display = dsv ? 'none' : ''; });
      c('add').style.display = c('reset').style.display = r('presets').style.display = dsv ? 'none' : '';
    };
    const compute = () => {
      const key = c('tpl').value, T = TC.templates[key];
      let res, toks = null, exact = false, srcLabel = '';
      if (key === 'dsv4') {
        const ref = TC.renders.dsv4['VEKTOR|00|'];
        res = { s: ref.s, segs: dsvSegs(ref.s), warn: [['g', 'Template ini bukan Jinja: DeepSeek-V4 merilis encoder Python resmi beserta vektor uji. Lab menampilkan vektor uji resmi apa adanya.'], ['g', 'Mode chat: </think> langsung sesudah <｜Assistant｜> pada giliran lama; giliran terakhir menulis <think>…</think>.']] };
        toks = { ids: ref.ids, o: ref.o }; exact = true; srcLabel = 'vektor uji resmi encoding/tests';
      } else {
        const f = { addGen: c('gen').checked, cont: c('cont').checked, think: key === 'qwen3' ? (c('think').checked ? undefined : false) : key === 'gemma4' ? c('think').checked : undefined, tools: st.msgs.some(hasTC) || st.preset === 'CTOOL' ? TC.tools : null };
        res = render(key, st.msgs, f);
        if (!res.err) {
          const ref = !st.dirty && TC.renders[key][`${st.preset}|${flagKey(key, f)}`];
          if (ref && ref.s === res.s) { toks = { ids: ref.ids, o: ref.o }; exact = true; srcLabel = 'praterhitung (tokenizer resmi, Python)'; }
          else { const t = tokenize(key, res.s); toks = t; exact = t.exact; srcLabel = t.exact ? 'dihitung di browser: ' + EXACT[key] : 'PERKIRAAN: tokenizer asli tidak dibundel, dipakai o200k_base'; if (ref && ref.s !== res.s) console.warn('[M22] render JS berbeda dari render resmi', key, st.preset); }
        }
      }
      if (res.err) {
        last = null; tokP.redraw();
        r('raw').innerHTML = `<span style="color:var(--red)">${esc(res.err)}</span>`;
        r('warn').innerHTML = `<div class="m22-warn r">apply_chat_template melempar error; aplikasi tidak menerima string apa pun.</div>`;
        r('out').innerHTML = stat('error', 'hasil render', 'acc');
        return;
      }
      const segStart = []; let pos = 0; res.segs.forEach((g) => { segStart.push(pos); pos += g.t.length; });
      const segAt = (ofs) => { let lo = 0, hi = res.segs.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (segStart[m] <= ofs) lo = m; else hi = m - 1; } return res.segs[lo] || { r: 'tpl', inj: true }; };
      const spIds = new Set(Object.values(T.special || {}));
      const list = toks.ids.map((id, i) => { const g = segAt(toks.o[i]); return { id, text: tokText(res.s, toks.o, i), r: g.r, inj: g.inj, sp: spIds.has(id) }; });
      last = { toks: list.slice(0, 600), exact };
      r('raw').innerHTML = rawHtml(res.segs, key);
      r('warn').innerHTML = (res.warn || []).map(([lvl, t]) => `<div class="m22-warn ${lvl}">${esc(t)}</div>`).join('');
      const nSp = list.filter((t) => t.sp).length, nInj = list.filter((t) => t.inj).length, n = list.length;
      r('out').innerHTML = stat((exact ? '' : '≈ ') + idn(n), exact ? 'token (eksak)' : 'token (perkiraan)', 'acc') + stat(idn(nSp), 'special token') + stat(idn(nInj), 'disuntik template', 'cyan') + stat(idn(n - nInj), 'dari isi pesan') + stat(idn(res.s.length), 'karakter');
      r('info').innerHTML = `<h4>${esc(T.nama)}</h4><table><tr><td>repo</td><td><code>${esc(T.repo)}</code></td></tr><tr><td>revisi</td><td><code>${esc(T.sha.slice(0, 7))}</code></td></tr><tr><td>lisensi</td><td>${esc(T.lisensi)}</td></tr><tr><td>repo dibuat</td><td>${esc(T.dibuat)}</td></tr><tr><td>token</td><td>${esc(srcLabel)}</td></tr></table>${T.jinja ? `<details><summary>Teks Jinja asli (${idn(T.nJinja)} karakter)</summary><pre class="m22-raw" style="max-height:220px">${esc(T.jinja)}</pre></details>` : ''}`;
      tokP.redraw();
    };
    const run = VAI.debounce(compute, 90);
    r('presets').innerHTML = PRESETS.map((p) => `<button type="button" class="btn sm ${p === st.preset ? 'on' : ''}" data-p="${p}">${esc(TC.presetLabel[p] || p)}</button>`).join('');
    const loadPreset = (p) => { st.preset = p; st.msgs = presetMsgs(p); st.dirty = false; const f = presetFlags(p); c('gen').checked = f.addGen; c('cont').checked = f.cont; r('presets').querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.p === p)); renderMsgs(); compute(); };
    r('presets').addEventListener('click', (e) => { const b = e.target.closest('button[data-p]'); if (b) loadPreset(b.dataset.p); });
    r('msgs').addEventListener('input', (e) => { const box = e.target.closest('.m22-msg'); if (!box) return; const m = st.msgs[+box.dataset.i], f = e.target.dataset.f; if (f === 'content') m.content = e.target.value; if (f === 'thinking') { if (e.target.value) m.thinking = e.target.value; else delete m.thinking; } st.dirty = true; run(); });
    r('msgs').addEventListener('change', (e) => { const box = e.target.closest('.m22-msg'); if (!box || e.target.dataset.f !== 'role') return; const m = st.msgs[+box.dataset.i]; m.role = e.target.value; if (m.role !== 'assistant') { delete m.thinking; delete m.tool_calls; } st.dirty = true; renderMsgs(); compute(); });
    r('msgs').addEventListener('click', (e) => { const b = e.target.closest('[data-f=del]'); if (!b) return; st.msgs.splice(+b.closest('.m22-msg').dataset.i, 1); st.dirty = true; renderMsgs(); compute(); });
    c('add').addEventListener('click', () => { const lr = st.msgs.length ? st.msgs[st.msgs.length - 1].role : 'assistant'; st.msgs.push({ role: lr === 'user' ? 'assistant' : 'user', content: '' }); st.dirty = true; renderMsgs(); compute(); });
    c('reset').addEventListener('click', () => loadPreset(st.preset));
    c('tpl').addEventListener('change', () => { const key = c('tpl').value; c('think').checked = key === 'qwen3'; syncToggles(); renderMsgs(); compute(); });
    ['gen', 'cont', 'think', 'ids'].forEach((n) => c(n).addEventListener('change', compute));
    c('think').checked = c('tpl').value === 'qwen3';
    syncToggles(); renderMsgs(); compute();
  });

  /* =====================================================================
     LAB 3D — Percakapan sebagai Aliran Token
     ===================================================================== */
  const SYN = { S: 10, o: 3, og: 3 };
  /** aliranSintetis({n, ua, h, keep, cache}) → giliran [{kirim, cache, baru, jawab, peranKirim, peranJawab}] (rumus R22 §7.2) */
  const aliranSintetis = ({ n, ua, h, keep, cache }) => {
    const out = []; let prev = null;
    for (let k = 1; k <= n; k++) {
      const runs = prev ? prev.hist.slice() : [['system', SYN.S]];
      if (prev) { if (keep && h) runs.push(['thinking', h]); runs.push(['assistant', ua]); }
      runs.push(['penanda', SYN.o], ['user', ua], ['penanda', SYN.og]);
      const kirim = runs.reduce((a, x) => a + x[1], 0);
      let cch = 0; if (prev && cache) cch = keep || !h ? prev.kirim + (keep ? h : 0) + ua : prev.kirim;
      const jawab = h + ua;
      out.push({ kirim, cache: cch, baru: kirim - cch, jawab, peranKirim: runs.filter((x) => x[1] > 0), peranJawab: [['thinking', h], ['assistant', ua]].filter((x) => x[1] > 0) });
      prev = { kirim, hist: runs };
    }
    return out;
  };
  M22.aliranSintetis = aliranSintetis;
  const aliranNyata = (key, cache) => TC.aliran[key].map((t) => Object.assign({}, t, { cache: cache ? t.cache : 0, baru: cache ? t.baru : t.kirim }));
  VAI.lab('lab-aliran-percakapan-3d', (el) => {
    const { c, r } = kit(el);
    if (!TC) return;
    const LANES = [['system', 'system'], ['user', 'user'], ['thinking', 'thinking'], ['tool', 'tool'], ['assistant', 'asisten'], ['penanda', 'penanda']];
    const LZ = 0.26, laneZ = Object.fromEntries(LANES.map(([k], i) => [k, i * LZ])), DEPTH = (LANES.length - 1) * LZ, RH = 0.42, WX = 12;
    const COLV = { system: '--muted', user: '--cyan', thinking: '--violet', tool: '--orange', assistant: '--green', penanda: '--yellow' };
    const host = el.querySelector('.v3-host');
    const v = V3.create(host, { height: (host.clientWidth || 600) < 560 ? 300 : 380, camera: [3, 5, 16], grid: false, help: 'Seret: putar · Scroll: zoom · Arahkan ke kotak: peran dan jumlah token' });
    let turns = [], flowObj = null, flowTimer = 0;
    r('legend').innerHTML = LANES.map(([k, lab]) => `<span class="m22-leg"><i style="background:var(${COLV[k]})"></i>${lab}</span>`).join('') + '<span class="m22-leg"><i style="background:transparent;border:1px solid var(--green)"></i>jawaban model (kotak tipis)</span><span class="m22-leg"><i style="background:var(--green-soft);border:1px solid var(--green)"></i>awalan dari cache</span><span class="m22-leg"><i style="background:var(--accent-soft);border:1px solid var(--accent)"></i>diproses baru</span>';
    const chart = Plot.mount(r('chart'), ({ ctx, w, h, theme }) => {
      if (!turns.length) return;
      const a = Plot.area(w, h, { l: 46, r: 10, t: 24, b: 40 }), n = turns.length, mx = Math.max(...turns.map((t) => t.kirim)) * 1.1;
      const { sy } = Plot.axes(ctx, a, { x: [0.5, n + 0.5], y: [0, mx], theme, xlabel: 'giliran', ylabel: 'token', xfmt: () => '' });
      const bw = Math.min(26, (a.w / n) * 0.36);
      turns.forEach((t, i) => { const cx = a.x0 + ((i + 1 - 0.5) / n) * a.w; Plot.text(ctx, String(i + 1), cx, a.y1 + 14, { theme, size: 11, mono: true, align: 'center' }); ctx.fillStyle = theme.cyan; ctx.globalAlpha = 0.8; ctx.fillRect(cx - bw - 1, sy(t.kirim), bw, a.y1 - sy(t.kirim)); ctx.fillStyle = theme.accent; ctx.fillRect(cx + 1, sy(t.baru), bw, a.y1 - sy(t.baru)); ctx.globalAlpha = 1; });
      Plot.legend(ctx, [{ label: 'dikirim', color: theme.cyan, mark: 'box' }, { label: 'diproses baru', color: theme.accent, mark: 'box' }], a.x0 + 4, 14, theme);
    }, { height: 200 });
    const geom = () => { const N = turns.length, maxLen = Math.max(...turns.map((t) => t.kirim + t.jawab)); return { N, sx: WX / maxLen, dy: N <= 4 ? 1.35 : N <= 7 ? 0.95 : 0.7 }; };
    const build = () => {
      const src = c('src').value, sint = src === 'sint', cache = c('cache').checked;
      r('nt').style.display = r('ua').style.display = r('h').style.display = r('keepw').style.display = sint ? '' : 'none';
      turns = sint ? aliranSintetis({ n: +c('n').value, ua: +c('ua').value, h: +c('h').value, keep: c('keep').checked, cache }) : aliranNyata(src, cache);
      const { N, sx, dy } = geom(), narrow = (host.clientWidth || 600) < 560;
      const totK = turns.reduce((s, t) => s + t.kirim, 0), totB = turns.reduce((s, t) => s + t.baru, 0), lt = turns[N - 1];
      if (v) {
        if (flowObj) { flowObj.stop(); flowObj = null; }
        v.clear();
        turns.forEach((t, k) => {
          const y = k * dy; let x = 0;
          const box = (role, n, gen) => { if (n <= 0) return; const w = Math.max(0.01, n * sx), z = laneZ[role] != null ? laneZ[role] : laneZ.penanda; v.box({ size: [w, gen ? RH * 0.7 : RH, LZ * 0.8], pos: [x + w / 2, y + RH / 2, z], color: COLV[role] || '--yellow', opacity: gen ? 0.3 : 0.95, edges: !!gen, edgeColor: COLV[role], edgeOpacity: 0.9, tip: `<b>giliran ${k + 1} · ${role}${gen ? ' (ditulis model)' : ' (dikirim)'}</b><code>${n} token</code>` }); x += n * sx; };
          t.peranKirim.forEach(([role, n]) => box(role, n, false));
          t.peranJawab.forEach(([role, n]) => box(role, n, true));
          const fr = (x0, n, col, tip) => { if (n > 0) v.box({ size: [n * sx, RH + 0.16, DEPTH + LZ], pos: [x0 + (n * sx) / 2, y + RH / 2, DEPTH / 2], color: col, opacity: 0.1, edges: true, edgeColor: col, edgeOpacity: 0.85, depthWrite: false, tip }); };
          fr(0, t.cache, '--green', `<b>giliran ${k + 1}: awalan identik → dari cache</b><code>${t.cache} token</code>`);
          fr(t.cache * sx, t.baru, '--accent', `<b>giliran ${k + 1}: diproses baru</b><code>${t.baru} token</code>`);
          v.label(narrow ? `G${k + 1} ${t.kirim}/${t.cache}/${t.baru}` : `G${k + 1}: kirim ${t.kirim} · cache ${t.cache} · baru ${t.baru}`, [(t.kirim + t.jawab) * sx + (narrow ? 0.9 : 1.75), y + RH / 2, DEPTH / 2], { cls: 'small' });
        });
        v.label('posisi token →', [WX * 0.45, -0.32, DEPTH + 0.1], { cls: 'plain small' });
        const room = narrow ? 2.7 : 3.6, box3 = new v.THREE.Box3(new v.THREE.Vector3(-0.2, -0.45, -0.15), new v.THREE.Vector3(WX + room, (N - 1) * dy + RH + 0.2, DEPTH + 0.15));
        v.fit(box3, 1.02, [0.1, 0.42, 1]);
      }
      chart.redraw();
      r('out').innerHTML = stat(`${lt.kirim} · ${lt.cache} · ${lt.baru}`, `giliran ${N}: kirim · cache · baru`, 'acc') + stat(idn(totK), `total dikirim (${N} giliran)`) + stat(idn(totB), 'total diproses baru', 'cyan') + stat(totK ? pct(1 - totB / totK) : '0%', 'dihemat cache');
      r('info').innerHTML = sint ? `<p class="small mb0">Sintetis: system S = ${SYN.S}, overhead penanda o = ${SYN.o} per pesan, generation prompt ${SYN.og}. \\(R_k = R_{k-1} + H_{\\text{simpan}} + A + o + U + o_{\\text{gen}}\\). Lajur tool kosong: model sintetis ini tanpa panggilan tool.</p>` : `<p class="small mb0">Percakapan rekaman: system "${esc(TC.aliran.percakapan.system)}", lalu ${TC.aliran.percakapan.giliran.map((g) => '"' + esc(g.user) + '"').join(', ')}. Jawaban ditulis kursus (bukan keluaran model); token dari tokenizer resmi. ${src === 'qwen3' ? 'Thinking lama dibuang template, jadi cache hanya prompt sebelumnya.' : 'SmolLM2 tanpa thinking: render riwayat identik, cache = prompt + jawaban sebelumnya.'} Lajur tool kosong: rekaman ini tanpa panggilan tool.</p>`;
      if (VAI.renderMath) VAI.renderMath(r('info'));
    };
    c('play').addEventListener('click', () => {
      if (!v || !turns.length) return;
      if (flowObj) flowObj.stop();
      const { N, sx, dy } = geom(), lt = turns[N - 1], y = (N - 1) * dy + RH + 0.14;
      flowObj = v.flow([[0, y, DEPTH / 2], [lt.kirim * sx * 0.5, y + 0.12, DEPTH / 2], [lt.kirim * sx, y, DEPTH / 2]], { packets: 8, speed: 0.45, radius: 0.06, color: '--accent' });
      clearTimeout(flowTimer); flowTimer = setTimeout(() => { if (flowObj) { flowObj.stop(); flowObj = null; build(); } }, 4200);
    });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') build(); }, 80));
    el.addEventListener('change', (e) => { if (e.target.type !== 'range') build(); });
    build();
  });

  /* =====================================================================
     LAB — Token Mana yang Dilatih (label mask)
     ===================================================================== */
  const miniExample = (seed, k) => { const conv = TXT.mini.qa(5, seed)[k], { ids, mask } = TXT.mini.renderChat(conv); const roles = []; conv.forEach(([q, a]) => { roles.push('penanda'); q.forEach(() => roles.push('user')); roles.push('penanda'); a.forEach(() => roles.push('asisten')); roles.push('akhir'); }); return { ids, mask, roles, text: ids.map((i) => TXT.mini.VOCAB_CHAT[i]), conv }; };
  M22.miniExample = miniExample;
  /** porsi dilatih atas qa(N, seed): {targets, trained} (posisi 0 tidak pernah target) */
  const miniPortion = (N, seed, mode, eot) => { let T = 0, A = 0; TXT.mini.qa(N, seed).forEach((conv) => { const { ids, mask } = TXT.mini.renderChat(conv); T += ids.length - 1; if (mode === 'semua') A += ids.length - 1; else for (let i = 1; i < ids.length; i++) A += mask[i] && (eot || ids[i] !== 90) ? 1 : 0; }); return { targets: T, trained: A }; };
  M22.miniPortion = miniPortion;
  VAI.lab('lab-loss-mask', (el) => {
    const { c, r } = kit(el);
    let st = null, sel = -1, cells = [];
    const plot = Plot.mount(r('tok'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const fs = w < 520 ? 11 : 13.5, pad = 5, chipH = fs + 10, labH = fs + 6, rowH = chipH + 4 + labH + 14; let x = 4, y = 6; cells = [];
      ctx.font = `500 ${fs}px ${theme.mono}`;
      st.items.forEach((t, i) => {
        const txt = t.text.replace(/ /g, '·').replace(/\n/g, '↵') || '∅', lab = i === 0 ? '—' : t.lab === -100 ? '−100' : String(t.lab);
        const cw = Math.max(26, ctx.measureText(txt).width + pad * 2, ctx.measureText(lab).width + 8);
        if (x + cw > w - 4 && x > 4) { x = 4; y += rowH; }
        cells.push({ x, y, w: cw, i });
        const col = colOf(theme, t.r);
        ctx.save(); ctx.globalAlpha = 0.24; ctx.fillStyle = col; Plot.rrect(ctx, x, y, cw, chipH, 5); ctx.fill(); ctx.restore();
        ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = t.sp ? 2.6 : 1; Plot.rrect(ctx, x + 0.5, y + 0.5, cw - 1, chipH - 1, 5); ctx.stroke(); ctx.restore();
        Plot.text(ctx, txt, x + cw / 2, y + chipH / 2 + fs * 0.36, { theme, size: fs, mono: true, align: 'center', color: theme.ink });
        const ly = y + chipH + 4, trained = i > 0 && t.lab !== -100;
        ctx.save(); ctx.globalAlpha = trained ? 0.3 : 0.12; ctx.fillStyle = trained ? theme.green : theme.muted; Plot.rrect(ctx, x, ly, cw, labH, 4); ctx.fill(); ctx.restore();
        Plot.text(ctx, lab, x + cw / 2, ly + labH / 2 + fs * 0.33, { theme, size: fs - 1.5, mono: true, align: 'center', color: trained ? theme.ink : theme.muted, weight: trained ? 700 : 500 });
        if (trained) { ctx.save(); ctx.strokeStyle = theme.green; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.moveTo(x + 2, y + chipH + 1.5); ctx.lineTo(x + cw - 2, y + chipH + 1.5); ctx.stroke(); ctx.restore(); }
        x += cw + 4;
      });
      if (sel > 0 && cells[sel] && cells[sel - 1]) { const a = cells[sel - 1], b = cells[sel]; Plot.arrow(ctx, a.x + a.w / 2, a.y + chipH / 2, b.x + b.w / 2, b.y + chipH + 4 + labH / 2, theme.accent, 8, 2); }
      // pergeseran satu posisi: pasangan (masukan di posisi t − 1) → (label di posisi t) untuk posisi yang dilatih
      const show = (s) => s.replace(/ /g, '·').replace(/\n/g, '↵') || '∅';
      let y2 = y + rowH + 6, x2 = 4; const pH = fs + 10, pairs = st.items.map((t, i) => i).filter((i) => i > 0 && st.items[i].lab !== -100), MAXP = 16;
      Plot.text(ctx, Plot.fitText(ctx, ['Pergeseran: logit di posisi t − 1 dinilai terhadap label posisi t', 'Pergeseran: posisi t − 1 → label t'], w - 8, { size: fs - 0.5, weight: 650, theme }), 4, y2, { theme, size: fs - 0.5, weight: 650, color: theme.ink2 });
      y2 += 8;
      ctx.font = `500 ${fs - 1}px ${theme.mono}`;
      pairs.slice(0, MAXP).forEach((i) => {
        const ta = show(st.items[i - 1].text), tb = show(st.items[i].text) + ' ' + st.items[i].lab, wa = ctx.measureText(ta).width + 10, wb = ctx.measureText(tb).width + 10, wp = wa + 22 + wb;
        if (x2 + wp > w - 4 && x2 > 4) { x2 = 4; y2 += pH + 6; }
        const ca = colOf(theme, st.items[i - 1].r);
        ctx.save(); ctx.globalAlpha = 0.22; ctx.fillStyle = ca; Plot.rrect(ctx, x2, y2, wa, pH, 4); ctx.fill(); ctx.restore(); ctx.save(); ctx.strokeStyle = ca; Plot.rrect(ctx, x2 + 0.5, y2 + 0.5, wa - 1, pH - 1, 4); ctx.stroke(); ctx.restore();
        Plot.text(ctx, ta, x2 + wa / 2, y2 + pH / 2 + fs * 0.33, { theme, size: fs - 1, mono: true, align: 'center', color: theme.ink });
        Plot.arrow(ctx, x2 + wa + 3, y2 + pH / 2, x2 + wa + 19, y2 + pH / 2, theme.accent, 6, 1.6);
        ctx.save(); ctx.globalAlpha = 0.3; ctx.fillStyle = theme.green; Plot.rrect(ctx, x2 + wa + 22, y2, wb, pH, 4); ctx.fill(); ctx.restore();
        Plot.text(ctx, tb, x2 + wa + 22 + wb / 2, y2 + pH / 2 + fs * 0.33, { theme, size: fs - 1, mono: true, align: 'center', color: theme.ink, weight: 700 });
        x2 += wp + 12;
      });
      if (pairs.length > MAXP) Plot.text(ctx, `+ ${pairs.length - MAXP} pasangan lagi`, x2, y2 + pH / 2 + 4, { theme, size: fs - 1.5 });
      const need = y2 + pH + 8; if (Math.abs(need - h) > 2) requestAnimationFrame(() => plot.setHeight(need));
    }, { height: 120 });
    const bars = Plot.mount(r('bar'), ({ ctx, w, theme }) => { if (!st) return; Plot.hbars(ctx, { x0: 0, x1: w, y0: 8, y1: 8 + 2 * 30 }, [{ label: 'contoh ini', value: st.pEx, color: theme.green }, { label: st.dsLabel, value: st.pDs, color: theme.cyan }], { max: 1, labelW: w < 480 ? 96 : 150, rowH: 24, gap: 6, fmt: (v) => pct(v), theme }); }, { height: 76 });
    plot.canvas.addEventListener('click', (e) => { const p = plot.pos(e); const hit = cells.find((q) => p.x >= q.x && p.x <= q.x + q.w && p.y >= q.y && p.y <= q.y + 60); if (!hit) return; sel = hit.i > 0 && st.items[hit.i].lab !== -100 ? hit.i : -1; plot.redraw(); r('info').innerHTML = st.info + (sel > 0 ? `<p class="small mb0"><b>Posisi ${sel}</b>: logit yang dihitung di posisi ${sel - 1} (token <code>${esc(st.items[sel - 1].text)}</code>) dinilai terhadap label <code>${st.items[sel].lab}</code> (<code>${esc(st.items[sel].text)}</code>).</p>` : ''); });
    const compute = () => {
      const src = c('src').value, mode = c('mode').dataset.value || 'asisten', eot = c('eot').checked, mini = src === 'mini';
      r('seedwrap').style.display = r('kwrap').style.display = r('nwrap').style.display = mini ? '' : 'none';
      let items, dsT, dsA, dsLabel, convTxt, endName;
      if (mini) {
        const ex = miniExample(+c('seed').value, +c('k').value); endName = '<|akhir|>';
        items = ex.ids.map((id, i) => { const m = mode === 'semua' ? 1 : ex.mask[i] && (eot || id !== 90) ? 1 : 0; return { id, text: ex.text[i], r: ex.roles[i], sp: id >= 88, lab: m ? id : -100 }; });
        const N = +c('n').value, P = miniPortion(N, +c('seed').value, mode, eot); dsT = P.targets; dsA = P.trained; dsLabel = `qa(${N}, ${c('seed').value})`;
        convTxt = ex.conv.map(([q, a]) => `<li><b>user:</b> ${esc(q.join(' '))}<br><b>asisten:</b> ${esc(a.join(' '))}</li>`).join('');
      } else {
        const mc = TC.maskContoh.find((x) => x.nama === src), ids = mc.ids; endName = '<|im_end|>';
        const roleOf2 = (ofs) => { let pos = 0, role = 'tpl'; const msgs = mc.pesan; for (const m of msgs) { const j = mc.s.indexOf(m.content, pos); if (j >= 0 && ofs >= j && ofs < j + m.content.length) return roleOf(m); if (j >= 0) pos = j + m.content.length; } return role; };
        items = ids.map((id, i) => { const m = mode === 'semua' ? 1 : mc.mask[i] && (eot || id !== 2) ? 1 : 0; return { id, text: tokText(mc.s, mc.o, i), r: roleOf2(mc.o[i]), sp: id === 1 || id === 2, lab: m ? id : -100 }; });
        const all = src === 'C3' ? [TC.maskContoh[0]] : TC.maskContoh.slice(1);
        dsT = all.reduce((s, x) => s + x.ids.length - 1, 0); dsA = all.reduce((s, x) => s + (mode === 'semua' ? x.ids.length - 1 : x.mask.slice(1).reduce((a, v, i) => a + (v && (eot || x.ids[i + 1] !== 2) ? 1 : 0), 0)), 0);
        dsLabel = src === 'C3' ? 'C3 saja' : 'lima percakapan';
        convTxt = mc.pesan.map((m) => `<li><b>${esc(m.role)}:</b> ${esc(m.content)}</li>`).join('');
      }
      const n = items.length, trained = items.filter((t, i) => i > 0 && t.lab !== -100).length;
      st = { items, pEx: trained / (n - 1), pDs: dsA / dsT, dsLabel, info: `<h4>Percakapan</h4><ol class="small">${convTxt}</ol>${!eot && mode !== 'semua' ? `<div class="m22-warn r">${esc(endName)} di luar mask: model tidak pernah belajar berhenti, padahal loss training tetap tampak sehat (smoke test: berhenti 0%).</div>` : ''}${mode === 'semua' ? '<div class="m22-warn y">Latih pada semua: pertanyaan dan penanda ikut dilatih. Posisi 0 tetap bukan target.</div>' : ''}` };
      sel = -1; r('info').innerHTML = st.info;
      r('out').innerHTML = stat(idn(n), 'token') + stat(idn(n - 1), 'target (n − 1)') + stat(idn(trained), 'dilatih', 'acc') + stat(pct(trained / (n - 1)), 'porsi contoh ini', 'cyan') + stat(`${idn(dsA)} / ${idn(dsT)} = ${pct(dsA / dsT, 2)}`, `porsi ${dsLabel}`);
      plot.redraw(); bars.redraw();
    };
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') compute(); }, 60));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     LAB — Akibat Template yang Salah (aset base-vs-chat → salah)
     ===================================================================== */
  const VARIAN = [['benar', 'Template benar', 'template resmi + add_generation_prompt'], ['tanpaGen', 'Tanpa generation prompt', 'template resmi, add_generation_prompt=False'], ['gemma4', 'Penanda Gemma 4', 'teks <|turn>…: bukan token SmolLM2'], ['mentah', 'Teks mentah', 'prompt tanpa template']];
  const MARK = /<\|im_start\|>|<\|turn>|<turn\|>|<\|turn\|>/;
  const salahSummary = () => Object.fromEntries(VARIAN.map(([k]) => { const rows = BVC.salah[k]; return [k, { stop: rows.filter((x) => x.stop).length, avg: rows.reduce((a, x) => a + x.n, 0) / rows.length, empty: rows.filter((x) => x.stop && x.out.replace(CTL, '').trim() === '').length, mark: rows.filter((x) => MARK.test(x.out)).length }]; }));
  M22.salahSummary = salahSummary;
  VAI.lab('lab-template-salah', (el) => {
    const { c, r } = kit(el);
    if (!BVC) return;
    let cur = 0;
    const S = salahSummary();
    const bars = Plot.mount(r('bar'), ({ ctx, w, theme }) => { Plot.text(ctx, 'berhenti sendiri (dari 10 prompt)', 6, 14, { theme, size: 12, weight: 650, color: theme.ink2 }); Plot.hbars(ctx, { x0: 0, x1: w, y0: 24, y1: 24 + 4 * 28 }, VARIAN.map(([k, lab]) => ({ label: w < 480 ? lab.split(' ')[0] + (k === 'tanpaGen' ? ' gen' : '') : lab, value: S[k].stop, color: k === 'benar' ? theme.green : k === 'mentah' ? theme.yellow : theme.red, note: k === 'mentah' ? `(${S[k].empty} kosong)` : '' })), { max: 10, labelW: w < 480 ? 92 : 190, rowH: 22, gap: 6, fmt: (v) => v + '/10', theme }); }, { height: 146 });
    const draw = () => {
      const opt = { ctl: true, inp: c('inp').checked }, mark = c('ctl').checked;
      r('psel').innerHTML = BVC.salah.idx.map((pi, j) => `<option value="${j}" ${j === cur ? 'selected' : ''}>${esc(BVC.prompts[pi].p)}</option>`).join('');
      r('plist').innerHTML = BVC.salah.idx.map((pi, j) => `<button type="button" class="btn sm ${j === cur ? 'on' : ''}" data-j="${j}" title="${esc(BVC.prompts[pi].p)}">${esc(BVC.prompts[pi].p.length > 30 ? BVC.prompts[pi].p.slice(0, 29) + '…' : BVC.prompts[pi].p)}</button>`).join('');
      r('cards').innerHTML = VARIAN.map(([k, lab, sub]) => { const row = BVC.salah[k][cur], rep = MARK.test(row.out); const empty = row.stop && row.out.replace(CTL, '').trim() === ''; return outCard(`${lab} <span class="muted small">· ${esc(sub)}</span>`, row, Object.assign({}, opt, { ctl: true, mark }), (mark && rep ? ' ' + pill('model menulis penanda', 'no') : '') + (empty ? ' ' + pill('jawaban kosong', 'mid') : '')); }).join('');
      r('out').innerHTML = VARIAN.map(([k, lab]) => stat(`${S[k].stop}/10 · ${idn(S[k].avg, 1)}`, `${lab}: berhenti · rata-rata token`, k === 'benar' ? 'acc' : '')).join('');
      r('info').innerHTML = `<p class="small mb0">Tidak ada varian yang memunculkan error. Penanda <code>&lt;|turn&gt;</code> bukan token SmolLM2, jadi dipecah menjadi teks biasa; model lalu meniru pola teks itu. Pada teks mentah, ${S.mentah.empty} dari ${S.mentah.stop} jawaban yang berhenti sebenarnya kosong.</p>`;
    };
    r('plist').addEventListener('click', (e) => { const b = e.target.closest('button[data-j]'); if (!b) return; cur = +b.dataset.j; draw(); });
    r('psel').addEventListener('change', () => { cur = +r('psel').value; });
    el.addEventListener('change', draw);
    draw(); bars.redraw();
  });

  /* =====================================================================
     SELFTEST — vektor uji riset R22 §7 dan keluaran skrip builder
     ===================================================================== */
  M22.selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: typeof exp === 'number' ? Math.abs(got - exp) <= tol : got === exp });
    const out = [];
    // lab-perender-template
    const P = M22.parity();
    out.push(row('lab-perender-template', `perender JS == render resmi (${P.n} string; ${P.bad.slice(0, 3).join('; ') || 'semua cocok'})`, P.ok, P.n, 0));
    out.push(row('lab-perender-template', `tokenisasi browser == ID resmi (SmolLM2, gpt-oss, Phi-4-mini; ${P.nTok} render)`, P.okTok, P.nTok, 0));
    const c3 = render('smollm2', presetMsgs('C3'), {});
    out.push(row('lab-perender-template', 'C3 SmolLM2: 149 karakter', c3.s.length, 149, 0));
    out.push(row('lab-perender-template', 'C3 SmolLM2: 38 token (tokenizer browser)', tokenize('smollm2', c3.s).ids.length, 38, 0));
    out.push(row('lab-perender-template', 'C3 tanpa jawaban + generation prompt: 30 token', tokenize('smollm2', render('smollm2', presetMsgs('C3P'), { addGen: true }).s).ids.length, 30, 0));
    out.push(row('lab-perender-template', 'gpt-oss C3: 94 token (o200k + special Harmony)', tokenize('gptoss', render('gptoss', presetMsgs('C3'), {}).s).ids.length, 94, 0));
    const mid = render('gptoss', presetMsgs('CMIDSYS'), { addGen: true });
    out.push(row('lab-perender-template', 'gpt-oss membuang system di tengah (string tanpa kalimatnya)', mid.s.includes('Mulai sekarang jawab dalam bahasa Inggris.') ? 1 : 0, 0, 0));
    out.push(row('lab-perender-template', 'OLMo-2: "<|user|>↵" = 5 token biasa [27, 91, 882, 91, 397] (> bergabung dengan ↵)', TC.renders.olmo2['C3|00|'].ids.slice(12, 17).join(','), '27,91,882,91,397', 0));
    // lab-aliran-percakapan-3d
    const s3 = TC.aliran.smollm2[2], q2 = TC.aliran.qwen3[1];
    out.push(row('lab-aliran-percakapan-3d', 'SmolLM2 giliran 3: kirim 94 · cache 77 · baru 17', `${s3.kirim}/${s3.cache}/${s3.baru}`, '94/77/17', 0));
    out.push(row('lab-aliran-percakapan-3d', 'Qwen3 giliran 2: kirim 58 · cache 29 (thinking lama dibuang)', `${q2.kirim}/${q2.cache}/${q2.baru}`, '58/29/29', 0));
    const sy3 = aliranSintetis({ n: 3, ua: 10, h: 0, keep: false, cache: true });
    out.push(row('lab-aliran-percakapan-3d', 'sintetis R = [26, 52, 78], total 156', sy3.map((t) => t.kirim).join(',') + ' / ' + sy3.reduce((a, t) => a + t.kirim, 0), '26,52,78 / 156', 0));
    out.push(row('lab-aliran-percakapan-3d', 'sintetis 10 giliran: total 1.430', aliranSintetis({ n: 10, ua: 10, h: 0, keep: false, cache: true }).reduce((a, t) => a + t.kirim, 0), 1430, 0));
    const hd = aliranSintetis({ n: 2, ua: 10, h: 20, keep: false, cache: true })[1], hk = aliranSintetis({ n: 2, ua: 10, h: 20, keep: true, cache: true })[1];
    out.push(row('lab-aliran-percakapan-3d', 'H = 20 dibuang: R₂ 52, cache 26, baru 26', `${hd.kirim}/${hd.cache}/${hd.baru}`, '52/26/26', 0));
    out.push(row('lab-aliran-percakapan-3d', 'H = 20 disimpan: R₂ 72, cache 56, baru 16', `${hk.kirim}/${hk.cache}/${hk.baru}`, '72/56/16', 0));
    // lab-loss-mask
    const e2 = miniExample(22, 2), e0 = miniExample(22, 0), e4 = miniExample(22, 4);
    out.push(row('lab-loss-mask', 'qa(5, 22)[2] ids', e2.ids.join(','), '88,4,55,19,2,85,68,55,19,3,89,4,2,90', 0));
    out.push(row('lab-loss-mask', 'qa(5, 22)[2] porsi 3/13', e2.mask.slice(1).reduce((a, b) => a + b, 0) / (e2.ids.length - 1), 3 / 13, 1e-12));
    out.push(row('lab-loss-mask', 'qa(5, 22)[0] ids · porsi 6/11', e0.ids.join(',') + ' · ' + e0.mask.slice(1).reduce((a, b) => a + b, 0), '88,81,5,86,3,89,81,5,78,17,2,90 · 6', 0));
    out.push(row('lab-loss-mask', 'qa(5, 22)[4]: 17 token, 8/16', `${e4.ids.length}/${e4.mask.slice(1).reduce((a, b) => a + b, 0)}`, '17/8', 0));
    const p1 = miniPortion(1000, 7, 'asisten', true), p2 = miniPortion(1000, 7, 'semua', true);
    out.push(row('lab-loss-mask', 'qa(1000, 7): 7.148 / 17.319 (41,27%)', `${p1.trained}/${p1.targets}`, '7148/17319', 0));
    out.push(row('lab-loss-mask', 'qa(1000, 7) latih semua: 100%', p2.trained / p2.targets, 1, 0));
    const c3m = TC.maskContoh[0], five = TC.maskContoh.slice(1);
    out.push(row('lab-loss-mask', 'C3 SmolLM2: dilatih indeks 30–37 (8/37)', c3m.mask.map((v, i) => (v ? i : -1)).filter((i) => i >= 0).join(','), '30,31,32,33,34,35,36,37', 0));
    out.push(row('lab-loss-mask', 'lima percakapan Indonesia: 99/358 = 27,65%', five.reduce((s, x) => s + x.mask.reduce((a, b) => a + b, 0), 0) / five.reduce((s, x) => s + x.ids.length - 1, 0), 99 / 358, 1e-12));
    // lab-base-vs-chat
    const S = bvcSummary();
    out.push(row('lab-base-vs-chat', 'Instruct #0: "The capital of France is Paris.<|im_end|>" (8 token, berhenti)', `${BVC.inst[0].out}|${BVC.inst[0].n}|${BVC.inst[0].stop}`, 'The capital of France is Paris.<|im_end|>|8|true', 0));
    out.push(row('lab-base-vs-chat', 'berhenti sendiri base · Instruct · base+ChatML = 2 · 9 · 0', `${S.base.stop}/${S.inst.stop}/${S.chatml.stop}`, '2/9/0', 0));
    out.push(row('lab-base-vs-chat', 'rata-rata token baru base 59,6', S.base.avg, 59.6, 1e-9));
    out.push(row('lab-base-vs-chat', 'rata-rata token baru Instruct 49,4', S.inst.avg, 49.4, 1e-9));
    out.push(row('lab-base-vs-chat', 'base #13 berhenti setelah 20 token (sisa blog)', `${BVC.base[13].n}|${BVC.base[13].stop}|${BVC.base[13].out.includes('Tidak ada komentar')}`, '20|true|true', 0));
    out.push(row('lab-base-vs-chat', 'perubahan bobot global 0,0858', BVC.bobot.global, 0.0858, 0.0001));
    out.push(row('lab-base-vs-chat', 'tensor terbesar layers.0.self_attn.v_proj 0,328', BVC.bobot.tensor.slice().sort((a, b) => b[1] - a[1])[0][1], 0.328, 0.001));
    out.push(row('lab-base-vs-chat', 'field config berbeda = 3 (bos/eos/pad)', BVC.configBeda.length, 3, 0));
    // lab-template-salah
    const T = salahSummary();
    out.push(row('lab-template-salah', 'berhenti sendiri benar · tanpa gen · Gemma 4 · mentah = 5 · 4 · 0 · 3', `${T.benar.stop}/${T.tanpaGen.stop}/${T.gemma4.stop}/${T.mentah.stop}`, '5/4/0/3', 0));
    out.push(row('lab-template-salah', 'teks mentah: 3 jawaban kosong', T.mentah.empty, 3, 0));
    out.push(row('lab-template-salah', 'rata-rata token baru benar 49,2 · tanpa gen 50,8', Math.round(T.benar.avg * 10) / 10 + '/' + Math.round(T.tanpaGen.avg * 10) / 10, '49.2/50.8', 0));
    out.push(row('lab-template-salah', 'tanpa gen #0: model menulis sendiri <|im_start|>assistant (12 token)', `${BVC.salah.tanpaGen[0].out.startsWith('<|im_start|>assistant\n')}|${BVC.salah.tanpaGen[0].n}`, 'true|12', 0));
    return out;
  };
})();
