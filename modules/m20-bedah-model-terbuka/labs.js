/* =========================================================================
   M20 — Bedah Model Terbuka · lab interaktif
   Data: aset konfig-model (config.json resmi + metadata API 21 checkpoint, R20) + dekomposisi header
   yang diperiksa ulang skrip code/bedah_*.py (25 Des 2026). Semua hitungan dikerjakan di browser.
   ========================================================================= */
(function () {
  'use strict';
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const int = (v) => (v == null || !isFinite(v) ? '—' : Math.round(Number(v)).toLocaleString('id-ID'));
  const sgn = (v) => (v > 0 ? '+' : v < 0 ? '−' : '') + int(Math.abs(v));
  const fx = (v, d = 2) => Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d });
  const pct = (v, d = 2) => fx(v * 100, d) + '%';
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const human = (v) => (v >= 1e12 ? fx(v / 1e12, 2) + ' T' : v >= 1e9 ? fx(v / 1e9, 2) + ' miliar' : v >= 1e6 ? fx(v / 1e6, 1) + ' juta' : int(v));
  const KM = () => (VAI.assets && VAI.assets['konfig-model']) || null;
  const srcHtml = (sumber, tanggal) => `<span class="sd-k">Sumber</span> ${esc(sumber)} <span class="sd-k">Tanggal</span> ${esc(tanggal)}`;

  /* ---------- preset tambahan: Nemotron (config resmi dari cache riset R20, sha 382ac0c) ---------- */
  const EXTRA = {
    'nemotron-cascade-3-30b-a3b': {
      id: 'nemotron-cascade-3-30b-a3b', repo: 'nvidia/Nemotron-Labs-Cascade-3-30B-A3B', tahun_model: 2026, createdAt_repo: '2026-12-18', tanggal_unduh: '2026-12-24',
      sha: '382ac0c782af4bf77e1648df08cbfd219b99dcf1', lisensi_api: 'other', lisensi_nama: 'openmdw-1.1', lisensi_keterangan: 'OpenMDW-1.1 (teks tidak dibaca)', gated: false,
      safetensors_total_api: 31577937344, safetensors_per_dtype_api: { BF16: 31577937344, F32: 2944 }, hitung: null,
      config: {"architectures":["NemotronHForCausalLM"],"attention_bias":false,"attention_dropout":0,"auto_map":{"AutoConfig":"configuration_nemotron_h.NemotronHConfig","AutoModel":"modeling_nemotron_h.NemotronHForCausalLM","AutoModelForCausalLM":"modeling_nemotron_h.NemotronHForCausalLM"},"bos_token_id":1,"chunk_size":128,"conv_kernel":4,"dtype":"float32","eos_token_id":11,"expand":2,"head_dim":128,"hidden_dropout":0,"hidden_size":2688,"hybrid_override_pattern":"MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME","initializer_range":0.02,"intermediate_size":1856,"layer_norm_epsilon":0.00001,"mamba_head_dim":64,"mamba_hidden_act":"silu","mamba_num_heads":64,"mamba_proj_bias":false,"max_position_embeddings":1048576,"mlp_bias":false,"mlp_hidden_act":"relu2","model_type":"nemotron_h","moe_intermediate_size":1856,"moe_shared_expert_intermediate_size":3712,"n_group":1,"n_groups":8,"n_routed_experts":128,"n_shared_experts":1,"norm_eps":0.00001,"norm_topk_prob":true,"num_attention_heads":32,"num_experts_per_tok":6,"num_hidden_layers":52,"num_key_value_heads":2,"num_logits_to_keep":1,"pad_token_id":0,"partial_rotary_factor":1,"rescale_prenorm_residual":true,"residual_in_fp32":false,"rope_theta":10000,"routed_scaling_factor":2.5,"sliding_window":null,"ssm_state_size":128,"tie_word_embeddings":false,"time_step_floor":0.0001,"time_step_max":0.1,"time_step_min":0.001,"topk_group":1,"torch_dtype":"bfloat16","transformers_version":"4.56.1","use_bias":false,"use_cache":true,"use_conv_bias":true,"use_mamba_kernels":true,"vocab_size":131072},
    },
  };
  const NAMES = { 'gpt2-small': 'GPT-2 small', 'mixtral-8x7b': 'Mixtral 8x7B', 'mistral-7b-v0.3': 'Mistral 7B v0.3', 'llama-3.1-8b': 'Llama 3.1 8B', 'olmoe-1b-7b': 'OLMoE-1B-7B', 'smollm2-135m': 'SmolLM2-135M', 'deepseek-v3': 'DeepSeek-V3', 'qwen3-0.6b': 'Qwen3-0.6B', 'qwen3-30b-a3b': 'Qwen3-30B-A3B', 'kimi-k2-instruct': 'Kimi K2 Instruct', 'gpt-oss-20b': 'gpt-oss-20b', 'qwen3.5-397b-a17b': 'Qwen3.5-397B-A17B', 'gemma-4-31b-it': 'Gemma 4 31B', 'gemma-4-e2b-it': 'Gemma 4 E2B', 'deepseek-v4-flash': 'DeepSeek-V4-Flash', 'kimi-k3': 'Kimi K3', 'minimax-m3': 'MiniMax-M3', 'mistral-large-4': 'Mistral Large 4', 'glm-5.4': 'GLM-5.4', 'qwen4-35b-a3b': 'Qwen4-35B-A3B', 'deepseek-v4.1-flash-1214': 'DeepSeek-V4.1-Flash-1214', 'nemotron-cascade-3-30b-a3b': 'Nemotron-Labs-Cascade-3-30B-A3B' };
  const byId = (id) => (KM() && KM().paket_konfigurasi.model.find((m) => m.id === id)) || EXTRA[id] || null;
  const allModels = () => (KM() ? KM().paket_konfigurasi.model.concat([EXTRA['nemotron-cascade-3-30b-a3b']]) : []);
  const sortedModels = () => allModels().slice().sort((a, b) => a.tahun_model - b.tahun_model || String(a.createdAt_repo).localeCompare(String(b.createdAt_repo)));

  /* =====================================================================
     Kalkulator: deteksi pola layer (lima cara penulisan) + rumus per keluarga.
     Diuji di Node terhadap 11 total resmi dan 21 pola_layer riset (cocok semua).
     ===================================================================== */
  const CALC = (() => {
    const T = (cfg) => (cfg && cfg.text_config ? cfg.text_config : cfg) || {};
    const tied = (cfg) => { const t = T(cfg); return t.tie_word_embeddings != null ? !!t.tie_word_embeddings : cfg.tie_word_embeddings != null ? !!cfg.tie_word_embeddings : (t.model_type || cfg.model_type) === 'gpt2'; };
    const mtype = (cfg) => String(T(cfg).model_type || cfg.model_type || '');
    const nLayers = (cfg) => { const t = T(cfg); return t.num_hidden_layers != null ? t.num_hidden_layers : t.n_layer; };
    const nExperts = (t) => t.num_experts || t.n_routed_experts || t.num_local_experts || 0;
    const MIXMAP = { sliding_attention: 'local', full_attention: 'full', linear_attention: 'linear', indexed_attention: 'sparse' };
    const USED = new Set(['model_type', 'architectures', 'text_config', 'vision_config', 'audio_config', 'num_hidden_layers', 'n_layer', 'hidden_size', 'n_embd', 'num_attention_heads', 'n_head', 'num_key_value_heads', 'head_dim', 'intermediate_size', 'n_inner', 'vocab_size', 'n_positions', 'max_position_embeddings', 'tie_word_embeddings', 'layer_types', 'compress_ratios', 'linear_attn_config', 'hybrid_override_pattern', 'sparse_attention_config', 'kv_lora_rank', 'q_lora_rank', 'qk_nope_head_dim', 'qk_rope_head_dim', 'v_head_dim', 'mlp_layer_types', 'moe_layer_freq', 'num_experts', 'n_routed_experts', 'num_local_experts', 'num_experts_per_tok', 'num_experts_per_token', 'n_shared_experts', 'moe_intermediate_size', 'first_k_dense_replace', 'num_hash_layers', 'topk_method', 'attention_bias', 'indexer_budget', 'index_topk', 'ple_layer_ids', 'ngram_size', 'engram_layer_ids', 'engram_max_ngram_size', 'hidden_size_per_layer_input', 'num_nextn_predict_layers', 'mtp_num_hidden_layers', 'num_mtp_modules', 'sliding_window', 'full_attention_interval', 'rope_theta', 'rope_scaling', 'rope_parameters', 'hidden_act', 'rms_norm_eps', 'layer_norm_epsilon', 'bos_token_id', 'eos_token_id', 'pad_token_id', 'torch_dtype', 'dtype', 'transformers_version', '_name_or_path', 'use_cache', 'initializer_range', 'activation_function', 'quantization_config']);
    function pattern(cfg) {
      const t = T(cfg), L = nLayers(cfg), mt = mtype(cfg);
      const mixer = new Array(L).fill(null), ffn = new Array(L).fill(null), src = {}, notes = [];
      let only = false;
      if (Array.isArray(t.layer_types)) {
        for (let i = 0; i < L; i++) { let m = MIXMAP[t.layer_types[i]] || 'unknown'; if (m === 'full' && t.indexer_budget != null) m = 'sparse'; mixer[i] = m; }
        src.mixer = 'layer_types' + (t.indexer_budget != null ? ' (indexer_budget ada: full_attention → jarang)' : '');
        if (t.indexer_budget != null) notes.push('Berkas menulis "full_attention" untuk layer ber-indexer; kelas config transformers 5.27.1 menulisnya ulang menjadi "indexed_attention".');
      } else if (Array.isArray(t.compress_ratios)) {
        const set = new Set(t.compress_ratios.slice(0, L)), v41 = !set.has(4) && !set.has(128);
        const map = v41 ? { 0: 'local', 1: 'sparse', 2: 'compressed' } : { 0: 'local', 4: 'sparse', 128: 'compressed' };
        for (let i = 0; i < L; i++) mixer[i] = map[t.compress_ratios[i]] || 'unknown';
        src.mixer = 'compress_ratios' + (v41 ? ' (nilai {0, 1, 2}: pemetaan tebakan berlabel)' : ' (0 = jendela, 4 = CSA, 128 = HCA)');
        if (v41) notes.push('Arti compress_ratios {0, 1, 2} di model ini belum terverifikasi; warna jarang/terkompresi adalah tebakan berlabel.');
        if (t.compress_ratios.length > L) { const exN = t.compress_ratios.length - L, nm = t.num_nextn_predict_layers || 0; notes.push(`compress_ratios berisi ${t.compress_ratios.length} entri untuk ${L} layer. Selisih ${exN}${nm === exN ? ' sama dengan num_nextn_predict_layers, jadi entri terakhir dibaca sebagai milik modul MTP' : ' tidak sama dengan jumlah modul MTP; artinya belum terverifikasi'}.`); }
      } else if (t.linear_attn_config && Array.isArray(t.linear_attn_config.full_attn_layers)) {
        const full = new Set(t.linear_attn_config.full_attn_layers), kda = new Set(t.linear_attn_config.kda_layers || []);
        for (let i = 0; i < L; i++) mixer[i] = full.has(i + 1) ? 'full' : kda.has(i + 1) ? 'linear' : 'unknown';
        src.mixer = 'linear_attn_config.full_attn_layers / kda_layers (indeks mulai 1)';
      } else if (typeof t.hybrid_override_pattern === 'string') {
        only = true;
        for (let i = 0; i < L; i++) { const ch = t.hybrid_override_pattern[i]; if (ch === 'M') mixer[i] = 'linear'; else if (ch === '*') mixer[i] = 'full'; else if (ch === 'E') ffn[i] = 'moe'; else if (ch === '-') ffn[i] = 'dense'; }
        src.mixer = src.ffn = 'hybrid_override_pattern (M = Mamba/linear, * = attention penuh, E = MoE, - = MLP)';
        notes.push('Pola huruf: setiap "layer" hanya berisi satu blok, mixer ATAU FFN.');
      } else if (t.sparse_attention_config && Array.isArray(t.sparse_attention_config.sparse_attention_freq)) {
        for (let i = 0; i < L; i++) mixer[i] = t.sparse_attention_config.sparse_attention_freq[i] ? 'sparse' : 'full';
        src.mixer = 'sparse_attention_config.sparse_attention_freq (1 = jarang, 0 = penuh)';
      } else if (t.kv_lora_rank != null) { mixer.fill('mla'); src.mixer = 'kv_lora_rank ada → MLA'; }
      else { mixer.fill('full'); src.mixer = mt === 'gpt2' ? 'tanpa field pola (GPT-2: attention penuh dari kode)' : 'tanpa field pola → attention penuh'; }
      if (!only) {
        const E = nExperts(t), fk = t.first_k_dense_replace || 0, hash = t.num_hash_layers || 0;
        if (Array.isArray(t.mlp_layer_types)) { for (let i = 0; i < L; i++) ffn[i] = t.mlp_layer_types[i] === 'sparse' ? 'moe' : 'dense'; src.ffn = 'mlp_layer_types (dense / sparse)'; }
        else if (Array.isArray(t.moe_layer_freq)) { for (let i = 0; i < L; i++) ffn[i] = t.moe_layer_freq[i] ? 'moe' : 'dense'; src.ffn = 'moe_layer_freq (daftar biner)'; }
        else if (E > 0) { const ef = t.num_experts ? 'num_experts' : t.n_routed_experts ? 'n_routed_experts' : 'num_local_experts'; for (let i = 0; i < L; i++) ffn[i] = i < fk ? 'dense' : 'moe'; src.ffn = `${ef} ${E}` + (fk ? ` + first_k_dense_replace ${fk}` : ''); }
        else { ffn.fill('dense'); src.ffn = 'tanpa expert → FFN dense'; }
        if (hash) { for (let i = 0; i < hash && i < L; i++) ffn[i] = 'moe-hash'; src.ffn += ` + num_hash_layers ${hash}`; }
      }
      const extras = {};
      if (Array.isArray(t.ple_layer_ids) && t.ngram_size) extras.ngram = { layers: t.ple_layer_ids.slice(), field: 'ple_layer_ids' };
      if (Array.isArray(t.engram_layer_ids)) extras.ngram = { layers: t.engram_layer_ids.slice(), field: 'engram_layer_ids' };
      if (t.hidden_size_per_layer_input > 0) extras.ple = { field: 'hidden_size_per_layer_input', dim: t.hidden_size_per_layer_input };
      const mtp = t.num_nextn_predict_layers || t.mtp_num_hidden_layers || 0;
      if (mtp > 0 || t.num_mtp_modules > 0) extras.mtp = { n: mtp || t.num_mtp_modules, modules: t.num_mtp_modules || null, field: t.num_nextn_predict_layers ? 'num_nextn_predict_layers' : t.mtp_num_hidden_layers ? 'mtp_num_hidden_layers' : 'num_mtp_modules' };
      if (cfg.vision_config) extras.vision = true;
      if (cfg.audio_config) extras.audio = true;
      const unmapped = Object.keys(t).filter((k) => !USED.has(k) && !k.startsWith('dspark_') && !k.startsWith('engram_') && !k.startsWith('loop_')).concat(Object.keys(t).filter((k) => k.startsWith('dspark_') || k.startsWith('loop_') || (k.startsWith('engram_') && !USED.has(k))));
      return { L, mixer, ffn, src, notes, extras, only, unmapped };
    }
    const sh = (...a) => '(' + a.map((x) => int(x)).join(', ') + ')';
    function family(cfg) {
      const mt = mtype(cfg);
      if (mt === 'gpt2') return 'gpt2';
      if (['llama', 'mistral', 'qwen2', 'qwen3'].includes(mt)) return 'llama';
      if (['mixtral', 'qwen3_moe', 'olmoe'].includes(mt)) return 'moe';
      if (mt === 'gpt_oss') return 'gpt_oss';
      if (['deepseek_v3', 'kimi_k2'].includes(mt)) return 'mla';
      return null;
    }
    function count(cfg) {
      const fam = family(cfg); if (!fam) return null;
      const t = T(cfg), L = nLayers(cfg), V = t.vocab_size, isTied = tied(cfg), comps = [], perLayer = [], extras = [];
      if (fam === 'gpt2') {
        const d = t.n_embd, Tn = t.n_positions, f = t.n_inner || 4 * d, embed = V * d, pos = Tn * d;
        const attn = d * 3 * d + 3 * d + d * d + d, mlp = d * f + f + f * d + d, ln = 4 * d;
        for (let i = 0; i < L; i++) perLayer.push({
          mixer: { p: attn + 2 * d, parts: [['ln_1 (bobot + bias)', sh(d) + ' ×2', 2 * d], ['attn.c_attn (Conv1D: masukan × keluaran)', sh(d, 3 * d) + ' + bias ' + sh(3 * d), d * 3 * d + 3 * d], ['attn.c_proj + bias', sh(d, d) + ' + ' + sh(d), d * d + d]] },
          ffn: { p: mlp + 2 * d, parts: [['ln_2 (bobot + bias)', sh(d) + ' ×2', 2 * d], ['mlp.c_fc + bias', sh(d, f) + ' + ' + sh(f), d * f + f], ['mlp.c_proj + bias', sh(f, d) + ' + ' + sh(d), f * d + d]] },
        });
        comps.push({ key: 'wte', name: 'embedding token (wte, tied)', value: embed, cat: 'emb' }, { key: 'wpe', name: 'embedding posisi (wpe)', value: pos, cat: 'emb' }, { key: 'attn', name: `attention (${L} blok)`, value: L * attn, cat: 'mix' }, { key: 'ffn', name: `FFN (${L} blok)`, value: L * mlp, cat: 'ffn' }, { key: 'norm', name: 'LayerNorm (2 per blok + ln_f)', value: L * ln + 2 * d, cat: 'norm' });
        extras.push({ name: 'buffer h.N.attn.bias (mask causal T × T)', value: L * Tn * Tn });
        const total = embed + pos + L * (attn + mlp + ln) + 2 * d;
        return { fam, comps, perLayer, embed: embed + pos, head: 0, finalNorm: 2 * d, total, extras, active: null, d, L, V, tied: true };
      }
      const d = t.hidden_size, H = t.num_attention_heads, K = t.num_key_value_heads != null ? t.num_key_value_heads : H, hd = t.head_dim || d / H, mt = mtype(cfg);
      const embed = V * d, head = isTied ? 0 : V * d, finalNorm = d, pat = pattern(cfg);
      let attnTot = 0, ffnTot = 0, normTot = 0, routerTot = 0, expTot = 0, sharedTot = 0, sinkTot = 0, qkTot = 0, denseTot = 0, mlaTot = 0;
      const qkPerHead = mt === 'qwen3' || mt === 'qwen3_moe', qkFull = mt === 'olmoe';
      for (let i = 0; i < L; i++) {
        const mix = { p: 0, parts: [] }, ff = { p: 0, parts: [] }, add = (o, name, shape, v) => { o.parts.push([name, shape, v]); o.p += v; };
        add(mix, 'input_layernorm', sh(d), d);
        if (fam === 'mla') {
          const rq = t.q_lora_rank, rkv = t.kv_lora_rank, dn = t.qk_nope_head_dim, dr = t.qk_rope_head_dim, dv = t.v_head_dim;
          add(mix, 'q_a_proj', sh(rq, d), rq * d); add(mix, 'q_a_layernorm', sh(rq), rq); add(mix, 'q_b_proj', sh(H * (dn + dr), rq), H * (dn + dr) * rq);
          add(mix, 'kv_a_proj_with_mqa', sh(rkv + dr, d), (rkv + dr) * d); add(mix, 'kv_a_layernorm', sh(rkv), rkv); add(mix, 'kv_b_proj', sh(H * (dn + dv), rkv), H * (dn + dv) * rkv); add(mix, 'o_proj', sh(d, H * dv), d * H * dv);
          mlaTot += mix.p - d;
        } else {
          const ab = !!t.attention_bias;
          add(mix, 'q_proj' + (ab ? ' + bias' : ''), sh(H * hd, d), H * hd * d + (ab ? H * hd : 0));
          add(mix, 'k_proj' + (ab ? ' + bias' : ''), sh(K * hd, d), K * hd * d + (ab ? K * hd : 0));
          add(mix, 'v_proj' + (ab ? ' + bias' : ''), sh(K * hd, d), K * hd * d + (ab ? K * hd : 0));
          add(mix, 'o_proj' + (ab ? ' + bias' : ''), sh(d, H * hd), d * H * hd + (ab ? d : 0));
          attnTot += mix.p - d;
          if (qkPerHead) { add(mix, 'q_norm, k_norm (per head)', sh(hd) + ' ×2', 2 * hd); qkTot += 2 * hd; }
          if (qkFull) { add(mix, 'q_norm, k_norm (seluruh proyeksi)', sh(H * hd) + ' + ' + sh(K * hd), H * hd + K * hd); qkTot += H * hd + K * hd; }
          if (fam === 'gpt_oss') { add(mix, 'self_attn.sinks (1 per head)', sh(H), H); sinkTot += H; }
        }
        add(ff, 'post_attention_layernorm', sh(d), d); normTot += 2 * d;
        if (pat.ffn[i] === 'dense') {
          const f = t.intermediate_size;
          add(ff, 'gate_proj, up_proj', sh(f, d) + ' ×2', 2 * f * d); add(ff, 'down_proj', sh(d, f), d * f);
          if (fam === 'llama') ffnTot += 3 * d * f; else denseTot += 3 * d * f;
        } else {
          const E = nExperts(t), S = t.n_shared_experts || 0, fe = fam === 'moe' ? (t.moe_intermediate_size || t.intermediate_size) : fam === 'gpt_oss' ? t.intermediate_size : t.moe_intermediate_size;
          const rb = fam === 'gpt_oss' ? E : (fam === 'mla' && t.topk_method === 'noaux_tc' ? E : 0);
          add(ff, 'router' + (rb ? (fam === 'gpt_oss' ? ' + bias' : ' + bias koreksi') : ''), sh(E, d) + (rb ? ' + ' + sh(E) : ''), E * d + rb); routerTot += E * d + rb;
          if (fam === 'gpt_oss') {
            add(ff, `experts.gate_up_proj + bias (${E} expert)`, `${E} × ${sh(2 * fe, d)} + ${E} × ${sh(2 * fe)}`, E * (2 * fe * d + 2 * fe));
            add(ff, `experts.down_proj + bias (${E} expert)`, `${E} × ${sh(d, fe)} + ${E} × ${sh(d)}`, E * (d * fe + d));
            expTot += E * (3 * fe * d + 2 * fe + d);
          } else {
            add(ff, `${E} expert routed (gate, up, down)`, `${E} × 3 × ${sh(fe, d)}`, E * 3 * fe * d); expTot += E * 3 * fe * d;
            if (S) { add(ff, `${S} shared expert`, `${S} × 3 × ${sh(fe, d)}`, S * 3 * fe * d); sharedTot += S * 3 * fe * d; }
          }
        }
        perLayer.push({ mixer: mix, ffn: ff });
      }
      let mtpUnique = 0, mtpCopies = 0; const nMtp = t.num_nextn_predict_layers || 0;
      if (fam === 'mla' && nMtp > 0) { const last = perLayer[L - 1]; mtpUnique = nMtp * (last.mixer.p + last.ffn.p + 2 * d + 2 * d * d + d); mtpCopies = nMtp * 2 * V * d; }
      const total = embed + head + attnTot + mlaTot + qkTot + sinkTot + ffnTot + denseTot + routerTot + expTot + sharedTot + normTot + finalNorm + mtpUnique;
      comps.push({ key: 'embed', name: 'embedding token' + (isTied ? ' (tied)' : ''), value: embed, cat: 'emb' });
      if (attnTot) comps.push({ key: 'attn', name: 'attention' + (t.attention_bias ? ' + bias' : '') + ` (${L} layer)`, value: attnTot, cat: 'mix' });
      if (mlaTot) comps.push({ key: 'mla', name: `attention MLA (${L} layer)`, value: mlaTot, cat: 'mix' });
      if (qkTot) comps.push({ key: 'qk', name: qkFull ? 'QK-norm penuh' : 'q_norm + k_norm per head', value: qkTot, cat: 'norm' });
      if (sinkTot) comps.push({ key: 'sink', name: 'attention sink', value: sinkTot, cat: 'mix' });
      if (ffnTot) comps.push({ key: 'ffn', name: `FFN SwiGLU (${L} layer)`, value: ffnTot, cat: 'ffn' });
      const nDense = pat.ffn.filter((x) => x === 'dense').length, nMoe = L - nDense;
      if (denseTot) comps.push({ key: 'dense', name: `FFN dense (${nDense} layer awal)`, value: denseTot, cat: 'ffn' });
      if (routerTot) comps.push({ key: 'router', name: `router (${nMoe} layer MoE)`, value: routerTot, cat: 'ffn' });
      if (expTot) comps.push({ key: 'exp', name: `expert routed${fam === 'gpt_oss' ? ' + bias' : ''} (${nMoe} × ${nExperts(t)})`, value: expTot, cat: 'ffn' });
      if (sharedTot) comps.push({ key: 'shared', name: `shared expert (${nMoe} × ${t.n_shared_experts})`, value: sharedTot, cat: 'ffn' });
      comps.push({ key: 'norm', name: 'norm (2 per layer + akhir)', value: normTot + finalNorm, cat: 'norm' });
      if (head) comps.push({ key: 'head', name: 'lm_head (untied)', value: head, cat: 'head' });
      if (mtpUnique) comps.push({ key: 'mtp', name: `modul MTP (${nMtp} layer + proyeksi)`, value: mtpUnique, cat: 'extra' });
      if (mtpCopies) extras.push({ name: 'salinan embed_tokens + shared_head.head di MTP', value: mtpCopies });
      let active = null, activeNote = '';
      if (fam !== 'llama') {
        const k = t.num_experts_per_tok, E = nExperts(t); let a = 0;
        perLayer.forEach((pl, i) => { a += pl.mixer.p; if (pat.ffn[i] === 'dense') { a += pl.ffn.p; return; } const ex = pl.ffn.parts.filter((p) => /expert routed|experts\./.test(p[0])).reduce((s, p) => s + p[2], 0); a += pl.ffn.p - ex + (ex * k) / E; });
        active = a + finalNorm + (head || embed);
        activeNote = `${k} dari ${E} expert${t.n_shared_experts ? ` + ${t.n_shared_experts} shared` : ''}; tanpa embedding masukan${nMtp ? ' dan tanpa MTP' : ''}`;
      }
      return { fam, comps, perLayer, embed, head, finalNorm, total, extras, active, activeNote, d, L, V, tied: isTied, mtpUnique, mtpCopies };
    }
    return { pattern, count, family, T, tied, nLayers, mtype };
  })();

  /* =====================================================================
     Dekomposisi header (model hibrida 2026), diperiksa ulang code/bedah_*.py 25 Des 2026.
     ===================================================================== */
  const RES_Q4 = ['residual bergerbang (4 cabang)', 'hc_norm 8.192, down (256, 8.192), up (8.192, 256), inject (4, 8.192)', 4235264];
  const DECOMP = {
    'qwen4-35b-a3b': {
      method: 'header safetensors (1.466 tensor): rumus gaya Llama tidak berlaku',
      layer: (mix) => ({
        mixer: mix === 'linear' ? [['Gated DeltaNet (linear_attn)', 'qkv (8.192, 2.048), z (4.096, 2.048), a/b (32, 2.048), conv (8.192, 1, 4), out (2.048, 4.096), A_log/dt_bias 32, norm 128', 33718464], RES_Q4]
          : [['Qwen Sparse Attention', 'q (8.192, 2.048), k/v (512, 2.048), o (2.048, 4.096), q/k_norm 256', 27263488], ['indexer', 'index_qk_proj (640, 2.048) + 2 norm 128', 1310976], RES_Q4],
        ffn: [['router', '(256, 2.048)', 524288], ['256 expert routed', 'gate_up (256, 1.024, 2.048), down (256, 2.048, 512)', 805306368], ['shared expert + gerbang', '3 × (512 × 2.048) + (1, 2.048)', 3147776], RES_Q4],
      }),
      embed: 508559360, head: 508559360, other: [['mixer residual tingkat model', 4202496]],
      ngram: [{ layer: 2, params: 20480458752, label: 'tabel n-gram: 128 shard (1.250.028, 128) = 16 kepala prima ≈ 10 juta baris × 128', extra: [['proyeksi dan gerbang n-gram', 21028864], ['buffer konstanta hash (I64)', 35]] }],
      mtp: { params: 858624768, n: 1 }, vision: 446571248, total: 56823261843, active: 3323425920,
    },
    'deepseek-v4-flash': {
      method: 'header safetensors (69.187 tensor), hitung logis: FP4 ×2, skala E8M0 tidak dihitung',
      layer: (mix, ffn) => {
        const m = [['attention: wq_a, q_norm, wq_b, wkv, kv_norm, wo_a, wo_b, sink', '(1.024, 4.096), 1.024, (32.768, 1.024), (512, 4.096), 512, (8.192, 4.096), (4.096, 8.192), 64', 106956352], ['attn_norm', '(4.096)', 4096], ['mHC attention (hc_attn_*)', '24 + (24, 16.384) + 3', 393243]];
        if (mix === 'sparse') m.push(['kompresor KV rasio 4 (CSA)', 'wkv/wgate (1.024, 4.096), ape (4, 1.024), norm 512', 8393216], ['indexer', 'wq_b (8.192, 1.024), weights_proj (64, 4.096), kompresor sendiri', 10749056]);
        if (mix === 'compressed') m.push(['kompresor KV rasio 128 (HCA)', 'wkv/wgate (512, 4.096), ape (128, 512), norm 512', 4260352]);
        const f = [['ffn_norm', '(4.096)', 4096], ['mHC FFN (hc_ffn_*)', '24 + (24, 16.384) + 3', 393243]];
        if (ffn === 'moe-hash') f.push(['router (tanpa bias koreksi)', '(256, 4.096)', 1048576], ['buffer tid2eid (I64, tabel hash token→expert)', '(129.280, 6)', 775680]);
        else f.push(['router + bias koreksi', '(256, 4.096) + 256', 1048832]);
        f.push(['256 expert routed (FP4, nilai logis)', '256 × 3 × (2.048 × 4.096)', 6442450944], ['shared expert (FP8)', '3 × (2.048 × 4.096)', 25165824]);
        return { mixer: m, ffn: f };
      },
      embed: 529530880, head: 529530880, other: [['norm akhir + mHC kepala', 69637]],
      mtp: { params: 6610048891, n: 1 }, total: 290944616402, active: 13270101591, mainModel: 284334567511,
    },
    'deepseek-v4.1-flash-1214': {
      method: 'header safetensors (96.085 tensor), hitung logis; pembagian per layer = rata-rata (tidak diurai per layer)',
      avg: true,
      layer: () => ({ mixer: [['attention + kompresor + indexer + ½ mHC + ½ norm (rata-rata per layer)', 'total 5.146.434.104 ÷ 40', 5146434104 / 40]], ffn: [['router + 384 expert (FP4) + shared + ½ mHC + ½ norm (rata-rata)', 'total 545.095.919.160 ÷ 40', 545095919160 / 40]] }),
      embed: 661913600, head: 661913600, other: [['proyeksi dan gerbang Engram', 314654720]],
      ngram: [{ layer: 1, params: 196613849600 / 2, label: 'tabel Engram (salah satu dari dua: 384.006.168 atau 384.016.682 baris × 256, FP8)' }, { layer: 14, params: 196613849600 / 2, label: 'tabel Engram (salah satu dari dua: 384.006.168 atau 384.016.682 baris × 256, FP8)' }],
      mtp: { params: 14225362530, n: 3 }, vision: 485268480, total: 763205315794, active: null,
    },
  };
  const decompTotal = (D, pat) => { let s = D.embed + D.head + D.other.reduce((a, o) => a + o[1], 0) + (D.ngram ? D.ngram.reduce((a, n) => a + n.params + (n.extra || []).reduce((b, e) => b + e[1], 0), 0) : 0) + (D.mtp ? D.mtp.params : 0) + (D.vision || 0); pat.mixer.forEach((m, i) => { const l = D.layer(m, pat.ffn[i]); s += l.mixer.reduce((a, p) => a + p[2], 0) + l.ffn.reduce((a, p) => a + p[2], 0); }); return Math.round(s); };

  /* =====================================================================
     Warna dan pola per jenis (bahasa visual: attention ungu, FFN hijau, embedding cyan, logit aksen)
     ===================================================================== */
  const hex2rgb = (h) => { h = String(h).trim(); if (h.startsWith('rgb')) { const m = h.match(/[\d.]+/g); return [+m[0], +m[1], +m[2]]; } if (h.length === 4) h = '#' + h[1] + h[1] + h[2] + h[2] + h[3] + h[3]; const n = parseInt(h.slice(1, 7), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
  const mix = (a, b, t) => { const A = hex2rgb(a), B = hex2rgb(b); return '#' + A.map((x, i) => Math.round(x + (B[i] - x) * t).toString(16).padStart(2, '0')).join(''); };
  const STYLE = () => {
    const t = Plot.theme();
    return {
      full: { c: t.violet, p: 'solid', label: 'attention penuh' }, local: { c: mix(t.violet, '#ffffff', 0.45), p: 'solid', label: 'jendela lokal' },
      linear: { c: t.violet, p: 'stripe', label: 'linear (DeltaNet, KDA, Mamba)' }, sparse: { c: mix(t.violet, t.accent, 0.35), p: 'dots', label: 'jarang (indexer, CSA)' },
      compressed: { c: mix(t.violet, t.red, 0.4), p: 'bands', label: 'terkompresi (HCA)' }, mla: { c: mix(t.violet, t.cyan, 0.3), p: 'grid', label: 'MLA (KV laten)' },
      unknown: { c: t.muted, p: 'solid', label: 'tidak dikenal' },
      dense: { c: mix(t.green, '#ffffff', 0.35), p: 'solid', label: 'FFN dense' }, moe: { c: t.green, p: 'grid', label: 'MoE' }, 'moe-hash': { c: mix(t.green, t.yellow, 0.4), p: 'stripe', label: 'MoE ber-hash' },
      emb: { c: t.cyan, p: 'solid', label: 'embedding' }, ngram: { c: mix(t.cyan, t.violet, 0.35), p: 'dots', label: 'tabel n-gram / PLE' }, head: { c: t.accent, p: 'solid', label: 'lm_head' },
      mtp: { c: t.accent, p: 'stripe', label: 'MTP' }, vision: { c: t.muted, p: 'solid', label: 'vision / audio' }, norm: { c: t.muted, p: 'solid', label: 'norm' },
    };
  };
  const drawPat = (g, w, h, p, col, ink) => {
    g.fillStyle = col; g.fillRect(0, 0, w, h); g.fillStyle = ink; g.strokeStyle = ink;
    if (p === 'stripe') { g.lineWidth = w / 5; for (let k = -w; k < 2 * w; k += w / 2) { g.beginPath(); g.moveTo(k, h); g.lineTo(k + h, 0); g.stroke(); } }
    else if (p === 'dots') { const s = w / 3; for (let x = s / 2; x < w; x += s) for (let y = s / 2; y < h; y += s) { g.beginPath(); g.arc(x, y, s * 0.22, 0, 6.2832); g.fill(); } }
    else if (p === 'bands') { for (let y = 0; y < h; y += h / 3) g.fillRect(0, y, w, h / 10); }
    else if (p === 'grid') { g.lineWidth = Math.max(1, w / 24); for (let x = 0; x <= w; x += w / 3) { g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke(); } for (let y = 0; y <= h; y += h / 3) { g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke(); } }
  };
  const patCache = {};
  const pat2d = (ctx, type, S) => { const st = S[type] || S.unknown, key = type + st.c; if (!patCache[key]) { const cv = document.createElement('canvas'); cv.width = cv.height = 12; drawPat(cv.getContext('2d'), 12, 12, st.p, st.c, 'rgba(0,0,0,0.30)'); patCache[key] = cv; } return ctx.createPattern(patCache[key], 'repeat'); };
  const swatch = (type, S) => { const st = S[type] || S.unknown, cv = document.createElement('canvas'); cv.width = 32; cv.height = 24; const g = cv.getContext('2d'); drawPat(g, 32, 24, st.p, st.c, 'rgba(0,0,0,0.30)'); return cv.toDataURL(); };
  const legendHtml = (types, S, src) => types.map((k) => `<span><i style="background-image:url(${swatch(k, S)});background-size:cover"></i>${esc(S[k].label)}${src && src[k] ? ` <small class="muted">(${esc(src[k])})</small>` : ''}</span>`).join('');

  /** pita pola layer 2D (hero, banding, tebak): baris atas = mixer, bawah = FFN */
  const drawStrip = (ctx, x, y, w, h, pat, S) => {
    const L = pat.L, cw = w / L;
    for (let i = 0; i < L; i++) {
      const xx = x + i * cw, ww = Math.max(0.6, cw - (cw > 4 ? 1 : 0.2));
      if (pat.mixer[i]) { ctx.fillStyle = pat2d(ctx, pat.mixer[i], S); ctx.fillRect(xx, y, ww, h / 2 - 1); }
      if (pat.ffn[i]) { ctx.fillStyle = pat2d(ctx, pat.ffn[i], S); ctx.fillRect(xx, y + h / 2, ww, h / 2 - 1); }
    }
  };

  /* =====================================================================
     Hero: pola layer enam model dibaca dari config resmi + field yang menentukannya + total tersimpan
     ===================================================================== */
  VAI.lab('hero-m20', (el) => {
    if (!KM()) return;
    const HF = { 'gpt2-small': ['n_layer', 'n_embd', 'n_head', 'vocab_size'], 'smollm2-135m': ['num_hidden_layers', 'hidden_size', 'num_key_value_heads', 'tie_word_embeddings'], 'gpt-oss-20b': ['layer_types', 'num_local_experts', 'num_experts_per_tok', 'vocab_size'], 'qwen4-35b-a3b': ['layer_types', 'num_experts', 'ngram_size', 'ple_layer_ids'], 'deepseek-v4-flash': ['compress_ratios', 'n_routed_experts', 'num_hash_layers', 'hc_mult'], 'kimi-k3': ['linear_attn_config.kda_layers', 'linear_attn_config.full_attn_layers', 'num_experts', 'num_experts_per_token'] };
    const short = (v) => { if (Array.isArray(v)) { const s = fmtVal(v).replace(/"(\w+)_attention"/g, '$1'); return s.length > 34 ? s.slice(0, 33) + '…' : s; } return JSON.stringify(v); };
    const items = Object.keys(HF).map((id) => { const m = byId(id), pat = CALC.pattern(m.config), R = CALC.count(m.config), t = CALC.T(m.config); const get = (k) => k.split('.').reduce((o, p) => (o ? o[p] : undefined), t); return { id, name: NAMES[id], year: m.tahun_model, pat, L: pat.L, total: R ? R.total : m.safetensors_total_api, api: m.safetensors_total_api, how: R ? 'dihitung dari config' : 'safetensors.total API', fields: HF[id].map((k) => [k.replace('linear_attn_config.', ''), Array.isArray(get(k)) && k.startsWith('linear_attn') ? `${get(k).length} layer` : short(get(k))]) }; });
    const cv = document.createElement('canvas'); cv.setAttribute('aria-label', 'Pola layer enam model terbuka dari config.json resmi'); cv.style.width = '100%'; cv.style.height = '100%'; cv.style.display = 'block'; el.appendChild(cv);
    const ctx = cv.getContext('2d'); let W = 300, H = 220, k = 0, t0 = performance.now(), visible = true, raf = 0;
    const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const size = () => { const r = el.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1); W = Math.max(200, r.width); H = Math.max(160, r.height); cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const draw = (now) => {
      const th = Plot.theme(), S = STYLE(), it = items[k], u = reduce ? 1 : Math.min(1, Math.max(0, (now - t0) / 1200)), e = u * u * (3 - 2 * u);
      ctx.clearRect(0, 0, W, H);
      Plot.text(ctx, 'config.json → menara layer', 16, 24, { theme: th, size: 12, weight: 650, color: th.muted });
      Plot.text(ctx, Plot.fitText(ctx, [`${it.name} (${it.year})`, it.name], W - 90, { theme: th, size: 16, weight: 750 }), 16, 47, { theme: th, size: 16, weight: 750, color: th.ink });
      items.forEach((_, j) => Plot.dot(ctx, W - 16 - (items.length - 1 - j) * 12, 20, 3.6, j === k ? th.accent : th.line2));
      // menara: tinggi dinormalkan per model; kolom kiri mixer, kanan FFN
      const top = 64, bot = H - 30, tw = Math.max(64, Math.min(130, W * 0.3)), x0 = 16, lh = (bot - top) / it.L;
      for (let i = 0; i < it.L; i++) {
        const y = bot - (i + 1) * lh, hh = Math.max(0.8, lh - (lh > 4 ? 1 : 0.25));
        if (it.pat.mixer[i]) { ctx.fillStyle = pat2d(ctx, it.pat.mixer[i], S); ctx.fillRect(x0, y, tw / 2 - 1, hh); }
        if (it.pat.ffn[i]) { ctx.fillStyle = pat2d(ctx, it.pat.ffn[i], S); ctx.fillRect(x0 + tw / 2, y, tw / 2, hh); }
      }
      const scanY = bot - e * (bot - top); ctx.fillStyle = th.accent; ctx.globalAlpha = u < 1 ? 0.9 : 0; ctx.fillRect(x0 - 4, scanY - 1, tw + 8, 2); ctx.globalAlpha = 1;
      if (it.pat.extras.ngram) { const yy = bot - (it.pat.extras.ngram.layers[0] + 1) * lh; ctx.fillStyle = pat2d(ctx, 'ngram', S); ctx.fillRect(x0 + tw + 6, yy - 24, 26, 24); Plot.text(ctx, 'n-gram', x0 + tw + 36, yy - 13, { theme: th, size: 11, color: th.ink2 }); Plot.text(ctx, '36%', x0 + tw + 36, yy, { theme: th, size: 11, color: th.ink2 }); }
      Plot.text(ctx, `mixer · FFN · ${it.L} layer`, x0, H - 12, { theme: th, size: 10.5, color: th.muted });
      // kolom kanan: field yang dibaca + total
      const cx = x0 + tw + (it.pat.extras.ngram ? 84 : 26), fw = W - cx - 12;
      if (fw > 120) {
        Plot.text(ctx, 'dibaca dari config:', cx, top + 10, { theme: th, size: 11.5, color: th.muted });
        it.fields.forEach(([key, val], j) => { const y = top + 30 + j * 34; Plot.text(ctx, Plot.fitText(ctx, [key, key.slice(0, 18) + '…'], fw, { theme: th, size: 11, mono: true }), cx, y, { theme: th, size: 11, mono: true, color: th.cyan }); Plot.text(ctx, Plot.fitText(ctx, [val, val.slice(0, 20) + '…'], fw, { theme: th, size: 12, mono: true }), cx, y + 15, { theme: th, size: 12, mono: true, color: th.ink }); });
        Plot.text(ctx, 'total parameter', cx, bot - 36, { theme: th, size: 11.5, color: th.muted });
        Plot.text(ctx, Plot.fitText(ctx, [int(it.total * e), human(it.total * e)], fw, { theme: th, size: 18, weight: 750, mono: true }), cx, bot - 14, { theme: th, size: 18, weight: 750, mono: true, color: th.accent });
        Plot.text(ctx, it.how + (it.total === it.api ? ' = API' : ''), cx, bot + 4, { theme: th, size: 11, color: th.ink2 });
      }
    };
    const loop = (now) => { if (!visible) return; if (now - t0 > (reduce ? 5200 : 4200)) { k = (k + 1) % items.length; t0 = now; } draw(now); raf = requestAnimationFrame(loop); };
    new ResizeObserver(() => { size(); draw(performance.now()); }).observe(el);
    new IntersectionObserver((es) => { const vis = es[es.length - 1].isIntersecting; if (vis && !visible) { visible = true; t0 = performance.now() - 1300; raf = requestAnimationFrame(loop); } else if (!vis) { visible = false; cancelAnimationFrame(raf); } }).observe(el);
    window.addEventListener('vai:theme', () => draw(performance.now()));
    size(); t0 = performance.now() - 1300; draw(performance.now()); raf = requestAnimationFrame(loop);
  }, { eager: true });

  /* =====================================================================
     Lab 20.1 — Dari config.json ke Menara 3D
     ===================================================================== */
  const analyze = (cfg, id) => {
    const pat = CALC.pattern(cfg), R = CALC.count(cfg), m = id ? byId(id) : null, D = id && DECOMP[id] ? DECOMP[id] : null, t = CALC.T(cfg);
    const L = pat.L, layers = [];
    for (let i = 0; i < L; i++) {
      if (R) layers.push({ mixer: pat.mixer[i] ? R.perLayer[i].mixer : null, ffn: pat.ffn[i] ? R.perLayer[i].ffn : null });
      else if (D) { const l = D.layer(pat.mixer[i], pat.ffn[i]); const pk = (arr) => ({ p: arr.reduce((a, x) => a + x[2], 0), parts: arr }); layers.push({ mixer: pk(l.mixer), ffn: pk(l.ffn) }); }
      else layers.push({ mixer: pat.mixer[i] ? { p: null, parts: [] } : null, ffn: pat.ffn[i] ? { p: null, parts: [] } : null });
    }
    const out = { pat, R, D, m, t, L, layers, cfg, id };
    out.total = R ? R.total : D ? decompTotal(D, pat) : null;
    out.stored = R ? R.total + R.extras.reduce((a, e) => a + e.value, 0) : out.total;
    out.api = m ? m.safetensors_total_api : null;
    out.active = R ? R.active : D ? D.active : null;
    out.embed = R ? R.embed : D ? D.embed : null;
    out.head = R ? R.head : D ? D.head : null;
    out.hasSizes = !!(R || D);
    return out;
  };
  const presetSrc = (m) => (m ? `${m.repo} · sha ${String(m.sha).slice(0, 7)} · lisensi ${m.lisensi_nama || m.lisensi_api || '—'}${m.status_repo && /MIRROR/i.test(m.status_repo) ? ' · config dari mirror unsloth' : ''}` : 'config.json yang ditempel pembaca');

  VAI.lab('lab-penampil-config-3d', (el) => {
    const { c, r } = kit(el);
    if (!KM()) { r('info').textContent = 'Aset konfig-model tidak termuat.'; return; }
    const v = V3.create(el.querySelector('.v3-host'), { height: 560, camera: [8, 6, 10], target: [0, 3.5, 0], grid: { size: 14, div: 14, y: -0.02 }, help: 'Seret: putar · Scroll: zoom · Klik lempeng: rincian' });
    const sel = c('preset');
    sel.innerHTML = sortedModels().map((m) => `<option value="${m.id}">${m.tahun_model} · ${esc(NAMES[m.id] || m.id)}</option>`).join('');
    sel.value = 'gpt2-small';
    let A = null, picked = null, texCache = {};
    const tex = (type, S, rep) => {
      const THREE = v.THREE, st = S[type] || S.unknown, key = st.p + '|' + rep.toFixed(2);
      if (!texCache[st.p]) { const cv = document.createElement('canvas'); cv.width = cv.height = 64; drawPat(cv.getContext('2d'), 64, 64, st.p, '#ffffff', '#7a7a7a'); texCache[st.p] = cv; }
      if (st.p === 'solid') return null;
      if (!texCache[key]) { const tx = new THREE.CanvasTexture(texCache[st.p]); tx.wrapS = tx.wrapT = THREE.RepeatWrapping; tx.repeat.set(rep, rep); texCache[key] = tx; }
      return texCache[key];
    };
    const slab = (type, S, size, pos, tip, onClick, opacity) => {
      const m = v.box({ size, pos, color: S[type] ? S[type].c : S.unknown.c, opacity: opacity == null ? 0.95 : opacity, edges: size[0] > 0.25 && A.L <= 48, tip, onClick });
      const tx = tex(type, S, Math.max(1, Math.round(size[0] / 0.5)));
      if (tx) { m.material.map = tx; m.material.needsUpdate = true; }
      return m;
    };
    const panelLayer = (i) => {
      const P = A.pat, Ly = A.layers[i], S = STYLE();
      const tbl = (o, title) => (o ? `<h4>${esc(title)}</h4>${o.parts.length ? `<table class="m20-tbl">${o.parts.map(([n, s, val]) => `<tr><td>${esc(n)}<br><small class="muted">${esc(s)}</small></td><td class="r">${int(val)}</td></tr>`).join('')}<tr class="tot"><td>jumlah</td><td class="r">${int(o.p)}</td></tr></table>` : '<p class="m20-note">Rumus tidak tersedia untuk keluarga ini; hanya jenis layer yang dibaca dari config.</p>'}` : '');
      r('info').innerHTML = `<h4>Layer ${i + 1} dari ${A.L} <small class="muted">(indeks ${i})</small></h4>`
        + (P.mixer[i] ? `<p class="m20-note">mixer: <b>${esc(S[P.mixer[i]].label)}</b> · sumber: <code>${esc(P.src.mixer || '')}</code></p>` : '')
        + (P.ffn[i] ? `<p class="m20-note">FFN: <b>${esc(S[P.ffn[i]].label)}</b> · sumber: <code>${esc(P.src.ffn || '')}</code></p>` : '')
        + tbl(Ly.mixer, 'mixer') + tbl(Ly.ffn, 'FFN') + (A.D && A.D.avg ? '<p class="m20-note">Model ini: angka per layer adalah rata-rata total komponen ÷ 40.</p>' : '');
    };
    const panelSummary = () => {
      const P = A.pat, m = A.m, S = STYLE();
      const cnt = (arr) => Object.entries(arr.filter(Boolean).reduce((o, x) => ((o[x] = (o[x] || 0) + 1), o), {})).map(([k, n]) => `${n} ${S[k] ? S[k].label : k}`).join(', ');
      const rows = A.R ? A.R.comps.map((q) => [q.name, q.value]) : A.D ? [] : [];
      let html = `<h4>${esc(m ? NAMES[m.id] || m.id : 'config tempel')}</h4><dl class="m12-kv"></dl>`;
      html += `<p class="m20-note">L = ${A.L}; mixer: ${esc(cnt(P.mixer))}; FFN: ${esc(cnt(P.ffn))}.</p>`;
      if (rows.length) html += `<table class="m20-tbl">${rows.map(([n, val]) => `<tr><td>${esc(n)}</td><td class="r">${int(val)}</td></tr>`).join('')}<tr class="tot"><td>total parameter (rumus)</td><td class="r">${int(A.total)}</td></tr>${A.R.extras.map((e) => `<tr class="trap"><td>+ ${esc(e.name)}</td><td class="r">${int(e.value)}</td></tr>`).join('')}</table>`;
      if (A.D) html += `<p class="m20-note">Dekomposisi: ${esc(A.D.method)}. Jumlah komponen ${int(A.total)}${A.api ? (A.total === A.api ? ' = API ✓' : ' ≠ API') : ''}${A.D.mainModel ? `; model utama tanpa MTP ${int(A.D.mainModel)}` : ''}.</p>`;
      if (!A.hasSizes) html += `<p class="m20-note">Rumus tidak tersedia untuk keluarga ini (<code>${esc(CALC.mtype(A.cfg))}</code>): menara digambar dari pola layer saja, tinggi lempeng seragam.${A.id === 'kimi-k3' ? ' Satu fakta tetap persis: 92 × 896 × 3 × 3.584 × 3.072 = 2.722.740.830.208 = U8 API (seluruh bobot 4-bit adalah expert routed).' : ''}</p>`;
      if (A.id === 'gpt2-small') html += '<p class="m20-note">Metadata 137.022.720 = 124.439.808 + 12 buffer mask causal 1.024² (<code>h.N.attn.bias</code>).</p>';
      if (A.id === 'qwen3-0.6b') html += '<p class="m20-note">API 751.632.384: <code>lm_head</code> tersimpan walau tied (+155.582.464), terlihat hanya di header.</p>';
      if (A.id === 'kimi-k2-instruct') html += '<p class="m20-note">API lebih besar 3.416: buffer <code>rotary_emb.inv_freq</code> 61 × 56, terlihat hanya di header.</p>';
      P.notes.forEach((n) => { html += `<p class="m20-note">⚑ ${esc(n)}</p>`; });
      if (P.unmapped.length) html += `<p class="m20-note">Field yang tidak dipakai lab (artinya tidak ditebak): ${P.unmapped.slice(0, 10).map((k) => `<code>${esc(k)}</code>`).join(', ')}${P.unmapped.length > 10 ? ` dan ${P.unmapped.length - 10} lainnya` : ''}.</p>`;
      r('info').innerHTML = html.replace('<dl class="m12-kv"></dl>', '');
    };
    const build = () => {
      if (!v) return;
      v.clear();
      const S = STYLE(), P = A.pat, L = A.L, narrow = el.clientWidth < 560;
      const vol = A.hasSizes && (c('mode').dataset.value || 'vol') === 'vol';
      const showX = c('extra').checked;
      const sMax = 2.6, sMin = 0.16, pitch = Math.min(0.55, 10 / (L + 4)), hs = pitch * 0.42;
      const sizes = []; A.layers.forEach((ly) => { if (ly.mixer && ly.mixer.p) sizes.push(ly.mixer.p); if (ly.ffn && ly.ffn.p) sizes.push(ly.ffn.p); });
      const pMax = vol ? Math.max(...sizes, A.embed || 0, A.head || 0) : 1;
      const side = (p) => (vol && p ? Math.max(sMin, sMax * Math.sqrt(p / pMax)) : 1.5);
      const volSide = (p) => (vol && p ? Math.max(0.3, Math.cbrt((p * sMax * sMax * hs) / pMax)) : 1.1);
      let y = 0;
      const se = side(A.embed);
      slab('emb', S, [se, hs, se], [0, hs / 2, 0], `<b>embedding</b>${A.embed ? `<code>${int(A.embed)} parameter</code>` : ''}`, () => panelOther('emb'));
      if (!narrow) v.label('embedding', [se / 2 + 0.75, hs / 2, 0], { cls: 'plain small' });
      y = pitch;
      let maxS = se;
      const step = L <= 16 ? 4 : L <= 48 ? 8 : 16;
      for (let i = 0; i < L; i++) {
        const ly = A.layers[i], tipL = `<b>layer ${i + 1}</b>${P.mixer[i] ? `<br>mixer: ${S[P.mixer[i]].label}${ly.mixer && ly.mixer.p ? ' · ' + int(ly.mixer.p) : ''}` : ''}${P.ffn[i] ? `<br>FFN: ${S[P.ffn[i]].label}${ly.ffn && ly.ffn.p ? ' · ' + int(ly.ffn.p) : ''}` : ''}`;
        if (P.mixer[i]) { const s = side(ly.mixer.p); maxS = Math.max(maxS, s); slab(P.mixer[i], S, [s, hs, s], [0, y + hs / 2, 0], tipL, () => panelLayer(i)); }
        if (P.ffn[i]) { const s = side(ly.ffn.p); maxS = Math.max(maxS, s); slab(P.ffn[i], S, [s, hs, s], [0, y + pitch * 0.47 + hs / 2, 0], tipL, () => panelLayer(i)); }
        if (!narrow && ((i + 1) % step === 0 || i === 0)) v.label(String(i + 1), [-(sMax / 2) - 0.55, y + pitch / 2, 0], { cls: 'plain small' });
        y += pitch;
      }
      const sh = A.head ? side(A.head) : se;
      slab('head', S, [sh, hs, sh], [0, y + hs / 2, 0], A.head ? `<b>lm_head</b><code>${int(A.head)} parameter</code>` : '<b>lm_head</b>: tied, memakai tabel embedding (0 parameter tambahan)', () => panelOther('head'), A.head ? 0.95 : 0.25);
      if (!narrow) v.label(A.head || !A.hasSizes ? 'lm_head' : 'lm_head (tied)', [sh / 2 + 0.75, y + hs / 2, 0], { cls: 'plain small' });
      let topY = y + pitch;
      const D = A.D, ex = P.extras;
      if (showX && ex.mtp) {
        const n = ex.mtp.n || 1, per = D && D.mtp ? D.mtp.params / n : A.R && A.R.mtpUnique ? A.R.mtpUnique / n : null;
        for (let k = 0; k < Math.min(n, 7); k++) { const s = side(per); slab('mtp', S, [s, hs, s], [0, topY + hs / 2, 0], `<b>modul MTP ${k + 1}</b>${per ? `<code>${int(per)} parameter${n > 1 ? ' (rata-rata)' : ''}</code>` : ''}<br>field <code>${ex.mtp.field}</code>`, () => panelOther('mtp'), 0.8); topY += pitch; }
        v.label(`MTP × ${ex.mtp.modules || n}`, [side(per) / 2 + 0.6, topY + 0.3, 0], { cls: 'small' });   // di atas lempeng MTP agar tidak menindih label lm_head
      }
      if (showX && ex.ngram) {
        const ng = D && D.ngram ? D.ngram : ex.ngram.layers.map((l) => ({ layer: l, params: null, label: 'tabel n-gram' }));
        ng.forEach((n, k) => { const s = volSide(n.params), yy = pitch * (n.layer + 1) + s / 2; slab('ngram', S, [s, s, s], [maxS / 2 + 0.45 + s / 2 + k * 0.08, yy, k * 0.4], `<b>${esc(n.label)}</b>${n.params ? `<code>${int(n.params)} parameter</code>` : ''}<br>disuntikkan di layer ${n.layer + 1} (indeks ${n.layer})`, () => panelOther('ngram'), 0.88); if (k === 0) v.label(narrow ? 'n-gram' : `tabel n-gram (indeks ${ex.ngram.layers.join(', ')})`, [maxS / 2 + 0.45 + s / 2, yy + s / 2 + 0.3, 0], { cls: 'small' }); });
        v.line([[maxS / 2, pitch * (ng[0].layer + 1) + hs, 0], [maxS / 2 + 0.45, pitch * (ng[0].layer + 1) + hs, 0]], { color: '--cyan' });
      }
      if (showX && ex.ple) { const s = 0.5, hh = L * pitch; slab('ngram', S, [s, hh, s], [maxS / 2 + 0.5 + s / 2, pitch + hh / 2, -0.6], '<b>PLE (Per-Layer Embedding)</b><br>tabel per layer untuk semua layer; field <code>hidden_size_per_layer_input</code>', () => panelOther('ple'), 0.55); if (!narrow) v.label('PLE (semua layer)', [maxS / 2 + 0.5 + s + 0.95, pitch + hh * 0.72, -0.6], { cls: 'small' }); }
      if (showX && (ex.vision || ex.audio)) { const p = D && D.vision ? D.vision : null, s = volSide(p); slab('vision', S, [s, s, s], [-(maxS / 2) - 0.7 - s / 2, s / 2, 0.6], `<b>${ex.audio ? 'vision + audio encoder' : 'vision encoder'}</b>${p ? `<code>${int(p)} parameter</code>` : ''}<br>awalan tensor terpisah di checkpoint yang sama`, () => panelOther('vision'), 0.7); if (!narrow) v.label(ex.audio ? 'vision + audio' : 'vision', [-(maxS / 2) - 0.7 - s / 2, s + 0.3, 0.6], { cls: 'small' }); }
      const H = topY + 0.4, box = new v.THREE.Box3(new v.THREE.Vector3(-(maxS / 2) - 1.6, 0, -1.8), new v.THREE.Vector3(maxS / 2 + (showX && (ex.ngram || ex.ple) ? 2.6 : 1.2), H, 1.8));
      v.fit(box, 1.05, [0.85, 0.42, 1.0]);
      // legenda: hanya jenis yang ada
      const types = [...new Set(P.mixer.filter(Boolean))].concat([...new Set(P.ffn.filter(Boolean))]).concat(['emb', 'head']).concat(showX && (ex.ngram || ex.ple) ? ['ngram'] : []).concat(showX && ex.mtp ? ['mtp'] : []).concat(showX && (ex.vision || ex.audio) ? ['vision'] : []);
      const fieldsOf = (s) => { const f = (String(s || '').match(/[a-z]+_[a-z_.]+/g) || []).filter((x, i, a) => a.indexOf(x) === i); return f.length ? f.slice(0, 2).join(' + ') : /tanpa expert/.test(String(s)) ? 'tanpa field expert' : 'tanpa field pola'; };
      const srcOf = {}; [...new Set(P.mixer.filter(Boolean))].forEach((k) => (srcOf[k] = fieldsOf(P.src.mixer))); [...new Set(P.ffn.filter(Boolean))].forEach((k) => (srcOf[k] = fieldsOf(P.src.ffn)));
      r('legend').innerHTML = legendHtml(types, S, narrow ? null : srcOf);
    };
    const panelOther = (what) => {
      const D = A.D, ex = A.pat.extras;
      if (what === 'emb') r('info').innerHTML = `<h4>Embedding token</h4><p class="m20-note">V × d = ${int(CALC.T(A.cfg).vocab_size)} × ${int(CALC.T(A.cfg).hidden_size || CALC.T(A.cfg).n_embd)}${A.embed ? ` = ${int(A.embed)}` : ''}${A.id === 'gpt2-small' ? ' (termasuk wpe 786.432)' : ''}.</p>`;
      else if (what === 'head') r('info').innerHTML = `<h4>lm_head</h4><p class="m20-note">${A.head ? `Tidak tied: matriks sendiri ${int(A.head)} parameter.` : 'Tied: memakai tabel embedding yang sama, 0 parameter tambahan (lempeng transparan).'}</p>`;
      else if (what === 'ngram') r('info').innerHTML = `<h4>Tabel n-gram</h4>${D && D.ngram ? D.ngram.map((n) => `<p class="m20-note">${esc(n.label)}: ${int(n.params)} parameter (${pct(n.params / A.total)} model), layer indeks ${n.layer}.</p>${(n.extra || []).map((e) => `<p class="m20-note">+ ${esc(e[0])}: ${int(e[1])}</p>`).join('')}`).join('') : ''}<p class="m20-note">Field <code>${esc(ex.ngram.field)}</code>. Per token dibaca beberapa baris saja (Qwen4: 16 × 128 = 2.048 angka). Rinci di Bagian 20.4.</p>`;
      else if (what === 'mtp') r('info').innerHTML = `<h4>Modul MTP</h4><p class="m20-note">${ex.mtp.n} modul (field <code>${esc(ex.mtp.field)}</code>${ex.mtp.modules ? `, num_mtp_modules ${ex.mtp.modules}` : ''}).${D && D.mtp ? ` Parameter dari header: ${int(D.mtp.params)}.` : A.R && A.R.mtpUnique ? ` Parameter unik dari rumus: ${int(A.R.mtpUnique)} + salinan tabel ${int(A.R.mtpCopies)}.` : ''} Tidak ikut angka vendor; rinci di Bagian 20.5.</p>`;
      else if (what === 'ple') r('info').innerHTML = '<h4>Per-Layer Embedding (Gemma 4 E2B)</h4><p class="m20-note">Tabel <code>embed_tokens_per_layer</code> [262.144, 8.960] = 262.144 × 35 layer × 256 = 2.348.810.240 parameter (45,85% model). Alasan "E2B" = effective 2,3B.</p>';
      else r('info').innerHTML = `<h4>Encoder lain</h4><p class="m20-note">${D && D.vision ? `Vision encoder ${int(D.vision)} parameter, awalan tensor tersendiri.` : 'Ada <code>vision_config</code>/<code>audio_config</code> di config; ukurannya dari header (tidak didekomposisi untuk model ini).'} Ikut dihitung <code>safetensors.total</code> walau bukan bagian model bahasa.</p>`;
    };
    const readout = () => {
      const m = A.m;
      r('out').innerHTML = stat(String(A.L), 'layer') + stat(A.total != null ? int(A.total) : 'rumus tidak tersedia', A.R ? 'parameter (rumus)' : A.D ? 'jumlah komponen header' : 'parameter', 'acc')
        + (A.api != null ? stat(int(A.api), 'safetensors.total API') : m ? stat('None', 'API (format consolidated)') : '')
        + (A.api != null && A.stored != null ? stat(A.stored === A.api ? '✓ cocok' : sgn(A.api - A.stored), A.stored === A.api ? 'selisih 0' : 'selisih vs API (lihat panel)', A.stored === A.api ? 'good' : 'bad') : '')
        + (A.active ? stat(int(A.active), 'aktif per token', 'cyan') : '');
      const src = r('src'); if (src) src.innerHTML = srcHtml(presetSrc(m), m ? `diunduh ${m.tanggal_unduh}` : 'tempel pembaca');
    };
    const loadPreset = () => { const m = byId(sel.value); A = analyze(m.config, m.id); c('mode').style.display = A.hasSizes ? '' : 'none'; panelSummary(); build(); readout(); };
    const fill = () => { const m = byId(sel.value); c('paste').value = JSON.stringify(m.config, null, 2); };
    c('fill').addEventListener('click', fill);
    c('build').addEventListener('click', () => {
      const txt = c('paste').value, err = r('err'); err.textContent = '';
      let cfg; try { cfg = JSON.parse(txt); } catch (e) { const pos = (String(e.message).match(/position (\d+)/) || [])[1]; err.textContent = 'JSON tidak sah' + (pos ? ` di karakter ke-${pos}` : '') + ': ' + String(e.message).slice(0, 120); return; }
      const t = CALC.T(cfg), L = CALC.nLayers(cfg);
      if (!L || L < 1 || L > 400) { err.textContent = 'Tidak ada num_hidden_layers / n_layer yang sah (1–400).'; return; }
      try { A = analyze(cfg, null); } catch (e) { err.textContent = 'Config tidak bisa dihitung: ' + String(e.message).slice(0, 140); return; }
      if (A.R && !isFinite(A.R.total)) { err.textContent = 'Field dimensi tidak lengkap untuk rumus keluarga ' + A.R.fam + '.'; A.R = null; A.hasSizes = false; A.total = null; }
      void t; c('mode').style.display = A.hasSizes ? '' : 'none'; panelSummary(); build(); readout();
    });
    sel.addEventListener('change', () => { picked = null; loadPreset(); });
    c('mode').addEventListener('change', build); c('extra').addEventListener('change', build);
    window.addEventListener('vai:theme', () => { texCache = {}; if (A) build(); });
    fill(); loadPreset(); void picked;
  });

  /* =====================================================================
     Lab 20.2 — Harus Cocok Sampai Satuan
     ===================================================================== */
  const HP = (() => {
    const cfgOf = (id) => byId(id).config, Rof = (id) => CALC.count(cfgOf(id));
    const comp = (key, name, f, v, cat) => ({ key, name, f, v, cat });
    const out = [];
    { // GPT-2
      const R = Rof('gpt2-small'), g = (k) => R.comps.find((q) => q.key === k).value;
      out.push({ id: 'gpt2-small', name: 'GPT-2 small', targets: { api: 137022720 }, comps: { api: [comp('wte', 'embedding token wte (tied)', 'V·d = 50.257 · 768', g('wte'), 'emb'), comp('wpe', 'embedding posisi wpe', 'T·d = 1.024 · 768', g('wpe'), 'emb'), comp('attn', 'attention (12 blok)', '12 · (4d² + 4d)', g('attn'), 'mix'), comp('ffn', 'FFN (12 blok)', '12 · (8d² + 5d)', g('ffn'), 'ffn'), comp('norm', 'LayerNorm', '12 · 4d + 2d', g('norm'), 'norm')] },
        traps: { api: [{ key: 'buf', name: 'buffer h.N.attn.bias (mask causal)', f: '12 · 1.024²', v: 12582912, hints: ['Selisih +12.582.912, 9,18% dari target: ada 12,6 juta elemen tersimpan yang tidak ada di rumus.', '12.582.912 = 12 × 1.048.576 = 12 × 1.024². Angka 12 = jumlah blok; 1.024 = n_positions.', 'Tensor <code>h.N.attn.bias</code> berbentuk [1, 1, 1.024, 1.024]: mask causal segitiga bawah, satu per blok. Itu buffer, bukan parameter.'] }] } });
    }
    { // Qwen3-0.6B
      const R = Rof('qwen3-0.6b'), g = (k) => R.comps.find((q) => q.key === k).value;
      out.push({ id: 'qwen3-0.6b', name: 'Qwen3-0.6B', targets: { api: 751632384 }, comps: { api: [comp('embed', 'embedding token (tied)', 'V·d = 151.936 · 1.024', g('embed'), 'emb'), comp('attn', 'attention (28 layer)', '28 · (d·Hd_h + 2d·Kd_h + Hd_h·d)', g('attn'), 'mix'), comp('ffn', 'FFN SwiGLU (28 layer)', '28 · 3·d·d_ff', g('ffn'), 'ffn'), comp('norm', 'RMSNorm', '28 · 2d + d', g('norm'), 'norm')] },
        traps: { api: [{ key: 'qk', name: 'q_norm + k_norm per head', f: '28 · 2 · 128', v: 7168, hints: ['Selisih 155.589.632. Coba bagi dengan V·d = 155.582.464: tersisa 7.168. Ada dua jebakan; mulai dari yang kecil.', '7.168 = 28 × 256 = L × 2·d_h (d_h = 128).', 'Qwen3 punya <code>self_attn.q_norm.weight</code> dan <code>k_norm.weight</code>, masing-masing (128,), di setiap layer.'] }, { key: 'lmh', name: 'lm_head tersimpan walau tied', f: 'V·d', v: 155582464, hints: ['Selisih 155.582.464, 20,70% dari target.', '155.582.464 = 151.936 × 1.024 = V × d: persis satu tabel embedding.', 'Config menulis <code>tie_word_embeddings: true</code>, tetapi berkas menyimpan <code>lm_head.weight</code> terpisah.'] }] } });
    }
    { // gpt-oss-20b
      const base = [comp('embed', 'embedding token', 'V·d = 201.088 · 2.880', 579133440, 'emb'), comp('attn', 'attention q, k, v, o (24 layer, tanpa bias)', '24 · (d·4.096·2 + 2·d·512)', 24 * (2880 * 4096 * 2 + 2 * 2880 * 512), 'mix'), comp('router', 'router (24 layer, tanpa bias)', '24 · 32 · d', 24 * 32 * 2880, 'ffn'), comp('exp', 'bobot expert (24 × 32, tanpa bias)', '24 · 32 · (2.880·5.760 + 2.880·2.880)', 19110297600, 'ffn'), comp('norm', 'RMSNorm', '24 · 2d + d', 24 * 5760 + 2880, 'norm'), comp('head', 'lm_head (untied)', 'V·d', 579133440, 'head')];
      const bias = { key: 'bias', name: 'bias q/k/v/o, router, expert', f: '24 · (8.000 + 32 + 32 · 8.640)', v: 6828288, hints: ['Selisih 6.829.824: 0,03% dari target.', 'Per layer: 6.829.824 / 24 = 284.576 = 8.000 + 32 + 32 × (5.760 + 2.880) + 64.', 'gpt-oss memakai bias di q, k, v, o (8.000 per layer), router (32), dan setiap expert (gate_up 5.760 + down 2.880): tensor <code>*_bias</code>.'] };
      const sink = { key: 'sink', name: 'attention sink', f: '24 · 64', v: 1536, hints: ['Selisih 1.536 tersisa.', '1.536 = 24 × 64 = L × H.', '<code>self_attn.sinks</code>: satu logit sink per head, bentuk (64,), di setiap layer.'] };
      out.push({ id: 'gpt-oss-20b', name: 'gpt-oss-20b', targets: { api: 20914757184, header: 11956805184 }, comps: { api: base, header: base.concat([comp('bias', 'bias q/k/v/o, router, expert', '24 · 284.512', 6828288, 'mix'), comp('sink', 'attention sink', '24 · 64', 1536, 'mix')]) },
        traps: { api: [bias, sink], header: [{ key: 'pack', name: 'FP4 dikemas dua nilai per byte (×½)', f: '−19.110.297.600 / 2', v: -9555148800, hints: ['Jumlahmu melebihi target sebesar 8.957.952.000: rumus menghitung nilai, header menghitung byte.', 'Bobot expert = 19.110.297.600 nilai FP4; satu byte memuat dua nilai 4-bit.', 'Tensor <code>*_blocks</code> (U8) berbentuk (32, 5.760, 90, 16): 90 blok × 16 byte per baris = 1.440 byte untuk 2.880 nilai.'] }, { key: 'scale', name: 'tensor skala MXFP4', f: '19.110.297.600 / 32', v: 597196800, hints: ['Masih kurang 597.196.800.', '597.196.800 = 19.110.297.600 / 32: satu byte per blok 32 nilai.', 'Tensor <code>*_scales</code> (U8) berbentuk (32, 5.760, 90): skala bersama MXFP4, tersimpan di header tetapi tidak dihitung API.'] }] } });
    }
    { // DeepSeek-V3
      const R = Rof('deepseek-v3'), g = (k) => R.comps.find((q) => q.key === k).value;
      out.push({ id: 'deepseek-v3', name: 'DeepSeek-V3', targets: { api: 684489845504 }, comps: { api: [comp('embed', 'embedding token', 'V·d = 129.280 · 7.168', g('embed'), 'emb'), comp('mla', 'attention MLA (61 layer)', '61 · 187.107.328', g('mla'), 'mix'), comp('dense', 'FFN dense (3 layer awal)', '3 · 3·d·18.432', g('dense'), 'ffn'), comp('router', 'router + bias koreksi (58 layer)', '58 · (256·d + 256)', g('router'), 'ffn'), comp('exp', 'expert routed (58 × 256)', '58 · 256 · 3·d·2.048', g('exp'), 'ffn'), comp('shared', 'shared expert (58 × 1)', '58 · 3·d·2.048', g('shared'), 'ffn'), comp('norm', 'norm', '61 · 2d + d', g('norm'), 'norm'), comp('head', 'lm_head (untied)', 'V·d', g('head'), 'head')] },
        traps: { api: [{ key: 'mtp', name: 'modul MTP (1 layer + proyeksi)', f: '11.507.286.272 + 14.336 + 102.760.448 + 7.168', v: 11610068224, hints: ['Selisih 13.463.426.304 (1,97%) ≈ 13,46 miliar. README menulis "685B = 671B + 14B MTP".', 'num_nextn_predict_layers = 1: satu modul MTP = satu layer MoE penuh + enorm, hnorm, eh_proj (7.168 × 14.336), dan norm kepala.', 'Tensor <code>model.layers.61.*</code>: layer berindeks 61 sesudah 61 layer utama (indeks 0–60).'] }, { key: 'copies', name: 'salinan embed_tokens + shared_head.head di MTP', f: '2 · V·d', v: 1853358080, hints: ['Masih kurang 1.853.358.080.', '1.853.358.080 = 2 × 926.679.040 = 2 × V·d.', 'Modul MTP menyimpan ulang <code>embed_tokens</code> dan <code>shared_head.head</code>: salinan tabel embedding dan lm_head.'] }] } });
    }
    { // Kimi K2
      const R = Rof('kimi-k2-instruct');
      out.push({ id: 'kimi-k2-instruct', name: 'Kimi K2 Instruct', targets: { api: 1026408235864 }, comps: { api: R.comps.map((q) => comp(q.key, q.name, '', q.value, q.cat)) },
        traps: { api: [{ key: 'inv', name: 'buffer rotary_emb.inv_freq', f: '61 · 56', v: 3416, hints: ['Selisih 3.416 dari 1,03 triliun: 0,0000003%. Tetap harus dijelaskan.', '3.416 = 61 × 56: satu tensor 56 elemen per layer.', '<code>self_attn.rotary_emb.inv_freq</code> (56,) BF16: buffer frekuensi RoPE yang ikut tersimpan. Mengapa panjangnya 56 (bukan 32) belum diketahui.'] }] } });
    }
    { // Gemma 4 E2B (dari header, fisik)
      const C = [comp('embed', 'embedding token (tied)', '262.144 · 1.536', 402653184, 'emb'), comp('ple', 'PLE embed_tokens_per_layer', '262.144 · 35 · 256', 2348810240, 'ngram'), comp('dec', 'layer decoder + proyeksi per layer + norm (header)', 'dari header', 1895986467, 'mix'), comp('aud', 'audio encoder + proyeksi (header, fisik)', 'dari header', 307184384, 'extra'), comp('vis', 'vision encoder + proyeksi (header, fisik)', 'dari header', 168544704, 'extra')];
      out.push({ id: 'gemma-4-e2b-it', name: 'Gemma 4 E2B (tantangan)', targets: { api: 5123178051, header: 5123178979 }, comps: { api: C, header: C },
        traps: { api: [{ key: 'scalar', name: '928 tensor skalar dihitung 0 oleh API', f: '−928', v: -928, hints: ['Jumlahmu melebihi target API sebesar 928 elemen.', '928 tidak cocok dengan dimensi mana pun di config. Tensor dengan satu elemen?', '928 tensor berdimensi nol (shape <code>[]</code>) di audio (480) dan vision (448): header menghitung 1 elemen, API menghitung 0.'] }], header: [] } });
    }
    { // OLMoE latihan
      const R = Rof('olmoe-1b-7b'), g = (k) => R.comps.find((q) => q.key === k).value;
      out.push({ id: 'olmoe-1b-7b', name: 'OLMoE-1B-7B (latihan)', latihan: true, targets: { api: 6919161856 }, comps: { api: [comp('embed', 'embedding token', 'V·d = 50.304 · 2.048', g('embed'), 'emb'), comp('attn', 'attention (16 layer, MHA)', '16 · 4d²', g('attn'), 'mix'), comp('router', 'router (16 layer)', '16 · E·d = 16 · 64 · 2.048', g('router'), 'ffn'), comp('exp', 'expert (16 × 64)', '16 · 64 · 3·d·1.024', g('exp'), 'ffn'), comp('norm', 'RMSNorm', '16 · 2d + d', g('norm'), 'norm'), comp('head', 'lm_head (untied)', 'V·d', g('head'), 'head')] },
        traps: { api: [{ key: 'qk', name: 'QK-norm atas seluruh proyeksi', f: '16 · (H·d_h + K·d_h)', v: g('qk'), hints: ['Selisih 65.536.', '65.536 = 16 × 4.096 = L × (H·d_h + K·d_h).', 'OLMoE memakai QK-norm atas seluruh proyeksi: <code>q_norm</code> (2.048,) dan <code>k_norm</code> (2.048,) per layer.'] }] } });
    }
    return out;
  })();
  const CATC = (th) => ({ emb: th.cyan, mix: th.violet, ffn: th.green, norm: th.muted, head: th.accent, extra: th.yellow, ngram: mix(th.cyan, th.violet, 0.35), trap: th.orange });

  VAI.lab('lab-hitung-persis', (el) => {
    const { c, r } = kit(el);
    if (!KM()) return;
    c('model').innerHTML = HP.map((p, i) => `<option value="${i}">${esc(p.name)}</option>`).join('');
    let P = HP[0], mode = 'api', on = {}, opened = 0, hintLv = 0, typed = {}, own = 0;
    let bar = null;
    const target = () => P.targets[mode];
    const comps = () => P.comps[mode] || P.comps.api;
    const traps = () => (P.traps[mode] || []);
    const sum = () => comps().reduce((a, q) => a + (on[q.key] ? q.v : 0), 0) + traps().slice(0, opened).reduce((a, q) => a + (on['T' + q.key] ? q.v : 0), 0) + own;
    bar = Plot.mount(r('bar'), ({ ctx, w, theme }) => {
      if (!P) return;
      const th = theme, CC = CATC(th), T = target(), S = sum(), gap = T - S, x0 = 8, x1 = w - 8, W = x1 - x0, scale = W / Math.max(T, S, 1) * 0.92;
      Plot.text(ctx, `jumlah komponen vs target ${mode === 'api' ? 'API (logis)' : 'header (fisik)'}`, x0, 14, { theme: th, size: 12, weight: 650, color: th.ink2 });
      let x = x0;
      const segs = comps().filter((q) => on[q.key]).map((q) => [q.v, CC[q.cat] || th.muted]).concat(traps().slice(0, opened).filter((q) => on['T' + q.key]).map((q) => [q.v, CC.trap])).concat(own ? [[own, th.ink2]] : []);
      segs.filter((s) => s[0] > 0).forEach(([val, col]) => { const ww = val * scale; ctx.fillStyle = col; ctx.globalAlpha = 0.85; ctx.fillRect(x, 24, Math.max(0.5, ww - 0.6), 26); ctx.globalAlpha = 1; x += ww; });
      segs.filter((s) => s[0] < 0).forEach(([val]) => { const ww = -val * scale; x -= ww; ctx.fillStyle = th.orange; ctx.globalAlpha = 0.35; ctx.fillRect(x, 24, ww, 26); ctx.globalAlpha = 1; ctx.strokeStyle = th.orange; ctx.setLineDash([3, 3]); ctx.strokeRect(x, 24, ww, 26); ctx.setLineDash([]); });
      const xt = x0 + T * scale; ctx.strokeStyle = th.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(xt, 18); ctx.lineTo(xt, 56); ctx.stroke(); ctx.lineWidth = 1;
      Plot.text(ctx, Plot.fitText(ctx, [`target ${int(T)}`, int(T)], Math.max(60, xt - x0 - 4), { theme: th, size: 11, mono: true }), xt - 4, 68, { theme: th, size: 11, mono: true, align: 'right', color: th.ink2 });
      // batang selisih skala log
      const lg = gap === 0 ? 0 : Math.log10(Math.abs(gap) + 1) / Math.log10(T + 1);
      Plot.text(ctx, 'selisih (panjang ∝ log)', x0, 90, { theme: th, size: 11.5, color: th.muted });
      ctx.fillStyle = gap === 0 ? th.green : th.red; ctx.globalAlpha = 0.85; ctx.fillRect(x0, 98, Math.max(gap === 0 ? 0 : 3, W * 0.7 * lg), 14); ctx.globalAlpha = 1;
      const gl = gap === 0 ? '✓ cocok sampai satuan' : `${sgn(gap)} (${fx((Math.abs(gap) / T) * 100, Math.abs(gap) / T < 1e-4 ? 7 : 2)}%)`, gst = { theme: th, size: 12, mono: true, weight: 650, color: gap === 0 ? th.green : th.red };
      const gx = x0 + Math.max(4, W * 0.7 * lg) + 8;
      if (Plot.fitText(ctx, [gl, ''], x1 - gx, gst) === gl) Plot.text(ctx, gl, gx, 110, gst);
      else Plot.text(ctx, gl, x1, 90, Object.assign({ align: 'right' }, gst));   // layar sempit: label di atas batang, rata kanan
    }, { height: 124 });
    const renderComps = () => {
      const lat = P.latihan;
      let html = comps().map((q) => `<label class="m20-comp ${on[q.key] ? 'done' : ''}"><input type="checkbox" data-k="${q.key}" ${on[q.key] ? 'checked' : ''} ${lat && !typed[q.key] ? 'disabled' : ''} aria-label="${esc(q.name)}"><span>${esc(q.name)}</span>${lat ? `<input type="number" min="0" step="1" data-t="${q.key}" value="${typed[q.key] ? q.v : ''}" placeholder="hasilmu" aria-label="nilai ${esc(q.name)}">` : `<span class="v">${int(q.v)}</span>`}<span class="f">${esc(q.f)}</span></label>`).join('');
      html += traps().slice(0, opened).map((q) => `<label class="m20-comp trap ${on['T' + q.key] ? 'done' : ''}"><input type="checkbox" data-k="T${q.key}" ${on['T' + q.key] ? 'checked' : ''} aria-label="${esc(q.name)}"><span>jebakan: ${esc(q.name)}</span><span class="v">${sgn(q.v)}</span><span class="f">${esc(q.f)}</span></label>`).join('');
      r('comps').innerHTML = html;
    };
    const update = () => {
      bar.redraw();
      const T = target(), S = sum(), gap = T - S, nOn = comps().filter((q) => on[q.key]).length, nTrap = traps().slice(0, opened).filter((q) => on['T' + q.key]).length;
      r('out').innerHTML = stat(int(S), 'jumlah', 'acc') + stat(int(T), `target ${mode === 'api' ? 'API' : 'header'}`) + stat(gap === 0 ? '0 ✓' : sgn(gap), 'selisih', gap === 0 ? 'good' : 'bad') + stat(`${nOn} + ${nTrap}`, 'komponen + jebakan');
      if (gap === 0 && traps().length) r('info').innerHTML = `<h4>✓ Cocok sampai satuan</h4><p class="m20-note">${nOn} komponen rumus dan ${nTrap} jebakan bernama menjelaskan ${int(T)} elemen tanpa sisa.</p>`;
    };
    const reset = (keepMode) => {
      P = HP[+c('model').value]; if (!keepMode) mode = 'api';
      const seg = c('target'); seg.style.display = P.targets.header ? '' : 'none';
      seg.querySelectorAll('button').forEach((b) => { b.classList.toggle('on', b.dataset.value === mode); b.setAttribute('aria-pressed', b.dataset.value === mode); }); seg.dataset.value = mode;
      on = {}; typed = {}; opened = 0; hintLv = 0; own = 0; c('own').value = 0;
      comps().forEach((q) => { on[q.key] = !P.latihan; });
      r('info').innerHTML = P.latihan ? '<h4>Mode latihan</h4><p class="m20-note">Nilai komponen disembunyikan. Hitung tiap baris dari rumusnya dan ketik hasilnya; baris yang benar tercentang otomatis. Tekan "Cari selisih" bila semua sudah benar tetapi masih ada sisa.</p>' : `<h4>${esc(P.name)}</h4><p class="m20-note">Komponen rumus sudah dicentang. ${traps().length ? 'Tekan "Cari selisih" untuk petunjuk bertingkat.' : 'Target header: jumlah komponen sama dengan header fisik.'}</p>`;
      renderComps(); update();
    };
    c('model').addEventListener('change', () => reset(false));
    c('target').addEventListener('change', (e) => { mode = e.detail ? e.detail.value : c('target').dataset.value; reset(true); });
    r('comps').addEventListener('change', (e) => { const k = e.target.dataset.k; if (k) { on[k] = e.target.checked; e.target.closest('.m20-comp').classList.toggle('done', e.target.checked); update(); } });
    r('comps').addEventListener('input', VAI.debounce((e) => {
      const k = e.target.dataset.t; if (!k) return;
      const q = comps().find((x) => x.key === k), val = String(e.target.value).trim();
      if (val === '') return;
      if (!/^\d+$/.test(val)) { VAI.toast('Masukkan bilangan bulat ≥ 0.'); return; }
      if (+val === q.v) { typed[k] = true; on[k] = true; renderComps(); update(); VAI.toast(`✓ ${q.name} benar`); }
    }, 250));
    c('own').addEventListener('input', VAI.debounce(() => { const s = String(c('own').value).trim(); if (s === '' || !/^\d+$/.test(s)) { own = 0; if (s !== '') VAI.toast('Komponen saya: hanya bilangan bulat ≥ 0.'); } else own = +s; update(); }, 200));
    c('hint').addEventListener('click', () => {
      const tr = traps(); const gap = target() - sum();
      if (P.latihan && comps().some((q) => !typed[q.key])) { const q = comps().find((x) => !typed[x.key]); r('info').innerHTML = `<div class="m20-hint">Selesaikan dulu baris komponen. Baris berikutnya: <b>${esc(q.name)}</b> = ${esc(q.f)}.</div>`; return; }
      const idx = Math.min(opened, tr.length - 1);
      if (!tr.length || (opened >= tr.length && gap === 0)) { r('info').innerHTML = '<div class="m20-hint">Tidak ada selisih tersisa.</div>'; return; }
      if (opened > 0 && !on['T' + tr[opened - 1].key] && opened <= tr.length) { r('info').innerHTML = `<div class="m20-hint">Centang dulu jebakan yang sudah dibuka: <b>${esc(tr[opened - 1].name)}</b>.</div>`; return; }
      const q = tr[idx]; hintLv = Math.min(3, hintLv + 1);
      r('info').innerHTML = `<h4>Petunjuk ${hintLv}/3 · jebakan ${idx + 1} dari ${tr.length}</h4>` + q.hints.slice(0, hintLv).map((h) => `<div class="m20-hint">${h}</div>`).join('');
      if (hintLv === 3) { opened = idx + 1; hintLv = 0; renderComps(); update(); }
    });
    c('reset').addEventListener('click', () => reset(true));
    reset(false);
  });

  /* =====================================================================
     Lab 20.3 — Porsi Embedding
     ===================================================================== */
  const PORSI = (() => {
    const rows = [];
    const fromR = (id, extra) => { const R = CALC.count(byId(id).config), g = (k) => (R.comps.find((q) => q.key === k) || { value: 0 }).value; return Object.assign({ id, name: NAMES[id], total: R.total, emb: g('embed') || g('wte') + g('wpe'), head: g('head'), ngram: 0, mix: g('attn') + g('mla') + g('sink') + (id.startsWith('qwen3') ? g('qk') : 0), ffn: g('ffn') + g('dense') + g('router') + g('exp') + g('shared'), other: g('norm') + (id.startsWith('qwen3') ? 0 : g('qk')) + g('mtp') }, extra || {}); };
    rows.push(fromR('gpt2-small', { note: 'termasuk wpe (posisi) 786.432; tied', base: 'parameter unik' }));
    rows.push(fromR('smollm2-135m', { note: 'tied' }));
    rows.push(fromR('qwen3-0.6b', { note: 'tied; basis parameter unik (tersimpan 751.632.384)', base: 'parameter unik' }));
    rows.push(fromR('llama-3.1-8b', { note: 'untied' }));
    rows.push(fromR('mixtral-8x7b', { note: 'untied' }));
    rows.push(fromR('gpt-oss-20b', { note: 'untied' }));
    { const r0 = fromR('deepseek-v3'); r0.total = 684489845504; r0.emb = 926679040 * 2; r0.head = 926679040 * 2; r0.other = 881664 + 11610068224; r0.note = 'embedding dan head termasuk salinan di modul MTP; lain = norm + MTP'; rows.push(r0); }
    rows.push({ id: 'gemma-4-e2b-it', name: 'Gemma 4 E2B', total: 5123178051, emb: 402653184, head: 0, ngram: 2348810240, mix: 0, ffn: 0, dec: 1895986467, other: 307183904 + 168544256, note: 'PLE; layer decoder tidak dipisah mixer/FFN; lain = audio + vision encoder (logis)' });
    rows.push({ id: 'gemma-4-31b-it', name: 'Gemma 4 31B', total: 31273088876, emb: 1409286144, head: 0, ngram: 0, mix: 0, ffn: 0, undec: 29863802732, other: 0, note: 'hanya tabel token yang dihitung (262.144 × 5.376); sisanya belum didekomposisi, termasuk vision' });
    rows.push({ id: 'deepseek-v4-flash', name: 'DeepSeek-V4-Flash', total: 290944616402, emb: 529530880, head: 529530880, ngram: 0, mix: 4599123136 + 261464576 + 225730176, ffn: 45099008 + 277025390592 + 1082130432, other: 6610048891 + 33884439 + 356352 + 2327040, note: 'lain = MTP 2,27% + mHC, norm, buffer hash' });
    rows.push({ id: 'deepseek-v4.1-flash-1214', name: 'DeepSeek-V4.1-Flash-1214', total: 763205315794, emb: 661913600, head: 661913600, ngram: 196613849600, mix: 5064696320 + 18352128 + 43516416, ffn: 78673920 + 1415577600 + 543581798400, other: 14225362530 + 485268480 + 39323760 + 414720 + 314654720, note: 'Engram FP8 di layer 1 dan 14; lain = MTP/DSpark, vision, mHC, proyeksi Engram' });
    rows.push({ id: 'qwen4-35b-a3b', name: 'Qwen4-35B-A3B', total: 56823261843, emb: 508559360, head: 508559360, ngram: 20480458752, mix: 1011553920 + 272634880 + 13109760, ffn: 32212254720 + 125911040 + 20971520, other: 343023616 + 858624768 + 446571248 + 21028864 + 35, note: 'tabel n-gram di layer 2; lain = residual, MTP, vision, proyeksi n-gram' });
    rows.forEach((q) => { q.dec = q.dec || 0; q.undec = q.undec || 0; });
    return rows;
  })();
  const DEF6 = ['gpt2-small', 'smollm2-135m', 'llama-3.1-8b', 'gpt-oss-20b', 'deepseek-v4-flash', 'qwen4-35b-a3b'];

  VAI.lab('lab-porsi-embedding', (el) => {
    const { c, r } = kit(el);
    if (!KM()) return;
    const picks = new Set(DEF6);
    r('picks').innerHTML = PORSI.map((q) => `<label class="toggle m20-pick"><input type="checkbox" data-pick="${q.id}" ${picks.has(q.id) ? 'checked' : ''}> ${esc(q.name)}</label>`).join('');
    let rowsShown = [], p = null, hover = -1, segHit = [];
    const SEGS = (th) => [['emb', 'embedding token', th.cyan], ['head', 'lm_head', mix(th.cyan, th.accent, 0.5)], ['ngram', 'tabel n-gram / PLE', 'NGRAM'], ['mix', 'mixer (attention)', th.violet], ['ffn', 'FFN / MoE + router', th.green], ['dec', 'layer decoder (gabungan)', mix(th.violet, th.green, 0.5)], ['undec', 'belum didekomposisi', th.line2], ['other', 'lain (norm, MTP, encoder lain)', th.muted]];
    p = Plot.mount(r('bars'), ({ ctx, w, theme }) => {
      if (!rowsShown.length) return;
      const th = theme, S = STYLE(), split = c('split').checked, logm = (c('scale').dataset.value || 'pct') === 'log';
      const segs = SEGS(th).filter((s) => (split || s[0] !== 'head') && rowsShown.some((q) => q[s[0]] > 0));
      const lab = Math.min(170, w * 0.34), x0 = lab + 8, x1 = w - 10, rh = 24, gap = 10;
      const items = segs.map((s) => ({ label: s[1], color: s[2] === 'NGRAM' ? pat2d(ctx, 'ngram', S) : s[2], mark: 'box' }));
      const nRows = Plot.legendRows(ctx, items, w - 16, th).length, top = 12 + 16 * nRows + 6;
      Plot.legendWrap(ctx, items, 8, 16, w - 16, th);
      const lmin = Math.log10(1e8), lmax = Math.log10(1e12), xr = logm ? x1 - 84 : x1;   // mode log: sisakan ruang label total di kanan
      segHit = [];
      rowsShown.forEach((q, i) => {
        const y = top + i * (rh + gap), full = logm ? (xr - x0) * Math.max(0.08, (Math.log10(q.total) - lmin) / (lmax - lmin)) : x1 - x0;
        Plot.text(ctx, Plot.fitText(ctx, [q.name, q.name.replace(/-Flash-1214|-Instruct/, ''), q.name.replace('DeepSeek-', 'DS-').replace('-1214', ''), q.name.replace('DeepSeek-', 'DS-').replace(/-Flash(-1214)?/, ''), q.name.slice(0, 11) + '…'], lab - 6, { theme: th, size: 12 }), lab, y + 16, { theme: th, size: 12, align: 'right', color: i === hover ? th.ink : th.ink2 });
        let x = x0;
        segs.forEach(([k, nm, col]) => {
          let val = q[k]; if (!split && k === 'emb') val = q.emb + q.head; if (!val) return;
          const ww = (val / q.total) * full;
          ctx.fillStyle = col === 'NGRAM' ? pat2d(ctx, 'ngram', S) : col; ctx.globalAlpha = hover < 0 || hover === i ? 0.92 : 0.5; ctx.fillRect(x, y, Math.max(0.6, ww - 0.5), rh); ctx.globalAlpha = 1;
          if (ww > 40) Plot.text(ctx, fx((val / q.total) * 100, ww > 64 ? 2 : 1) + '%', x + ww / 2, y + 16, { theme: th, size: 10.5, align: 'center', mono: true, color: '#111' });
          segHit.push({ i, x, w: ww, y, k, nm, val });
          x += ww;
        });
        if (logm) Plot.text(ctx, human(q.total), x + 6, y + 16, { theme: th, size: 10.5, mono: true, color: th.muted });
      });
      p._top = top;
    }, { height: 300 });
    const info = (hit) => {
      if (!hit) { r('info').innerHTML = '<p class="m20-note">Arahkan kursor atau ketuk batang.</p>'; return; }
      const q = rowsShown[hit.i];
      r('info').innerHTML = `<h4>${esc(q.name)}</h4><table class="m20-tbl"><tr><td>${esc(hit.nm)}</td><td class="r">${int(hit.val)}</td></tr><tr><td>porsi</td><td class="r">${pct(hit.val / q.total)}</td></tr><tr><td>total basis</td><td class="r">${int(q.total)}</td></tr></table><p class="m20-note">${esc(q.note || '')}</p>`;
    };
    const compute = () => {
      rowsShown = PORSI.filter((q) => picks.has(q.id));
      const h = 12 + 16 * 2 + 6 + rowsShown.length * 34 + 10; p.setHeight(Math.max(120, h + (el.clientWidth < 560 ? 32 : 0))); p.redraw();
      const q4 = PORSI.find((q) => q.id === 'qwen4-35b-a3b'), g = PORSI.find((q) => q.id === 'gpt2-small');
      const share = (q) => (q.emb + q.head) / q.total;
      const big = rowsShown.length ? rowsShown.reduce((a, q) => (share(q) > share(a) ? q : a)) : null;
      const small = rowsShown.length > 1 ? rowsShown.reduce((a, q) => (share(q) < share(a) ? q : a)) : null;
      r('out').innerHTML = (big ? stat(pct(share(big)), `embedding terbesar: ${big.name}`, 'cyan') : stat(pct(g.emb / g.total), 'GPT-2 embedding + posisi', 'cyan'))
        + (small ? stat(pct(share(small)), `embedding terkecil: ${small.name}`) : '')
        + stat(pct(q4.ngram / q4.total), 'tabel n-gram Qwen4', 'acc') + stat(String(rowsShown.length), 'model dipilih');
    };
    r('picks').addEventListener('change', (e) => { const id = e.target.dataset.pick; if (!id) return; if (e.target.checked) picks.add(id); else picks.delete(id); compute(); });
    c('split').addEventListener('change', () => p.redraw()); c('scale').addEventListener('change', () => p.redraw());
    const cvs = r('bars');
    const hitAt = (e) => { const q = p.pos(e); return segHit.find((s) => q.x >= s.x && q.x <= s.x + s.w && q.y >= s.y && q.y <= s.y + 24) || null; };
    cvs.addEventListener('mousemove', (e) => { const h = hitAt(e); const nh = h ? h.i : -1; if (nh !== hover) { hover = nh; p.redraw(); } if (h) info(h); });
    cvs.addEventListener('mouseleave', () => { hover = -1; p.redraw(); });
    cvs.addEventListener('click', (e) => info(hitAt(e)));
    info(null); compute();
  });

  /* =====================================================================
     Lab 20.4 — Apa Bedanya Dua Model Ini?
     ===================================================================== */
  const ADMIN = new Set(['transformers_version', '_name_or_path', 'torch_dtype', 'dtype', 'unsloth_fixed']);
  const flat = (o, pre, out) => { out = out || {}; for (const [k, v] of Object.entries(o || {})) { const key = pre ? pre + '.' + k : k; if (v && typeof v === 'object' && !Array.isArray(v)) flat(v, key, out); else out[key] = v; } return out; };
  const fmtVal = (v) => {
    if (v === undefined) return '—';
    if (Array.isArray(v)) {
      if (v.length <= 6) return JSON.stringify(v);
      const toks = []; for (const x of v) { const s = JSON.stringify(x); if (toks.length && toks[toks.length - 1].s === s) toks[toks.length - 1].n++; else toks.push({ s, n: 1 }); }
      const tk = toks.map((t) => (t.n > 1 ? `${t.s}×${t.n}` : t.s)); const outp = []; let i = 0;
      while (i < tk.length) { let best = null; for (let b = 1; b <= 4; b++) { let reps = 1; while (i + (reps + 1) * b <= tk.length && tk.slice(i + reps * b, i + (reps + 1) * b).join() === tk.slice(i, i + b).join()) reps++; if (reps >= 2 && (!best || reps * b > best.reps * best.b)) best = { b, reps }; } if (best) { outp.push(`(${tk.slice(i, i + best.b).join(', ')}) ×${best.reps}`); i += best.b * best.reps; } else { outp.push(tk[i]); i++; } }
      const s = outp.join(', '); return `[${v.length}] ` + (s.length > 140 ? s.slice(0, 137) + '…' : s);
    }
    return JSON.stringify(v);
  };
  const flatModel = (cfg) => { const t = cfg.text_config || cfg, out = flat(t, ''); if (cfg.text_config) { const root = Object.assign({}, cfg); delete root.text_config; delete root.vision_config; delete root.audio_config; Object.entries(flat(root, '')).forEach(([k, v]) => { out['(akar) ' + k] = v; }); } return out; };
  const groupOf = (key, G) => { const k = key.replace(/^\(akar\) /, ''), first = k.split('.')[0], last = k.split('.').pop(); for (const [g, list] of Object.entries(G)) if (list.includes(k)) return g; for (const [g, list] of Object.entries(G)) if (list.includes(first) || list.includes(last)) return g; return 'lain'; };
  const DEFAULTS = { sliding_window: null, attention_bias: false, mlp_bias: false, pretraining_tp: 1 };
  const effVal = (k, v, cfg) => { const base = k.replace(/^\(akar\) /, ''), t = cfg.text_config || cfg; if (v !== undefined) return v; if (base === 'head_dim' && t.hidden_size && t.num_attention_heads) return t.hidden_size / t.num_attention_heads; if (base in DEFAULTS) return DEFAULTS[base]; return undefined; };
  const diffModels = (A, B, opt) => {
    const fa = flatModel(A.config), fb = flatModel(B.config), keys = [...new Set(Object.keys(fa).concat(Object.keys(fb)))].sort();
    const G = KM().banding_model.grup_field, rows = [];
    keys.forEach((k) => { const base = k.replace(/^\(akar\) /, ''); if (opt.admin && ADMIN.has(base)) return; const va = fa[k], vb = fb[k], same = JSON.stringify(va) === JSON.stringify(vb); const effSame = !same && (va === undefined || vb === undefined) && JSON.stringify(effVal(k, va, A.config)) === JSON.stringify(effVal(k, vb, B.config)); const st = same ? 'sama' : effSame ? 'default' : va === undefined ? 'hanya-B' : vb === undefined ? 'hanya-A' : 'beda'; if (same && !opt.same) return; rows.push({ k, va, vb, st, g: groupOf(k, G) }); });
    return rows;
  };
  VAI.lab('lab-banding-model', (el) => {
    const { c, r } = kit(el);
    if (!KM()) return;
    const opts = sortedModels().map((m) => `<option value="${m.id}">${m.tahun_model} · ${esc(NAMES[m.id] || m.id)}</option>`).join('');
    c('a').innerHTML = opts; c('b').innerHTML = opts; c('a').value = 'llama-3.1-8b'; c('b').value = 'mistral-7b-v0.3';
    let PA = null, PB = null, sp = null;
    sp = Plot.mount(r('strip'), ({ ctx, w, theme }) => {
      if (!PA) return;
      const S = STYLE(), lw = Math.min(150, w * 0.3), sw = w - lw - 16;
      [[PA, c('a').value], [PB, c('b').value]].forEach(([pt, id], j) => { const y = 8 + j * 40; Plot.text(ctx, Plot.fitText(ctx, [`${NAMES[id]} · ${pt.L} layer`, `${pt.L} layer`], lw - 6, { theme, size: 11.5 }), 0, y + 18, { theme, size: 11.5, color: theme.ink2 }); drawStrip(ctx, lw, y, sw, 28, pt, S); });
      Plot.text(ctx, Plot.fitText(ctx, ['atas: mixer · bawah: FFN · satu kolom = satu layer', 'atas mixer · bawah FFN · 1 kolom = 1 layer', 'atas mixer · bawah FFN'], sw, { theme, size: 10.5 }), lw, 92, { theme, size: 10.5, color: theme.muted });
    }, { height: 100 });
    const compute = () => {
      const A = byId(c('a').value), B = byId(c('b').value), opt = { same: c('same').checked, admin: c('admin').checked };
      PA = CALC.pattern(A.config); PB = CALC.pattern(B.config); sp.redraw();
      const rows = diffModels(A, B, opt), G = Object.keys(KM().banding_model.grup_field).concat(['lain']), byG = {};
      rows.forEach((x) => { (byG[x.g] = byG[x.g] || []).push(x); });
      const nd = rows.filter((x) => x.st !== 'sama' && x.st !== 'default'), nDef = rows.filter((x) => x.st === 'default').length, groupsDiff = G.filter((g) => (byG[g] || []).some((x) => x.st !== 'sama' && x.st !== 'default'));
      const blok = ['mixer urutan', 'FFN atau MoE'].filter((g) => !groupsDiff.includes(g));
      let html = `<table class="m20-tbl m20-diff"><thead><tr><th>field</th><th>${esc(NAMES[A.id])}</th><th>${esc(NAMES[B.id])}</th></tr></thead><tbody>`;
      G.forEach((g) => { const list = byG[g]; if (!list || !list.length) return; html += `<tr class="grp"><td colspan="3">${esc(g)}</td></tr>` + list.map((x) => `<tr class="${x.st === 'sama' ? '' : x.st === 'default' ? 'dflt' : 'beda'}"><td><code>${esc(x.k)}</code>${x.st === 'default' ? '<br><small class="muted">tidak ditulis = nilai default sama</small>' : ''}</td><td class="val">${esc(fmtVal(x.va))}</td><td class="val">${esc(fmtVal(x.vb))}</td></tr>`).join(''); });
      html += '</tbody></table>';
      r('diff').innerHTML = rows.length ? html : '<p class="m20-note">Tidak ada beda: kedua sisi config yang sama.</p>';
      const ta = A.safetensors_total_api, tb = B.safetensors_total_api, RA = CALC.count(A.config), RB = CALC.count(B.config);
      const sumTxt = A.id === B.id ? 'Model sama di kedua sisi: tidak ada beda.' : `${nd.length} field berbeda di ${groupsDiff.length} grup (${groupsDiff.join(', ') || '—'})${nDef ? `; ${nDef} field lain hanya beda penulisan (tidak ditulis = default yang sama)` : ''}.` + (blok.length === 2 ? ' <b>Blok sama</b>: grup mixer urutan dan FFN/MoE tidak berbeda; beda ada di tokenizer, posisi, atau konteks.' : '') + (A.id !== B.id && ta && tb ? ` Total API: ${int(ta)} vs ${int(tb)}.` : '');
      r('sum').innerHTML = sumTxt;
      r('out').innerHTML = stat(String(nd.length), 'field berbeda', 'acc') + (ta && tb ? stat(sgn(ta - tb), 'Δ total API (A − B)') : stat('—', 'Δ total (API tidak tersedia)')) + (RA && RB && RA.active && RB.active ? stat(sgn(RA.active - RB.active), 'Δ aktif (rumus)', 'cyan') : '') + stat(`${PA.L} vs ${PB.L}`, 'layer');
    };
    const setPair = (a, b) => { c('a').value = a; c('b').value = b; compute(); };
    c('pair1').addEventListener('click', () => setPair('llama-3.1-8b', 'mistral-7b-v0.3'));
    c('pair2').addEventListener('click', () => setPair('qwen3-30b-a3b', 'nemotron-cascade-3-30b-a3b'));
    c('pair3').addEventListener('click', () => setPair('gemma-4-31b-it', 'gemma-4-e2b-it'));
    el.addEventListener('change', (e) => { if (e.target.closest('.lab-controls')) compute(); });
    compute();
  });

  /* =====================================================================
     Lab 20.5 — Tebak Model dari Konfigurasinya
     ===================================================================== */
  const ANS_ID = { 'GPT-2 small (2019)': 'gpt2-small', 'Llama 3.1 8B (2024)': 'llama-3.1-8b', 'Mixtral 8x7B (2023)': 'mixtral-8x7b', 'DeepSeek-V3 (2024)': 'deepseek-v3', 'gpt-oss-20b (2025)': 'gpt-oss-20b', 'Gemma 4 E2B (2026)': 'gemma-4-e2b-it', 'DeepSeek-V4 (2026)': 'deepseek-v4-flash', 'Kimi K3 (2026)': 'kimi-k3', 'Qwen4-35B-A3B (2026)': 'qwen4-35b-a3b', 'GLM-5.4 (2026)': 'glm-5.4', 'DeepSeek-V4.1-Flash-1214 (2026)': 'deepseek-v4.1-flash-1214', 'SmolLM2-135M (2024)': 'smollm2-135m' };
  const KEYF = { 'gpt2-small': ['n_embd', 'n_positions', 'activation_function'], 'llama-3.1-8b': ['rope_theta', 'vocab_size', 'num_key_value_heads'], 'mixtral-8x7b': ['num_local_experts', 'num_experts_per_tok', 'vocab_size'], 'deepseek-v3': ['kv_lora_rank', 'first_k_dense_replace', 'num_nextn_predict_layers'], 'gpt-oss-20b': ['sliding_window', 'swiglu_limit', 'vocab_size'], 'gemma-4-e2b-it': ['hidden_size_per_layer_input', 'num_kv_shared_layers', 'vocab_size'], 'deepseek-v4-flash': ['compress_ratios', 'hc_mult', 'num_hash_layers', 'expert_dtype'], 'kimi-k3': ['linear_attn_config', 'num_experts', 'attn_res_block_size', 'hidden_act'], 'qwen4-35b-a3b': ['ngram_size', 'ngram_vocab_size_base', 'hc_count', 'indexer_budget'], 'glm-5.4': ['loop_prelude_layers', 'loop_layers', 'loop_cycles', 'loop_coda_layers'], 'deepseek-v4.1-flash-1214': ['engram_layer_ids', 'dspark_block_size', 'num_nextn_predict_layers'], 'smollm2-135m': ['hidden_size', 'num_attention_heads', 'num_key_value_heads', 'tie_word_embeddings'] };
  const jsonHtml = (o, hl) => { const keys = Object.keys(o); return '{\n' + keys.map((k, i) => { const v = o[k], val = typeof v === 'string' ? `<span class="s">${esc(JSON.stringify(v))}</span>` : typeof v === 'number' ? `<span class="n">${esc(JSON.stringify(v))}</span>` : esc(JSON.stringify(v)); const line = `  <span class="k">"${esc(k)}"</span>: ${val}${i < keys.length - 1 ? ',' : ''}`; return hl && hl.includes(k) ? `<span class="hl">${line}</span>` : line; }).join('\n') + '\n}'; };
  const quizOrder = (seed) => { const n = KM().tebak_model.soal.length, g = TXT_rng(seed), idx = Array.from({ length: n }, (_, i) => i); for (let i = n - 1; i > 0; i--) { const j = Math.floor(g() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; } return idx; };
  const TXT_rng = (seed) => { let s = seed >>> 0; return () => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
  const yearOf = (ans) => +((ans.match(/\((\d{4})\)/) || [])[1] || 0);
  const options = (qi, g) => {
    const S = KM().tebak_model.soal, ans = S[qi].jawaban, y = yearOf(ans);
    const pool = S.map((s) => s.jawaban).filter((a) => a !== ans).sort((a, b) => Math.abs(yearOf(a) - y) - Math.abs(yearOf(b) - y) || (g() - 0.5));
    const near = pool.slice(0, 5), pick = []; while (pick.length < 3) { const j = Math.floor(g() * near.length); if (!pick.includes(near[j])) pick.push(near[j]); }
    const opts = pick.concat([ans]); for (let i = opts.length - 1; i > 0; i--) { const j = Math.floor(g() * (i + 1)); [opts[i], opts[j]] = [opts[j], opts[i]]; } return opts;
  };
  VAI.lab('lab-tebak-model', (el) => {
    const { c, r } = kit(el);
    if (!KM()) return;
    const S = KM().tebak_model.soal, seed = (Date.now() % 100000) + 7;
    let order = quizOrder(seed), pos = 0, score = 0, answered = false, usedHint = false, wrong = [], opts = [], mini = null, cur = null;
    mini = Plot.mount(r('mini'), ({ ctx, w, theme }) => { if (!cur) return; if (!answered) { Plot.text(ctx, 'pola layer model jawaban tampil sesudah kamu menjawab', 0, 14, { theme, size: 11.5, color: theme.muted }); ctx.strokeStyle = theme.line2; ctx.setLineDash([4, 4]); ctx.strokeRect(0.5, 22.5, w - 1, 29); ctx.setLineDash([]); Plot.text(ctx, '?', w / 2, 42, { theme, size: 14, align: 'center', color: theme.muted }); return; } const m = byId(ANS_ID[cur.jawaban]); if (!m) return; const pt = CALC.pattern(m.config); Plot.text(ctx, `pola layer ${NAMES[m.id]} (${pt.L} layer, dari config resmi)`, 0, 14, { theme, size: 11.5, color: theme.ink2 }); drawStrip(ctx, 0, 22, w, 30, pt, STYLE()); }, { height: 60 });
    const show = () => {
      cur = S[order[pos]]; answered = false; usedHint = false;
      r('json').innerHTML = jsonHtml(cur.potongan, null);
      opts = options(order[pos], TXT_rng(seed + pos * 31));
      r('opts').innerHTML = opts.map((o, i) => `<button type="button" class="btn sm" data-o="${i}">${'ABCD'[i]}. ${esc(o)}</button>`).join('');
      r('info').innerHTML = `<h4>Soal ${pos + 1} dari ${S.length}</h4><p class="m20-note">Potongan config resmi tanpa nama. Model apa ini?</p>`;
      mini.redraw(); score2();
    };
    const score2 = () => { r('out').innerHTML = stat(fx(score, 1).replace(',0', ''), 'skor') + stat(`${pos + (answered ? 1 : 0)} / ${S.length}`, 'dijawab') + stat(wrong.length ? String(wrong.length) : '0', 'keliru', wrong.length ? 'bad' : 'good'); };
    r('opts').addEventListener('click', (e) => {
      const b = e.target.closest('button[data-o]'); if (!b || answered) return;
      answered = true; const pick = opts[+b.dataset.o], ok = pick === cur.jawaban;
      if (ok) score += usedHint ? 0.5 : 1; else wrong.push(order[pos]);
      r('opts').querySelectorAll('button').forEach((x) => { const o = opts[+x.dataset.o]; if (o === cur.jawaban) x.classList.add('benar'); else if (x === b) x.classList.add('salah'); x.disabled = true; });
      const id = ANS_ID[cur.jawaban];
      r('json').innerHTML = jsonHtml(cur.potongan, KEYF[id] || []);
      r('info').innerHTML = `<h4>${ok ? '✓ Benar' : '✗ Belum tepat'}: ${esc(cur.jawaban)}</h4><p class="m20-note"><b>Sidik jari:</b> ${esc(cur.petunjuk)}.</p>`;
      mini.redraw(); score2();
      if (pos === S.length - 1) finish();
    });
    const finish = () => {
      const fields = {}; wrong.forEach((qi) => (KEYF[ANS_ID[S[qi].jawaban]] || []).forEach((f) => (fields[f] = (fields[f] || 0) + 1)));
      const top = Object.entries(fields).sort((a, b) => b[1] - a[1]).slice(0, 6).map(([f]) => `<code>${esc(f)}</code>`).join(', ');
      r('info').innerHTML += `<h4>Selesai: skor ${fx(score, 1).replace(',0', '')} dari ${S.length}</h4><p class="m20-note">${wrong.length ? `Field yang paling sering membuatmu keliru: ${top}.` : 'Semua benar. Coba lagi tanpa petunjuk.'}</p>`;
    };
    c('hint').addEventListener('click', () => { if (answered) return; usedHint = true; const id = ANS_ID[cur.jawaban]; r('json').innerHTML = jsonHtml(cur.potongan, (KEYF[id] || []).slice(0, 1)); r('info').innerHTML += `<div class="m20-hint">Perhatikan field yang disorot. Petunjuk mengurangi poin soal ini menjadi ½.</div>`; });
    c('next').addEventListener('click', () => { if (pos < S.length - 1) { if (!answered) wrong.push(order[pos]); pos++; show(); } else { VAI.toast('Soal terakhir. Tekan "Mulai ulang" untuk urutan baru.'); } });
    c('restart').addEventListener('click', () => { order = quizOrder((Date.now() % 100000) + 13); pos = 0; score = 0; wrong = []; show(); });
    show();
  });

  /* =====================================================================
     Lab 20.6 (tambahan) — Hash n-gram Qwen4 (BigInt; paritas dengan kode resmi)
     ===================================================================== */
  const NG = (() => {
    const isPrime = (n) => { if (n < 2) return false; if (n % 2 === 0) return n === 2; for (let p = 3; p * p <= n; p += 2) if (n % p === 0) return false; return true; };
    const sizes = []; let x = 10000000 - 1; while (sizes.length < 16) { x++; if (isPrime(x)) sizes.push(x); }
    const offs = sizes.map((_, i) => sizes.slice(0, i).reduce((a, b) => a + b, 0));
    const M = [23703573157769n, 20109073645365n, 8052911324071n];   // _build_layer_multipliers(248320, 3, 0, seed 1234)
    const mixes = (t0, t1, t2) => { const bi = (BigInt(t0) * M[0]) ^ (BigInt(t1) * M[1]); return { bi, tri: bi ^ (BigInt(t2) * M[2]) }; };
    const rows = (t0, t1, t2) => { const { bi, tri } = mixes(t0, t1, t2); return sizes.map((s, k) => Number((k < 8 ? bi : tri) % BigInt(s)) + offs[k]); };
    return { sizes, offs, M, mixes, rows, total: sizes.reduce((a, b) => a + b, 0) };
  })();
  VAI.lab('lab-hash-ngram', (el) => {
    const { c, r } = kit(el);
    let st = null, prev = null, p = null;
    p = Plot.mount(r('tabel'), ({ ctx, w, theme }) => {
      if (!st) return;
      const th = theme, lab = 64, x0 = lab, x1 = w - 10, rh = 12, gap = 3;
      Plot.text(ctx, Plot.fitText(ctx, ['16 tabel berukuran prima (≈10 juta baris); garis = baris yang dibaca', '16 tabel prima ≈10 juta baris; garis = baris dibaca', '16 tabel prima; garis = baris dibaca'], w, { theme: th, size: 11.5 }), 0, 12, { theme: th, size: 11.5, color: th.ink2 });
      for (let k = 0; k < 16; k++) {
        const y = 20 + k * (rh + gap), s = NG.sizes[k], local = st.rows[k] - NG.offs[k];
        Plot.text(ctx, `${k < 8 ? 'bi' : 'tri'} ${k}`, lab - 6, y + 10, { theme: th, size: 10.5, align: 'right', mono: true, color: k < 8 ? th.cyan : th.violet });
        ctx.fillStyle = th.panel2 || th.line; ctx.fillRect(x0, y, x1 - x0, rh);
        const xx = x0 + (local / s) * (x1 - x0), moved = prev && prev[k] !== st.rows[k];
        ctx.fillStyle = moved ? th.accent : th.yellow; ctx.fillRect(xx - 1.5, y - 1, 3, rh + 2);
        if (prev && moved) { const xp = x0 + ((prev[k] - NG.offs[k]) / s) * (x1 - x0); ctx.fillStyle = th.muted; ctx.globalAlpha = 0.5; ctx.fillRect(xp - 1, y + 2, 2, rh - 4); ctx.globalAlpha = 1; }
      }
    }, { height: 20 + 16 * 15 + 6 });
    const compute = (keepPrev) => {
      const vals = ['t0', 't1', 't2'].map((k) => String(c(k).value).trim());
      if (vals.some((s) => !/^\d+$/.test(s) || +s > 248319)) { r('info').innerHTML = '<p class="m20-err">Token harus bilangan bulat 0–248.319 (vocabulary Qwen4).</p>'; return; }
      const [t0, t1, t2] = vals.map(Number), mx = NG.mixes(t0, t1, t2), rows = NG.rows(t0, t1, t2);
      prev = keepPrev && st ? st.rows : null; st = { t0, t1, t2, rows, mx };
      p.redraw();
      const moved = prev ? rows.filter((x, k) => x !== prev[k]).length : null;
      const nar = el.clientWidth < 560;   // layar sempit: kolom kepala dan n-gram digabung agar tabel tidak menggulir
      r('rows').innerHTML = `<table class="m20-tbl"><thead><tr><th>kepala</th>${nar ? '' : '<th>n-gram</th>'}<th class="r">ukuran (prima)</th><th class="r">baris global</th></tr></thead><tbody>${rows.map((x, k) => `<tr${prev && prev[k] !== x ? ' class="trap"' : ''}><td>${k}${nar ? ` <small class="muted">${k < 8 ? 'bi' : 'tri'}</small>` : ''}</td>${nar ? '' : `<td>${k < 8 ? 'bigram' : 'trigram'}</td>`}<td class="r">${int(NG.sizes[k])}</td><td class="r">${int(x)}</td></tr>`).join('')}</tbody></table>`;
      r('info').innerHTML = `<h4>Campuran hash (int64)</h4><p class="m20-note">bigram = ${t0}·a₀ ⊕ ${t1}·a₁ = <code>${mx.bi.toString()}</code></p><p class="m20-note">trigram = bigram ⊕ ${t2}·a₂ = <code>${mx.tri.toString()}</code></p>${moved != null ? `<p class="m20-note">Dibanding sebelumnya: ${moved} dari 16 baris berpindah.</p>` : ''}`;
      r('out').innerHTML = stat(int(rows[0]), 'baris kepala 0', 'acc') + stat(int(rows[8]), 'baris kepala 8 (trigram)') + stat(moved != null ? `${moved} / 16` : '—', 'baris berpindah', 'cyan') + stat(int(NG.total), 'total baris (sebelum pad)');
    };
    el.addEventListener('input', VAI.debounce(() => compute(true), 200));
    c('bump').addEventListener('click', () => { c('t2').value = Math.min(248319, +c('t2').value + 1); compute(true); });
    c('reset').addEventListener('click', () => { c('t0').value = 1000; c('t1').value = 2000; c('t2').value = 3000; st = null; compute(false); });
    compute(false);
  });

  /* =====================================================================
     Selftest (dipakai QA): nilai acuan dari riset R20 §7 dan skrip code/*.py
     ===================================================================== */
  (VAI.m20 = VAI.m20 || {}).selftest = () => {
    const row = (lab, name, got, exp, tol = 0) => ({ lab, name, got, exp, tol, pass: typeof exp === 'number' ? Math.abs(got - exp) <= tol : got === exp });
    const out = [];
    const cnt = (arr) => arr.filter(Boolean).reduce((o, x) => ((o[x] = (o[x] || 0) + 1), o), {});
    // Lab 20.1: vektor uji penampil 3D (R20 §7.1) + pola semua preset + rumus
    const V3T = [['gpt2-small', 12, { full: 12 }, { dense: 12 }], ['smollm2-135m', 30, { full: 30 }, { dense: 30 }], ['gpt-oss-20b', 24, { local: 12, full: 12 }, { moe: 24 }], ['qwen4-35b-a3b', 40, { linear: 30, sparse: 10 }, { moe: 40 }], ['deepseek-v4-flash', 43, { local: 2, sparse: 21, compressed: 20 }, { 'moe-hash': 3, moe: 40 }], ['kimi-k3', 93, { linear: 69, full: 24 }, { dense: 1, moe: 92 }]];
    V3T.forEach(([id, L, mx, ff]) => { const p = CALC.pattern(byId(id).config), cm = cnt(p.mixer), cf = cnt(p.ffn); out.push(row('lab-penampil-config-3d', `${id}: L, mixer, FFN`, p.L === L && JSON.stringify(Object.entries(cm).sort()) === JSON.stringify(Object.entries(mx).sort()) && JSON.stringify(Object.entries(cf).sort()) === JSON.stringify(Object.entries(ff).sort()) ? 1 : 0, 1)); });
    out.push(row('lab-penampil-config-3d', '21 preset: pola = pola_layer riset', KM().paket_konfigurasi.model.filter((m) => { const p = CALC.pattern(m.config); return JSON.stringify(p.mixer) === JSON.stringify(m.pola_layer.mixer) && JSON.stringify(p.ffn) === JSON.stringify(m.pola_layer.ffn); }).length, 21));
    out.push(row('lab-penampil-config-3d', 'GPT-2 total rumus', CALC.count(byId('gpt2-small').config).total, 124439808), row('lab-penampil-config-3d', 'SmolLM2 total rumus', CALC.count(byId('smollm2-135m').config).total, 134515008), row('lab-penampil-config-3d', 'gpt-oss-20b total rumus', CALC.count(byId('gpt-oss-20b').config).total, 20914757184));
    out.push(row('lab-penampil-config-3d', 'Qwen4 jumlah dekomposisi = API', decompTotal(DECOMP['qwen4-35b-a3b'], CALC.pattern(byId('qwen4-35b-a3b').config)), 56823261843), row('lab-penampil-config-3d', 'V4-Flash jumlah dekomposisi = API', decompTotal(DECOMP['deepseek-v4-flash'], CALC.pattern(byId('deepseek-v4-flash').config)), 290944616402), row('lab-penampil-config-3d', 'V4.1 jumlah dekomposisi = API', decompTotal(DECOMP['deepseek-v4.1-flash-1214'], CALC.pattern(byId('deepseek-v4.1-flash-1214').config)), 763205315794));
    const sm = JSON.parse(JSON.stringify(byId('smollm2-135m').config)); sm.num_key_value_heads = 9;
    out.push(row('lab-penampil-config-3d', 'tempel: SmolLM2 K = 9 → attention per layer (MHA)', CALC.count(sm).perLayer[0].mixer.p - 576, 1327104));
    out.push(row('lab-penampil-config-3d', 'Nemotron pola huruf 23 M + 6 * + 23 E', (() => { const p = CALC.pattern(byId('nemotron-cascade-3-30b-a3b').config); return p.mixer.filter((x) => x === 'linear').length * 10000 + p.mixer.filter((x) => x === 'full').length * 100 + p.ffn.filter((x) => x === 'moe').length; })(), 230623));
    // Lab 20.2: vektor uji hitung persis (R20 §7.2)
    const hsum = (id, mode, nTrap) => { const P = HP.find((x) => x.id === id), comps = P.comps[mode] || P.comps.api, tr = P.traps[mode] || []; return comps.reduce((a, q) => a + q.v, 0) + tr.slice(0, nTrap).reduce((a, q) => a + q.v, 0); };
    out.push(row('lab-hitung-persis', 'GPT-2: komponen rumus', hsum('gpt2-small', 'api', 0), 124439808), row('lab-hitung-persis', 'GPT-2: + buffer = API', hsum('gpt2-small', 'api', 1), 137022720));
    out.push(row('lab-hitung-persis', 'Qwen3-0.6B: rumus tanpa QK-norm', hsum('qwen3-0.6b', 'api', 0), 596042752), row('lab-hitung-persis', 'Qwen3-0.6B: + QK-norm', hsum('qwen3-0.6b', 'api', 1), 596049920), row('lab-hitung-persis', 'Qwen3-0.6B: + lm_head = API', hsum('qwen3-0.6b', 'api', 2), 751632384));
    out.push(row('lab-hitung-persis', 'gpt-oss-20b: tanpa bias dan sink', hsum('gpt-oss-20b', 'api', 0), 20907927360), row('lab-hitung-persis', 'gpt-oss-20b: + bias + sink = API', hsum('gpt-oss-20b', 'api', 2), 20914757184), row('lab-hitung-persis', 'gpt-oss-20b: mode header = 11.956.805.184', hsum('gpt-oss-20b', 'header', 2), 11956805184));
    out.push(row('lab-hitung-persis', 'DeepSeek-V3: utama + MTP unik', hsum('deepseek-v3', 'api', 1), 682636487424), row('lab-hitung-persis', 'DeepSeek-V3: + salinan = API', hsum('deepseek-v3', 'api', 2), 684489845504), row('lab-hitung-persis', 'Kimi K2: + inv_freq = API', hsum('kimi-k2-instruct', 'api', 1), 1026408235864), row('lab-hitung-persis', 'Gemma 4 E2B: header − 928 = API', hsum('gemma-4-e2b-it', 'api', 1), 5123178051), row('lab-hitung-persis', 'OLMoE: + QK-norm = API', hsum('olmoe-1b-7b', 'api', 1), 6919161856));
    // Lab 20.3: porsi (R20 §7.4)
    const P_ = (id) => PORSI.find((q) => q.id === id);
    out.push(row('lab-porsi-embedding', 'GPT-2 wte / total', 38597376 / P_('gpt2-small').total, 0.3102, 5e-5), row('lab-porsi-embedding', 'Llama 3.1 8B embedding + head', (P_('llama-3.1-8b').emb + P_('llama-3.1-8b').head) / P_('llama-3.1-8b').total, 0.1308, 5e-5), row('lab-porsi-embedding', 'gpt-oss-20b embedding + head', (P_('gpt-oss-20b').emb + P_('gpt-oss-20b').head) / P_('gpt-oss-20b').total, 0.0554, 5e-5), row('lab-porsi-embedding', 'Qwen4 tabel n-gram', P_('qwen4-35b-a3b').ngram / P_('qwen4-35b-a3b').total, 0.3604, 5e-5), row('lab-porsi-embedding', 'V4.1 Engram', P_('deepseek-v4.1-flash-1214').ngram / P_('deepseek-v4.1-flash-1214').total, 0.2576, 5e-5), row('lab-porsi-embedding', 'Gemma 4 E2B PLE', P_('gemma-4-e2b-it').ngram / P_('gemma-4-e2b-it').total, 0.4585, 5e-5), row('lab-porsi-embedding', 'Gemma 4 31B tabel token', P_('gemma-4-31b-it').emb / P_('gemma-4-31b-it').total, 0.0451, 5e-5));
    out.push(row('lab-porsi-embedding', 'semua baris: jumlah segmen = total', PORSI.filter((q) => q.emb + q.head + q.ngram + q.mix + q.ffn + q.dec + q.undec + q.other === q.total).length, PORSI.length));
    // Lab 20.4: banding (R20 §7.3)
    const d1 = diffModels(byId('llama-3.1-8b'), byId('mistral-7b-v0.3'), { same: false, admin: true }).map((x) => x.k).sort().join(',');
    out.push(row('lab-banding-model', 'Llama vs Mistral: field beda = diff verifikator', d1, 'architectures,attention_bias,bos_token_id,eos_token_id,head_dim,max_position_embeddings,mlp_bias,model_type,pad_token_id,pretraining_tp,rope_scaling.factor,rope_scaling.high_freq_factor,rope_scaling.low_freq_factor,rope_scaling.original_max_position_embeddings,rope_scaling.rope_type,rope_theta,sliding_window,vocab_size'));
    out.push(row('lab-banding-model', 'Llama vs Mistral: Δ total API', byId('llama-3.1-8b').safetensors_total_api - byId('mistral-7b-v0.3').safetensors_total_api, 782237696));
    out.push(row('lab-banding-model', 'Llama vs Mistral: blok identik (tak ada beda di mixer/FFN)', diffModels(byId('llama-3.1-8b'), byId('mistral-7b-v0.3'), { same: false, admin: true }).filter((x) => ['num_hidden_layers', 'hidden_size', 'num_attention_heads', 'num_key_value_heads', 'intermediate_size'].includes(x.k)).length, 0));
    out.push(row('lab-banding-model', 'Qwen3-30B-A3B: 48 attention penuh', cnt(CALC.pattern(byId('qwen3-30b-a3b').config).mixer).full, 48));
    // Lab 20.5: tebak
    const SQ = KM().tebak_model.soal;
    out.push(row('lab-tebak-model', '12 soal, semua jawaban punya preset', SQ.filter((s) => byId(ANS_ID[s.jawaban])).length, 12));
    out.push(row('lab-tebak-model', 'pengecoh tidak pernah sama dengan jawaban (200 undian)', (() => { let bad = 0; for (let k = 0; k < 200; k++) { const qi = k % SQ.length, o = options(qi, TXT_rng(k + 1)); if (o.length !== 4 || new Set(o).size !== 4 || !o.includes(SQ[qi].jawaban)) bad++; } return bad; })(), 0));
    out.push(row('lab-tebak-model', 'soal GLM-5.4 menyebut "belum terverifikasi"', SQ.find((s) => /GLM/.test(s.jawaban)).petunjuk.includes('belum terverifikasi') ? 1 : 0, 1));
    // Lab 20.6: hash n-gram (R20 §4.5, dijalankan ulang 25 Des 2026)
    const rw = NG.rows(1000, 2000, 3000), mx0 = NG.mixes(1000, 2000, 3000);
    out.push(row('lab-hash-ngram', 'campuran bigram (int64)', mx0.bi.toString(), '61595153280803128'), row('lab-hash-ngram', 'campuran trigram (int64)', mx0.tri.toString(), '40251242644188208'), row('lab-hash-ngram', 'baris kepala 0–2', rw.slice(0, 3).join(','), '234253,12936375,27259071'), row('lab-hash-ngram', 'baris kepala 8–10', rw.slice(8, 11).join(','), '81494330,91840552,103052658'), row('lab-hash-ngram', 'ukuran kepala pertama/terakhir, total', `${NG.sizes[0]},${NG.sizes[15]},${NG.total}`, '10000019,10000339,160003086'));
    return out;
  };
})();
