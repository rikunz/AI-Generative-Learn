/* ==========================================================================
   V3 — helper visualisasi 3D di atas three.js r147 (classic script → window.V3)
   Butuh: assets/vendor/three/three.min.js + OrbitControls.js dimuat lebih dulu.

   const v = V3.create(el, { height: 440, camera: [8,6,10], target: [0,0,0], grid: true });
   if (!v) return;                       // WebGL tidak tersedia → pesan fallback sudah ditampilkan
   v.box({ size:[1,2,3], pos:[0,1,0], color:'#ff6a3d', tip:'<b>Conv</b> ...', label:'Conv1d' });
   v.layerStack([...]);  v.surface(Z, {...});  v.spheres([...]);  v.label('teks', [x,y,z]);
   v.imagePlane(im, {...});  v.featureStack(im, {...});  v.points(xyz, rgb, {...});  v.frustum({...});
   v.onFrame((dt, t) => {...});  v.fit();  v.clear();
   ========================================================================== */
(function () {
  'use strict';
  const V3 = (window.V3 = {});
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const glOK = () => { try { const c = document.createElement('canvas'); return !!(window.WebGLRenderingContext && (c.getContext('webgl2') || c.getContext('webgl'))); } catch (e) { return false; } };
  V3.available = () => !!(window.THREE && window.THREE.OrbitControls) && glOK();
  V3.TYPE_COLORS = { input: '#3ec7e9', conv: '#ff6a3d', attn: '#a68cff', ffn: '#3fd093', norm: '#f6c445', rnn: '#ff7ab6', proj: '#8aa4c8', pool: '#8aa4c8', output: '#ff5e6e', embed: '#2dd4bf', quant: '#f59e0b', act: '#c084fc', latent: '#f25fb4', text: '#f6c445', time: '#7dd3fc', skip: '#94a3b8', other: '#9aa6bd' };
  const ICON = {
    home: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 3v6h6"/></svg>',
    spin: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-2.6-6.4"/><path d="M21 4v5h-5"/></svg>',
    full: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/></svg>',
  };

  /**
   * Buat scene 3D di dalam elemen.
   * opt: { height=420, camera:[x,y,z], target:[x,y,z], fov=45, grid:true|{size,div,y}, autoRotate=false,
   *        help:'teks bantuan', tools=true, minDistance, maxDistance, light=1, ortho=false }
   */
  V3.create = (container, opt = {}) => {
    if (typeof container === 'string') container = document.querySelector(container);
    if (!container) throw new Error('V3.create: container tidak ditemukan');
    container.classList.add('v3');
    container.style.height = (opt.height || 420) + 'px';
    if (!V3.available()) {
      container.style.height = 'auto';
      container.innerHTML = '<div class="info-panel" style="margin:14px">Visual 3D tidak tersedia: WebGL nonaktif atau library three.js gagal dimuat. Materi & lab 2D lain tetap berfungsi.</div>';
      return null;
    }
    const THREE = window.THREE;
    const col = (c) => { const v = c && c.startsWith('--') ? css(c) : c || css('--accent'); if (!v) console.warn('[V3] variabel warna CSS tidak dikenal:', c); return new THREE.Color(v || '#ff00ff'); };
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(opt.fov || 45, 1, 0.05, 5000);
    camera.position.set(...(opt.camera || [8, 6, 10]));
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: !!opt.preserve });
    renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    renderer.domElement.style.height = '100%';
    container.appendChild(renderer.domElement);
    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true; controls.dampingFactor = 0.08; controls.screenSpacePanning = true;
    controls.target.set(...(opt.target || [0, 0, 0]));
    controls.autoRotate = !!opt.autoRotate; controls.autoRotateSpeed = opt.autoRotateSpeed || 1.0;
    controls.minDistance = opt.minDistance || 0.5; controls.maxDistance = opt.maxDistance || 500;
    controls.update();
    const home = { pos: camera.position.clone(), target: controls.target.clone() };
    const L = opt.light == null ? 1 : opt.light;
    const amb = new THREE.AmbientLight(0xffffff, 0.62 * L), d1 = new THREE.DirectionalLight(0xffffff, 0.72 * L), d2 = new THREE.DirectionalLight(0xffffff, 0.28 * L);
    d1.position.set(6, 12, 8); d2.position.set(-8, 5, -6);
    scene.add(amb, d1, d2);
    const root = new THREE.Group(); scene.add(root);
    const themed = []; // {mat, v, alpha}
    let grid = null;
    const addGrid = () => {
      if (opt.grid === false) return;
      if (grid) { scene.remove(grid); grid.geometry.dispose(); }
      const g = typeof opt.grid === 'object' ? opt.grid : {};
      grid = new THREE.GridHelper(g.size || 24, g.div || 24, col('--line-2'), col('--line'));
      grid.position.y = g.y == null ? 0 : g.y;
      grid.material.transparent = true; grid.material.opacity = 0.9;
      scene.add(grid);
    };
    addGrid();
    // overlay: tip + help + tools
    const tip = document.createElement('div'); tip.className = 'v3-tip'; container.appendChild(tip);
    const help = document.createElement('div'); help.className = 'v3-help'; help.textContent = opt.help || 'Seret: putar · Scroll/pinch: zoom · Klik kanan: geser'; container.appendChild(help);
    const labels = [], pickables = [], frameCbs = [];
    let dirty = true;
    const api = { THREE, scene, camera, renderer, controls, root, container, col };
    if (opt.tools !== false) {
      const t = document.createElement('div'); t.className = 'v3-tools';
      t.innerHTML = `<button type="button" title="Reset tampilan" aria-label="Reset tampilan" data-a="home">${ICON.home}</button><button type="button" title="Putar otomatis" aria-label="Putar otomatis" data-a="spin" class="${controls.autoRotate ? 'on' : ''}">${ICON.spin}</button><button type="button" title="Layar penuh" aria-label="Layar penuh" data-a="full" data-qa-skip>${ICON.full}</button>`;
      t.addEventListener('click', (e) => {
        const b = e.target.closest('button'); if (!b) return;
        if (b.dataset.a === 'home') api.reset();
        if (b.dataset.a === 'spin') { controls.autoRotate = !controls.autoRotate; b.classList.toggle('on', controls.autoRotate); }
        if (b.dataset.a === 'full') { if (document.fullscreenElement) document.exitFullscreen(); else if (container.requestFullscreen) container.requestFullscreen().catch(() => {}); }
      });
      container.appendChild(t);
    }
    // sizing
    const resize = () => { const w = container.clientWidth, h = container.clientHeight; if (!w || !h) return; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); dirty = true; };
    const ro = new ResizeObserver(resize); ro.observe(container); resize();
    // labels
    const v3 = new THREE.Vector3();
    const updateLabels = () => {
      const w = container.clientWidth, h = container.clientHeight;
      for (const lb of labels) {
        if (lb.follow) { lb.follow.getWorldPosition(v3); v3.add(lb.offset); } else v3.copy(lb.pos);
        v3.project(camera);
        const vis = lb.visible && v3.z < 1 && v3.z > -1 && (!lb.follow || lb.follow.visible);
        lb.el.style.display = vis ? '' : 'none';
        if (vis) lb.el.style.transform = `translate(${((v3.x * 0.5 + 0.5) * w).toFixed(1)}px, ${((-v3.y * 0.5 + 0.5) * h).toFixed(1)}px) translate(-50%, -50%)`;
      }
    };
    // loop
    let visible = false, raf = 0, last = performance.now();
    const loop = (now) => {
      raf = requestAnimationFrame(loop);
      const dt = Math.max(0, Math.min(0.1, (now - last) / 1000)); last = now; // timestamp rAF bisa lebih awal dari performance.now() di callback IO, jadi dt bisa negatif (QA M11)
      controls.update();
      for (const cb of frameCbs) { try { cb(dt, now / 1000); } catch (e) { console.error(e); } }
      renderer.render(scene, camera);
      updateLabels();
    };
    const io = new IntersectionObserver((es) => { const v = es[es.length - 1].isIntersecting; if (v && !visible) { visible = true; last = performance.now(); raf = requestAnimationFrame(loop); } else if (!v && visible) { visible = false; cancelAnimationFrame(raf); } }, { rootMargin: '100px' });
    io.observe(container);
    // picking
    const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
    let hovered = null, hoveredId = null;
    const setHover = (obj, id) => {
      const prev = hovered, prevId = hoveredId;
      if (hovered && hovered.material && hovered.material.emissive && hovered.userData._em != null) hovered.material.emissive.setHex(hovered.userData._em);
      hovered = obj; hoveredId = id;
      // onLeave(idLama, objLama) dipanggil saat kursor meninggalkan objek/instance (termasuk keluar kanvas)
      if (prev && (prev !== obj || prevId !== id) && prev.userData.onLeave) { try { prev.userData.onLeave(prevId, prev); } catch (err) { console.error(err); } }
      if (obj && obj.material && obj.material.emissive && !obj.isInstancedMesh) { obj.userData._em = obj.material.emissive.getHex(); obj.material.emissive.set(col('--accent')).multiplyScalar(0.35); }
    };
    renderer.domElement.addEventListener('pointermove', (e) => {
      const r = renderer.domElement.getBoundingClientRect();
      mouse.x = ((e.clientX - r.left) / r.width) * 2 - 1; mouse.y = -((e.clientY - r.top) / r.height) * 2 + 1;
      ray.setFromCamera(mouse, camera);
      const hit = pickables.length ? ray.intersectObjects(pickables, false).find((h) => h.object.visible) : null;
      if (hit) {
        const o = hit.object, id = hit.instanceId;
        if (o !== hovered || id !== hoveredId) setHover(o, id);
        const html = typeof o.userData.tip === 'function' ? o.userData.tip(id, o, hit) : o.userData.tip;
        if (html) { tip.innerHTML = html; tip.style.display = 'block'; const tw = tip.offsetWidth, th = tip.offsetHeight; let x = e.clientX - r.left + 14, y = e.clientY - r.top + 14; if (x + tw > r.width - 6) x = e.clientX - r.left - tw - 14; if (y + th > r.height - 6) y = e.clientY - r.top - th - 14; tip.style.left = Math.max(4, x) + 'px'; tip.style.top = Math.max(4, y) + 'px'; }
        renderer.domElement.style.cursor = o.userData.onClick ? 'pointer' : 'help';
        if (o.userData.onHover) o.userData.onHover(id, o, hit);
      } else if (hovered) { setHover(null, null); tip.style.display = 'none'; renderer.domElement.style.cursor = ''; }
    });
    renderer.domElement.addEventListener('pointerleave', () => { setHover(null, null); tip.style.display = 'none'; });
    let downAt = null;
    renderer.domElement.addEventListener('pointerdown', (e) => { downAt = [e.clientX, e.clientY]; });
    renderer.domElement.addEventListener('pointerup', (e) => {
      if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5) return;
      if (hovered && hovered.userData.onClick) hovered.userData.onClick(hoveredId, hovered);
      else if (opt.onBackgroundClick) opt.onBackgroundClick();
    });
    window.addEventListener('vai:theme', () => { addGrid(); themed.forEach((t) => { t.mat.color = col(t.v); }); dirty = true; });

    /* ---- API ---- */
    const V = (p) => (p && p.isVector3 ? p : new THREE.Vector3(...(p || [0, 0, 0])));
    const register = (m, o) => { if (o.tip || o.onClick || o.onHover || o.onLeave) { m.userData.tip = o.tip; m.userData.onClick = o.onClick; m.userData.onHover = o.onHover; m.userData.onLeave = o.onLeave; pickables.push(m); } (o.parent || root).add(m); if (o.name) m.name = o.name; return m; };
    const edgeMat = (o) => { const m = new THREE.LineBasicMaterial({ color: col(o.edgeColor || '--ink'), transparent: true, opacity: o.edgeOpacity == null ? 0.28 : o.edgeOpacity }); if (!o.edgeColor || String(o.edgeColor).startsWith('--')) themed.push({ mat: m, v: o.edgeColor || '--ink' }); return m; };
    // warna variabel CSS (mis. '--cyan') didaftarkan ke daftar tema agar ikut berubah saat tema gelap/terang diganti (laporan builder M02)
    const themedMat = (c, m) => { const v = c || '--accent'; if (String(v).startsWith('--')) themed.push({ mat: m, v }); return m; };
    api.material = (o = {}) => themedMat(o.color, new THREE.MeshStandardMaterial({ color: col(o.color), roughness: o.roughness == null ? 0.55 : o.roughness, metalness: o.metalness || 0.05, transparent: (o.opacity == null ? 1 : o.opacity) < 1, opacity: o.opacity == null ? 1 : o.opacity, side: o.side || THREE.FrontSide, emissive: o.emissive ? col(o.emissive) : new THREE.Color(0x000000), depthWrite: o.depthWrite == null ? true : o.depthWrite }));
    /** Kotak. o: { size:[w,h,d], pos, color, opacity, edges=true, tip, onClick, label, labelOffset, labelCls, rot:[x,y,z] }. tip boleh string HTML atau fungsi (id, obj, hit) → HTML (berlaku untuk semua objek yang di-register; QA M35). */
    api.box = (o = {}) => {
      const [w, h, d] = o.size || [1, 1, 1];
      const geo = new THREE.BoxGeometry(w, h, d);
      const m = new THREE.Mesh(geo, api.material(o));
      m.position.copy(V(o.pos)); if (o.rot) m.rotation.set(...o.rot);
      if (o.edges !== false) m.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo), edgeMat(o)));
      register(m, o);
      if (o.label) api.label(o.label, null, { follow: m, offset: o.labelOffset || [0, h / 2 + 0.32, 0], cls: o.labelCls });
      return m;
    };
    /** Bola. o: { r, pos, color, opacity, tip, onClick, label } */
    api.sphere = (o = {}) => { const m = new THREE.Mesh(new THREE.SphereGeometry(o.r || 0.2, 24, 16), api.material(o)); m.position.copy(V(o.pos)); register(m, o); if (o.label) api.label(o.label, null, { follow: m, offset: o.labelOffset || [0, (o.r || 0.2) + 0.3, 0], cls: o.labelCls }); return m; };
    /** Garis polyline (lebar selalu 1px di WebGL). o: { color, opacity, dashed, dash, gap } */
    api.line = (pts, o = {}) => {
      const g = new THREE.BufferGeometry().setFromPoints(pts.map(V));
      const mat = o.dashed ? new THREE.LineDashedMaterial({ color: col(o.color || '--muted'), dashSize: o.dash || 0.2, gapSize: o.gap || 0.12, transparent: true, opacity: o.opacity == null ? 0.9 : o.opacity }) : new THREE.LineBasicMaterial({ color: col(o.color || '--muted'), transparent: true, opacity: o.opacity == null ? 0.9 : o.opacity });
      if (String(o.color || '--muted').startsWith('--')) themed.push({ mat, v: o.color || '--muted' });
      const l = new THREE.Line(g, mat); if (o.dashed) l.computeLineDistances();
      (o.parent || root).add(l); return l;
    };
    /** Tabung sepanjang kurva (garis tebal). o: { radius=0.03, color, opacity, closed } */
    api.tube = (pts, o = {}) => { const curve = new THREE.CatmullRomCurve3(pts.map(V), !!o.closed); const m = new THREE.Mesh(new THREE.TubeGeometry(curve, o.segments || Math.max(32, pts.length * 4), o.radius || 0.03, 8, !!o.closed), api.material(o)); return register(m, o); };
    /** Panah. o: { color, head, headW } */
    api.arrow = (from, to, o = {}) => { const a = V(from), b = V(to), dir = b.clone().sub(a), len = dir.length(); const ar = new THREE.ArrowHelper(dir.normalize(), a, len, col(o.color || '--muted'), o.head || Math.min(0.4, len * 0.3), o.headW || Math.min(0.22, len * 0.18)); (o.parent || root).add(ar); return ar; };
    /** Label HTML yang mengikuti posisi 3D. o: { follow: Object3D, offset:[x,y,z], cls:'plain|small', html=false } */
    api.label = (text, pos, o = {}) => {
      const el = document.createElement('div'); el.className = 'v3-label ' + (o.cls || '');
      if (o.html) el.innerHTML = text; else el.textContent = text;
      container.appendChild(el);
      const lb = { el, pos: V(pos), follow: o.follow || null, offset: V(o.offset || [0, 0, 0]), visible: true, set(t) { if (o.html) el.innerHTML = t; else el.textContent = t; }, remove() { el.remove(); const i = labels.indexOf(lb); if (i > -1) labels.splice(i, 1); } };
      labels.push(lb); return lb;
    };
    /** Banyak bola (InstancedMesh, efisien). items: [{pos:[x,y,z], color, r?, tip?}] o: { r=0.08, onClick(i) } → { mesh, update(items) } */
    api.spheres = (items, o = {}) => {
      const geo = new THREE.SphereGeometry(1, 14, 10);
      const mat = new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0.05, transparent: o.opacity != null, opacity: o.opacity == null ? 1 : o.opacity });
      let mesh = null, cur = items;
      const build = (arr) => {
        if (mesh) { (o.parent || root).remove(mesh); const i = pickables.indexOf(mesh); if (i > -1) pickables.splice(i, 1); mesh.dispose && mesh.dispose(); }
        mesh = new THREE.InstancedMesh(geo, mat, Math.max(1, arr.length));
        const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3();
        arr.forEach((it, i) => { const r = it.r || o.r || 0.08; s.set(r, r, r); m4.compose(V(it.pos), q, s); mesh.setMatrixAt(i, m4); mesh.setColorAt(i, col(it.color || '--cyan')); });
        mesh.count = arr.length; mesh.frustumCulled = false;
        mesh.instanceMatrix.needsUpdate = true; if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
        mesh.userData.tip = (i) => (cur[i] && cur[i].tip) || null;
        mesh.userData.onClick = o.onClick ? (i) => o.onClick(i, cur[i]) : null;
        pickables.push(mesh);
        (o.parent || root).add(mesh);
      };
      build(items);
      // setPositions: pindahkan instance tanpa membangun ulang mesh (animasi ratusan titik per frame); pos: [[x,y,z], …] atau Float32Array 3n
      const setPositions = (pos, r) => { const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), pv = new THREE.Vector3(), n = Math.min(mesh.count, pos.length / (pos[0] && pos[0].length ? 1 : 3)); for (let i = 0; i < n; i++) { const dflt = (cur[i] && cur[i].r) || o.r || 0.08, rr = typeof r === 'number' ? r : r && r[i] != null ? r[i] : dflt; /* radius 0 di array = 0, bukan jatuh ke array (laporan builder M15) */ s.set(rr, rr, rr); if (pos[0] && pos[0].length) pv.set(pos[i][0], pos[i][1], pos[i][2] || 0); else pv.set(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]); m4.compose(pv, q, s); mesh.setMatrixAt(i, m4); } mesh.instanceMatrix.needsUpdate = true; };
      return { get mesh() { return mesh; }, update(arr) { cur = arr; build(arr); }, setPositions };
    };
    /**
     * Permukaan 3D dari matriks Z[rows][cols] (mis. spektrogram: rows=frekuensi, cols=waktu).
     * o: { sizeX=8, sizeZ=5, height=2.5, vmin, vmax, cmap='magma', wire=false, opacity, tip(row,col,val) }
     * Return { mesh, update(Z) }
     */
    api.surface = (Z, o = {}) => {
      const rows = Z.length, cols = Z[0].length;
      const geo = new THREE.PlaneGeometry(o.sizeX || 8, o.sizeZ || 5, cols - 1, rows - 1);
      geo.rotateX(-Math.PI / 2);
      const colors = new Float32Array(rows * cols * 3);
      geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      const mat = new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.7, metalness: 0, transparent: o.opacity != null, opacity: o.opacity == null ? 1 : o.opacity });
      const mesh = new THREE.Mesh(geo, mat);
      let wire = null, Zcur = Z;
      const update = (Zn) => {
        Zcur = Zn;
        let vmin = o.vmin, vmax = o.vmax;
        if (vmin == null || vmax == null) { let mn = Infinity, mx = -Infinity; Zn.forEach((r) => { for (let i = 0; i < r.length; i++) { if (r[i] < mn) mn = r[i]; if (r[i] > mx) mx = r[i]; } }); if (vmin == null) vmin = mn; if (vmax == null) vmax = mx; }
        const pos = geo.attributes.position, H = o.height || 2.5, span = vmax - vmin || 1;
        for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
          const idx = (rows - 1 - r) * cols + c; // baris 0 (frekuensi rendah) di depan
          const u = Math.max(0, Math.min(1, (Zn[r][c] - vmin) / span));
          pos.setY(idx, u * H);
          const cc = window.Plot ? window.Plot.cmap(o.cmap || 'magma', u) : [255 * u, 80, 255 * (1 - u)];
          colors[idx * 3] = cc[0] / 255; colors[idx * 3 + 1] = cc[1] / 255; colors[idx * 3 + 2] = cc[2] / 255;
        }
        pos.needsUpdate = true; geo.attributes.color.needsUpdate = true; geo.computeVertexNormals();
        geo.computeBoundingSphere(); // picking tetap tepat setelah tinggi berubah (QA M45)
      };
      update(Z);
      if (o.wire) { wire = new THREE.LineSegments(new THREE.WireframeGeometry(geo), new THREE.LineBasicMaterial({ color: col('--ink'), transparent: true, opacity: 0.08 })); mesh.add(wire); }
      if (o.pos) mesh.position.copy(V(o.pos));
      // tip(row, col, value): baris/kolom dihitung dari koordinat UV titik yang disentuh kursor
      const userTip = o.tip;
      register(mesh, Object.assign({}, o, { tip: typeof userTip === 'function' ? (id, obj, hit) => { if (!hit || !hit.uv) return ''; const c = Math.round(hit.uv.x * (cols - 1)), r = Math.round(hit.uv.y * (rows - 1)); return userTip(r, c, Zcur[r] ? Zcur[r][c] : NaN); } : userTip }));
      return { mesh, rows, cols, update: (Zn) => { update(Zn); if (wire) { wire.geometry.dispose(); wire.geometry = new THREE.WireframeGeometry(geo); } } };
    };
    /**
     * Visual 3D layering arsitektur: slab per layer berjajar di sumbu X.
     * layers: [{ name, label?, shape:'1500×512', h: nilai_dim_vertikal (mis. T), w: nilai_dim_dalam (mis. D), thick?, opacity?,
     *            type:'conv|attn|ffn|norm|input|output|rnn|proj|embed|quant|act', color?, info?:{k:v}, tip?, group? }]
     * o: { gap=0.55, maxH=4, maxW=4, minS=0.3, thick=0.35, scale='sqrt'|'linear'|'log', connect=true,
     *      showShape='changes'|true|false, names=true, stagger=true, onSelect(layer, i), center=true }
     * Return { group, items:[{layer, mesh}], length }
     */
    api.layerStack = (layers, o = {}) => {
      const g = new THREE.Group(); (o.parent || root).add(g);
      const gap = o.gap == null ? 0.55 : o.gap, maxH = o.maxH || 4, maxW = o.maxW || 4, minS = o.minS || 0.3, th = o.thick || 0.35;
      const hv = layers.map((l) => Math.max(1, l.h || 1)), wv = layers.map((l) => Math.max(1, l.w || 1));
      // skala ukuran slab: 'sqrt' (default, proporsi tetap terbaca), 'linear', atau 'log' (rentang min..max dipetakan penuh —
      // cocok bila nilai berbeda beberapa orde besaran). Kompatibel lama: log:false → 'linear'.
      const scale = o.scale || (o.log === false ? 'linear' : 'sqrt');
      const mapF = (vals, maxS) => {
        const mx = Math.max(...vals), mn = Math.min(...vals);
        if (scale === 'log') return (v) => (mx === mn ? maxS * 0.7 : minS + ((maxS - minS) * (Math.log(v) - Math.log(mn))) / (Math.log(mx) - Math.log(mn)));
        if (scale === 'linear') return (v) => Math.max(minS, (maxS * v) / mx);
        return (v) => Math.max(minS, maxS * Math.sqrt(v / mx));
      };
      const fh = mapF(hv, maxH), fw = mapF(wv, maxW);
      let x = 0, prevShape = null;
      const items = [];
      layers.forEach((l, i) => {
        const h = fh(hv[i]), w = fw(wv[i]), t = l.thick || th;
        const color = l.color || V3.TYPE_COLORS[l.type] || V3.TYPE_COLORS.other;
        const rows = l.info ? Object.entries(l.info).map(([k, v]) => `<tr><td>${k}</td><td><code>${v}</code></td></tr>`).join('') : '';
        const tipHtml = l.tip || `<b>${l.name}</b>${l.shape ? `Output: <code>${l.shape}</code>` : ''}${rows ? `<table>${rows}</table>` : ''}`;
        const m = api.box({ size: [t, h, w], pos: [x + t / 2, h / 2, 0], color, opacity: l.opacity == null ? 0.92 : l.opacity, tip: tipHtml, parent: g, onClick: o.onSelect ? () => o.onSelect(l, i) : null });
        m.userData.layer = l;
        // label nama di bawah-depan slab; zig-zag (stagger) agar slab rapat tidak saling tumpuk
        const st = o.stagger === false ? 0 : (i % 2) * 0.45;
        if (o.names !== false) api.label(l.label || l.name, null, { follow: m, offset: [0, -h / 2 - 0.28 - st, w / 2 + 0.1], cls: 'plain small' });
        // label shape: default hanya saat shape berubah dari layer sebelumnya ('changes'); true = semua; false = tidak ada
        const showShape = o.showShape == null ? 'changes' : o.showShape;
        if (showShape && l.shape && (showShape === true || l.shape !== prevShape)) api.label(l.shape, null, { follow: m, offset: [0, h / 2 + 0.3 + st, 0], cls: 'small' });
        if (l.shape) prevShape = l.shape;
        items.push({ layer: l, mesh: m, x: x + t / 2, h, w });
        if (o.connect !== false && i > 0) { const p = items[i - 1]; api.line([[p.x + (layers[i - 1].thick || th) / 2, p.h / 2, 0], [x, h / 2, 0]], { color: '--muted', opacity: 0.6, parent: g }); }
        x += t + gap;
      });
      // brackets for repeated groups
      const groups = {};
      items.forEach((it) => { if (it.layer.group) (groups[it.layer.group] = groups[it.layer.group] || []).push(it); });
      Object.entries(groups).forEach(([name, arr]) => {
        const x0 = arr[0].x - 0.3, x1 = arr[arr.length - 1].x + 0.3, y = Math.max(...arr.map((a) => a.h)) + 0.75;
        api.line([[x0, y - 0.18, 0], [x0, y, 0], [x1, y, 0], [x1, y - 0.18, 0]], { color: '--accent', opacity: 0.9, parent: g });
        // jangkar di dalam grup → label ikut offset pemusatan grup (g.position.x)
        const anchor = new THREE.Object3D(); anchor.position.set((x0 + x1) / 2, y + 0.3, 0); g.add(anchor);
        api.label(name, null, { follow: anchor, cls: 'small' });
      });
      g.position.x = o.center === false ? 0 : -x / 2;
      return { group: g, items, length: x };
    };
    /* ---- tambahan kursus AI Image ---- */
    const texOf = (im, o) => { const t = new THREE.CanvasTexture(im.getContext ? im : window.IMG.toCanvas(im, o)); t.magFilter = o.smooth ? THREE.LinearFilter : THREE.NearestFilter; t.minFilter = THREE.LinearFilter; t.generateMipmaps = false; return t; };
    /**
     * Bidang bertekstur dari citra IMG (atau <canvas>). Default tegak menghadap +Z.
     * o: { w=2 (lebar), h (default ikut rasio), pos, rot:[x,y,z], cmap, vmin, vmax, auto, smooth=false, opacity, border='--line-2', tip, onClick, label }
     * Return mesh dengan .setImage(im, opt) untuk mengganti isi tanpa membuat ulang.
     */
    api.imagePlane = (im, o = {}) => {
      const W = im.w || im.width, H = im.h || im.height, w = o.w || 2, h = o.h || (w * H) / W, mat = new THREE.MeshBasicMaterial({ map: texOf(im, o), side: THREE.DoubleSide, transparent: (o.opacity == null ? 1 : o.opacity) < 1, opacity: o.opacity == null ? 1 : o.opacity }), m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
      m.position.copy(V(o.pos)); if (o.rot) m.rotation.set(...o.rot);
      if (o.border !== false) m.add(new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), edgeMat({ edgeColor: o.border || '--line-2', edgeOpacity: 0.9 })));
      m.setImage = (im2, o2) => { mat.map.dispose(); mat.map = texOf(im2, Object.assign({}, o, o2)); mat.needsUpdate = true; };
      register(m, o); if (o.label) api.label(o.label, null, { follow: m, offset: o.labelOffset || [0, h / 2 + 0.28, 0], cls: o.labelCls || 'small' }); return m;
    };
    /**
     * Tumpukan feature map: tiap kanal citra C×H×W jadi satu bidang bertekstur sepanjang sumbu Z (atau X).
     * o: { pos, size=2 (lebar bidang), gap=0.18, max=32 (kanal ditampilkan), axis='z'|'x', cmap='magma', auto=true (min–max per kanal), tip(k), onClick(k), opacity }
     * Return { group, planes, depth, update(im) }
     */
    api.featureStack = (im, o = {}) => {
      const g = api.group({ parent: o.parent, pos: o.pos }), n = Math.min(im.c, o.max || 32), gap = o.gap == null ? 0.18 : o.gap, ax = o.axis || 'z', opt = { w: o.size || 2, cmap: o.cmap === undefined ? 'magma' : o.cmap, auto: o.auto !== false, vmin: o.vmin, vmax: o.vmax, opacity: o.opacity, parent: g };
      const at = (k) => { const q = (k - (n - 1) / 2) * gap; return ax === 'x' ? [q, 0, 0] : [0, 0, -q]; };
      const planes = Array.from({ length: n }, (_, k) => api.imagePlane(window.IMG.channel(im, k), Object.assign({}, opt, { pos: at(k), rot: ax === 'x' ? [0, Math.PI / 2, 0] : null, tip: o.tip ? () => o.tip(k) : `Kanal ${k + 1}/${im.c} · ${im.h}×${im.w}`, onClick: o.onClick ? () => o.onClick(k) : null })));
      return { group: g, planes, depth: (n - 1) * gap, update(im2) { planes.forEach((p, k) => p.setImage(window.IMG.channel(im2, k))); } };
    };
    /**
     * Awan titik efisien (THREE.Points, sampai ratusan ribu). xyz: Float32Array(3n), rgb: Float32Array(3n) 0..1 atau warna css.
     * o: { size=0.05 (satuan dunia) , opacity, attenuate=true } → { mesh, set(xyz, rgb) }
     */
    api.points = (xyz, rgb, o = {}) => {
      const geo = new THREE.BufferGeometry(), css1 = typeof rgb === 'string' || !rgb, disc = document.createElement('canvas'); disc.width = disc.height = 32; const dg = disc.getContext('2d'); dg.fillStyle = '#fff'; dg.beginPath(); dg.arc(16, 16, 15, 0, 6.2832); dg.fill();
      const mat = new THREE.PointsMaterial({ size: o.size || 0.05, sizeAttenuation: o.attenuate !== false, vertexColors: !css1, color: css1 ? col(rgb || '--accent') : 0xffffff, map: new THREE.CanvasTexture(disc), alphaTest: 0.5 * Math.min(1, o.opacity == null ? 1 : o.opacity), transparent: (o.opacity == null ? 1 : o.opacity) < 1, opacity: o.opacity == null ? 1 : o.opacity }), m = new THREE.Points(geo, mat);
      const set = (p, c) => { const a = geo.attributes.position; if (a && a.array.length === p.length) { a.array.set(p); a.needsUpdate = true; } else geo.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(p), 3)); if (c && typeof c !== 'string') { const b = geo.attributes.color; if (b && b.array.length === c.length) { b.array.set(c); b.needsUpdate = true; } else geo.setAttribute('color', new THREE.BufferAttribute(Float32Array.from(c), 3)); } geo.computeBoundingSphere(); };
      set(xyz, rgb); if (css1 && String(rgb || '--accent').startsWith('--')) themed.push({ mat, v: rgb || '--accent' }); (o.parent || root).add(m); return { mesh: m, set };
    };
    /**
     * Frustum kamera. o: { pos, target | R (3×3 kolom = sumbu kanan/atas/belakang), fov=50 (vertikal, derajat), aspect=4/3, depth=1.2, color='--cyan', image (IMG di bidang depan), label }
     * Return { group, set({pos, target, fov, aspect, depth}) }
     */
    api.frustum = (o = {}) => {
      const g = api.group({ parent: o.parent }), cur = Object.assign({ fov: 50, aspect: 4 / 3, depth: 1.2, color: '--cyan', pos: [0, 0, 0], target: [0, 0, -1] }, o); let lb = null;
      const build = () => { while (g.children.length) { const c = g.children.pop(); c.parent = null; c.traverse((q) => { if (q.geometry) q.geometry.dispose(); }); } const h = Math.tan((cur.fov * Math.PI) / 360) * cur.depth, w = h * cur.aspect, d = -cur.depth, P = [[-w, h, d], [w, h, d], [w, -h, d], [-w, -h, d]]; P.forEach((p) => api.line([[0, 0, 0], p], { color: cur.color, parent: g })); api.line([...P, P[0]], { color: cur.color, parent: g }); api.line([[-w * 0.35, h * 1.08, d], [0, h * 1.5, d], [w * 0.35, h * 1.08, d]], { color: cur.color, parent: g }); if (cur.image) api.imagePlane(cur.image, { w: 2 * w, h: 2 * h, pos: [0, 0, d], parent: g, border: false, smooth: true, opacity: 0.95 });
        g.position.copy(V(cur.pos)); if (cur.R) g.setRotationFromMatrix(new THREE.Matrix4().set(cur.R[0][0], cur.R[0][1], cur.R[0][2], 0, cur.R[1][0], cur.R[1][1], cur.R[1][2], 0, cur.R[2][0], cur.R[2][1], cur.R[2][2], 0, 0, 0, 0, 1)); else { const c = new THREE.Matrix4().lookAt(V(cur.pos), V(cur.target), new THREE.Vector3(0, 1, 0)); g.setRotationFromMatrix(c); } };
      build(); if (o.label) lb = api.label(o.label, null, { follow: g, offset: [0, 0.35, 0], cls: 'small' }); return { group: g, label: lb, set(n) { Object.assign(cur, n); build(); }, get cur() { return cur; } };
    };
    /** Sumbu koordinat berwarna (X merah, Y hijau, Z biru) sepanjang L. */
    api.axes = (L = 1, o = {}) => { const g = api.group(o); [['#ff6552', [L, 0, 0], 'X'], ['#3fd093', [0, L, 0], 'Y'], ['#5b8cff', [0, 0, L], 'Z']].forEach(([c, p, n]) => { api.arrow([0, 0, 0], p, { color: c, parent: g, head: o.head || Math.min(0.4, L * 0.12), headW: o.headW || Math.min(0.22, L * 0.06) }); if (o.labels !== false) { const a = new THREE.Object3D(); a.position.set(p[0] * 1.14, p[1] * 1.14, p[2] * 1.14); g.add(a); api.label(n, null, { follow: a, cls: 'plain small' }); } }); return g; };
    /** Grup kosong (untuk menyusun objek). */
    api.group = (o = {}) => { const gr = new THREE.Group(); if (o.pos) gr.position.copy(V(o.pos)); (o.parent || root).add(gr); return gr; };
    /** Callback tiap frame (dt detik, t detik). */
    api.onFrame = (cb) => { frameCbs.push(cb); return () => { const i = frameCbs.indexOf(cb); if (i > -1) frameCbs.splice(i, 1); }; };
    /** Arahkan kamera agar objek (default: root) terlihat penuh. */
    // Fit berbasis proyeksi 8 sudut kotak pembatas (bukan bounding sphere), jadi scene lebar/datar tidak tampak kecil dan pojok tidak terpotong.
    api.fit = (obj, pad = 1.12, dirv) => {
      resize(); // aspect kamera bisa basi bila fit dipanggil sebelum ResizeObserver berjalan (laporan builder M02)
      const box = obj && obj.isBox3 ? obj : new THREE.Box3().setFromObject(obj || root);
      if (!(obj && obj.isBox3)) { const m4 = new THREE.Matrix4(), pp = new THREE.Vector3(), qq = new THREE.Quaternion(), ss = new THREE.Vector3(); (obj || root).traverse((m) => { if (!m.isInstancedMesh || !m.visible) return; m.updateWorldMatrix(true, false); for (let k = 0; k < m.count; k++) { m.getMatrixAt(k, m4); m4.premultiply(m.matrixWorld); m4.decompose(pp, qq, ss); const r = Math.max(ss.x, ss.y, ss.z); box.expandByPoint(pp.clone().addScalar(r)); box.expandByPoint(pp.clone().addScalar(-r)); } }); }
      if (box.isEmpty()) return;
      const c = box.getCenter(new THREE.Vector3());
      // pakai FOV terkecil (vertikal vs horizontal) agar objek lebar tidak terpotong di kanvas yang tinggi/sempit
      const vf = (camera.fov * Math.PI) / 180, hf = 2 * Math.atan(Math.tan(vf / 2) * (camera.aspect || 1));
      const d = V(dirv || [0.62, 0.48, 0.85]).clone().normalize(), right = new THREE.Vector3().crossVectors(new THREE.Vector3(0, 1, 0), d); if (right.lengthSq() < 1e-6) right.set(1, 0, 0); right.normalize(); const up = new THREE.Vector3().crossVectors(d, right), tv = Math.tan(vf / 2), th = Math.tan(hf / 2); let dist = 0.5; const q = new THREE.Vector3();
      for (let i = 0; i < 8; i++) { q.set(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z).sub(c); const z = q.dot(d); dist = Math.max(dist, z + (Math.abs(q.dot(up)) * pad) / tv, z + (Math.abs(q.dot(right)) * pad) / th); }
      camera.position.copy(c.clone().add(d.multiplyScalar(dist)));
      controls.target.copy(c); controls.update();
      home.pos.copy(camera.position); home.target.copy(c);
    };
    /* ---- tambahan kursus Generative AI (FOUNDATION-SPEC §3.3) ---- */
    const P3 = (p) => (p.length === 2 ? [p[0], p[1], 0] : p);
    const clearGroup = (g, lbs) => { lbs.splice(0).forEach((l) => l.remove()); g.traverse((q) => { if (q.geometry) q.geometry.dispose(); const i = pickables.indexOf(q); if (i > -1) pickables.splice(i, 1); }); while (g.children.length) g.remove(g.children[0]); };
    const PALETTE = ['--accent', '--cyan', '--green', '--violet', '--yellow', '--pink', '--red'];
    /**
     * Panah dari titik asal (vektor embedding 2D/3D). vectors: [[x,y,z?], …] atau [{v, label, color, tip}]
     * o: { origin=[0,0,0], labels:[…], colors:[…], scale=1, tipR=0.06, parent } → { group, update(vectors) }
     */
    api.arrows = (vectors, o = {}) => {
      const g = api.group({ parent: o.parent }), lbs = [];
      const build = (vs) => {
        clearGroup(g, lbs);
        vs.forEach((it, i) => {
          const v = P3(Array.isArray(it) ? it : it.v).map((x) => x * (o.scale || 1)), org = P3(o.origin || [0, 0, 0]), to = [org[0] + v[0], org[1] + v[1], org[2] + v[2]];
          const color = (it && it.color) || (o.colors && o.colors[i]) || PALETTE[i % PALETTE.length], label = (it && it.label) || (o.labels && o.labels[i]);
          const L = Math.hypot(...v); if (L > 1e-9) api.arrow(org, to, { color, parent: g, head: Math.min(o.head || 0.22, L * 0.18), headW: Math.min(o.headW || 0.11, L * 0.09) });
          api.sphere({ r: o.tipR || 0.06, pos: to, color, parent: g, tip: (it && it.tip) || (label ? `<b>${label}</b><code>[${v.map((x) => x.toFixed(2)).join(', ')}]</code>` : null), onClick: o.onClick ? () => o.onClick(i) : null });
          if (label) lbs.push(api.label(label, [to[0], to[1] + 0.22, to[2]], { cls: 'small' }));
        });
      };
      build(vectors);
      return { group: g, update: build };
    };
    /**
     * Busur attention antar titik (mis. token berjajar di sumbu X). weights: matriks W[i][j] (i menatap j) atau [{i, j, w}]
     * o: { min=0.02, height=0.8 (× jarak), radius=0.07 (w = 1), color='--violet', only (baris i saja), parent, tip(i,j,w) } → { group, update(weights) }
     */
    api.arcs = (points, weights, o = {}) => {
      const g = api.group({ parent: o.parent }), lbs = [];
      const build = (W) => {
        clearGroup(g, lbs);
        const list = Array.isArray(W[0]) || ArrayBuffer.isView(W[0]) ? W.flatMap((row, i) => Array.from(row, (w, j) => ({ i, j, w }))) : W;
        for (const { i, j, w } of list) {
          if (w < (o.min == null ? 0.02 : o.min) || (o.only != null && i !== o.only)) continue;
          const a = P3(points[j]), b = P3(points[i]), d = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]), h = (o.height || 0.8) * Math.max(0.3, d) * 0.5;
          const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + h, (a[2] + b[2]) / 2];
          if (i === j) { api.sphere({ r: 0.05 + 0.1 * w, pos: [a[0], a[1] + 0.25, a[2]], color: o.color || '--violet', opacity: 0.35 + 0.6 * w, parent: g, tip: o.tip ? o.tip(i, j, w) : `${i} → ${j}: ${w.toFixed(3)}` }); continue; }
          api.tube([a, mid, b], { radius: Math.max(0.006, (o.radius || 0.07) * w), color: o.color || '--violet', opacity: Math.min(1, 0.25 + 0.75 * w), segments: 24, parent: g, tip: o.tip ? o.tip(i, j, w) : `${i} → ${j}: ${w.toFixed(3)}` });
        }
      };
      build(weights);
      return { group: g, update: build };
    };
    /**
     * Graf simpul–sisi. nodes: [{id, label, pos?, color, r, tip}], edges: [{a, b, w=1, color, dashed}]
     * o: { layout='force'|'circle'|'given', iters=300, seed=1, dims=3, spread=4, onClick(node), parent } → { group, pos: Map(id → [x,y,z]), meshes: Map, highlight(ids) }
     */
    api.graph = (nodes, edges, o = {}) => {
      const g = api.group({ parent: o.parent }), n = nodes.length, P = nodes.map((nd) => (nd.pos ? P3(nd.pos).slice() : null)), ix = new Map(nodes.map((nd, i) => [nd.id, i])), S = o.spread || 4, dims = o.dims || 3;
      let s = (o.seed || 1) >>> 0; const rnd = () => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
      const layout = o.layout || (P.every(Boolean) ? 'given' : 'force');
      if (layout === 'circle') nodes.forEach((_, i) => { const a = (2 * Math.PI * i) / n; P[i] = [S * Math.cos(a), 0, S * Math.sin(a)]; });
      else if (layout === 'force') {
        for (let i = 0; i < n; i++) if (!P[i]) P[i] = [(rnd() - 0.5) * S, dims === 3 ? (rnd() - 0.5) * S : 0, (rnd() - 0.5) * S];
        const k = S / Math.sqrt(n || 1), E = edges.map((e) => [ix.get(e.a), ix.get(e.b)]);
        for (let it = 0, T = S / 4; it < (o.iters || 300); it++, T *= 0.985) {
          const D = P.map(() => [0, 0, 0]);
          for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const d = [0, 1, 2].map((c) => P[i][c] - P[j][c]), L = Math.max(0.01, Math.hypot(...d)), f = (k * k) / L; for (let c = 0; c < 3; c++) { D[i][c] += (d[c] / L) * f; D[j][c] -= (d[c] / L) * f; } }
          for (const [a, b] of E) { const d = [0, 1, 2].map((c) => P[a][c] - P[b][c]), L = Math.max(0.01, Math.hypot(...d)), f = (L * L) / k; for (let c = 0; c < 3; c++) { D[a][c] -= (d[c] / L) * f; D[b][c] += (d[c] / L) * f; } }
          for (let i = 0; i < n; i++) { if (nodes[i].pos) continue; const L = Math.max(1e-9, Math.hypot(...D[i])), m = Math.min(L, T); for (let c = 0; c < 3; c++) P[i][c] += (D[i][c] / L) * m; if (dims !== 3) P[i][1] = 0; }
        }
      }
      const meshes = new Map(), pos = new Map();
      nodes.forEach((nd, i) => { pos.set(nd.id, P[i]); meshes.set(nd.id, api.sphere({ r: nd.r || 0.18, pos: P[i], color: nd.color || '--accent', parent: g, tip: nd.tip || `<b>${nd.label || nd.id}</b>`, onClick: o.onClick ? () => o.onClick(nd) : null, label: nd.label, labelCls: 'small' })); });
      edges.forEach((e) => { const a = pos.get(e.a), b = pos.get(e.b); if (!a || !b) return; if (e.w != null && e.w !== 1) api.tube([a, b], { radius: 0.01 + 0.04 * Math.min(1, e.w), color: e.color || '--muted', opacity: 0.8, parent: g }); else api.line([a, b], { color: e.color || '--muted', dashed: e.dashed, opacity: 0.75, parent: g }); });
      return { group: g, pos, meshes, highlight(ids) { const on = new Set(ids); meshes.forEach((m, id) => { m.material.opacity = on.size && !on.has(id) ? 0.25 : 1; m.material.transparent = true; }); } };
    };
    /**
     * Pohon (beam search, pohon pencarian, pohon merge BPE). root: {label, children:[…], color, tip, data}
     * o: { dx=1.2, dy=1.1, r=0.14, onClick(node), parent } — daun berjarak dx di sumbu X, kedalaman ke bawah (−Y). → { group, nodes: [{node, mesh, pos, depth}] }
     */
    api.tree = (rootNode, o = {}) => {
      const g = api.group({ parent: o.parent }), dx = o.dx || 1.2, dy = o.dy || 1.1, out = []; let leaf = 0;
      const place = (nd, depth) => { const ch = nd.children || []; let x; if (!ch.length) x = leaf++ * dx; else { const xs = ch.map((c) => place(c, depth + 1)); x = (xs[0] + xs[xs.length - 1]) / 2; } nd._p = [x, -depth * dy, 0]; nd._d = depth; return x; };
      place(rootNode, 0); const shift = ((leaf - 1) * dx) / 2;
      const draw = (nd) => { const p = [nd._p[0] - shift, nd._p[1], 0]; const m = api.sphere({ r: o.r || 0.14, pos: p, color: nd.color || (nd._d ? '--cyan' : '--accent'), parent: g, tip: nd.tip || (nd.label ? `<b>${nd.label}</b>` : null), onClick: o.onClick ? () => o.onClick(nd) : null }); out.push({ node: nd, mesh: m, pos: p, depth: nd._d }); if (nd.label) api.label(nd.label, [p[0], p[1] - 0.32, 0], { cls: 'plain small' }); (nd.children || []).forEach((c) => { const q = [c._p[0] - shift, c._p[1], 0]; api.line([p, q], { color: c.edgeColor || '--muted', opacity: 0.8, parent: g }); draw(c); }); };
      draw(rootNode);
      return { group: g, nodes: out };
    };
    /**
     * Paket beranimasi di sepanjang jalur (aliran token, aliran data antar komponen).
     * o: { packets=6, speed=0.25 (putaran jalur per detik), radius=0.07, color='--accent', tube=true, tubeColor='--line-2', closed=false, parent }
     * → { group, setSpeed(s), pause(on), stop() }
     */
    api.flow = (path, o = {}) => {
      const g = api.group({ parent: o.parent }), curve = new THREE.CatmullRomCurve3(path.map((p) => V(P3(p))), !!o.closed);
      if (o.tube !== false) api.tube(path.map(P3), { radius: 0.015, color: o.tubeColor || '--line-2', opacity: 0.8, parent: g, closed: o.closed });
      const k = o.packets || 6, balls = Array.from({ length: k }, () => api.sphere({ r: o.radius || 0.07, color: o.color || '--accent', parent: g })); let speed = o.speed == null ? 0.25 : o.speed, t0 = 0, paused = false;
      const off = api.onFrame((dt) => { if (paused) return; t0 = (t0 + dt * speed) % 1; balls.forEach((b, i) => { const u = (t0 + i / k) % 1; b.position.copy(curve.getPointAt(u)); }); });
      return { group: g, setSpeed(s) { speed = s; }, pause(on) { paused = on == null ? !paused : on; }, stop() { off(); } };
    };
    /**
     * Matriks sebagai bidang berwarna (attention map, heatmap aktivasi) dalam scene 3D.
     * o: { pos, size=[w,h], rot, cmap='viridis', vmin, vmax, tip(r,c,v), onClick(r,c,v), border='--line-2', parent } → mesh dengan .update(M)
     */
    api.heatPlane = (M, o = {}) => {
      const cv = document.createElement('canvas'); let cur = M;
      const paint = (A) => { cur = A; const R = A.length, C = A[0].length; cv.width = C; cv.height = R; const ctx = cv.getContext('2d'), img = ctx.createImageData(C, R); let mn = o.vmin, mx = o.vmax; if (mn == null || mx == null) { let a = Infinity, b = -Infinity; A.forEach((row) => { for (const v of row) { if (v < a) a = v; if (v > b) b = v; } }); if (mn == null) mn = a; if (mx == null) mx = b; } const span = mx - mn || 1; for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) { const u = Math.max(0, Math.min(1, (A[r][c] - mn) / span)), cc = window.Plot ? window.Plot.cmap(o.cmap || 'viridis', u) : [255 * u, 255 * u, 255 * u], q = (r * C + c) * 4; img.data[q] = cc[0]; img.data[q + 1] = cc[1]; img.data[q + 2] = cc[2]; img.data[q + 3] = 255; } ctx.putImageData(img, 0, 0); };
      paint(M);
      const [w, h] = o.size || [2, 2], m = api.imagePlane(cv, { w, h, pos: o.pos, rot: o.rot, border: o.border, parent: o.parent, label: o.label, tip: o.tip ? (id, obj, hit) => { if (!hit || !hit.uv) return ''; const R = cur.length, C = cur[0].length, c = Math.min(C - 1, Math.floor(hit.uv.x * C)), r = Math.min(R - 1, Math.floor((1 - hit.uv.y) * R)); return o.tip(r, c, cur[r][c]); } : null, onClick: o.onClick ? () => o.onClick() : null });
      m.update = (A) => { paint(A); m.material.map.needsUpdate = true; };
      return m;
    };
    /**
     * Menara layer: kotak bertumpuk ke atas, luas penampang ∝ jumlah parameter (tinggi sama → volume ∝ parameter).
     * layers: [{name, params, type, color, tip, h?}] o: { maxW=3, h=0.45, gap=0.12, minW=0.15, labels=true, onClick(layer, i), parent } → { group, items, height }
     */
    api.tower = (layers, o = {}) => {
      const g = api.group({ parent: o.parent }), mx = Math.max(...layers.map((l) => l.params || 1)), items = []; let y = 0;
      layers.forEach((l, i) => {
        const h = l.h || o.h || 0.45, side = Math.max(o.minW || 0.15, (o.maxW || 3) * Math.sqrt((l.params || 1) / mx)), color = l.color || V3.TYPE_COLORS[l.type] || V3.TYPE_COLORS.other;
        const m = api.box({ size: [side, h, side], pos: [0, y + h / 2, 0], color, opacity: 0.9, parent: g, tip: l.tip || `<b>${l.name}</b>${l.params != null ? `<code>${Number(l.params).toLocaleString('id-ID')} parameter</code>` : ''}`, onClick: o.onClick ? () => o.onClick(l, i) : null });
        if (o.labels !== false) api.label(l.name, null, { follow: m, offset: [side / 2 + 0.35, 0, 0], cls: 'plain small' });
        items.push({ layer: l, mesh: m, y, h, side }); y += h + (o.gap == null ? 0.12 : o.gap);
      });
      return { group: g, items, height: y };
    };
    /**
     * Jalur paralel sepanjang waktu (agent paralel, aliran full-duplex, Gantt 3D).
     * tracks: [{name, color, segments: [{t0, t1, label, color, tip}]}] o: { scale=0.05 (unit per detik/menit), laneGap=0.8, h=0.3, parent }
     * → { group, setTime(t) (bidang penanda waktu), length }
     */
    api.lanes = (tracks, o = {}) => {
      const g = api.group({ parent: o.parent }), sc = o.scale || 0.05, gap = o.laneGap || 0.8, h = o.h || 0.3; let tMax = 0;
      tracks.forEach((tr, k) => { const z = k * gap; api.label(tr.name, [-0.4, h / 2, z], { cls: 'plain small' }); (tr.segments || []).forEach((s) => { tMax = Math.max(tMax, s.t1); const w = Math.max(0.02, (s.t1 - s.t0) * sc); api.box({ size: [w, h, gap * 0.7], pos: [s.t0 * sc + w / 2, h / 2, z], color: s.color || tr.color || PALETTE[k % PALETTE.length], opacity: s.opacity == null ? 0.9 : s.opacity, parent: g, tip: s.tip || (s.label ? `<b>${s.label}</b><code>${s.t0} → ${s.t1}</code>` : null) }); }); });
      const marker = api.box({ size: [0.02, h * 3, tracks.length * gap], pos: [0, h, ((tracks.length - 1) * gap) / 2], color: '--red', opacity: 0.6, edges: false, parent: g });
      return { group: g, length: tMax * sc, setTime(t) { marker.position.x = t * sc; } };
    };
    api.reset = () => { camera.position.copy(home.pos); controls.target.copy(home.target); controls.update(); };
    api.setHome = () => { home.pos.copy(camera.position); home.target.copy(controls.target); };
    /** Hapus semua objek pengguna (lampu & grid tetap). */
    api.clear = () => {
      const gone = new Set();
      root.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => { gone.add(m); m.dispose(); }); });
      for (let i = themed.length - 1; i >= 0; i--) if (gone.has(themed[i].mat)) themed.splice(i, 1); // cegah daftar warna-tema tumbuh tiap rebuild
      root.clear(); labels.slice().forEach((l) => l.remove()); pickables.length = 0; setHover(null, null); tip.style.display = 'none';
    };
    api.dispose = () => { cancelAnimationFrame(raf); io.disconnect(); ro.disconnect(); api.clear(); renderer.dispose(); container.innerHTML = ''; };
    api.tipEl = tip;
    return api;
  };
})();
