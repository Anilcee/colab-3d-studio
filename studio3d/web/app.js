// Frontend controller for Colab 3D Studio Web UI.
import { StudioViewer } from '/static/viewer.js';

// The server exchanges the initial URL token for an HttpOnly cookie.
const currentUrl = new URL(location.href);
if (currentUrl.searchParams.has('token')) {
  currentUrl.searchParams.delete('token');
  history.replaceState(null, '', currentUrl);
}

function addText(parent, tag, className, value = '') {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = value;
  parent.appendChild(node);
  return node;
}

const viewer = new StudioViewer(document.getElementById('viewport'));
const uploadedFiles = { front: null, right: null, back: null, left: null };
let selectedAsset = null;

const el = (id) => document.getElementById(id);

function appendLog(line) {
  const box = el('log-console');
  box.textContent += (box.textContent ? '\n' : '') + line;
  box.scrollTop = box.scrollHeight;
}

function setStatusPill(text, tone = 'neutral') {
  const pill = el('job-status-pill');
  pill.textContent = text;
  const styles = {
    neutral: 'bg-slate-800 text-slate-400',
    running: 'bg-sky-900/80 text-sky-300',
    done: 'bg-emerald-900/80 text-emerald-300',
    error: 'bg-rose-900/80 text-rose-300',
  };
  pill.className = `text-[10px] px-1.5 py-0.5 rounded ${styles[tone] || styles.neutral}`;
}

function setViewportBanner(visible, title = '', detail = '', tone = 'running') {
  const banner = el('viewport-job-banner');
  if (!banner) return;
  if (!visible) {
    banner.classList.add('hidden');
    el('viewport-job-cancel')?.classList.add('hidden');
    return;
  }
  banner.classList.remove('hidden');
  el('viewport-job-title').textContent = title || 'İşlem çalışıyor...';
  el('viewport-job-detail').textContent = detail || 'Sunucu yanıtı bekleniyor...';
  const isWarning = tone === 'warning';
  banner.classList.toggle('border-sky-500/70', !isWarning);
  banner.classList.toggle('border-rose-500/80', isWarning);
  el('viewport-job-title').classList.toggle('text-sky-200', !isWarning);
  el('viewport-job-title').classList.toggle('text-rose-300', isWarning);
  el('viewport-job-spinner').classList.toggle('hidden', isWarning);
}

function switchQaTab(name) {
  document.querySelectorAll('.qa-tab').forEach((btn) => {
    const active = btn.dataset.qatab === name;
    btn.className = active
      ? 'qa-tab px-2 py-1 rounded text-[11px] font-medium bg-sky-600 text-white'
      : 'qa-tab px-2 py-1 rounded text-[11px] font-medium bg-slate-800 text-slate-300 hover:bg-slate-700';
  });
  for (const key of ['preflight', 'heatmap', 'review']) {
    el(`pane-${key}`).classList.toggle('hidden', key !== name);
  }
}

document.querySelectorAll('.qa-tab').forEach((btn) => {
  btn.addEventListener('click', () => switchQaTab(btn.dataset.qatab));
});

// Setup upload slots (click + drag-and-drop)
for (const slotName of ['front', 'right', 'back', 'left']) {
  const input = el(`file-${slotName}`);
  const label = input.closest('.drop-slot');
  const preview = label.querySelector('.preview');

  const applyFile = (file) => {
    if (!file) return;
    uploadedFiles[slotName] = file;
    if (preview.src.startsWith('blob:')) URL.revokeObjectURL(preview.src);
    preview.src = URL.createObjectURL(file);
    preview.classList.remove('hidden');
    label.classList.add('filled');
  };

  window.addEventListener('pagehide', (event) => {
    if (!event.persisted && preview.src.startsWith('blob:')) URL.revokeObjectURL(preview.src);
  });
  input.addEventListener('change', (e) => applyFile(e.target.files[0]));
  label.addEventListener('dragover', (e) => {
    e.preventDefault();
    label.classList.add('border-sky-400');
  });
  label.addEventListener('dragleave', () => label.classList.remove('border-sky-400'));
  label.addEventListener('drop', (e) => {
    e.preventDefault();
    label.classList.remove('border-sky-400');
    if (e.dataTransfer.files.length) applyFile(e.dataTransfer.files[0]);
  });
}

async function fetchStatus() {
  const res = await fetch('/api/status');
  const data = await res.json();
  el('gpu-label').textContent = `GPU: ${data.gpu.name}${data.gpu.vram_gb ? ` (${data.gpu.vram_gb} GB)` : ''}`;
  const snaps = Object.values(data.snapshots || {});
  const cachedSnaps = snaps.filter((s) => s.cached);
  const snapEl = el('snapshot-label');
  if (snapEl) {
    if (cachedSnaps.length > 0) {
      snapEl.textContent = `⚡ Drive Önbellek: ${cachedSnaps.length} ortam hazır`;
      snapEl.className = 'px-2 py-0.5 rounded bg-emerald-950/80 border border-emerald-800 text-[11px] text-emerald-300';
      snapEl.title = cachedSnaps.map((s) => `${s.label} (${s.size_mb} MB)`).join('\n');
    } else {
      snapEl.textContent = 'Drive Önbellek: İlk kurulumda kaydedilecek';
      snapEl.title = 'Her motor sadece ilk çalıştırmada kurulur ve Drive içine tek .tar.zst dosyası olarak paketlenir (açılış süresi Drive hızına bağlı).';
    }
  }
  if (!data.demo_mode) watchModel();
  const badge = el('mode-badge');
  if (data.demo_mode) {
    badge.textContent = 'Demo / Yerel Mod';
    badge.className = 'text-[11px] px-2 py-0.5 rounded-full bg-amber-950 text-amber-300 border border-amber-700';
  } else {
    badge.textContent = 'Colab GPU Aktif';
    badge.className = 'text-[11px] px-2 py-0.5 rounded-full bg-emerald-950 text-emerald-300 border border-emerald-700';
  }
}

async function runPreflight() {
  if (!uploadedFiles.front) {
    alert('Önce en azından Ön (0°) görselini yükle.');
    return;
  }
  const fd = new FormData();
  for (const [k, f] of Object.entries(uploadedFiles)) {
    if (f) fd.append(k, f);
  }
  setStatusPill('Hizalanıyor', 'running');
  appendLog('OpenCV Pre-Flight hizalama çalıştırılıyor...');
  try {
    const res = await fetch('/api/preflight', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Preflight hatası');

    el('qa-placeholder').classList.add('hidden');
    const imgPre = el('img-preflight');
    imgPre.src = data.preview_data_url;
    imgPre.classList.remove('hidden');

    const badge = el('qa-score-badge');
    badge.textContent = 'Hizalandı ✓';
    badge.className = 'text-[11px] font-semibold px-2 py-0.5 rounded bg-emerald-950 text-emerald-300';

    const rpt = data.report;
    const metrics = el('qa-metrics');
    metrics.replaceChildren();
    const percent = (ratio) => '%' + (ratio * 100).toFixed(1);
    const row = (label, before, after) => addText(metrics, 'div', 'text-[10px] text-sky-300',
      label + ' ' + percent(before) + ' → ' + percent(after));
    addText(metrics, 'div', 'font-semibold text-emerald-400', 'OpenCV Önce → Sonra');
    row('Boy sapması', rpt.height_drift_before, rpt.height_drift_after);
    row('Taban sapması', rpt.baseline_drift_before, rpt.baseline_drift_after);
    for (const [key, before] of Object.entries(rpt.per_view_before)) {
      const after = rpt.per_view_after[key];
      row(key.toUpperCase() + ' · Boy', before.height_ratio, after.height_ratio);
      row(key.toUpperCase() + ' · Taban', before.bottom_y_ratio, after.bottom_y_ratio);
    }
    metrics.classList.remove('hidden');
    switchQaTab('preflight');

    const ul = el('qa-warnings');
    ul.innerHTML = '';
    const warns = data.report.warnings || [];
    if (!warns.length) {
      appendLog('OpenCV Pre-Flight: Tüm açılar hizalandı, sapma düşük.');
    } else {
      warns.forEach((w) => {
        const li = document.createElement('li');
        li.textContent = w;
        ul.appendChild(li);
        appendLog(`Uyarı: ${w}`);
      });
    }
    setStatusPill('Hazır', 'done');
  } catch (err) {
    appendLog(`HATA: ${err.message}`);
    setStatusPill('Hata', 'error');
  }
}

function subscribeJob(jobId, onComplete, jobLabel = 'İşlem çalışıyor...') {
  const cancel = addText(el('queued-jobs'), 'button', 'hidden hover:underline', 'Bekleyen işi iptal et · ' + jobId);
  const bannerCancel = el('viewport-job-cancel');
  const doCancel = async () => {
    cancel.disabled = true;
    if (bannerCancel) bannerCancel.disabled = true;
    try {
      const response = await fetch('/api/jobs/' + jobId + '/cancel', { method: 'POST' });
      if (!response.ok) throw new Error((await response.json()).detail);
    } catch (err) {
      appendLog(err.message);
      cancel.disabled = false;
      if (bannerCancel) bannerCancel.disabled = false;
    }
  };
  cancel.onclick = doCancel;
  if (bannerCancel) {
    bannerCancel.disabled = false;
    bannerCancel.onclick = doCancel;
  }
  let printed = 0;
  let active = true;
  let consecutiveErrors = 0;
  setViewportBanner(true, jobLabel, 'İşlem kuyruğa alındı...');

  const poll = async () => {
    if (!active) return;
    try {
      const res = await fetch(`/api/jobs/${jobId}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      consecutiveErrors = 0;
      const data = await res.json();
      const isQueued = data.status === 'queued';
      cancel.classList.toggle('hidden', !isQueued);
      bannerCancel?.classList.toggle('hidden', !isQueued);
      if (['done', 'error', 'cancelled'].includes(data.status)) cancel.remove();
      const logs = data.logs || [];
      for (let i = printed; i < logs.length; i++) {
        appendLog(logs[i]);
      }
      printed = logs.length;
      const lastLine = [...logs].reverse().find((line) => line && line.trim()) || (isQueued ? 'Sırada bekliyor...' : 'Çalışıyor...');

      if (data.status === 'done') {
        active = false;
        setStatusPill('Tamamlandı', 'done');
        setViewportBanner(false);
        el('btn-generate').disabled = false;
        el('btn-rig').disabled = !selectedAsset;
        el('btn-animate').disabled = !selectedAsset?.urls.rigged_glb;
        await onComplete(data.result).catch(err => appendLog(err.message));
        return;
      }
      if (data.status === 'error' || data.status === 'cancelled') {
        active = false;
        setViewportBanner(false);
        if (data.status === 'cancelled') setStatusPill('İptal edildi');
        else setStatusPill('Hata', 'error');
        if (data.error) appendLog(`HATA: ${data.error}`);
        el('btn-generate').disabled = false;
        el('btn-rig').disabled = !selectedAsset;
        el('btn-animate').disabled = !selectedAsset?.urls.rigged_glb;
        return;
      }
      setViewportBanner(true, isQueued ? `${jobLabel} (Sırada)` : jobLabel, lastLine, 'running');
    } catch (err) {
      consecutiveErrors += 1;
      appendLog(`(Bağlantı yenileniyor: ${err.message})`);
      if (consecutiveErrors >= 3) {
        setViewportBanner(
          true,
          `Colab bağlantısı yanıt vermiyor (${err.message})`,
          'Colab sekmesini kontrol et; sunucu durduysa 3. hücreyi yeniden başlat.',
          'warning',
        );
      }
    }
    setTimeout(poll, 1500);
  };

  poll();
}

async function runGenerate() {
  if (!uploadedFiles.front) {
    alert('Önce en azından Ön (0°) görselini yükle.');
    return;
  }
  const fd = new FormData();
  fd.append('name', el('inp-name').value || 'character');
  fd.append('engine', el('sel-engine').value);
  fd.append('profile', el('sel-profile').value);
  fd.append('quality', el('sel-quality').value);
  fd.append('candidate_count', el('candidate-count').value);
  fd.append('seed', el('inp-seed').value || '42');
  fd.append('auto_align', el('chk-align').checked ? 'true' : 'false');
  fd.append('matte', el('chk-matte').checked ? 'true' : 'false');
  for (const [k, f] of Object.entries(uploadedFiles)) {
    if (f) fd.append(k, f);
  }

  const modelName = el('inp-name').value || 'character';
  el('btn-generate').disabled = true;
  el('log-console').textContent = '';
  setStatusPill('Üretiliyor...', 'running');
  setViewportBanner(true, `3D Model Üretiliyor · ${modelName}`, 'Görseller gönderiliyor...');
  try {
    const res = await fetch('/api/generate', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Üretim başlatılamadı');
    subscribeJob(
      data.job_id,
      async (manifest) => {
        await refreshGallery(manifest.asset_id);
      },
      `3D Model Üretiliyor · ${modelName}`,
    );
  } catch (err) {
    appendLog(`HATA: ${err.message}`);
    setStatusPill('Hata', 'error');
    setViewportBanner(false);
    el('btn-generate').disabled = false;
  }
}

async function runRig() {
  if (!selectedAsset) return;
  const fd = new FormData();
  fd.append('asset_id', selectedAsset.asset_id);
  fd.append('rig_engine', el('sel-rig-engine').value);

  el('btn-rig').disabled = true;
  setStatusPill('Rigleniyor...', 'running');
  setViewportBanner(true, `İskeletlendiriliyor · ${selectedAsset.name}`, 'Rig işlemi başlatılıyor...');
  try {
    const res = await fetch('/api/rig', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Rig başlatılamadı');
    subscribeJob(
      data.job_id,
      async (manifest) => {
        await refreshGallery(manifest.asset_id);
      },
      `İskeletlendiriliyor · ${selectedAsset.name}`,
    );
  } catch (err) {
    appendLog(`HATA: ${err.message}`);
    setStatusPill('Hata', 'error');
    setViewportBanner(false);
    el('btn-rig').disabled = false;
  }
}

el('motion-mode').onchange = () => {
  const ai = el('motion-mode').value === 'kimodo';
  el('motion-panel').classList.toggle('hidden', !ai);
  el('motion-file').classList.toggle('hidden', ai);
  el('btn-animate').textContent = ai ? '4. Hareket Üret ve GLB’ye Göm' : '4. Gerçek Animasyon Göm (Bake GLB)';
};

el('btn-animate').onclick = async () => {
  if (!selectedAsset?.urls.rigged_glb) return;
  const fd = new FormData();
  fd.append('asset_id', selectedAsset.asset_id);
  const file = el('anim-file').files[0];
  const ai = el('motion-mode').value === 'kimodo';
  if (ai) {
    const prompt = el('motion-prompt').value.trim();
    if (!prompt || prompt.replace(/\.+$/, '').includes('.')) return alert('Tek bir hareket cümlesi yazın.');
    fd.append('anim_pack', 'kimodo');
    fd.append('prompt', prompt);
    for (const key of ['duration', 'count', 'seed']) {
      const field = el('motion-' + key);
      if (!field.reportValidity()) return;
      fd.append(key, field.value);
    }
    fd.append('cpu', el('motion-cpu').checked);
    fd.append('postprocess', el('motion-post').checked);
  } else if (file) fd.append('anim_file', file);
  const label = (ai ? 'Kimodo' : 'Animasyon Gömülüyor') + ' · ' + selectedAsset.name;
  el('btn-animate').disabled = true;
  setStatusPill('Animasyon gömülüyor…', 'running');
  setViewportBanner(true, label, ai ? 'Kimodo hazırlanıyor…' : 'Blender retargeting başlatılıyor...');
  try {
    const res = await fetch('/api/animate', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Animasyon başlatılamadı');
    el('anim-file').value = '';
    subscribeJob(
      data.job_id,
      async manifest => refreshGallery(manifest.asset_id),
      label,
    );
  } catch (err) {
    appendLog('HATA: ' + err.message);
    setStatusPill('Hata', 'error');
    setViewportBanner(false);
    el('btn-animate').disabled = !selectedAsset?.urls.rigged_glb;
  }
};

function showClips(bar, clips) {
  bar.replaceChildren();
  bar.classList.remove('hidden');
  if (!clips?.length) {
    bar.textContent = "Gerçek animasyon için soldan 'Animasyon Göm (Bake GLB)' butonuna bas";
    return;
  }
  const buttons = ['Rest / Bind', ...clips].map((label, i) => {
    const btn = addText(bar, 'button', 'shrink-0 rounded px-2.5 py-1 hover:bg-slate-700', label);
    btn.classList.toggle('bg-sky-600', i === 0);
    btn.onclick = () => {
      viewer.setAnimation(i - 1);
      buttons.forEach(b => b.classList.toggle('bg-sky-600', b === btn));
    };
    return btn;
  });
}

async function selectAsset(asset, version = asset.urls.animated_glb ? 'animated_glb' : asset.urls.rigged_glb ? 'rigged_glb' : 'glb') {
  const picker = el('glb-version');
  for (const opt of picker.options || []) opt.disabled = !asset.urls[opt.value];
  picker.value = version;
  picker.disabled = !asset.urls.animated_glb && (!asset.urls.rigged_glb || asset.urls.rigged_glb === asset.urls.glb);
  el('btn-animate').disabled = !asset.urls.rigged_glb;
  el('anim-bar').classList.add('hidden');
  el('btn-delete').disabled = false;
  el('btn-optimize').disabled = version === 'animated_glb';
  selectedAsset = asset;
  el('qa-score-badge').textContent = '';
  el('qa-score-badge').classList.add('hidden');
  el('qa-metrics').classList.add('hidden');
  el('btn-rig').disabled = false;

  const glbUrl = asset.urls[version];
  el('hud-name').textContent = `${asset.name}${version === 'animated_glb' ? ' (Animated)' : version === 'rigged_glb' ? ' (Rigged)' : ''}`;
  const dl = el('btn-download-glb');
  dl.href = glbUrl;
  dl.classList.remove('hidden');

  const stats = await viewer.loadGLB(glbUrl).catch(err => appendLog('GLB açılamadı · ' + err.message));
  if (!stats || selectedAsset !== asset) return;
  el('hud-tris').textContent = `${stats.triangles.toLocaleString()} üçgen`;

  const bonesHud = el('hud-bones');
  const animBar = el('anim-bar');
  if (stats.boneCount > 0) {
    bonesHud.textContent = `${stats.boneCount} kemik`;
    bonesHud.classList.remove('hidden');
  } else {
    bonesHud.classList.add('hidden');
  }
  if (stats.boneCount || stats.clips?.length) showClips(animBar, stats.clips);

  // Update QA diagnostics panel
  el('qa-placeholder').classList.add('hidden');
  const score = asset.qa?.score_100;
  const badge = el('qa-score-badge');
  if (score != null) {
    badge.textContent = `IoU ${score}%`;
    badge.className =
      score >= 80
        ? 'text-[11px] font-semibold px-2 py-0.5 rounded bg-emerald-950 text-emerald-300'
        : 'text-[11px] font-semibold px-2 py-0.5 rounded bg-amber-950 text-amber-300';
  }
  for (const [imgId, urlKey] of [
    ['img-preflight', 'preflight'],
    ['img-heatmap', 'heatmap'],
    ['img-review', 'review'],
  ]) {
    const img = el(imgId);
    if (asset.urls[urlKey]) {
      img.src = asset.urls[urlKey];
      img.classList.remove('hidden');
    } else {
      img.classList.add('hidden');
    }
  }
  el('heatmap-legend').classList.toggle('hidden', !asset.urls.heatmap);
  el('review-legend').classList.toggle('hidden', !asset.urls.review);
  switchQaTab(asset.urls.heatmap ? 'heatmap' : 'review');
  const ul = el('qa-warnings');
  ul.innerHTML = '';
  for (const w of [...(asset.preflight?.warnings || []), ...(asset.qa?.warnings || [])]) {
    const li = document.createElement('li');
    li.textContent = w;
    ul.appendChild(li);
  }
}

el('glb-version').onchange = e => selectAsset(selectedAsset, e.target.value);

el('btn-optimize').onclick = async () => {
  if (!selectedAsset) return;
  const fd = new FormData();
  fd.append('asset_id', selectedAsset.asset_id);
  fd.append('rigged', el('glb-version').value === 'rigged_glb');
  el('btn-optimize').disabled = true;
  setStatusPill('Optimize ediliyor', 'running');
  try {
    const res = await fetch('/api/optimize', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail);
    await refreshGallery(data.asset_id);
    appendLog(data.name + ' kaydedildi. Silinen adacık sayısı · ' + data.settings.removed_islands);
    setStatusPill('Hazır', 'done');
  } catch (err) {
    appendLog(err.message);
    setStatusPill('Hata', 'error');
  } finally {
    el('btn-optimize').disabled = !selectedAsset;
  }
};

el('btn-delete').onclick = async () => {
  const asset = selectedAsset;
  if (!asset || !confirm(asset.name + ' ve tüm sürümleri kalıcı olarak silinsin mi?')) return;
  try {
    const res = await fetch('/api/assets/' + encodeURIComponent(asset.asset_id), { method: 'DELETE' });
    if (!res.ok) throw new Error((await res.json()).detail);
    if (selectedAsset?.asset_id === asset.asset_id) {
      selectedAsset = null;
      viewer.clear();
      for (const id of ['btn-delete', 'btn-animate', 'btn-rig', 'btn-optimize', 'glb-version']) el(id).disabled = true;
      for (const id of ['btn-download-glb', 'hud-bones', 'anim-bar', 'qa-score-badge', 'qa-metrics',
        'img-review', 'img-heatmap', 'img-preflight', 'review-legend', 'heatmap-legend']) el(id).classList.add('hidden');
      el('qa-placeholder').classList.remove('hidden');
      el('qa-warnings').replaceChildren();
      el('hud-name').textContent = 'Model seçilmedi';
      el('hud-tris').textContent = '0 üçgen';
      el('glb-version').value = 'glb';
    }
    await refreshGallery();
  } catch (err) {
    appendLog(err.message);
  }
};

async function refreshGallery(autoSelectId = null) {
  const res = await fetch('/api/assets');
  const data = await res.json();
  const list = el('gallery-list');
  list.innerHTML = '';

  if (!data.assets.length) {
    list.innerHTML = '<p class="text-xs text-slate-500">Henüz kayıtlı model yok.</p>';
    return;
  }

  for (const asset of data.assets) {
    const card = document.createElement('button');
    card.className =
      'w-full text-left p-2.5 rounded-lg bg-slate-950 hover:bg-slate-800/80 border border-slate-800 flex items-center justify-between gap-2 transition';
    const isRigged = Boolean(asset.urls.rigged_glb);
    const info = addText(card, 'div', 'min-w-0');
    addText(info, 'div', 'text-xs font-semibold text-slate-100 truncate', asset.name);
    addText(info, 'div', 'text-[10px] text-slate-400',
      asset.engine + ' · ' + (asset.glb_info?.triangles ?? '?') + ' △');
    const tags = addText(card, 'div', 'flex flex-col items-end gap-1 shrink-0');
    if (asset.batch_id) addText(info, 'div', 'text-[10px] text-sky-300', 'Seed ' + asset.settings.seed);
    if (asset.is_best) addText(tags, 'span', 'text-[10px] text-amber-300', '★ En iyi');
    if (isRigged) addText(tags, 'span', 'text-[10px] px-1.5 rounded bg-emerald-950 text-emerald-300', 'RIG');
    if (asset.qa?.score_100 != null) addText(tags, 'span', 'text-[10px] text-sky-400',
      'QA ' + asset.qa.score_100 + '%');
    card.addEventListener('click', () => selectAsset(asset));
    list.appendChild(card);

    if (autoSelectId && asset.asset_id === autoSelectId) {
      await selectAsset(asset);
    }
  }
}

// Viewport toggles
el('tog-wire').addEventListener('click', (e) => {
  const on = !viewer.wireframe;
  viewer.setWireframe(on);
  e.target.classList.toggle('bg-sky-600/80', on);
  e.target.classList.toggle('text-white', on);
});
el('tog-skel').addEventListener('click', (e) => {
  const on = !viewer.showSkeleton;
  viewer.setSkeletonVisible(on);
  e.target.classList.toggle('bg-emerald-600/80', on);
  e.target.classList.toggle('text-white', on);
});
el('tog-grid').addEventListener('click', (e) => {
  const on = !viewer.grid.visible;
  viewer.setGridVisible(on);
  e.target.classList.toggle('bg-sky-600/80', on);
  e.target.classList.toggle('text-white', on);
});

el('btn-preflight').addEventListener('click', runPreflight);
el('btn-generate').addEventListener('click', runGenerate);
el('btn-rig').addEventListener('click', runRig);
el('btn-refresh').addEventListener('click', () => refreshGallery());

async function uploadExistingGLB(file) {
  if (!file) return;
  if (!file.name.toLowerCase().endsWith('.glb')) {
    alert('Lütfen .glb uzantılı bir 3D model seç.');
    return;
  }
  const fd = new FormData();
  fd.append('file', file);
  setStatusPill('GLB Yükleniyor', 'running');
  appendLog(`Hazır GLB yükleniyor: ${file.name}...`);
  try {
    const res = await fetch('/api/upload_glb', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'GLB yüklenemedi');
    appendLog(`Yüklendi: ${data.name} (${data.glb_info.triangles} üçgen). Artık iskeletlendirebilirsin.`);
    setStatusPill('Hazır', 'done');
    await refreshGallery(data.asset_id);
  } catch (err) {
    appendLog(`HATA: ${err.message}`);
    setStatusPill('Hata', 'error');
  }
}

const glbInput = el('file-glb-upload');
const glbZone = el('glb-drop-zone');
glbInput.addEventListener('change', (e) => uploadExistingGLB(e.target.files[0]));
glbZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  glbZone.classList.add('border-sky-400');
});
glbZone.addEventListener('dragleave', () => glbZone.classList.remove('border-sky-400'));
glbZone.addEventListener('drop', (e) => {
  e.preventDefault();
  glbZone.classList.remove('border-sky-400');
  if (e.dataTransfer.files.length) uploadExistingGLB(e.dataTransfer.files[0]);
});

// Lightbox zoom for OpenCV diagnostic images
const lightbox = el('lightbox');
const lightboxImg = el('lightbox-img');
const lightboxTitle = el('lightbox-title');
for (const [id, title] of [
  ['img-preflight', 'OpenCV Pre-Flight: Üst = Önce (Ham), Alt = Sonra (Hizalı Cetvel)'],
  ['img-heatmap', 'OpenCV Auto-QA Fark Isı Haritası (Yeşil: Eşleşti, Kırmızı: Taşma, Mavi: Eksik)'],
  ['img-review', '12 Açılı Geometri & Y-Kesit İncelemesi'],
]) {
  el(id).addEventListener('click', () => {
    lightboxImg.src = el(id).src;
    lightboxTitle.textContent = title;
    lightbox.classList.remove('hidden');
  });
}
lightbox.addEventListener('click', () => lightbox.classList.add('hidden'));

async function watchModel() {
  const bar = el('model-status');
  let delay = 2500;
  try {
    const response = await fetch('/api/model-status', { cache: 'no-store' });
    if (!response.ok) throw new Error(response.status);
    const data = await response.json();
    const name = data.engine === 'pixal3d' ? 'Pixal3D' : 'Pixal3D MV';
    const failed = data.preload === 'error' && !data.engine;
    const loading = ['queued', 'running'].includes(data.preload) || data.engine;
    bar.classList.toggle('hidden', !loading && !failed);
    bar.classList.toggle('text-amber-300', failed);
    bar.classList.toggle('text-sky-300', !failed);
    bar.textContent = failed ? 'Ön yükleme başarısız. Üretimde tekrar denenecek. ' + data.error
      : data.ready ? name + ' · Bellekte hazır'
      : name + ' · ' + (data.detail || 'Ön yükleme bekliyor');
    bar.title = [bar.textContent, ...(data.timings || [])].join('\n');
    if (data.ready || !loading) delay = 8000;
  } catch {
    bar.classList.add('hidden');
    delay = 8000;
  }
  setTimeout(watchModel, delay);
}

fetchStatus();
refreshGallery();
