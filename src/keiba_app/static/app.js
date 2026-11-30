'use strict';

const view = document.getElementById('view');
const jobBox = document.getElementById('job');

// ---------------------------------------------------------------- helpers
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const pct = (p, digits = 1) => (p == null ? '–' : (p * 100).toFixed(digits) + '%');
const num = (v, digits = 2) => (v == null ? '–' : Number(v).toFixed(digits));
const regionName = (r) => (r === 'central' ? '中央' : '地方');
const store = {
  get(key, fallback) { try { return localStorage.getItem(key) ?? fallback; } catch (e) { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch (e) { /* storage unavailable */ } },
};

async function api(path, body) {
  const options = body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)};
  const response = await fetch('/api/' + path, options);
  const data = await response.json().catch(() => ({error: '応答を読めません。'}));
  if (!response.ok) throw new Error(data.error || `エラー（${response.status}）`);
  return data;
}

function todayJst() {
  const now = new Date(Date.now() + 9 * 3600 * 1000);
  return now.toISOString().slice(0, 10);
}

function dateLabel(day) {
  const week = '日月火水木金土'[new Date(day + 'T12:00:00Z').getUTCDay()];
  const year = day.slice(0, 4) === todayJst().slice(0, 4) ? '' : `${day.slice(0, 4)}年`;
  return `${year}${Number(day.slice(5, 7))}月${Number(day.slice(8, 10))}日（${week}）`;
}

function timeLabel(iso) {
  if (!iso) return '';
  return `${Number(iso.slice(5, 7))}/${Number(iso.slice(8, 10))} ${iso.slice(11, 16)}`;
}

function surfaceName(surface) {
  return ({'芝': '芝', 'ダ': 'ダート'})[surface] || surface || '';
}

// ---------------------------------------------------------------- sortable tables
// Every table with a header sorts by a column when its header is clicked (again: the other direction). A cell's
// data-value is used when present; otherwise the number at the start of its text (%, 円, 倍, + and commas allowed),
// else the text itself. Empty cells and "–" go last in both directions. A table with data-sort-key keeps its order
// when the page is drawn again. The race card (table.card) sorts its runners itself.
function compareValues(a, b, dir) {
  const missing = (v) => v == null || v === '' || (typeof v === 'number' && !Number.isFinite(v));
  if (missing(a) || missing(b)) return missing(a) - missing(b);
  if (typeof a === 'number' && typeof b === 'number') return (a - b) * dir;
  return String(a).localeCompare(String(b), 'ja', {numeric: true}) * dir;
}

function cellValue(cell) {
  if (!cell) return null;
  if (cell.dataset.value !== undefined) {
    if (cell.dataset.value === '') return null;
    const n = Number(cell.dataset.value);
    return Number.isFinite(n) ? n : cell.dataset.value;
  }
  const text = cell.textContent.trim();
  if (!text || text === '–' || text === '-') return null;
  const match = text.replace(/,/g, '').match(/^[+＋]?(-?\d+(?:\.\d+)?)/);
  return match ? Number(match[1]) : text;
}

const tableSorts = new Map();  // data-sort-key -> {column, dir}

function sortTable(table, column, dir) {
  const body = table.tBodies[0];
  if (!body) return;
  const rows = [...body.rows];
  rows.forEach((row, index) => { if (row.dataset.order === undefined) row.dataset.order = index; });
  rows.sort((a, b) => compareValues(cellValue(a.cells[column]), cellValue(b.cells[column]), dir)
    || a.dataset.order - b.dataset.order);
  rows.forEach((row) => body.appendChild(row));
  [...table.tHead.rows[0].cells].forEach((th, index) => {
    if (th.classList.contains('sortable')) th.setAttribute('aria-sort', index === column ? (dir > 0 ? 'ascending' : 'descending') : 'none');
  });
  if (table.dataset.sortKey) tableSorts.set(table.dataset.sortKey, {column, dir});
}

function prepareTables(root) {
  root.querySelectorAll('table:not(.card)').forEach((table) => {
    if (!table.tHead || !table.tBodies[0] || table.dataset.sortReady) return;
    table.dataset.sortReady = '1';
    [...table.tHead.rows[0].cells].forEach((th) => {
      if (th.textContent.trim()) { th.classList.add('sortable'); th.setAttribute('aria-sort', 'none'); }
    });
    const saved = table.dataset.sortKey && tableSorts.get(table.dataset.sortKey);
    if (saved) sortTable(table, saved.column, saved.dir);
  });
}

document.addEventListener('click', (event) => {
  const th = event.target.closest('thead th.sortable');
  const table = th?.closest('table');
  if (!th || !table || table.classList.contains('card')) return;
  const column = th.cellIndex;
  const current = th.getAttribute('aria-sort');
  // numbers start from the largest, text from the start of the order
  const first = [...table.tBodies[0].rows].map((row) => cellValue(row.cells[column])).find((v) => v != null);
  const dir = current === 'descending' ? 1 : current === 'ascending' ? -1 : (typeof first === 'number' ? -1 : 1);
  sortTable(table, column, dir);
});

new MutationObserver(() => prepareTables(view)).observe(view, {childList: true, subtree: true});

// ---------------------------------------------------------------- jobs
const watched = new Map();

function watch(job, onDone) {
  watched.set(job.id, onDone);
  showJob(job);
  poll();
}

let polling = null;
async function poll() {
  if (polling) return;
  polling = setInterval(async () => {
    if (!watched.size) { clearInterval(polling); polling = null; return; }
    for (const [id, onDone] of [...watched]) {
      try {
        const job = await api('job?id=' + id);
        showJob(job);
        if (job.status === 'done' || job.status === 'error') {
          watched.delete(id);
          if (job.status === 'done') { setTimeout(() => { if (!watched.size) jobBox.hidden = true; }, 2500); }
          onDone && onDone(job);
        }
      } catch (e) { watched.delete(id); }
    }
  }, 1500);
}

function showJob(job) {
  jobBox.hidden = false;
  jobBox.classList.toggle('error', job.status === 'error');
  jobBox.textContent = job.status === 'error' ? `${job.label}：${job.error}` : `${job.label}：${job.message}`;
  jobBox.title = jobBox.textContent;
}

// ---------------------------------------------------------------- router
async function route() {
  const parts = location.hash.replace(/^#\/?/, '').split('/');
  const page = parts[0] || 'day';
  document.querySelectorAll('[data-nav]').forEach((a) => a.classList.toggle('active', a.dataset.nav === (page === 'race' ? 'day' : page)));
  try {
    if (page === 'race') await raceView(parts[1], parts[2]);
    else if (page === 'records') await recordsView();
    else if (page === 'status') await statusView();
    else if (page === 'funds') await fundsView();
    else if (page === 'jobs') await jobsView();
    else await dayView(parts[1] || store.get('day', todayJst()));
  } catch (error) {
    view.innerHTML = `<p class="error-text">${esc(error.message)}</p>`;
  }
}
window.addEventListener('hashchange', () => { window.scrollTo(0, 0); route(); });

// ---------------------------------------------------------------- live refresh
// The page polls a small change token; when predictions, results, day lists, runs or jobs change
// (from this device, another device or the nightly task) the current page is redrawn in place.
let changeToken = null;
let refreshing = false;
async function checkChanges() {
  if (document.visibilityState !== 'visible' || refreshing) return;
  try {
    const {token} = await api('changes');
    if (changeToken !== null && token !== changeToken && !document.querySelector('select:focus, input:focus')) {
      refreshing = true;
      dayCache.clear();
      betsCache.clear();
      const y = window.scrollY;
      await route();
      window.scrollTo(0, y);
      refreshing = false;
    }
    changeToken = token;
    updateJobBadge();
  } catch (e) { refreshing = false; /* server restarting; try again next time */ }
}

// Top bar: how many jobs (from any device) and whether the nightly update is running.
let badgeBusy = false;
async function updateJobBadge() {
  if (watched.size || badgeBusy) return;  // a watched job shows its own progress
  badgeBusy = true;
  try {
    const data = await api('jobs');
    const active = data.jobs.filter((job) => job.status === 'queued' || job.status === 'running');
    const parts = [];
    if (active.length) parts.push(`処理中 ${active.length}件`);
    if (data.nightly) parts.push(`毎晩の更新：${data.nightly.step || '実行中'}${progressText(data.nightly)}`);
    jobBox.classList.remove('error');
    jobBox.hidden = !parts.length;
    jobBox.textContent = parts.join('　');
    jobBox.title = jobBox.textContent;
    if (location.hash.startsWith('#/jobs')) renderJobs(data);
  } catch (e) { /* ignore */ } finally { badgeBusy = false; }
}

function progressText(n) {
  if (!n || n.done == null) return '';
  return n.total ? `（${n.done.toLocaleString()} / ${n.total.toLocaleString()}${n.unit}）` : `（${n.done.toLocaleString()}${n.unit}取得）`;
}

// ---------------------------------------------------------------- jobs
const JOB_STATUS = {queued: '待ち', running: '実行中', done: '完了', error: 'エラー'};

async function jobsView() {
  view.innerHTML = '<h1>処理</h1><p class="muted">読み込み中…</p>';
  renderJobs(await api('jobs'));
}

function renderJobs(data) {
  if (!location.hash.startsWith('#/jobs')) return;
  const n = data.nightly;
  const active = data.jobs.filter((job) => job.status === 'queued' || job.status === 'running')
    .sort((a, b) => (a.status === 'running' ? 0 : a.position) - (b.status === 'running' ? 0 : b.position));
  const recent = data.jobs.filter((job) => job.status === 'done' || job.status === 'error').slice(0, 15);
  const link = (job) => (job.race_id && job.region ? `<a href="#/race/${job.region}/${job.race_id}">開く</a>` : '');
  const row = (job) => `<tr class="job-${job.status}">
      <td><span class="job-status">${JOB_STATUS[job.status] || job.status}${job.position ? ` ${job.position}番目` : ''}</span>${job.lane === 'long' ? '<div class="small muted">日単位</div>' : ''}</td>
      <td>${esc(job.label)}<div class="small muted">${esc(job.status === 'error' ? job.error : job.message)}</div></td>
      <td class="num small muted">${timeLabel(job.created_at).slice(-5)}${job.finished_at ? `<br>〜${timeLabel(job.finished_at).slice(-5)}` : ''}</td>
      <td class="num">${link(job)}</td></tr>`;
  view.innerHTML = `
    <h1>処理</h1>
    <h2>毎晩の更新</h2>
    ${n ? `<div class="kv"><dt>今の段階</dt><dd><b>${esc(n.step || '実行中')}</b> ${progressText(n)}</dd>
        <dt>最後の動き</dt><dd class="small">${esc(n.last_line || '')}</dd></div>
      <p class="small muted">毎晩の更新が動いている間は、netkeibaへの取得を順番に行うため、下の「最新の出馬表で予想」や「オッズを取得」も遅くなります。</p>`
      : '<p class="muted">動いていません。</p>'}
    <h2>このアプリの処理 ${active.length ? `<span class="small muted">${active.length}件</span>` : ''}</h2>
    ${active.length ? `<div class="list-wrap"><table class="list jobs">${active.map(row).join('')}</table></div>`
      : '<p class="muted">処理中・順番待ちはありません。</p>'}
    <p class="small muted">1レースの処理（オッズの取得が最優先、次に予想）と、日単位の長い処理は別々の列で進みます。netkeibaへの取得も、画面で待っている取得を毎晩の更新より先に通します。</p>
    ${recent.length ? `<h2>最近終わった処理</h2><div class="list-wrap"><table class="list jobs">${recent.map(row).join('')}</table></div>` : ''}`;
}
setInterval(() => { if (location.hash.startsWith('#/jobs') && document.visibilityState === 'visible') updateJobBadge(); }, 5000);
checkChanges();
setInterval(checkChanges, 5000);
document.addEventListener('visibilitychange', checkChanges);

// ---------------------------------------------------------------- day
async function dayView(day) {
  store.set('day', day);
  const data = await api('day?date=' + day);
  let region = store.get('region', 'central');
  const draw = () => {
    const races = data.races.filter((race) => race.region === region);
    const venues = new Map();
    races.forEach((race) => {
      if (!venues.has(race.course)) venues.set(race.course, []);
      venues.get(race.course).push(race);
    });
    const counts = {central: 0, local: 0};
    data.races.forEach((race) => { counts[race.region] += 1; });
    view.innerHTML = `
      <div class="datebar">
        <span class="date-title">${dateLabel(day)}</span>
        <a href="#/day/${data.previous}"><button type="button">前日</button></a>
        <input type="date" id="pick" value="${day}" aria-label="日付">
        <a href="#/day/${data.next}"><button type="button">翌日</button></a>
        <a href="#/day/${todayJst()}"><button type="button">今日</button></a>
      </div>
      <div class="row">
        <div class="segments" role="group" aria-label="中央・地方">
          <button type="button" data-region="central" aria-pressed="${region === 'central'}">中央 ${counts.central || ''}</button>
          <button type="button" data-region="local" aria-pressed="${region === 'local'}">地方 ${counts.local || ''}</button>
        </div>
        <span class="spacer"></span>
        <button type="button" id="discover">レース一覧を取得</button>
        <button type="button" id="all" class="primary" ${data.races.length ? '' : 'disabled'}>この日の全レースを予想</button>
      </div>
      ${races.length ? `<div class="venues">${[...venues].map(([course, list]) => `
        <section class="venue"><h3>${esc(course)}</h3><ol>${list.map((race) => `
          <li class="${race.supported ? '' : 'unsupported'}" data-day="${day}" data-start="${esc(race.start_time || '')}"><a href="#/race/${race.region}/${race.race_id}">
            <span class="rno">${race.race_number}R</span>
            <span class="time">${esc(race.start_time || '')}<span class="until"></span></span>
            <span class="name">${esc(race.race_name || (race.supported ? '' : '対象外'))}</span>
            <span class="mark">${race.confidence ? `<span class="conf-mini conf-${race.confidence.tier}" title="本命の自信度">${race.confidence.tier}</span>${race.confidence.overall ? `<span class="conf-mini whole conf-${race.confidence.overall}" title="予想全体の自信度">${race.confidence.overall}</span>` : ''}` : race.predictions ? '予想済' : ''}</span>
          </a></li>`).join('')}</ol></section>`).join('')}</div>`
        : `<p class="empty">${data.races.length ? `この日の${regionName(region)}のレースはありません。` : 'この日のレースはまだ取得していません。「レース一覧を取得」を押すと、netkeibaの日別一覧から取得します。'}</p>`}
      ${confidentPanel(races)}`;
    markStarts();
    view.querySelector('#pick').addEventListener('change', (event) => { location.hash = '#/day/' + event.target.value; });
    view.querySelectorAll('[data-region]').forEach((button) => button.addEventListener('click', () => {
      region = button.dataset.region; store.set('region', region); draw();
    }));
    view.querySelector('#discover').addEventListener('click', async (event) => {
      event.target.disabled = true;
      try {
        watch(await api('day/discover', {date: day}), (job) => {
          route();
          if (job.status === 'done') {
            const c = job.result.counts;
            const errors = job.result.errors || {};
            const failed = Object.entries(errors).map(([region, text]) => `${region === 'central' ? '中央' : '地方'}：${text}`).join(' / ');
            showJob({status: 'done', label: 'レース一覧', message: `中央${c.central}レース・地方${c.local}レースを取得しました${failed ? `（読めなかった一覧：${failed}）` : ''}`});
          }
        });
      } catch (e) { alertJob(e); event.target.disabled = false; }
    });
    view.querySelector('#all').addEventListener('click', async (event) => {
      event.target.disabled = true;
      try { watch(await api('day/predict', {date: day}), () => route()); } catch (e) { alertJob(e); event.target.disabled = false; }
    });
  };
  draw();
}

// Today's race list: finished races fade, the next race of each course is highlighted with the minutes left.
function markStarts() {
  const now = Date.now();
  view.querySelectorAll('.venue').forEach((venue) => {
    let next = null;
    venue.querySelectorAll('li[data-start]').forEach((li) => {
      li.classList.remove('done', 'next', 'soon');
      li.querySelector('.until').textContent = '';
      const start = li.dataset.start && Date.parse(`${li.dataset.day}T${li.dataset.start}:00+09:00`);
      if (!start) return;
      if (start <= now) { li.classList.add('done'); return; }
      if (!next) {
        next = li;
        const minutes = Math.ceil((start - now) / 60000);
        if (minutes <= 180) {
          li.classList.add('next');
          if (minutes <= 15) li.classList.add('soon');
          li.querySelector('.until').textContent = minutes >= 60 ? `あと${Math.floor(minutes / 60)}時間${minutes % 60}分` : `あと${minutes}分`;
        }
      }
    });
  });
}
setInterval(() => { if (view.querySelector('.venue li[data-start]')) markStarts(); }, 30000);

// Predicted races of the shown region with confidence A, most likely pick first.
function confidentPanel(races) {
  const predicted = races.filter((race) => race.confidence);
  if (!predicted.length) return '';
  const top = predicted.filter((race) => race.confidence.tier === 'A')
    .sort((a, b) => b.confidence.value - a.confidence.value);
  return `<section class="confident">
      <h2>本命の自信度が高いレース <span class="small muted">予想済み${predicted.length}レース中 A ${top.length}レース</span></h2>
      ${top.length ? `<ol>${top.map((race) => `<li><a href="#/race/${race.region}/${race.race_id}">
          <span class="tiers"><span class="conf-mini conf-A" title="本命の自信度">A</span>${race.confidence.overall ? `<span class="conf-mini whole conf-${race.confidence.overall}" title="予想全体の自信度">${race.confidence.overall}</span>` : ''}</span>
          <span class="where">${esc(race.course)} ${race.race_number}R</span>
          <span class="time">${esc(race.start_time || '')}</span>
          <span class="name">${esc(race.race_name || '')}</span>
          <span class="score small muted">本命勝率 ${pct(race.confidence.value, 0)}</span></a></li>`).join('')}</ol>`
        : '<p class="muted small">自信度Aのレースはありません。</p>'}
      <p class="small muted">左が本命の自信度、枠付きが予想全体の自信度です。自信度は予想済みのレースだけに付きます。全レースに付けるには「この日の全レースを予想」を押してください。</p>
    </section>`;
}

function alertJob(error) {
  showJob({status: 'error', label: '操作', error: error.message});
}

// ---------------------------------------------------------------- race
const raceState = {sort: 'number', dir: 1, open: new Set(), selectedId: null};
// Values the race card sorts by; null goes last in either direction.
const CARD_SORT = {
  frame: (r) => r.frame, number: (r) => r.horse_number, name: (r) => r.horse_name || r.horse_id,
  jockey: (r) => r.jockey_name, weight: (r) => r.weight_kg, odds: (r, odds) => odds?.win[r.horse_number],
  place: (r, odds) => { const v = odds?.place[r.horse_number]; return Array.isArray(v) ? v[0] : v; },
  win: (r) => r.win_probability, top3: (r) => r.top3_probability, expected: (r) => r.expected_rank,
  finish: (r) => (r.result?.finish_status === 'finished' ? r.result.finish_position : r.result ? 99 : null),
};
// Descending first for probabilities, ascending for numbers, names and odds.
const CARD_DESC_FIRST = new Set(['win', 'top3']);

// Race lists of a day, shared by the race pages (cleared whenever the live-refresh token changes).
const dayCache = new Map();
async function dayRaces(day) {
  if (!day) return [];
  const cached = dayCache.get(day);
  if (cached && Date.now() - cached.at < 60000) return cached.races;
  const data = await api('day?date=' + day);
  dayCache.set(day, {at: Date.now(), races: data.races});
  return data.races;
}

const raceHref = (race) => `#/race/${race.region}/${race.race_id}`;

// Previous / next race at the same course, every race number there, and the day's other courses.
function raceNav(races, raceId, currentNumber) {
  const current = races.find((race) => race.race_id === raceId);
  if (!current) return {html: '', previous: null, next: null};
  const venues = new Map();
  races.forEach((race) => {
    const key = `${race.region}|${race.course}`;
    if (!venues.has(key)) venues.set(key, {region: race.region, course: race.course, races: []});
    venues.get(key).races.push(race);
  });
  venues.forEach((venue) => venue.races.sort((a, b) => a.race_number - b.race_number));
  const here = venues.get(`${current.region}|${current.course}`).races;
  const index = here.findIndex((race) => race.race_id === raceId);
  const previous = here[index - 1] || null;
  const next = here[index + 1] || null;
  const step = (race, label, rel) => (race
    ? `<a class="navbtn" rel="${rel}" href="${raceHref(race)}">${label}</a>`
    : `<span class="navbtn" aria-disabled="true">${label}</span>`);
  const numbers = here.map((race) => `<a href="${raceHref(race)}" class="${race.supported ? '' : 'unsupported'}"
      ${race.race_id === raceId ? 'aria-current="page"' : ''} title="${esc(race.race_name || '')}">${race.race_number}R</a>`).join('');
  const target = (venue) => {
    const list = venue.races;
    return list.find((race) => race.race_number === currentNumber)
      || [...list].reverse().find((race) => race.race_number < currentNumber) || list[0];
  };
  const group = (region) => {
    const list = [...venues.values()].filter((venue) => venue.region === region);
    if (!list.length) return '';
    return `<div class="chips"><span class="chips-label">${regionName(region)}</span>${list.map((venue) => {
      const active = venue.region === current.region && venue.course === current.course;
      return `<a href="${raceHref(target(venue))}" ${active ? 'aria-current="true"' : ''}>${esc(venue.course)}</a>`;
    }).join('')}</div>`;
  };
  const html = `<nav class="racenav" aria-label="ほかのレースへ">
      <div class="racenav-step">
        ${step(previous, '‹ 前のレース', 'prev')}
        <div class="rnos">${numbers}</div>
        ${step(next, '次のレース ›', 'next')}
      </div>
      <div class="racenav-venues">${group('central')}${group('local')}</div>
    </nav>`;
  return {html, previous, next};
}

// ← / → move to the previous / next race while a race page is open.
document.addEventListener('keydown', (event) => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  if (!location.hash.startsWith('#/race/') || event.target.closest('input, select, textarea')) return;
  const link = view.querySelector(`.racenav a[rel="${event.key === 'ArrowLeft' ? 'prev' : event.key === 'ArrowRight' ? 'next' : ''}"]`);
  if (link) { event.preventDefault(); location.hash = link.getAttribute('href'); }
});

async function raceView(region, raceId) {
  const data = await api(`race?region=${region}&race_id=${raceId}`);
  const race = data.race;
  if (raceState.raceId !== raceId) { raceState.raceId = raceId; raceState.open = new Set(); raceState.selectedId = null; }
  const predictions = data.predictions;
  const prediction = predictions.find((p) => p.id === raceState.selectedId) || predictions[0] || null;
  const surface = race.race_surface || prediction?.surface || '';
  const course = race.race_course || prediction?.course || '';
  const number = race.race_number || prediction?.race_number || Number(raceId.slice(-2));
  const day = race.race_date || prediction?.race_date || '';
  let nav = {html: ''};
  try { nav = raceNav(await dayRaces(day), raceId, Number(number)); } catch (e) { /* the race page works without it */ }
  const facts = [surface && race.race_distance_m ? `${surfaceName(surface)}${race.race_distance_m}m` : '',
    race.race_track_condition ? `馬場 ${race.race_track_condition}` : '',
    race.race_weather ? `天候 ${race.race_weather}` : '',
    race.race_start_time ? `${race.race_start_time}発走` : '',
    race.race_declared_field_size ? `${race.race_declared_field_size}頭` : ''].filter(Boolean).join('　');
  const runners = mergeRunners(data.card, prediction, data.results);
  const yMax = Math.max(0.05, ...runners.flatMap((r) => r.distribution || []));
  const notices = [];
  if (prediction) {
    if (prediction.timing === 'after') notices.push('発走後に作った予想です。記録の集計には含めません。');
    if (prediction.history_through && day && prediction.history_through < shiftDay(day, -1)) {
      notices.push(`この予想に使った成績は${dateLabel(prediction.history_through)}までです。それ以降の成績は入っていません。`);
    }
    if (region === 'local' && !prediction.bodyweight_known) notices.push('馬体重が発表される前の出馬表で予想しています。');
  }
  const leader = Math.max(...runners.map((r) => r.win_probability ?? 0));
  const hasResults = !!data.results;
  const odds = data.odds && Object.keys(data.odds.win || {}).length ? data.odds : null;
  const key = CARD_SORT[raceState.sort] ? raceState.sort : 'number';
  const sorted = [...runners].sort((a, b) => compareValues(CARD_SORT[key](a, odds), CARD_SORT[key](b, odds), raceState.dir)
    || a.horse_number - b.horse_number);
  const th = (sortKey, label, cls = '') => `<th class="${cls} sortable" data-sort="${sortKey}" aria-sort="${key === sortKey ? (raceState.dir > 0 ? 'ascending' : 'descending') : 'none'}">${label}</th>`;
  if (odds) {  // 人気 from the win odds (ties share a rank)
    const values = Object.values(odds.win).sort((a, b) => a - b);
    odds.rank = (number) => (odds.win[number] == null ? null : values.indexOf(odds.win[number]) + 1);
  }
  view.innerHTML = `
    <div class="band ${surface === 'ダ' ? 'dirt' : ''}">
      <div class="where"><a href="#/day/${day}">${day ? dateLabel(day) : ''}</a>　${esc(course)} ${number}R　${regionName(region)}</div>
      <h1>${esc(race.race_name || `${course}${number}R`)}<span id="confidence-badge"></span></h1>
      <div class="facts">${esc(facts)}</div>
    </div>
    ${nav.html}
    <div class="controls">
      <button type="button" class="primary" id="refresh">最新の出馬表で予想</button>
      <button type="button" id="saved">保存済みの出馬表で予想</button>
      <button type="button" id="card-odds">${odds ? 'オッズを更新' : 'オッズを取得'}</button>
      ${odds ? `<span class="small muted">オッズ ${timeLabel(odds.retrieved_at)}取得${odds.official_at ? `（${esc(odds.official_at.slice(11, 16))}時点）` : ''}</span>` : ''}
      <span class="spacer"></span>
      ${predictions.length ? `<label class="small muted">予想
        <select id="history">${predictions.map((p) => `<option value="${p.id}" ${p === prediction ? 'selected' : ''}>
          ${timeLabel(p.created_at)}${p.timing === 'after' ? '（発走後）' : ''}${p.origin === 'nightly' ? '（自動）' : ''}</option>`).join('')}</select></label>` : ''}
    </div>
    ${notices.map((text) => `<div class="notice">${esc(text)}</div>`).join('')}
    ${prediction ? '' : '<p class="muted">まだ予想していません。「最新の出馬表で予想」を押すと、出馬表を取得して予想します（1〜3分ほどかかります）。</p>'}
    ${runners.length ? `
    <div class="card-wrap"><table class="card">
      <thead><tr>
        ${th('frame', '枠', 'opt')}${th('number', '馬番', 'num')}${th('name', '馬名')}${th('jockey', '騎手・厩舎', 'opt')}${th('weight', '馬体重', 'num opt')}
        ${odds ? `${th('odds', '単勝', 'num')}${th('place', '複勝', 'num opt')}` : ''}
        ${th('win', '勝率', 'num')}${th('top3', '3着内', 'num')}${th('expected', '期待着順', 'num opt')}
        <th>着順の確率</th>${hasResults ? th('finish', '着順') : ''}
      </tr></thead>
      <tbody>${sorted.map((r) => runnerRow(r, yMax, leader, hasResults, odds)).join('')}</tbody>
    </table></div>
    ${prediction ? `<h2>着順ごとの確率</h2><div class="heat-wrap">${heatmap(runners)}</div>
    <p class="small muted">色が濃いほど確率が高い着順です。${hasResults ? '枠で囲んだマスが実際の着順です。' : ''}右端は競走中止など完走しない確率です。</p>` : ''}
    ${prediction ? '<section id="bets" class="bets"><h2>買い目の提案</h2><p class="muted small">計算中…</p></section>' : ''}
    ${prediction?.outcome?.status === 'scored' ? outcomeBox(prediction.outcome) : ''}
    ${prediction ? `<p class="small muted">モデル：${esc(prediction.model_train_end)}より前の成績で学習　作成：${timeLabel(prediction.created_at)}</p>` : ''}`
    : ''}`;
  if (prediction) loadBets(region, raceId, prediction);
  const strip = view.querySelector('.rnos');
  const chosen = strip?.querySelector('[aria-current]');
  if (chosen) {
    const center = () => {
      const box = strip.getBoundingClientRect(), item = chosen.getBoundingClientRect();
      strip.scrollLeft += item.left - box.left - (box.width - item.width) / 2;
    };
    requestAnimationFrame(center);
    document.fonts?.ready.then(() => requestAnimationFrame(center));  // the web font changes the widths
  }
  view.querySelector('#refresh').addEventListener('click', () => predict(region, raceId, true));
  view.querySelector('#saved').addEventListener('click', () => predict(region, raceId, false));
  view.querySelector('#card-odds').addEventListener('click', async (event) => {
    event.target.disabled = true;
    try {
      watch(await api('race/odds', {region, race_id: raceId}), () => { betsCache.clear(); if (location.hash.includes(raceId)) raceView(region, raceId); });
    } catch (e) { alertJob(e); event.target.disabled = false; }
  });
  view.querySelector('#history')?.addEventListener('change', (e) => { const id = Number(e.target.value); raceState.selectedId = id === predictions[0].id ? null : id; raceView(region, raceId); });
  view.querySelectorAll('table.card [data-sort]').forEach((th) => th.addEventListener('click', () => {
    const next = th.dataset.sort;
    raceState.dir = raceState.sort === next ? -raceState.dir : (CARD_DESC_FIRST.has(next) ? -1 : 1);
    raceState.sort = next;
    raceView(region, raceId);
  }));
  view.querySelectorAll('tr.runner').forEach((tr) => tr.addEventListener('click', () => {
    const id = tr.dataset.horse;
    raceState.open.has(id) ? raceState.open.delete(id) : raceState.open.add(id);
    raceView(region, raceId);
  }));
}

// ---------------------------------------------------------------- bets
const betsCache = new Map();
const betsSettings = {
  get minHit() { return Number(store.get('minHit', '0.2')); },
  get maxPoints() { return Number(store.get('maxPoints', '10')); },
  get budget() { return Number(store.get('budget', '1000')); },
  get bankroll() { return Number(store.get('bankroll', '50000')); },
};

// ---------------------------------------------------------------- users
// Who is using the page (Tailscale login, or this PC = administrator) and whose bankroll the bets use.
let meInfo = null;
async function getMe(force) {
  if (!force && meInfo && Date.now() - meInfo.at < 30000) return meInfo.data;
  const data = await api('me');
  meInfo = {at: Date.now(), data};
  return data;
}
function walletUser(me) {
  if (!me || !me.users.length) return null;
  if (me.admin) return me.users.find((u) => u.login === store.get('walletUser', '')) || me.users.find((u) => u.login === me.login) || me.users[0];
  return me.users.find((u) => u.login === me.login) || null;
}
const yen = (v) => (v == null ? '–' : `${Math.round(v).toLocaleString()}円`);
const signedYen = (v) => (v == null ? '–' : `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(Math.round(v)).toLocaleString()}円`);
const BET_NAMES = {win: '単勝', place: '複勝', bracket: '枠連', quinella: '馬連', wide: 'ワイド', exacta: '馬単', trio: '3連複', trifecta: '3連単'};

function ticketLabel(key) {
  return key.replace(/>/g, '→');
}

function oddsLabel(value) {
  if (value == null) return '–';
  if (Array.isArray(value)) return value[0] === value[1] ? value[0].toFixed(1) : `${value[0].toFixed(1)}–${value[1].toFixed(1)}`;
  return value >= 100 ? value.toFixed(0) : value.toFixed(1);
}

function confidenceBadge(c) {
  if (!c) return '';
  return `<span class="conf conf-${c.tier}" title="本命の勝率 ${pct(c.value)}">本命 ${c.tier}</span>${c.overall
    ? `<span class="conf whole conf-${c.overall.tier}" title="上位3着の並びの当てやすさ">全体 ${c.overall.tier}</span>` : ''}`;
}

function overallText(o) {
  if (!o) return '';
  const hits = (tier) => o.rates[tier].top3_hits.toFixed(1);
  return `<p class="conf-line"><span class="conf whole conf-${o.tier}">全体 ${o.tier}</span>
    予想全体の自信度です。1〜3着の並び方がどれだけ絞れているかで決めていて、本命以外の馬も含みます。
    2025年の検証では、3着内に来る確率の高い3頭のうち実際に3着内に来たのは、全体Aのレースで平均${hits('A')}頭、Bで${hits('B')}頭、Cで${hits('C')}頭でした。
    ${o.approximate ? '<span class="muted small">（古い予想のため、今のモデルの温度で近似しています）</span>' : ''}</p>`;
}

function confidenceText(c) {
  if (!c) return '';
  const e = c.expected;
  const rec = c.record[c.tier];
  const past = rec ? `この画面での記録では${rec.races}Rで勝率${pct(rec.pick_win_rate, 0)}・3着内率${pct(rec.pick_top3_rate, 0)}。`
    : '';
  return `<p class="conf-line">${confidenceBadge(c)} 本命 ${c.pick_horse_number}番（勝率${pct(c.pick_win_probability)}・3着内${pct(c.pick_top3_probability)}）。
    2025年の検証では、自信度${c.tier}のレースの本命は勝率${pct(e.pick_win_rate, 0)}・3着内率${pct(e.pick_top3_rate, 0)}。${past}
    <span class="muted small">（本命の勝率が${pct(c.thresholds[1], 0)}以上でA、${pct(c.thresholds[0], 0)}未満でC。
    当たりやすさの目安で、回収率が高いという意味ではありません）</span></p>`;
}

function ticketChip(t) {
  return `<span class="ticket">${esc(ticketLabel(t.key))}<b class="stake">${t.stake.toLocaleString()}円</b><small>${oddsLabel(t.odds)}倍<span class="detail"> · ${pct(t.probability)}</span></small></span>`;
}

function growthText(rate) {
  if (rate == null) return '–';
  return `${rate >= 0 ? '+' : ''}${(rate * 100).toFixed(rate * 100 >= 1 || rate * 100 <= -1 ? 1 : 2)}%`;
}

// Mixes of two or three bet types: any ticket that hits alone still covers the total.
function mixesTable(mixes, hasOdds, recordable) {
  if (!hasOdds) return '';
  if (!mixes.length) return '<h3 class="mix-title">組み合わせの提案</h3><p class="muted small">この条件で、当たっても損にならない組み合わせはありません。</p>';
  return `<h3 class="mix-title">組み合わせの提案</h3>
    <p class="small muted">券種をまたいで買う提案です。当たりやすい券種と、当たりにくいが配当の大きい券種も組み合わせます。どの買い目が1つだけ当たっても合計金額以上が戻る配分で、複数当たれば払戻は足し算になります。的中率は「どれかが当たる確率」で、資金の伸びの高い順です。</p>
    <div class="list-wrap"><table class="list bets-table mixes">
      <thead><tr><th>買い目（金額）</th><th class="num opt">合計</th><th class="num">的中率</th><th class="num" title="1レースあたりの資金の対数成長率">資金の伸び</th><th class="num opt">期待値</th><th class="num opt">的中時の払戻</th>${recordable ? '<th class="nosort"></th>' : ''}</tr></thead>
      <tbody>${mixes.map((m, index) => `<tr class="${m.growth > 0 ? 'good' : ''}">
        <td>${m.parts.map((part) => `<div class="mix-part"><span class="bet-name">${esc(part.name)}</span><div class="tickets">${part.tickets.map(ticketChip).join('')}</div></div>`).join('')}</td>
        <td class="num opt">${m.cost.toLocaleString()}円<div class="small muted">${m.points}点</div></td>
        <td class="num prob">${pct(m.hit_rate)}</td>
        <td class="num" data-value="${m.growth}">${growthText(m.growth_rate)}</td>
        <td class="num opt">${pct(m.expected_return, 0)}</td>
        <td class="num opt">${m.min_payout.toLocaleString()}〜${m.max_payout.toLocaleString()}円<div class="small muted">+${(m.min_payout - m.cost).toLocaleString()}円〜</div></td>
        ${recordable ? `<td><button type="button" class="record" data-kind="mix" data-index="${index}">買った</button></td>` : ''}
      </tr>`).join('')}</tbody></table></div>`;
}

async function loadBets(region, raceId, prediction) {
  let me = null;
  try { me = await getMe(); } catch (e) { /* proposals work without users */ }
  const holder = walletUser(me);
  const bankrollChoice = store.get('bankroll', holder ? 'wallet' : '50000') === 'wallet' && holder ? 'wallet' : String(betsSettings.bankroll || 50000);
  const linked = bankrollChoice === 'wallet';
  const blend = store.get('blend', '1') !== '0';
  const key = `${prediction.id}|${blend}|${betsSettings.minHit}|${betsSettings.maxPoints}|${betsSettings.budget}|${bankrollChoice}|${holder ? holder.login + ':' + holder.balance + ':' + holder.kelly_fraction : ''}`;
  let data = betsCache.get(key);
  const box = () => view.querySelector('#bets');
  const select = (id, values, current, label) => `<label class="small">${label}
    <select id="${id}">${values.map(([v, t]) => `<option value="${v}" ${String(v) === String(current) ? 'selected' : ''}>${t}</option>`).join('')}</select></label>`;
  const controls = (odds, partial) => `<div class="controls">
      ${select('min-hit', [[0.1, '10%以上'], [0.2, '20%以上'], [0.3, '30%以上'], [0.5, '50%以上']], betsSettings.minHit, '的中率')}
      ${select('max-points', [[3, '3点まで'], [5, '5点まで'], [10, '10点まで'], [20, '20点まで']], betsSettings.maxPoints, '点数')}
      ${select('budget', [[500, '500円'], [1000, '1,000円'], [2000, '2,000円'], [3000, '3,000円'], [5000, '5,000円'], [10000, '10,000円']], betsSettings.budget, '1レースの上限')}
      ${select('bankroll', [...(holder ? [['wallet', `${holder.name}さんの残高に連動`]] : []), [10000, '1万円'], [30000, '3万円'], [50000, '5万円'], [100000, '10万円'], [300000, '30万円'], [1000000, '100万円']], bankrollChoice, '資金')}
      <label class="small" title="モデルの確率と単勝オッズを、2025年の検証で最もよく当たった重みで合わせます"><input type="checkbox" id="blend" ${blend ? 'checked' : ''}> オッズと合わせる</label>
      <span class="spacer"></span>
      ${partial ? '<span class="small muted">地方の3連複・3連単は、予想してからオッズを取得すると、確率の高い軸3頭の分を取ります</span>' : ''}
      <button type="button" id="odds">${odds ? 'オッズを更新' : 'オッズを取得'}</button>
    </div>`;
  const wire = () => {  // the settings stay usable whatever was drawn below them
    const reload = (name) => (e) => { store.set(name, e.target.value); loadBets(region, raceId, prediction); };
    box().querySelector('#min-hit').addEventListener('change', reload('minHit'));
    box().querySelector('#max-points').addEventListener('change', reload('maxPoints'));
    box().querySelector('#budget').addEventListener('change', reload('budget'));
    box().querySelector('#bankroll').addEventListener('change', reload('bankroll'));
    box().querySelector('#blend').addEventListener('change', (e) => { store.set('blend', e.target.checked ? '1' : '0'); loadBets(region, raceId, prediction); });
    box().querySelector('#odds')?.addEventListener('click', async (event) => {
      event.target.disabled = true;
      try {
        watch(await api('race/odds', {region, race_id: raceId}), () => { betsCache.clear(); loadBets(region, raceId, prediction); });
      } catch (e) { alertJob(e); event.target.disabled = false; }
    });
  };
  if (!data) {
    try {
      data = await api(`bets?prediction=${prediction.id}&min_hit=${betsSettings.minHit}&max_points=${betsSettings.maxPoints}&budget=${betsSettings.budget}&blend=${blend ? 1 : 0}&bankroll=${linked ? 50000 : bankrollChoice}${linked ? `&wallet=1&user=${encodeURIComponent(holder.login)}` : ''}`);
      betsCache.set(key, data);
    } catch (e) {
      if (box()) {
        box().innerHTML = `<h2>買い目の提案</h2>${controls(null, false)}<p class="error-text">${esc(e.message)}</p>`;
        wire();
      }
      return;
    }
  }
  if (!box() || !location.hash.includes(raceId)) return;
  const badge = view.querySelector('#confidence-badge');
  if (badge) badge.innerHTML = confidenceBadge(data.confidence);
  const odds = data.odds;
  const hasEv = data.proposals.some((p) => p.expected_return != null);
  box().innerHTML = `
    <h2>買い目の提案</h2>
    ${confidenceText(data.confidence)}
    ${overallText(data.confidence?.overall)}
    ${controls(odds, data.odds_partial)}
    ${data.budget_capped ? '<p class="small notice-text">1レースの上限が資金以上なので、資金までの金額で計算しています。</p>' : ''}
    ${bankrollText(data.bankroll_source, data.bankroll)}
    ${blendText(data.blend, !!odds)}
    <p class="small muted">${odds ? `オッズ：${timeLabel(odds.retrieved_at)}取得${odds.official_at ? `（${esc(odds.official_at.slice(11, 16))}時点）` : ''}。` : 'オッズ未取得のため、的中率の高い順です。'}
      ${hasEv ? '「資金の伸び」は、同じような買い方を続けたときに1レースあたり資金が平均で何%増えるか（対数成長率）で、高い順に並べています。合計金額は、資金がいちばん速く増える額（ケリー基準）を1レースの上限までで選んでいます。どれが当たっても払戻がほぼ同じになる配分で、当たっても損になる買い方は出しません。マイナスは、モデルの確率では買わない方が良いという意味です。資金は、競馬に使うと決めているお金の全体額です。金額は資金に比例します。モデルの確率は高めに出やすいので、資金を実際より少なめ（例：半分）にすると控えめな金額になります。資金のページで残高を記録していれば、「残高に連動」で残高×ケリー係数を資金にします。' : odds ? '' : 'オッズを取得すると、資金の伸びが一番大きい買い方と金額を出します。'}
      ${data.approximate ? 'この予想は温度の記録がない古い予想のため、確率は近似です。' : ''}</p>
    ${data.proposals.length ? `<div class="list-wrap"><table class="list bets-table">
      <thead><tr><th>券種</th><th>買い目（金額）</th><th class="num opt">合計</th><th class="num">的中率</th><th class="num" title="1レースあたりの資金の対数成長率">資金の伸び</th><th class="num opt">期待値</th><th class="num opt">的中時の払戻</th>${holder ? '<th class="nosort"></th>' : ''}</tr></thead>
      <tbody>${data.proposals.map((p, index) => `<tr class="${p.growth != null && p.growth > 0 ? 'good' : ''}">
        <td class="bet-name">${esc(p.name)}</td>
        <td><div class="tickets">${p.tickets.map((t) => `<span class="ticket">${esc(ticketLabel(t.key))}${p.priced ? `<b class="stake">${t.stake.toLocaleString()}円</b>` : ''}<small>${t.odds != null ? `${oddsLabel(t.odds)}倍` : ''}<span class="detail">${t.odds != null ? ' · ' : ''}${pct(t.probability)}</span></small></span>`).join('')}</div></td>
        <td class="num opt">${p.cost.toLocaleString()}円<div class="small muted">${p.points}点</div></td>
        <td class="num prob">${pct(p.hit_rate)}</td>
        <td class="num" data-value="${p.growth ?? ''}">${growthText(p.growth_rate)}</td>
        <td class="num opt">${p.expected_return != null ? pct(p.expected_return, 0) : '–'}</td>
        <td class="num opt">${p.min_payout != null ? `${p.min_payout.toLocaleString()}${p.max_payout > p.min_payout ? `〜${p.max_payout.toLocaleString()}` : ''}円<div class="small muted">+${(p.min_payout - p.cost).toLocaleString()}円〜</div>` : '–'}</td>
        ${holder ? `<td><button type="button" class="record" data-kind="proposal" data-index="${index}">買った</button></td>` : ''}
      </tr>`).join('')}</tbody></table></div>`
    : '<p class="muted">この条件に合う買い目はありません。的中率か点数の条件を緩めてください。</p>'}
    ${mixesTable(data.mixes || [], !!odds, !!holder)}
    ${holder ? manualBetForm(holder) : ''}`;
  wire();
  if (holder) wireRecording(box(), prediction, data, holder);
}

function blendText(b, hasOdds) {
  if (!b || !b.requested) return hasOdds ? '<p class="small notice-text">モデルの確率だけで計算しています。2025年の検証では、モデルだけでケリー基準どおりに単勝を買うと1レースあたり資金が約3.5%ずつ減りました。</p>' : '';
  if (!b.applied) return hasOdds ? '<p class="small muted">単勝オッズがそろっていない馬がいるため、モデルの確率だけで計算しています。</p>' : '';
  const p = b.params || {};
  const mix = (row) => `モデル${(row.s ?? 0).toFixed(2)}：オッズ${(row.m ?? 0).toFixed(2)}`;
  const how = p['1st'] ? `1着は${mix(p['1st'])}、2着以降は${mix(p['2nd_3rd'])}の重み（人気薄の補正${b.standardization ? '・頭数と出走経験の補正' : ''}つき）` : `${mix(p.all || {})}の重み`;
  return `<p class="small muted">確率は、モデルと単勝オッズを合わせたものです（${how}）。2025年の検証で1〜3着の並びを最もよく当てた混ぜ方で、単勝オッズは勝ち馬を当てるのには役立ちますが、2〜3着はモデルのほうが当てになります。どの設定でも長期的にプラスにはなっていないため、「資金の伸び」がプラスの買い目はまれです。</p>`;
}

function bankrollText(source, bankroll) {
  if (!source || source.kind !== 'wallet') return '';
  if (source.too_small) return `<p class="small notice-text">${esc(source.name)}さんの残高が${yen(source.balance)}で少ないため、資金は設定の金額で計算しています。</p>`;
  return `<p class="small muted">資金：${esc(source.name)}さんの残高 ${yen(source.balance)} × ケリー係数 ${source.kelly_fraction} ＝ ${yen(bankroll)}で計算しています（係数は<a href="#/funds">資金</a>のページで変えられます）。</p>`;
}

function manualBetForm(holder) {
  return `<details class="manual-bet"><summary>提案以外の馬券を記録する（${esc(holder.name)}さん）</summary>
    <div class="controls">
      <select id="manual-bet" aria-label="券種">${Object.entries(BET_NAMES).map(([k, n]) => `<option value="${k}">${n}</option>`).join('')}</select>
      <input id="manual-key" type="text" inputmode="numeric" placeholder="例：5 / 3-7 / 7>3>1" aria-label="買い目" size="14">
      <input id="manual-stake" type="number" min="100" step="100" value="100" aria-label="金額（円）" style="width:7em">
      <button type="button" id="manual-add">追加</button>
    </div>
    <div class="tickets" id="manual-list"></div>
    <div class="controls"><button type="button" class="primary" id="manual-save" disabled>記録する</button><span class="small muted" id="manual-msg"></span></div>
    <p class="small muted">馬単・3連単は着順の順に「>」でつなぎます（例：7>3>1）。精算は結果と払戻が取れたあとに自動で行います。</p>
  </details>`;
}

// "買った": first click asks, second click records the tickets with the shown stakes for the user.
function wireRecording(root, prediction, data, holder) {
  const save = async (button, tickets, label, done) => {
    button.disabled = true;
    try {
      const result = await api('wallet/bet', {prediction_id: prediction.id, user: holder.login, tickets, label});
      meInfo = null;
      done(`記録しました（残高 ${yen(result.balance)}）`);
    } catch (e) { button.disabled = false; alertJob(e); }
  };
  root.querySelectorAll('button.record').forEach((button) => button.addEventListener('click', () => {
    const item = button.dataset.kind === 'mix' ? data.mixes[Number(button.dataset.index)] : data.proposals[Number(button.dataset.index)];
    const parts = item.parts || [item];
    const tickets = parts.flatMap((part) => part.tickets.map((t) => ({bet: part.bet, key: t.key, stake: t.stake})));
    if (!button.classList.contains('confirm')) {
      button.classList.add('confirm');
      button.textContent = `${item.cost.toLocaleString()}円を記録`;
      setTimeout(() => { if (button.classList.contains('confirm') && !button.disabled) { button.classList.remove('confirm'); button.textContent = '買った'; } }, 5000);
      return;
    }
    const label = parts.map((part) => part.name).join('＋');
    save(button, tickets, label, (message) => { button.classList.remove('confirm'); button.textContent = '記録済み'; button.title = message; });
  }));
  const list = [];
  const draw = () => {
    root.querySelector('#manual-list').innerHTML = list.map((t, i) => `<span class="ticket">${BET_NAMES[t.bet]} ${esc(ticketLabel(t.key))}<b class="stake">${t.stake.toLocaleString()}円</b><button type="button" class="link" data-remove="${i}" aria-label="外す">×</button></span>`).join('');
    root.querySelectorAll('[data-remove]').forEach((b) => b.addEventListener('click', () => { list.splice(Number(b.dataset.remove), 1); draw(); }));
    root.querySelector('#manual-save').disabled = !list.length;
    root.querySelector('#manual-save').textContent = list.length ? `記録する（${list.reduce((a, t) => a + t.stake, 0).toLocaleString()}円）` : '記録する';
  };
  root.querySelector('#manual-add')?.addEventListener('click', () => {
    const key = root.querySelector('#manual-key').value.trim().replace(/[→＞]/g, '>').replace(/[ー－]/g, '-');
    const stake = Number(root.querySelector('#manual-stake').value);
    if (!key || !(stake >= 100) || stake % 100) { root.querySelector('#manual-msg').textContent = '買い目と100円単位の金額を入れてください。'; return; }
    list.push({bet: root.querySelector('#manual-bet').value, key, stake});
    root.querySelector('#manual-key').value = '';
    root.querySelector('#manual-msg').textContent = '';
    draw();
  });
  root.querySelector('#manual-save')?.addEventListener('click', (event) => {
    save(event.target, list.slice(), '手入力', (message) => { list.length = 0; draw(); root.querySelector('#manual-msg').textContent = message; });
  });
}

async function predict(region, raceId, refresh) {
  view.querySelectorAll('.controls button').forEach((b) => { b.disabled = true; });
  try {
    const job = await api('race/predict', {region, race_id: raceId, refresh});
    watch(job, (done) => {
      if (done.status === 'done') raceState.selectedId = null;
      if (location.hash.includes(raceId)) raceView(region, raceId);
    });
  } catch (error) {
    alertJob(error);
    view.querySelectorAll('.controls button').forEach((b) => { b.disabled = false; });
  }
}

function shiftDay(day, days) {
  const d = new Date(day + 'T12:00:00Z');
  d.setUTCDate(d.getUTCDate() + days);
  return d.toISOString().slice(0, 10);
}

function mergeRunners(card, prediction, results) {
  const predicted = new Map((prediction?.runners || []).map((r) => [r.horse_id, r]));
  const base = card.length ? card : (prediction?.runners || []);
  return base.map((row) => {
    const p = predicted.get(row.horse_id) || {};
    const merged = {...p, ...row, distribution: p.distribution || null, win_probability: p.win_probability,
      top3_probability: p.top3_probability, expected_rank: p.expected_rank, finish_probability: p.finish_probability};
    merged.status = row.finish_status === 'scratched' || row.finish_status === 'excluded' || p.status === 'scratched' || p.status === 'excluded' ? 'scratched' : 'starter';
    if (results && results[row.horse_id]) merged.result = results[row.horse_id];
    return merged;
  });
}

function weightText(r) {
  if (!r.weight_kg) return '';
  const change = r.weight_change_kg == null ? '' : `（${r.weight_change_kg > 0 ? '+' : ''}${r.weight_change_kg}）`;
  return `${r.weight_kg}${change}`;
}

function finishText(result) {
  if (!result) return '';
  if (result.finish_status === 'finished') return result.finish_position;
  return ({did_not_finish: '中止', disqualified: '失格', scratched: '取消', excluded: '除外'})[result.finish_status] || '–';
}

function runnerRow(r, yMax, leader, hasResults, odds) {
  const open = raceState.open.has(r.horse_id);
  const sexAge = `${r.sex || ''}${r.age || ''}`;
  const actual = r.result?.finish_status === 'finished' ? r.result.finish_position - 1
    : (r.result && r.result.finish_status !== 'scratched' && r.result.finish_status !== 'excluded' ? (r.distribution ? r.distribution.length - 1 : null) : null);
  const finish = finishText(r.result);
  const row = `
    <tr class="runner ${r.status === 'scratched' ? 'scratched' : ''}" data-horse="${esc(r.horse_id)}" aria-expanded="${open}">
      <td class="opt"><span class="frame f${r.frame || 0}">${r.frame || ''}</span></td>
      <td class="num"><span class="hn f${r.frame || 0}">${r.horse_number}</span></td>
      <td><div class="horse">${esc(r.horse_name || r.horse_id)}</div><div class="sub">${esc(sexAge)}　${r.carried_weight_kg ?? ''}kg<span class="narrow-only">${esc(r.jockey_name || '')}　${esc(weightText(r))}</span></div></td>
      <td class="opt"><div>${esc(r.jockey_name || '')}</div><div class="sub">${esc(r.trainer_name || '')}</div></td>
      <td class="num opt">${esc(weightText(r))}</td>
      ${odds ? `<td class="num odds">${oddsLabel(odds.win[r.horse_number])}<div class="sub">${odds.rank(r.horse_number) ? `${odds.rank(r.horse_number)}人気` : ''}</div></td>
        <td class="num opt odds-place">${oddsLabel(odds.place[r.horse_number])}</td>` : ''}
      <td class="num prob ${r.win_probability && r.win_probability === leader ? 'lead' : ''}">${r.status === 'scratched' ? '取消' : pct(r.win_probability)}</td>
      <td class="num">${pct(r.top3_probability)}</td>
      <td class="num opt">${num(r.expected_rank, 1)}</td>
      <td class="dist">${r.distribution ? miniChart(r.distribution, yMax, actual) : ''}</td>
      ${hasResults ? `<td class="finish ${typeof finish === 'number' && finish <= 3 ? 'top3' : ''}">${esc(finish)}</td>` : ''}
    </tr>`;
  if (!open || !r.distribution) return row;
  return row + `<tr class="detail"><td colspan="${(hasResults ? 10 : 9) + (odds ? 2 : 0)}"><div class="detail-grid">
    ${bigChart(r.distribution, actual)}
    <div class="facts">
      <div>勝率 <b>${pct(r.win_probability)}</b></div>
      <div>3着内 <b>${pct(r.top3_probability)}</b></div>
      <div>完走したときの期待着順 <b>${num(r.expected_rank, 1)}</b></div>
      <div>完走しない確率 <b>${pct(1 - (r.finish_probability ?? 1))}</b></div>
      ${r.result ? `<div>実際の着順 <b>${esc(finish)}</b></div>` : ''}
    </div></div></td></tr>`;
}

function miniChart(dist, yMax, actual) {
  const n = dist.length - 1, w = 6, g = 2, h = 30, gap = 5;
  const width = n * (w + g) + gap + w;
  const bars = dist.map((p, i) => {
    const x = i < n ? i * (w + g) : n * (w + g) + gap;
    const bh = Math.max(p > 0.002 ? 1 : 0, (p / yMax) * (h - 2));
    const hit = i === actual ? `<rect class="actual" x="${x - 1}" y="0.75" width="${w + 2}" height="${h - 1.5}" rx="1"/>` : '';
    return `<rect class="bar ${i === n ? 'nonfinish' : ''}" x="${x}" y="${h - bh}" width="${w}" height="${bh}"/>${hit}`;
  }).join('');
  const label = dist.slice(0, n).map((p, i) => `${i + 1}着${(p * 100).toFixed(0)}%`).join(' ');
  return `<svg class="mini" width="${width}" height="${h}" viewBox="0 0 ${width} ${h}" preserveAspectRatio="none" role="img" aria-label="${esc(label)}">${bars}</svg>`;
}

function bigChart(dist, actual) {
  const n = dist.length - 1, w = 24, g = 6, h = 150, top = 16, bottom = 20, gap = 12;
  const width = n * (w + g) + gap + w + 8;
  const yMax = Math.max(...dist, 0.05);
  const bars = dist.map((p, i) => {
    const x = 4 + (i < n ? i * (w + g) : n * (w + g) + gap);
    const bh = (p / yMax) * (h - top - bottom);
    const y = h - bottom - bh;
    const label = p >= 0.005 ? (p >= 0.1 ? (p * 100).toFixed(0) : (p * 100).toFixed(1)) : '';
    const hit = i === actual ? `<rect class="actual" x="${x - 2}" y="${top - 12}" width="${w + 4}" height="${h - bottom - top + 14}" rx="2"/>` : '';
    return `<rect class="bar ${i === n ? 'nonfinish' : ''}" x="${x}" y="${y}" width="${w}" height="${Math.max(bh, p > 0 ? 1 : 0)}" rx="2"/>
      <text class="value" x="${x + w / 2}" y="${y - 3}" text-anchor="middle">${label}</text>
      <text x="${x + w / 2}" y="${h - 5}" text-anchor="middle" font-size="11">${i < n ? i + 1 : '中止'}</text>${hit}`;
  }).join('');
  return `<svg width="${width}" height="${h}" viewBox="0 0 ${width} ${h}" role="img" aria-label="着順ごとの確率（%）">
    <line class="axis" x1="0" x2="${width}" y1="${h - bottom}" y2="${h - bottom}"/>${bars}</svg>`;
}

function heatmap(runners) {
  const active = runners.filter((r) => r.distribution).sort((a, b) => a.horse_number - b.horse_number);
  if (!active.length) return '';
  const n = active[0].distribution.length - 1;
  const max = Math.max(...active.flatMap((r) => r.distribution));
  const cell = (p, hit) => {
    const alpha = Math.min(1, p / max);
    const dark = alpha > 0.55;
    return `<td class="${hit ? 'hit' : ''}" style="background: color-mix(in srgb, var(--bar) ${(alpha * 100).toFixed(0)}%, var(--surface)); color: ${dark ? 'var(--surface)' : 'var(--ink)'}">${p >= 0.05 ? (p * 100).toFixed(0) : ''}</td>`;
  };
  const head = [...Array(n).keys()].map((i) => `<th>${i + 1}</th>`).join('') + '<th>中止</th>';
  const rows = active.map((r) => {
    const actual = r.result?.finish_status === 'finished' ? r.result.finish_position - 1 : (r.result ? n : -1);
    return `<tr><th class="who"><span class="frame f${r.frame || 0}" style="width:20px;height:20px;font-size:11px">${r.horse_number}</span> ${esc(r.horse_name || '')}</th>
      ${r.distribution.map((p, i) => cell(p, i === actual)).join('')}</tr>`;
  }).join('');
  return `<table class="heat"><thead><tr><th></th>${head}</tr></thead><tbody>${rows}</tbody></table>`;
}

function outcomeBox(o) {
  return `<h2>このレースの採点</h2><div class="figures">
    <div class="figure"><div class="value">${num(o.outcome_log_loss, 3)}</div><div class="label">順位分布の対数損失</div><div class="compare">全馬同じ確率なら ${num(o.uniform_log_loss, 3)}</div></div>
    <div class="figure"><div class="value">${o.pick_position ?? '–'}着</div><div class="label">3着内率1位の馬（${o.pick_horse_number}番）</div></div>
    <div class="figure"><div class="value">${o.favourite_won ? '的中' : '外れ'}</div><div class="label">勝率1位の馬（${o.favourite_horse_number}番）の1着</div></div>
  </div>`;
}

// ---------------------------------------------------------------- records
const recordState = {days: store.get('records-days', '30'), day: 'latest', region: '', after: false,
                     breakdown: store.get('records-breakdown', 'course'), split: store.get('records-split', '0') === '1'};
const BREAKDOWN_TABS = [['course', '競馬場'], ['confidence', '本命の自信度'], ['overall', '全体の自信度'], ['surface', '芝・ダート'], ['distance', '距離'],
                        ['race_number', 'R番号']];

function skillText(v) {
  return v == null ? '–' : `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}%`;
}

function breakdownTable(rows, label, key, split) {
  if (!rows || !rows.length) return '<p class="empty small">この条件ではまだありません。</p>';
  const badge = (tier) => `<span class="conf-mini conf-${tier}">${tier}</span>`;
  return `<div class="list-wrap"><table class="list breakdown" data-sort-key="records-${key}${split ? '-split' : ''}">
    <thead><tr><th>${label}</th>${split ? '<th>自信度</th>' : ''}<th class="num">レース</th><th class="num">本命1着</th><th class="num">本命3着内</th>
      <th class="num" title="全馬同じ確率と比べて、着順全体の対数損失がどれだけ小さいか">予想の良さ</th>
      <th class="num" title="本命の単勝を毎レース100円ずつ買った場合（確定オッズ）">本命単勝回収率</th></tr></thead>
    <tbody>${rows.map((r) => `<tr class="${r.races < 10 ? 'few' : ''}">
      <td data-value="${r.order}">${key === 'confidence' || key === 'overall' ? badge(r.name) : esc(r.name)}</td>
      ${split ? `<td>${badge(r.confidence)}</td>` : ''}
      <td class="num">${r.races}</td>
      <td class="num">${pct(r.favourite_win_rate, 0)}</td>
      <td class="num">${pct(r.favourite_top3_rate, 0)}</td>
      <td class="num">${skillText(r.skill)}</td>
      <td class="num">${r.favourite_roi == null ? '–' : pct(r.favourite_roi, 0)}${r.priced_races && r.priced_races < r.races ? `<span class="muted small">（${r.priced_races}R）</span>` : ''}</td>
    </tr>`).join('')}</tbody></table></div>
    <p class="muted small">10レース未満の行は薄く表示しています（数が少なく、偶然の影響が大きいため）。</p>`;
}

async function recordsView() {
  const daily = recordState.days === 'day';
  const query = `records?${daily ? `day=${recordState.day}` : `days=${recordState.days}`}&region=${recordState.region}&after=${recordState.after ? 1 : 0}`;
  const data = await api(query);
  const s = data.summary;
  const better = s.outcome_log_loss != null && s.uniform_log_loss != null ? s.uniform_log_loss - s.outcome_log_loss : null;
  const tab = BREAKDOWN_TABS.find(([key]) => key === recordState.breakdown) || BREAKDOWN_TABS[0];
  view.innerHTML = `
    <h1>予想の記録</h1>
    <div class="filters">
      <div class="segments" role="group" aria-label="期間">${[['day', '日別'], ['7', '7日'], ['30', '30日'], ['90', '90日'], ['all', '全期間']].map(([v, l]) =>
        `<button type="button" data-days="${v}" aria-pressed="${recordState.days === v}">${l}</button>`).join('')}</div>
      <select id="region" aria-label="中央・地方">
        <option value="" ${recordState.region === '' ? 'selected' : ''}>中央と地方</option>
        <option value="central" ${recordState.region === 'central' ? 'selected' : ''}>中央</option>
        <option value="local" ${recordState.region === 'local' ? 'selected' : ''}>地方</option>
      </select>
      <label class="small"><input type="checkbox" id="after" ${recordState.after ? 'checked' : ''}> 発走後に作った予想も含める</label>
    </div>
    ${daily ? `<div class="day-nav">
      <button type="button" id="prev-day" ${data.previous_day ? '' : 'disabled'}>◀ 前の開催日</button>
      <strong>${data.day ? dateLabel(data.day) : ''}</strong>
      <input type="date" id="pick-day" value="${data.day || ''}" aria-label="日付を選ぶ">
      <button type="button" id="next-day" ${data.next_day ? '' : 'disabled'}>次の開催日 ▶</button>
    </div>` : ''}
    ${s.races ? `
    <div class="figures">
      <div class="figure"><div class="value">${s.races}</div><div class="label">採点したレース</div><div class="compare">結果待ち ${s.pending_races}レース</div></div>
      <div class="figure"><div class="value">${pct(s.favourite_win_rate)}</div><div class="label">本命（勝率1位）が1着</div></div>
      <div class="figure"><div class="value">${pct(s.favourite_top3_rate)}</div><div class="label">本命が3着以内</div></div>
      <div class="figure"><div class="value">${s.favourite_roi == null ? '–' : pct(s.favourite_roi, 0)}</div><div class="label">本命の単勝回収率</div>
        <div class="compare">${s.priced_races ? `確定オッズ、${s.priced_races}レース` : 'オッズのある結果がまだありません'}</div></div>
      <div class="figure"><div class="value">${skillText(s.skill)}</div><div class="label">予想の良さ（着順全体）</div>
        <div class="compare">全馬同じ確率と比べた対数損失の改善</div></div>
      <div class="figure"><div class="value">${num(s.outcome_log_loss, 3)}</div><div class="label">順位分布の対数損失（小さいほど良い）</div>
        <div class="compare">全馬同じ確率なら ${num(s.uniform_log_loss, 3)}${better != null ? `（${Math.abs(better).toFixed(3)}${better >= 0 ? '良い' : '悪い'}）` : ''}</div></div>
    </div>
    ${!daily && data.daily.length >= 2 ? `<div class="chart-box"><div class="legend"><span>予想</span><span class="uniform">全馬同じ確率</span></div>${lineChart(data.daily)}</div>` : ''}
    <h2>条件ごとの成績</h2>
    <div class="segments tabs" role="group" aria-label="分け方">${BREAKDOWN_TABS.map(([key, label]) =>
      `<button type="button" data-breakdown="${key}" aria-pressed="${key === tab[0]}">${label}</button>`).join('')}</div>
    ${tab[0] !== 'confidence' ? `<label class="small split"><input type="checkbox" id="split" ${recordState.split ? 'checked' : ''}> 本命の自信度（A・B・C）ごとに分ける</label>` : ''}
    ${(() => {
      const split = recordState.split && tab[0] !== 'confidence';
      const rows = (split ? data.breakdowns_by_confidence[tab[0]] : data.breakdowns[tab[0]]) || [];
      const order = [...new Set(rows.map((r) => r.name))];  // the server's order: fixed bands, or most races first
      return breakdownTable(rows.map((r) => ({...r, order: order.indexOf(r.name)})), tab[1], tab[0], split);
    })()}
    <h2>レースごと</h2>
    <div class="list-wrap"><table class="list" data-sort-key="records-races">
      <thead><tr><th>日付</th><th>レース</th><th title="本命の自信度">自信度</th><th title="予想全体の自信度">全体</th><th>本命</th><th class="num">着順</th><th class="num">単勝</th><th>3着内率1位の馬</th><th class="num">着順</th><th class="num">予想の良さ</th></tr></thead>
      <tbody>${data.races.map((r) => `<tr>
        <td data-value="${r.race_date}${r.start_time ? ' ' + esc(r.start_time) : ''}">${dateLabel(r.race_date)}</td>
        <td><a href="#/race/${r.region}/${r.race_id}">${esc(r.course)} ${r.race_number}R</a> <span class="muted small">${esc(r.race_name || '')}</span></td>
        <td>${r.confidence ? `<span class="conf-mini conf-${r.confidence}">${r.confidence}</span>` : ''}</td>
        <td>${r.overall ? `<span class="conf-mini whole conf-${r.overall}">${r.overall}</span>` : ''}</td>
        <td>${r.favourite_horse_number ?? ''}</td>
        <td class="num">${r.favourite_position ?? '–'}</td>
        <td class="num">${r.favourite_odds != null ? num(r.favourite_odds, 1) : '–'}</td>
        <td>${r.pick_horse_number ?? ''} ${esc(r.pick_horse_name || '')}</td>
        <td class="num">${r.pick_position ?? '–'}</td>
        <td class="num">${skillText(r.skill)}</td></tr>`).join('')}</tbody>
    </table></div>` : `<p class="empty">この条件で採点済みの予想はまだありません。予想したレースは、結果が出たあとの自動処理で採点されます（結果待ち ${s.pending_races}レース）。</p>`}`;
  view.querySelectorAll('[data-days]').forEach((b) => b.addEventListener('click', () => {
    recordState.days = b.dataset.days; recordState.day = 'latest'; store.set('records-days', b.dataset.days); recordsView(); }));
  view.querySelectorAll('[data-breakdown]').forEach((b) => b.addEventListener('click', () => {
    recordState.breakdown = b.dataset.breakdown; store.set('records-breakdown', b.dataset.breakdown); recordsView(); }));
  view.querySelector('#split')?.addEventListener('change', (e) => {
    recordState.split = e.target.checked; store.set('records-split', e.target.checked ? '1' : '0'); recordsView(); });
  view.querySelector('#region').addEventListener('change', (e) => { recordState.region = e.target.value; recordsView(); });
  view.querySelector('#after').addEventListener('change', (e) => { recordState.after = e.target.checked; recordsView(); });
  if (daily) {
    view.querySelector('#prev-day').addEventListener('click', () => { recordState.day = data.previous_day; recordsView(); });
    view.querySelector('#next-day').addEventListener('click', () => { recordState.day = data.next_day; recordsView(); });
    view.querySelector('#pick-day').addEventListener('change', (e) => { if (e.target.value) { recordState.day = e.target.value; recordsView(); } });
  }
}

function lineChart(daily) {
  const w = Math.max(300, Math.min(1150, view.clientWidth - 58)), h = 200, left = 40, right = 24, top = 10, bottom = 24;
  const values = daily.flatMap((d) => [d.model, d.uniform]).filter((v) => v != null);
  let lo = Math.min(...values), hi = Math.max(...values);
  const pad = (hi - lo) * 0.1 || 0.1; lo -= pad; hi += pad;
  const x = (i) => left + (daily.length === 1 ? 0 : (i / (daily.length - 1)) * (w - left - right));
  const y = (v) => top + (1 - (v - lo) / (hi - lo)) * (h - top - bottom);
  const path = (key) => daily.map((d, i) => d[key] == null ? '' : `${i === 0 ? 'M' : 'L'}${x(i).toFixed(1)},${y(d[key]).toFixed(1)}`).join('');
  const ticks = [lo + pad, (lo + hi) / 2, hi - pad].map((v) => `<line class="axis" x1="${left}" x2="${w - right}" y1="${y(v)}" y2="${y(v)}"/>
    <text x="${left - 6}" y="${y(v) + 4}" text-anchor="end" font-size="11">${v.toFixed(2)}</text>`).join('');
  const labels = [0, Math.floor((daily.length - 1) / 2), daily.length - 1].filter((v, i, a) => a.indexOf(v) === i)
    .map((i) => `<text x="${x(i)}" y="${h - 6}" text-anchor="middle" font-size="11">${Number(daily[i].day.slice(5, 7))}/${Number(daily[i].day.slice(8, 10))}</text>`).join('');
  return `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-label="日ごとの対数損失">${ticks}${labels}
    <path class="line uniform" d="${path('uniform')}"/><path class="line" d="${path('model')}"/></svg>`;
}

// ---------------------------------------------------------------- status
async function statusView() {
  const [data, log] = await Promise.all([api('status'), api('log')]);
  const st = data.state;
  const stepNames = {collect: '成績の収集', prepare: 'DB更新', score: '照合', fit: '学習し直し', precompute: '当日の予想'};
  const statusNames = {ok: '完了', skipped: '不要', error: '失敗', incomplete: '未完了', running: '実行中', warning: '一部未完了', busy: '重複'};
  view.innerHTML = `
    <h1>状態</h1>
    <h2>データとモデル</h2>
    <dl class="kv">
      <dt>成績の収集</dt><dd>${st.collected_through ? dateLabel(st.collected_through) + 'まで' : '–'}</dd>
      <dt>予想に使うDB</dt><dd>${data.dataset?.last_day ? dateLabel(data.dataset.last_day) + 'までの成績' : '–'}<div class="small muted">${esc(st.dataset || '')}</div></dd>
      <dt>モデル</dt><dd>${data.model ? `${data.model.pipeline === 'v4-pipeline-1' ? 'LightGBM＋血統＋ニューラルネット / ' : ''}${dateLabel(data.model.train_end)}より前の成績で学習（作成 ${timeLabel(data.model.created_at)}）` : '–'}<div class="small muted">${esc(st.model_dir || '')}</div></dd>
      <dt>学習し直し</dt><dd>${st.last_fit ? dateLabel(st.last_fit) : '–'}に実行。${st.retrain_days}日ごとに自動で実行します。</dd>
    </dl>
    <div class="controls">
      <button type="button" class="primary" id="update" ${data.nightly_running ? 'disabled' : ''}>今すぐ成績を追加</button>
      <button type="button" id="refit" ${data.nightly_running ? 'disabled' : ''}>今すぐ学習し直す</button>
      ${data.nightly_running ? '<span class="small muted">更新処理を実行中です。</span>' : ''}
    </div>
    <p class="small muted">成績の追加は、収集・DB更新・照合・当日の予想まで行います（1〜2時間）。学習し直しは、それに加えてモデルを作り直します（さらに30分ほど）。</p>
    <h2>自動処理の履歴</h2>
    ${data.runs.length ? `<div class="list-wrap"><table class="list"><thead><tr><th>開始</th><th>結果</th><th>段階</th></tr></thead><tbody>
      ${data.runs.map((run) => `<tr><td data-value="${esc(run.started_at)}">${timeLabel(run.started_at)}</td><td>${statusNames[run.status] || esc(run.status)}</td>
        <td><div class="steps">${run.steps.map((s) => `<span class="step ${s.status}">${stepNames[s.step] || s.step} ${statusNames[s.status] || s.status}</span>`).join('')}</div></td></tr>`).join('')}
    </tbody></table></div>` : '<p class="muted">まだ自動処理を実行していません。</p>'}
    ${log.lines.length ? `<h2>最新のログ</h2><pre class="log">${esc(log.lines.join('\n'))}</pre>` : ''}`;
  const start = async (body) => {
    try { await api('nightly', body); statusView(); } catch (e) { alertJob(e); }
  };
  view.querySelector('#update').addEventListener('click', () => start({}));
  view.querySelector('#refit').addEventListener('click', () => start({force_fit: true}));
}

// ---------------------------------------------------------------- funds
const BET_STATUS = {open: '未精算', settled: '精算済み', void: '返還'};
const KELLY_CHOICES = [[0.25, '1/4（かなり控えめ）'], [0.33, '1/3'], [0.5, '1/2（おすすめ）'], [0.67, '2/3'], [1, '1（フルケリー）']];

function balanceChart(series) {
  const w = Math.max(300, Math.min(1150, view.clientWidth - 58)), h = 220, left = 64, right = 20, top = 12, bottom = 24;
  const points = series.length === 1 ? [{...series[0]}, {...series[0]}] : series;
  const values = points.map((d) => d.balance);
  let lo = Math.min(0, ...values), hi = Math.max(...values);
  if (hi === lo) hi = lo + 1000;
  const pad = (hi - lo) * 0.08; hi += pad; if (lo < 0) lo -= pad;
  const x = (i) => left + (points.length === 1 ? 0 : (i / (points.length - 1)) * (w - left - right));
  const y = (v) => top + (1 - (v - lo) / (hi - lo)) * (h - top - bottom);
  const path = points.map((d, i) => `${i === 0 ? 'M' : 'L'}${x(i).toFixed(1)},${y(d.balance).toFixed(1)}`).join('');
  const area = `${path}L${x(points.length - 1).toFixed(1)},${y(Math.max(lo, 0)).toFixed(1)}L${x(0).toFixed(1)},${y(Math.max(lo, 0)).toFixed(1)}Z`;
  const ticks = [lo < 0 ? lo + pad : 0, (lo + hi) / 2, hi - pad].map((v) => `<line class="axis" x1="${left}" x2="${w - right}" y1="${y(v)}" y2="${y(v)}"/>
    <text x="${left - 6}" y="${y(v) + 4}" text-anchor="end" font-size="11">${Math.round(v).toLocaleString()}</text>`).join('');
  const labels = [0, Math.floor((series.length - 1) / 2), series.length - 1].filter((v, i, a) => a.indexOf(v) === i)
    .map((i) => `<text x="${x(series.length === 1 ? 0 : i)}" y="${h - 6}" text-anchor="${series.length === 1 ? 'start' : 'middle'}" font-size="11">${Number(series[i].day.slice(5, 7))}/${Number(series[i].day.slice(8, 10))}</text>`).join('');
  const dots = series.length <= 60 ? series.map((d, i) => `<circle class="dot" cx="${x(i)}" cy="${y(d.balance)}" r="3"><title>${esc(dateLabel(d.day))}：${yen(d.balance)}（${signedYen(d.change)}）</title></circle>`).join('') : '';
  return `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-label="残高の推移">${ticks}${labels}
    <path class="balance-area" d="${area}"/><path class="line" d="${path}"/>${dots}</svg>`;
}

function ticketsText(bet) {
  const byType = {};
  bet.tickets.forEach((t) => (byType[t.bet] = byType[t.bet] || []).push(t));
  const result = Object.fromEntries((bet.details || []).map((d) => [`${d.bet}|${d.key}`, d]));
  return Object.entries(byType).map(([type, tickets]) => `<div class="mix-part"><span class="bet-name">${BET_NAMES[type] || type}</span><div class="tickets">${tickets.map((t) => {
    const r = result[`${t.bet}|${t.key}`];
    return `<span class="ticket ${r ? 'r-' + r.result : ''}">${esc(ticketLabel(t.key))}<b class="stake">${t.stake.toLocaleString()}円</b>${r && r.result !== 'miss' ? `<small>${r.result === 'hit' ? '的中 ' : '返還 '}${r.amount.toLocaleString()}円</small>` : ''}</span>`;
  }).join('')}</div></div>`).join('');
}

async function fundsView() {
  const me0 = await getMe(true);
  const chosen = me0.admin ? walletUser(me0) : null;
  const data = await api('wallet' + (chosen ? `?user=${encodeURIComponent(chosen.login)}` : ''));
  const me = data.me, user = data.user;
  const head = `<h1>資金</h1>
    <p class="small muted">${me.local ? 'このPCから開いているため管理者として表示しています。' : me.login ? `${esc(me.name || me.login)}（${esc(me.login)}）としてログイン中${me.admin ? '・管理者' : ''}。` : 'Tailscale経由ではないため、ユーザーがわかりません。'}</p>`;
  if (!user) {
    view.innerHTML = head + (me.admin
      ? `<p>まだユーザーがいません。使う人を追加してください。招待した人がTailscale経由で一度このアプリを開くと、下の「最近開いた未登録の人」に出てくるので、ボタンで追加できます。</p>${adminPanel(data)}`
      : me.login ? `<div class="notice-box"><p>まだ登録されていません。管理者の資金ページに「最近開いた未登録の人」として表示されているので、管理者に追加してもらってください（${esc(me.login)}）。</p></div>`
        : '<p class="muted">資金のページはTailscaleのアドレス（…ts.net）から開いてください。</p>');
    wireFunds(data);
    return;
  }
  const s = data.summary;
  const open = data.bets.filter((b) => b.status === 'open');
  view.innerHTML = `${head}
    ${me.admin && data.users.length > 1 ? `<div class="filters"><label class="small">表示するユーザー
      <select id="funds-user">${data.users.map((u) => `<option value="${esc(u.login)}" ${u.login === user.login ? 'selected' : ''}>${esc(u.name)}（${yen(u.balance)}）</option>`).join('')}</select></label></div>` : ''}
    <h2>${esc(user.name)}さん</h2>
    <div class="figures">
      <div class="figure"><div class="value">${yen(s.balance)}</div><div class="label">残高</div><div class="compare">${open.length ? `未精算 ${open.length}件（${yen(s.open_cost)}）を除く` : '未精算の馬券はありません'}</div></div>
      <div class="figure"><div class="value ${s.profit > 0 ? 'plus' : s.profit < 0 ? 'minus' : ''}">${signedYen(s.profit)}</div><div class="label">収支（入出金を除く）</div><div class="compare">入金の合計 ${yen(s.net_deposit)}</div></div>
      <div class="figure"><div class="value">${s.roi == null ? '–' : pct(s.roi, 0)}</div><div class="label">回収率</div><div class="compare">払戻 ${yen(s.returned)} ／ 購入 ${yen(s.staked)}</div></div>
      <div class="figure"><div class="value">${s.settled_bets ? `${s.hit_bets}/${s.settled_bets}` : '–'}</div><div class="label">的中した記録</div><div class="compare">${s.settled_bets ? `的中率 ${pct(s.hit_bets / s.settled_bets, 0)}` : '精算済みの馬券はまだありません'}</div></div>
      <div class="figure"><div class="value">${yen(Math.floor(Math.max(s.balance, 0) * user.kelly_fraction))}</div><div class="label">買い目の計算に使う資金</div><div class="compare">残高 × ケリー係数 ${user.kelly_fraction}</div></div>
    </div>
    ${data.series.length ? `<div class="chart-box"><div class="legend"><span>残高（日ごとの終わりの額。払戻は精算した日に計上）</span></div>${balanceChart(data.series)}</div>` : ''}
    <h2>入金・出金</h2>
    <div class="controls">
      <select id="move-kind" aria-label="種類"><option value="deposit">入金</option><option value="withdraw">出金</option><option value="adjust">調整（±）</option></select>
      <input id="move-amount" type="number" step="100" placeholder="金額（円）" aria-label="金額（円）" style="width:9em">
      <input id="move-note" type="text" placeholder="メモ（任意）" aria-label="メモ" size="16">
      <button type="button" class="primary" id="move-save">記録</button>
      <span class="small muted" id="move-msg"></span>
    </div>
    <p class="small muted">競馬に使うお金を入れたときは入金、引き出したときは出金に記録します。収支と回収率は入出金を除いて計算します。調整は残高を実際の額に合わせるためのもので、マイナスも入れられます。</p>
    <h2>馬券</h2>
    <p class="small muted">レース画面の「買った」で記録した馬券です。結果と払戻が取れると自動で精算します（取消・除外の馬を含む買い目は返還）。未精算のうちは取り消せます。レースの中止などで全額戻ったときは「返還にする」を使います。</p>
    ${data.bets.length ? `<div class="list-wrap"><table class="list funds-bets" data-sort-key="funds-bets">
      <thead><tr><th>日付</th><th>レース</th><th>買い目</th><th class="num">購入</th><th class="num">払戻</th><th class="num">収支</th><th>状態</th><th></th></tr></thead>
      <tbody>${data.bets.map((b) => {
        const back = (b.payout || 0) + (b.refund || 0);
        const net = b.status === 'open' ? null : back - b.cost;
        return `<tr class="${b.status === 'settled' && b.payout > 0 ? 'good' : ''}">
          <td data-value="${esc(b.race_date)}">${esc(dateLabel(b.race_date))}</td>
          <td><a href="#/race/${b.region}/${b.race_id}">${esc(b.course || '')}${b.race_number || ''}R</a><div class="small muted">${esc(b.race_name || '')}${b.label ? ` · ${esc(b.label)}` : ''}</div></td>
          <td>${ticketsText(b)}</td>
          <td class="num" data-value="${b.cost}">${yen(b.cost)}</td>
          <td class="num" data-value="${b.status === 'open' ? '' : back}">${b.status === 'open' ? '–' : yen(back)}${b.refund ? `<div class="small muted">うち返還 ${yen(b.refund)}</div>` : ''}</td>
          <td class="num ${net > 0 ? 'plus' : net < 0 ? 'minus' : ''}" data-value="${net ?? ''}">${net == null ? '–' : signedYen(net)}</td>
          <td>${BET_STATUS[b.status] || esc(b.status)}</td>
          <td>${b.status === 'open' ? `<button type="button" class="small-btn" data-cancel="${b.id}">取り消し</button>` : ''}${b.status !== 'void' ? `<button type="button" class="small-btn" data-void="${b.id}">返還にする</button>` : ''}</td>
        </tr>`;
      }).join('')}</tbody></table></div>` : '<p class="muted">まだ馬券の記録はありません。レース画面の買い目の提案から「買った」で記録できます。</p>'}
    <h2>入出金の履歴</h2>
    ${data.entries.length ? `<div class="list-wrap"><table class="list" data-sort-key="funds-ledger">
      <thead><tr><th>日時</th><th>種類</th><th>内容</th><th class="num">金額</th><th class="num">残高</th><th></th></tr></thead>
      <tbody>${data.entries.map((e) => `<tr>
        <td data-value="${esc(e.at)}">${timeLabel(e.at)}</td>
        <td>${esc(e.kind_name)}</td>
        <td>${e.bet_id ? `${esc(e.course || '')}${e.race_number || ''}R${e.label ? ` · ${esc(e.label)}` : ''}` : ''}${e.note ? `<span class="small muted"> ${esc(e.note)}</span>` : ''}</td>
        <td class="num ${e.amount > 0 ? 'plus' : 'minus'}" data-value="${e.amount}">${signedYen(e.amount)}</td>
        <td class="num" data-value="${e.balance}">${yen(e.balance)}</td>
        <td>${['deposit', 'withdraw', 'adjust'].includes(e.kind) ? `<button type="button" class="small-btn" data-entry="${e.id}">削除</button>` : ''}</td>
      </tr>`).join('')}</tbody></table></div>` : '<p class="muted">まだ記録がありません。</p>'}
    <h2>設定</h2>
    <div class="controls">
      <label class="small">ケリー係数 <select id="kelly">${KELLY_CHOICES.map(([v, t]) => `<option value="${v}" ${Math.abs(v - user.kelly_fraction) < 0.005 ? 'selected' : ''}>${t}</option>`).join('')}</select></label>
      <label class="small">表示名 <input id="user-name" type="text" value="${esc(user.name)}" size="12"></label>
      <button type="button" id="user-save">保存</button>
      <span class="small muted" id="user-msg"></span>
    </div>
    <p class="small muted">買い目の提案で「残高に連動」を選ぶと、残高×ケリー係数を資金として金額を決めます。ケリー基準どおり（係数1）に賭けると資金の増え方は理論上いちばん速いですが、上下の振れがとても大きく、モデルの確率が少しでも高めに出ていると逆に減っていきます。1/2にすると増え方は約3/4のまま、振れはおよそ半分になります。</p>
    ${me.admin ? adminPanel(data) : ''}`;
  wireFunds(data);
}

function adminPanel(data) {
  return `<h2>ユーザー（管理者）</h2>
    ${data.users.length ? `<div class="list-wrap"><table class="list"><thead><tr><th>名前</th><th>アカウント</th><th class="num">残高</th><th class="num">未精算</th><th>権限</th><th></th></tr></thead>
      <tbody>${data.users.map((u) => `<tr><td>${esc(u.name)}</td><td class="small">${esc(u.login)}</td><td class="num" data-value="${u.balance}">${yen(u.balance)}</td><td class="num">${u.open_bets}</td>
        <td><label class="small"><input type="checkbox" data-admin="${esc(u.login)}" ${u.admin ? 'checked' : ''}> 管理者</label></td>
        <td><button type="button" class="small-btn" data-show="${esc(u.login)}">表示</button>${u.login !== data.me.login ? `<button type="button" class="small-btn" data-remove-user="${esc(u.login)}">削除</button>` : ''}</td></tr>`).join('')}</tbody></table></div>` : ''}
    ${(data.visitors || []).length ? `<h3>最近開いた未登録の人</h3>
    <div class="list-wrap"><table class="list visitors"><thead><tr><th>Tailscaleの名前</th><th>アカウント</th><th>最後に開いた</th><th></th></tr></thead>
      <tbody>${data.visitors.map((v, i) => `<tr><td><input type="text" data-visitor-name="${i}" value="${esc(v.name || v.login.split('@')[0])}" size="10" aria-label="表示名"></td>
        <td class="small">${esc(v.login)}</td><td data-value="${esc(v.last_seen)}">${timeLabel(v.last_seen)}</td>
        <td><input type="number" data-visitor-deposit="${i}" step="1000" min="0" placeholder="初期資金（円）" aria-label="初期資金（円）" style="width:8em">
          <button type="button" class="small-btn primary" data-visitor-add="${i}">追加</button><button type="button" class="small-btn" data-visitor-forget="${i}">無視</button></td></tr>`).join('')}</tbody></table></div>` : ''}
    <details class="manual-bet"><summary>アカウントを入力して追加</summary>
    <div class="controls">
      <input id="new-login" type="text" placeholder="Tailscaleのアカウント（例：name@gmail.com）" aria-label="Tailscaleのアカウント" size="30">
      <input id="new-name" type="text" placeholder="表示名" aria-label="表示名" size="10">
      <input id="new-deposit" type="number" step="1000" min="0" placeholder="初期資金（円）" aria-label="初期資金（円）" style="width:9em">
      <label class="small"><input type="checkbox" id="new-admin"> 管理者</label>
      <button type="button" class="primary" id="new-save">追加</button>
      <span class="small muted" id="new-msg"></span>
    </div></details>
    <p class="small muted">招待した人がTailscale経由でこのアプリを一度開くと「最近開いた未登録の人」に出ます。名前と初期資金を入れて「追加」を押すだけで登録できます。このPCから開いたときは、上で選んだユーザーの資金を操作します。</p>`;
}

function wireFunds(data) {
  const subject = data.user ? data.user.login : undefined;
  const redraw = () => { meInfo = null; betsCache.clear(); fundsView(); };
  const act = async (button, path, body, message) => {
    if (button) button.disabled = true;
    try { await api(path, {...body, user: subject}); redraw(); } catch (e) {
      if (button) button.disabled = false;
      const box = message && view.querySelector(message);
      if (box) box.textContent = e.message; else alertJob(e);
    }
  };
  view.querySelector('#funds-user')?.addEventListener('change', (e) => { store.set('walletUser', e.target.value); redraw(); });
  view.querySelectorAll('[data-show]').forEach((b) => b.addEventListener('click', () => { store.set('walletUser', b.dataset.show); redraw(); window.scrollTo(0, 0); }));
  view.querySelector('#move-save')?.addEventListener('click', (e) => act(e.target, 'wallet/move', {
    kind: view.querySelector('#move-kind').value, amount: Number(view.querySelector('#move-amount').value), note: view.querySelector('#move-note').value}, '#move-msg'));
  view.querySelector('#user-save')?.addEventListener('click', (e) => act(e.target, 'wallet/user/update', {
    kelly_fraction: Number(view.querySelector('#kelly').value), name: view.querySelector('#user-name').value}, '#user-msg'));
  view.querySelectorAll('[data-cancel]').forEach((b) => b.addEventListener('click', () => {
    if (!b.classList.contains('confirm')) { b.classList.add('confirm'); b.textContent = '本当に取り消す'; return; }
    act(b, 'wallet/bet/cancel', {id: Number(b.dataset.cancel)});
  }));
  view.querySelectorAll('[data-void]').forEach((b) => b.addEventListener('click', () => {
    if (!b.classList.contains('confirm')) { b.classList.add('confirm'); b.textContent = '全額返還にする'; return; }
    act(b, 'wallet/bet/void', {id: Number(b.dataset.void)});
  }));
  view.querySelectorAll('[data-entry]').forEach((b) => b.addEventListener('click', () => {
    if (!b.classList.contains('confirm')) { b.classList.add('confirm'); b.textContent = '本当に削除'; return; }
    act(b, 'wallet/entry/delete', {id: Number(b.dataset.entry)});
  }));
  view.querySelectorAll('[data-admin]').forEach((c) => c.addEventListener('change', async () => {
    try { await api('wallet/user/update', {user: c.dataset.admin, admin: c.checked}); redraw(); } catch (e) { c.checked = !c.checked; alertJob(e); }
  }));
  view.querySelectorAll('[data-remove-user]').forEach((b) => b.addEventListener('click', async () => {
    if (!b.classList.contains('confirm')) { b.classList.add('confirm'); b.textContent = '記録ごと削除'; return; }
    b.disabled = true;
    try { await api('wallet/user/remove', {user: b.dataset.removeUser}); redraw(); } catch (e) { b.disabled = false; alertJob(e); }
  }));
  view.querySelectorAll('[data-visitor-add]').forEach((b) => b.addEventListener('click', async () => {
    const i = b.dataset.visitorAdd, v = data.visitors[Number(i)];
    b.disabled = true;
    try {
      const added = await api('wallet/user', {login: v.login, name: view.querySelector(`[data-visitor-name="${i}"]`).value,
        deposit: Number(view.querySelector(`[data-visitor-deposit="${i}"]`).value) || 0});
      store.set('walletUser', added.login);
      redraw();
    } catch (e) { b.disabled = false; alertJob(e); }
  }));
  view.querySelectorAll('[data-visitor-forget]').forEach((b) => b.addEventListener('click', async () => {
    b.disabled = true;
    try { await api('wallet/visitor/forget', {login: data.visitors[Number(b.dataset.visitorForget)].login}); redraw(); } catch (e) { b.disabled = false; alertJob(e); }
  }));
  view.querySelector('#new-save')?.addEventListener('click', async (e) => {
    e.target.disabled = true;
    try {
      const added = await api('wallet/user', {login: view.querySelector('#new-login').value, name: view.querySelector('#new-name').value,
        deposit: Number(view.querySelector('#new-deposit').value) || 0, admin: view.querySelector('#new-admin').checked});
      store.set('walletUser', added.login);
      redraw();
    } catch (error) { e.target.disabled = false; view.querySelector('#new-msg').textContent = error.message; }
  });
}

route();
