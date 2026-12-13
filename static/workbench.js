const $ = selector => document.querySelector(selector);
const scene = $('#scene'), promptBox = $('#prompt'), start = $('#start');
const video = $('video'), toggle = $('#toggle'), dialog = $('dialog');
const columns = [...document.querySelectorAll('section')];
const links = [...document.querySelectorAll('nav button')];
const log = $('pre'), details = $('details');
const clock = seconds => [Math.floor(seconds / 60), Math.floor(seconds % 60)]
  .map(n => String(n).padStart(2, '0')).join(':');
let folder, offset = 0, revision = 0, timer, activeCard, replay = false, busy = false;

function focusColumn(index) {
  columns[index].scrollIntoView({behavior:'smooth', block:'nearest', inline:'nearest'});
  links[index].scrollIntoView({behavior:'smooth', block:'nearest', inline:'nearest'});
}
links.forEach((link, index) => link.onclick = () => focusColumn(index));

function setMedia(node, url) {
  if (node.getAttribute('src') === url) return;
  node.hidden = !url;
  node.parentElement.querySelector('span').hidden = !!url;
  if (url) node.src = url;
  else {
    node.removeAttribute('src');
    if (node === video) node.load();
  }
}
for (const img of document.querySelectorAll('main img')) {
  img.onclick = () => {
    const preview = dialog.querySelector('img');
    preview.alt = img.alt;
    preview.src = img.src;
    dialog.showModal();
  };
  img.onkeydown = e => { if (e.key === 'Enter') img.click(); };
}
dialog.onclick = e => { if (e.target.tagName !== 'IMG') dialog.close(); };

function showVideo() {
  toggle.textContent = replay ? 'Watch original placement' : 'Watch with refinement';
  setMedia(video, '/result/' + folder + (replay ? '/replay' : '/video'));
}
toggle.onclick = () => { replay = !replay; showVideo(); video.play(); };

function showError(message) {
  $('#error').hidden = !message;
  $('#error').textContent = message || '';
}

function render(data) {
  const times = data.times || {};
  const running = data.state === 'running';
  const done = data.state === 'done';
  const changed = folder !== data.folder;
  if (changed) {
    folder = data.folder;
    replay = false;
    log.textContent = '';
    offset = 0;
    activeCard = null;
  }
  if (data.state === 'starting') delete promptBox.dataset.loaded;
  if (data.prompt != null && (changed || !promptBox.dataset.loaded)) {
    promptBox.value = data.prompt;
    promptBox.dataset.loaded = 'true';
  }
  busy = data.busy || running;
  scene.disabled = promptBox.disabled = busy;
  if (new URLSearchParams(location.search).get('scene') !== scene.value) {
    history.replaceState(null, '', '?scene=' + scene.value);
  }
  start.disabled = busy || !promptBox.value.trim();
  start.textContent = busy ? 'Simulation running…' : done ? 'Run again' : 'Start simulation';
  $('#run').textContent = folder || '';
  document.body.dataset.state = data.state;
  $('#clock').textContent = data.replay ? '–:–' : clock(data.elapsed || 0);
  const stage = data.stage || (busy ? 'Starting simulation' : 'Ready to start');
  const prefix = running && data.index ? data.index + ' / ' + data.total + ' · ' : '';
  $('#phase').textContent = data.state === 'error' ? 'Failed · ' + stage : prefix + stage;
  showError(data.error);
  $('#timeline').hidden = !data.stages;
  if (!data.stages) $('#stages').hidePopover?.();
  if (data.stages) {
    const stages = $('#stages');
    if (changed || !stages.childElementCount) {
      stages.replaceChildren(...data.stages.map(([, label]) => {
        const li = document.createElement('li');
        li.textContent = label;
        li.append(document.createElement('small'));
        return li;
      }));
    }
    data.stages.forEach(([key], i) => {
      const item = stages.children[i];
      const current = key === data.key && !(key in times);
      item.className = current ? 'moving' : '';
      item.lastChild.textContent = key in times ? 'T+' + clock(times[key]) :
        current ? (running ? 'Running' : 'Failed') : 'Pending';
    });
  }
  for (const card of document.querySelectorAll('article')) {
    const stamp = card.id === 'input' ? 0 : times[card.id];
    card.querySelector('time').textContent = stamp == null ? '' : 'T+' + clock(stamp);
  }
  if ($('#plan p').textContent !== (data.plan || '')) $('#plan p').textContent = data.plan || '';
  setMedia($('#input img'), '/input/' + scene.value);
  for (const key of ['goal','gt','masks','layout','result']) {
    const source = key === 'result' ? (data.refined ? 'refined' : 'placement') : key;
    setMedia($('#' + key + ' img'), key in times ? '/result/' + folder + '/' + source : null);
  }
  toggle.hidden = !data.refined;
  if ('video' in times) showVideo();
  else setMedia(video, null);
  for (const key of ['recgen','rgbtrack']) {
    const row = data[key], ring = $('#' + key + ' strong');
    ring.textContent = row ? row.done + '/' + row.total : '–/–';
    ring.style.setProperty('--ratio', row?.total ? (100 * row.done / row.total) + '%' : '0%');
    const label = data.key !== key ? 'Waiting to start' : data.error ? 'Failed' : 'Loading model…';
    $('#' + key + ' span').textContent = key in times ? 'Completed' : row?.current?.replaceAll('_', ' ') || label;
  }
  const list = $('#moves ol');
  const moves = data.moves || [];
  if (changed || moves.length !== list.children.length) {
    list.replaceChildren(...moves.map(move => {
      const li = document.createElement('li'), kind = document.createElement('small');
      li.textContent = move.name.replaceAll('_', ' ');
      kind.textContent = {buffer:'Temporary', group:'Group', goal:'Target'}[move.kind];
      li.append(kind);
      return li;
    }));
  }
  Array.from(list.children).forEach((item, i) => {
    if (data.skipped?.includes(i)) {
      item.className = '';
      item.lastChild.textContent = 'Skipped';
    } else item.className = i < data.moving ? 'done' : running && i === data.moving ? 'moving' : '';
  });
  const targets = {goalObjects:'plan', constraints:'masks', preview:'layout', depth:'layout',
    matching:'rgbtrack', se3:'rgbtrack', support:'layout', poses:'layout', teleport:'moves'};
  let key = targets[data.key] || data.key;
  if (key === 'plan' && 'plan' in times) key = 'goal';
  if (key === 'moves' && 'video' in times) key = 'video';
  const card = running && key ? $('#' + key) : null;
  if (card !== activeCard || changed) {
    $('article.active')?.classList.remove('active');
    card?.classList.add('active');
    links.forEach((link,i) => link.setAttribute('aria-current', columns[i].contains(card)));
    if (card) focusColumn(columns.indexOf(card.closest('section')));
    else if (done && !changed) focusColumn(5);
    activeCard = card;
  }
  if (data.log) {
    const atEnd = !offset || log.scrollHeight - log.scrollTop - log.clientHeight < 15;
    if (!offset) log.textContent = '';
    log.append(data.log);
    if (atEnd) log.scrollTop = log.scrollHeight;
    offset = data.offset;
  } else if (details.open && !log.textContent) {
    log.textContent = data.archive ? 'Archived run · no live log' : 'Waiting for log…';
  }
}

async function poll() {
  clearTimeout(timer);
  const version = ++revision;
  const url = '/status/' + scene.value + (details.open ? '?offset=' + offset + '&folder=' + (folder || '') : '');
  try {
    const response = await fetch(url, {cache:'no-store'});
    if (!response.ok) throw Error('Status unavailable (' + response.status + ')');
    const data = await response.json();
    if (version !== revision) return;
    render(data);
  } catch (error) {
    if (version === revision) showError(error.message);
  }
  if (version === revision) timer = setTimeout(poll, 1000);
}
scene.onchange = () => {
  start.disabled = true;
  delete promptBox.dataset.loaded;
  offset = 0;
  focusColumn(0);
  poll();
};
details.ontoggle = poll;
promptBox.oninput = () => { start.disabled = busy || !promptBox.value.trim(); };
$('form').onsubmit = async event => {
  event.preventDefault();
  ++revision;
  clearTimeout(timer);
  scene.disabled = promptBox.disabled = start.disabled = true;
  start.textContent = 'Starting…';
  try {
    const response = await fetch('/run/' + scene.value, {
      method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({prompt:promptBox.value})
    });
    if (!response.ok) throw Error((await response.json()).error);
    offset = 0;
    focusColumn(0);
    await poll();
  } catch (error) {
    showError(error.message);
    scene.disabled = promptBox.disabled = start.disabled = false;
    start.textContent = 'Retry';
    timer = setTimeout(poll, 5000);
  }
};
poll();
