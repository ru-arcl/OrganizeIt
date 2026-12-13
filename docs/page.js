'use strict';

const $ = selector => document.querySelector(selector);
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const navButton = $('.menu');
function closeNav() { navButton.setAttribute('aria-expanded', 'false'); }
navButton.onclick = () => navButton.setAttribute('aria-expanded', navButton.getAttribute('aria-expanded') !== 'true');
document.addEventListener('click', e => { if (!navButton.contains(e.target)) closeNav(); });
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && navButton.getAttribute('aria-expanded') === 'true') {
    closeNav();
    navButton.focus();
  }
});
const navLinks = [...document.querySelectorAll('.nav-links a[href^="#"]')];
function highlightSection() {
  const atEnd = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
  const current = atEnd ? navLinks.at(-1) : navLinks.filter(a => $(a.hash).getBoundingClientRect().top <= 120).at(-1);
  navLinks.forEach(a => {
    if (a === current) a.setAttribute('aria-current','location');
    else a.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll', highlightSection, {passive:true});
highlightSection();

const overview = $('#project-video');
const cover = $('#watch');
overview.hidden = true;
cover.hidden = false;
cover.onclick = () => {
  cover.hidden = true;
  overview.hidden = false;
  overview.focus({preventScroll:true});
  overview.play().catch(() => { overview.controls = true; });
};
overview.onended = () => {
  overview.hidden = true;
  cover.hidden = false;
};

// Scene IDs, object counts, prompts and seating are from metadata/scene_index.csv.
const scenes = [
  ["Breakfast bar", "oi_0029", 12, "We want to take our time finishing brunch and have some more coffee. (Both of us: near side, left and right.)"],
  ["Dining table", "oi_0163", 8, "It's just the two of us for dinner tonight. Please set the table for both of us. (Me: near side, center. Other diner: far side, center.)"],
  ["Kitchen counter", "oi_0293", 10, "I'm going to learn salad making on phone. I've put out all veg and seasonings I could find. (Me: near side)"],
  ["Living room", "oi_0498", 7, "I'd like to relax after work by watching a variety show and eating some fruit. (Me: near side, center.)"],
  ["Bedside table", "oi_0530", 6, "I'm waiting to get sleepy and want to read a little longer, drink some warm water, and maybe take a sleep aid. (Bed: right.)"],
  ["Study desk", "oi_0640", 10, "I am going to do my homework. (Me: near side, center.)"],
  ["Craft table", "oi_0794", 7, "I want to finish making this holiday card before tomorrow. (Me: near side, center.)"],
  ["Office desk", "oi_0904", 7, "I need to finish preparing the event materials this afternoon. (Me: near side, center.)"],
  ["Reception desk", "oi_0945", 9, "I'm checking a new member's class schedule. (Me: near side, center. New member: far side, center.)"],
  ["Tea station", "oi_0975", 6, "My clients just arrived. I'll make tea while we discuss our collaboration. (Me: near side. Client 1: far side, left. Client 2: far side, right.)"]
];
const robots = [
  ['Dining table','dining','The preview shows three place settings. The robot uses the two sets of dishes it actually sees.'],
  ['Kitchen counter','kitchen','The robot groups the dishes on the left and lines up the seasonings on the right.'],
  ['Study desk','desk','The robot puts the loose pens into the holder and clears the center of the desk.'],
  ['Workbench','bench','The robot groups the tape rolls together and places the screwdrivers in a parallel row.']
];

function carousel(root, choices, update, thumbnails = false) {
  const items = choices.map(([label,key], i) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.title = label;
    button.setAttribute('aria-label', label);
    if (thumbnails) {
      const image = new Image();
      image.alt = '';
      image.loading = 'lazy';
      image.src = 'img/scenes/' + key + '-tidy.webp';
      button.append(image);
    } else button.textContent = label;
    button.onclick = () => show(i);
    return button;
  });
  const strip = root.querySelector('[role=group].thumbs, .robot-options');
  strip.append(...items);
  let active = -1;
  function show(index) {
    const next = (index + choices.length) % choices.length;
    if (active === next) return;
    active = next;
    items.forEach((b, i) => b.setAttribute('aria-pressed', i === active));
    const button = items[active];
    if (strip.scrollWidth > strip.clientWidth) {
      const shift = button.getBoundingClientRect().left - strip.getBoundingClientRect().left;
      strip.scrollTo({left: strip.scrollLeft + shift - (strip.clientWidth - button.offsetWidth) / 2,
                      behavior: reducedMotion.matches ? 'instant' : 'smooth'});
    }
    update(choices[active], active + 1, choices.length);
  }
  root.querySelectorAll('[data-step]').forEach(b => {
    b.onclick = () => show(active + Number(b.dataset.step));
  });
  root.addEventListener('keydown', e => {
    if (e.target.matches('input,video') || e.altKey || e.metaKey || e.ctrlKey) return;
    const destination = {ArrowLeft:active-1, ArrowRight:active+1, Home:0, End:items.length-1}[e.key];
    if (destination === undefined) return;
    e.preventDefault();
    show(destination);
    if (strip.contains(e.target)) items[active].focus({preventScroll:true});
  });
  let start;
  root.addEventListener('touchstart', e => {
    start = e.touches.length === 1 && !e.target.closest('.thumbs,input,video,[data-mode=slider]') ? e.touches[0] : null;
  }, {passive:true});
  root.addEventListener('touchend', e => {
    if (!start) return;
    const dx = e.changedTouches[0].clientX - start.clientX;
    const dy = e.changedTouches[0].clientY - start.clientY;
    if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy) * 1.6) show(active + (dx < 0 ? 1 : -1));
    start = null;
  }, {passive:true});
  show(0);
}

const stage = $('#scene-stage');
const split = stage.querySelector('input');
function positionDivider() {
  stage.style.setProperty('--split', split.value + '%');
  split.setAttribute('aria-valuetext', split.value + '% messy, ' + (100 - split.value) + '% tidy');
}
split.oninput = positionDivider;
carousel($('#scene-card'), scenes, ([title,id,count,prompt], number, total) => {
  const [request, where] = prompt.split(' (');
  $('#scene-title').textContent = title;
  $('#scene-meta').textContent = id + ' · ' + count + ' objects';
  $('#scene-count').textContent = 'Scene ' + number + ' of ' + total;
  $('#request').textContent = '“' + request + '”';
  $('#seating').textContent = where.slice(0, -1);
  for (const [name, type] of [['input','messy'],['tidy','tidy']]) {
    const img = $('#' + name + '-img');
    img.src = 'img/scenes/' + id + '-' + type + '.webp';
    img.alt = title + (type === 'messy' ? ' before tidying' : ' arranged by a human');
  }
  split.value = 50;
  positionDivider();
}, true);
const modeButtons = document.querySelectorAll('button[data-mode]');
function setMode(mode) {
  stage.dataset.mode = mode;
  modeButtons.forEach(b => b.setAttribute('aria-pressed', b.dataset.mode === mode));
}
modeButtons.forEach(button => button.onclick = () => setMode(button.dataset.mode));
if (matchMedia('(max-width: 620px)').matches) setMode('slider');

const clip = $('#robot-vid');
let visible = false;
let resume = true;
function playRobot() {
  if (visible && resume && !reducedMotion.matches) clip.play().catch(() => {});
}
carousel($('#robot-card'), robots, ([title,key,description], number, total) => {
  for (const state of ['messy','goal','result']) {
    const img = $('#i-' + state);
    img.src = 'img/' + key + '-' + state + '.jpg';
    img.parentElement.href = img.src;
    img.alt = title + ', ' + img.nextElementSibling.textContent.toLowerCase();
  }
  const heading = document.createElement('strong');
  heading.textContent = title + '. ';
  $('#robot-note').replaceChildren(heading, description);
  $('#robot-count').textContent = number + ' / ' + total;
  clip.setAttribute('aria-label', title + ' robot demonstration at 32 times normal speed');
  clip.poster = 'vid/' + key + '.jpg';
  if (clip.getAttribute('src') !== 'vid/' + key + '.mp4') {
    clip.src = 'vid/' + key + '.mp4';
    resume = true;
    playRobot();
  }
});
new IntersectionObserver(([entry]) => {
  visible = entry.isIntersecting;
  if (visible) playRobot();
  else if (!clip.paused) { resume = true; clip.pause(); }
}, {threshold:0.15}).observe(clip);
clip.onpause = () => { if (visible && clip.readyState > 0) resume = false; };
clip.onplay = () => { resume = true; };
$('#insight').addEventListener('toggle', e => {
  if (!e.target.open) e.target.querySelectorAll('video').forEach(video => video.pause());
});

// Columns follow the paper: win, loss, tie and inconsistency (percent).
const benchmarks = [
  {title:'OrganizeIt dataset · 1,000 scenes',heading:'Comparison',rows:[
    ['Perception only',[56.6,17.7,6,19.7],[43.5,22.1,11.8,22.6]],
    ['VLM with goal',[52.9,20,1.6,25.5],[47,21.4,1.8,29.8]],
    ['VLM without goal',[59.8,20.1,0.5,19.6],[47.8,25.1,0.4,26.7]],
    ['Human reference',[23.6,60.4,0.2,15.8],[32.5,46.6,0.5,20.4]]
  ],note:'GPT-5.5 compared the full system with three variants and a human-authored reference.'},
  {title:'OrganizeIt vs. SG-Bot · 90 scenes',heading:'Judge',rows:[
    ['GPT-5.5',[52.2,31.1,0,16.7],[57.8,13.3,0,28.9]],
    ['Claude Opus 4.8',[47.8,28.9,5.6,17.8],[46.7,27.8,12.2,13.3]],
    ['Gemini 3.1 Pro',[52.2,34.4,10,3.3],[45.6,34.4,1.1,18.9]]
  ],note:'Both systems used the same scene graph and the same executor on SG-Bot’s benchmark.'}
];
const criteria = document.querySelectorAll('[data-criterion]');
function results(button) {
  criteria.forEach(b => b.setAttribute('aria-pressed', b === button));
  $('#results-tables').innerHTML = benchmarks.map(({title, heading, rows, note}) => {
    const body = rows.map(([label,tid,int]) => {
      const values = button.dataset.criterion === 'tid' ? tid : int;
      const preferred = values[0] > values[1] ? 0 : 1;
      return '<tr><th scope="row">' + label + '</th>' + values.map((v,i) =>
        '<td class="' + (preferred === i ? 'strong' : '') + '">' + v.toFixed(1) + '%</td>').join('') + '</tr>';
    }).join('');
    return '<h3>' + title + '</h3><div class="table-wrap" tabindex="0"><table aria-label="' + title + ', ' +
      button.textContent + '"><thead><tr><th>' + heading +
      '</th><th>Win</th><th>Loss</th><th>Tie</th><th><span class="wide">Inconsistent</span>' +
      '<abbr class="short" title="Inconsistent">Inc.</abbr></th></tr></thead><tbody>' +
      body + '</tbody></table></div><p>' + note + '</p>';
  }).join('');
}
criteria.forEach(button => button.onclick = () => results(button));
results(criteria[0]);

const lightbox = $('#image-view');
document.querySelectorAll('[data-zoom]').forEach(link => link.onclick = e => {
  if (e.metaKey || e.ctrlKey || !lightbox.showModal) return;
  e.preventDefault();
  const large = lightbox.querySelector('img');
  large.src = link.href;
  large.alt = link.querySelector('img').alt;
  lightbox.showModal();
});
lightbox.onclick = e => { if (e.target === lightbox) lightbox.close(); };
$('#copy').onclick = async () => {
  const code = $('#bibtext');
  const label = $('#copy span');
  try {
    await navigator.clipboard.writeText(code.textContent);
    label.textContent = 'Copied';
  } catch {
    const range = new Range();
    range.selectNodeContents(code);
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    label.textContent = 'Press Ctrl/Cmd+C';
  }
  setTimeout(() => label.textContent = 'Copy', 2200);
};
