"""Tiny local browser interface for FoodBalance."""

from __future__ import annotations

from dataclasses import asdict
from datetime import date
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import tempfile
from urllib.parse import parse_qs, unquote, urlparse

from app import (
    Questionnaire,
    cancel_pending_action,
    chat_turn,
    clear_chat_session,
    confirm_pending_action,
    daily_targets,
    delete_plan,
    delete_weight,
    format_pending_summary,
    get_chat_messages,
    get_daily_summary,
    get_pending_action,
    get_period_stats,
    get_plans,
    get_profile,
    get_weight_history,
    list_users,
    list_workout_activities,
    save_prediction,
    save_weight,
    save_workout,
)
from app.drafts import (
    entry_change,
    missing_meal_info,
    preference_change,
    save_preferences,
    save_targets,
    save_week,
)
from app.history import DB_PATH, apply_entry_change, get_saved_targets, transaction
from app.planning import merge_exclusions, plan_week_from_targets
from app.guardrails import check_input
from app.recognition import describe_meal, draft_from_label, estimate_photo, read_label
from app.workouts import build_workout_entry

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = int(os.environ.get("FOODBALANCE_PORT", "8000"))

PAGE = r'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FoodBalance</title><style>
:root{font:16px/1.5 system-ui,-apple-system,sans-serif;color:#202820;background:#f4f6f1;--green:#316747;--pale:#e5eee4;--line:#dce3da}*{box-sizing:border-box}body{margin:0}.wrap{max-width:980px;margin:auto;padding:28px 20px 60px}header{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:22px}h1{font-size:27px;margin:0}header p{margin:2px 0;color:#6b756d;font-size:14px}.nav{display:flex;gap:8px;flex-wrap:wrap}button,.tab{border:0;border-radius:12px;padding:11px 16px;background:var(--green);color:white;font:inherit;font-weight:650;cursor:pointer}.tab{background:white;color:#435249;border:1px solid var(--line)}.tab.active{background:var(--green);color:white}.card{background:white;border:1px solid var(--line);border-radius:18px;padding:20px;margin:14px 0;box-shadow:0 3px 12px #24382208}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.stat{background:#f6f8f5;border-radius:14px;padding:14px}.stat b{display:block;font-size:22px}.muted{color:#778178;font-size:14px}.row{display:flex;justify-content:space-between;align-items:center;gap:12px}.meal{padding:12px 0;border-bottom:1px solid #eef0ed}.meal:last-child{border:0}label{display:block;margin:10px 0 5px;font-weight:600}input,select,textarea{width:100%;padding:11px 12px;border:1px solid #cfd8ce;border-radius:10px;font:inherit;background:white}textarea{min-height:80px}form{max-width:620px}.actions{display:flex;gap:9px;align-items:center;margin-top:16px;flex-wrap:wrap}.secondary{background:#edf2eb;color:#304536}.danger{color:#ae3d30}.hidden{display:none}.chips{display:flex;gap:8px;flex-wrap:wrap}.notice{padding:12px 14px;background:#fff7df;border-radius:12px;color:#675326;margin:12px 0}.food{margin:12px 0;padding:14px;background:#f6f8f5;border-radius:12px}.day{padding:14px 0;border-bottom:1px solid var(--line)}h2{font-size:20px;margin:0 0 12px}h3{font-size:17px;margin:8px 0}.preview{border:1px solid var(--line);border-radius:14px;padding:16px;margin-top:15px}.chatlog{display:flex;flex-direction:column;gap:10px;max-height:460px;overflow:auto;padding:8px 0;margin-bottom:12px}.msg{max-width:82%;padding:11px 14px;border-radius:14px;white-space:pre-wrap;line-height:1.45}.msg.user{align-self:flex-end;background:var(--green);color:white}.msg.assistant{align-self:flex-start;background:#f1f5ef;color:#202820}.pending{border:1px solid #d9c585;background:#fffaf0;border-radius:14px;padding:14px;margin:12px 0}.inline3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px}.inline2{display:grid;grid-template-columns:2fr 1fr;gap:8px}.inline5{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}.inline5 label{font-size:13px;margin:6px 0 3px}.userbar{display:flex;align-items:center;gap:6px}.userbar select{width:auto;min-width:110px;padding:7px 10px;font-size:14px}.userbar button{padding:7px 11px;font-size:14px}.chart{width:100%;height:auto;display:block;margin:10px 0}.bar-row{display:grid;grid-template-columns:64px 1fr 90px;gap:10px;align-items:center;margin:6px 0;font-size:14px}.bar-track{height:12px;background:#edf2eb;border-radius:999px;overflow:hidden}.bar-fill{height:100%;background:var(--green);border-radius:999px}.bar-fill.over{background:#c57b27}.pill-row{display:flex;gap:8px;margin-bottom:12px}.saved-plan{padding:10px 0;border-bottom:1px solid #eef0ed}.saved-plan:last-child{border:0}.saved-plan>div:first-child{min-width:0}.saved-plan .actions{flex-shrink:0;flex-wrap:nowrap}.inline-err{margin:10px 0 0}@media(max-width:620px){.grid,.inline3,.inline2,.inline5{grid-template-columns:repeat(2,1fr)}.bar-row{grid-template-columns:56px 1fr 78px}header{align-items:flex-start;flex-direction:column}.wrap{padding:18px 14px 45px}}
</style></head><body><main class="wrap"><header><div><h1>🥗 FoodBalance</h1><p>Дневник питания, тренировки и чат-ассистент</p></div><div class="nav"><div class="userbar"><select id="userswitch" title="Профиль пользователя" aria-label="Профиль пользователя"></select><button type="button" class="secondary" id="useradd" title="Новый профиль">+</button></div><button class="tab active" data-view="today">Сегодня</button><button class="tab" data-view="chat">Чат</button><button class="tab" data-view="add">Добавить еду</button><button class="tab" data-view="week">Меню на неделю</button><button class="tab" data-view="progress">Прогресс</button><button class="tab" data-view="targets">Мои цели</button></div></header>
<div id="status" class="muted"></div><section id="today"></section><section id="chat" class="hidden"></section><section id="add" class="hidden"></section><section id="week" class="hidden"></section><section id="progress" class="hidden"></section><section id="targets" class="hidden"></section></main>
<script>
const $=(s,root=document)=>root.querySelector(s), esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const names={calories_kcal:['Калории','ккал'],protein_g:['Белки','г'],fat_g:['Жиры','г'],carbs_g:['Углеводы','г']};
const weekdays={monday:'Понедельник',tuesday:'Вторник',wednesday:'Среда',thursday:'Четверг',friday:'Пятница',saturday:'Суббота',sunday:'Воскресенье'};
let currentUser = 'local';
try { currentUser = localStorage.getItem('foodbalance_user') || 'local'; } catch {}
let statsDays = 7;
let selectedDate = '';
let activeView = 'today';
function userHeaders(extra={}) { return {...extra, 'X-FoodBalance-User': encodeURIComponent(currentUser)}; }
function formatDate(iso){if(!iso)return new Date().toLocaleDateString('ru-RU',{day:'numeric',month:'long'});const [y,m,d]=iso.split('-').map(Number);return new Date(Date.UTC(y,m-1,d)).toLocaleDateString('ru-RU',{day:'numeric',month:'long',timeZone:'UTC'})}
function formatShortDate(iso){const [y,m,d]=iso.split('-').map(Number);return new Date(Date.UTC(y,m-1,d)).toLocaleDateString('ru-RU',{day:'2-digit',month:'2-digit',timeZone:'UTC'})}
function todayIso(){const d=new Date(),tz=d.getTime()+(d.getTimezoneOffset()*60000)+3*3600000;return new Date(tz).toISOString().slice(0,10)}
function value(n,k){let v=n?.[k];return v==null?'—':`${Math.round(v*10)/10} ${names[k][1]}`}
function stats(n){return `<div class="grid">${Object.keys(names).map(k=>`<div class="stat"><span class="muted">${names[k][0]}</span><b>${value(n,k)}</b></div>`).join('')}</div>`}
function missingNotice(missing){if(!missing)return '';const labels={calories_kcal:'калории',protein_g:'белки',fat_g:'жиры',carbs_g:'углеводы'};const parts=Object.entries(labels).filter(([k])=>missing[k]>0).map(([k,l])=>`${l} (${missing[k]})`);return parts.length?`<div class="notice">Не во всех блюдах указаны ${parts.join(', ')}. Итоги и остаток могут быть неточными.</div>`:''}
function bindNutrientRecalc(fields, rawBases, onChange) {
  const bases = (rawBases || []).filter(b => b.mass_g > 0);
  const manual = new Set();
  for (const key of Object.keys(names)) {
    fields[key].oninput = () => { manual.add(key); if (onChange) onChange(); };
  }
  fields.mass_g.oninput = () => {
    const grams = fields.mass_g.valueAsNumber;
    const basis = bases.find(b => b.mass_g === grams) || bases[0];
    if (basis) {
      for (const key of Object.keys(names)) {
        if (manual.has(key)) continue;
        const val = basis.nutrients?.[key];
        fields[key].value = grams > 0 && val != null
          ? Math.round(val * grams / basis.mass_g * 1000) / 1000 : '';
      }
    }
    if (onChange) onChange();
  };
}
function bindPortion(form, draft, advance) {
  const fields = form.elements;
  bindNutrientRecalc(fields, draft.bases);
  form.onsubmit = async event => {
    event.preventDefault();
    const button = $('button', form);
    if (button.disabled) return;
    if (fields.mass_g.value === '' && fields.calories_kcal.value === '') {
      error(new Error('Укажи массу или калорийность блюда перед сохранением.'));
      fields.mass_g.focus();
      return;
    }
    button.disabled = true;
    $('#skipMeal').disabled = true;
    const prediction = {product: fields.product.value};
    for (const key of ['mass_g', ...Object.keys(names)]) {
      prediction[key] = fields[key].value === '' ? null : fields[key].valueAsNumber;
    }
    try {
      await postJSON('/api/save', {prediction});
      advance(true);
    } catch (err) {
      button.disabled = false;
      $('#skipMeal').disabled = false;
      error(err);
    }
  };
}
function postJSON(path, data) {
  return api(path, {method:'POST', headers:userHeaders({'Content-Type':'application/json'}), body:JSON.stringify(data)});
}
function labelDetails(l,estimate){if(!l)return '';let cols=[['На 100 г',l.per_100g],['На порцию',l.per_serving]].filter(x=>x[1]);return `<div class="food"><b>Распознано на этикетке</b>${cols.length?cols.map(([title,b])=>`<div class="meal"><b>${title}${title==='На порцию'&&b.mass_g?` · ${b.mass_g} г`:''}</b><div class="muted">${Object.keys(names).map(k=>`${names[k][0]}: ${value(b,k)}`).join(' · ')}</div></div>`).join(''):'<p class="muted">Числовые значения КБЖУ на этикетке не распознаны.</p>'}</div>${estimate?`<div class="food"><b>По названию (ориентировочно)</b><div class="muted">На 100 г: ${Object.keys(names).map(k=>`${names[k][0]}: ${value(estimate.per_100g,k)}`).join(' · ')}</div>${estimate.per_serving?`<div class="muted">На указанную порцию (${estimate.per_serving.mass_g} г): ${Object.keys(names).map(k=>`${names[k][0]}: ${value(estimate.per_serving,k)}`).join(' · ')}</div>`:''}</div>`:''}`}
function pendingDetails(a){if(!a)return '';const p=a.payload||{},notes=(a.notes||[]).map(n=>`<div class="muted">${esc(n)}</div>`).join('');if(a.kind==='meal')return notes;if(a.kind==='targets')return `<div class="muted">Профиль: ${esc(p.profile?.age_years)} лет, ${esc(p.profile?.height_cm)} см, ${esc(p.profile?.weight_kg)} кг</div>${p.profile?.food_preferences?`<div class="muted">Предпочтения: ${esc(p.profile.food_preferences)}</div>`:''}${p.profile?.food_exclusions?`<div class="muted">Исключения: ${esc(p.profile.food_exclusions)}</div>`:''}${notes}`;if(a.kind==='week_plan')return `<div style="max-height:320px;overflow:auto;margin-top:8px">${renderWeek(p, true, {hideHeader:true})}</div>${notes}`;return notes}
async function api(url,opts={}){const headers=userHeaders(opts.headers||{});let r=await fetch(url,{...opts,headers}),j=await r.json();if(!r.ok)throw Error(j.error||'Ошибка');return j}
function error(e){$('#status').innerHTML=`<div class="notice">${esc(e.message)}</div>`}
function chatError(e){const box=$('#chaterror');if(!box){error(e);return}box.innerHTML=e?`<div class="notice inline-err">${esc(e.message||e)}</div>`:''}
async function loadUsers() {
  try {
    const data = await api('/api/users');
    const list = data.users.includes(currentUser) ? data.users : [...data.users, currentUser];
    const sel = $('#userswitch');
    sel.innerHTML = list.map(u => `<option value="${esc(u)}" ${u === currentUser ? 'selected' : ''}>${esc(u === 'local' ? 'Основной (local)' : u)}</option>`).join('');
    sel.onchange = () => switchUser(sel.value);
    $('#useradd').onclick = () => {
      const name = prompt('Имя нового профиля (буквы, цифры, «-», «_», «.»):');
      if (!name) return;
      const trimmed = name.trim();
      if (!trimmed || trimmed.length > 64 || !/^[\p{L}\p{N}_.-]+$/u.test(trimmed)) {
        error(new Error('Имя профиля: до 64 символов (буквы, цифры, «-», «_», «.»).'));
        return;
      }
      switchUser(trimmed);
    };
  } catch {}
}
function switchUser(name) {
  currentUser = name || 'local';
  selectedDate = '';
  try { localStorage.setItem('foodbalance_user', currentUser); } catch {}
  delete $('#add').dataset.ready;
  $('#add').innerHTML = '';
  delete $('#week').dataset.profile;
  delete $('#week').dataset.planId;
  $('#week').innerHTML = '';
  $('#chat').innerHTML = '';
  loadUsers();
  show(activeView);
}
const plurals = new Intl.PluralRules('ru');

function counted(n, one, few, many) {
  const forms = {one, few, many};
  return `${n} ${forms[plurals.select(n)] || many}`;
}

function entryButtons(kind, index) {
  return `<div class="actions" data-kind="${kind}" data-index="${index}">
    <button class="secondary" data-action="edit">Изменить</button>
    <button class="secondary" data-action="delete">Удалить</button>
  </div>`;
}

async function changeEntry(button, day) {
  const {kind, index} = button.parentElement.dataset;
  const meal = kind === 'meal';
  const row = meal ? day.entries[index] : day.workouts[index];
  const name = meal ? row.product : row.activity_name;
  const action = button.dataset.action;
  const change = {kind, action, entry_id: row.entry_id || row.workout_id, before: row};
  if (action === 'delete') {
    if (!confirm(`Удалить «${name}»?`)) return;
  } else {
    const unit = meal ? 'масса, г' : 'длительность, мин';
    const value = prompt(`${name}: новая ${unit}`, row.mass_g ?? row.duration_min ?? '');
    if (value === null) return;
    change.amount = Number(value.replace(',', '.'));
  }
  button.disabled = true;
  try {
    await postJSON('/api/entries/change', change);
    await today();
  } catch (err) {
    button.disabled = false;
    error(err);
  }
}

function mealRow(meal, index) {
  const mass = meal.mass_g ? Math.round(meal.mass_g) + ' г · ' : '';
  return `<div class="meal row">
    <div><b>${esc(meal.product)}</b>
      <div class="muted">${mass}${value(meal, 'calories_kcal')}</div>
    </div>
    ${entryButtons('meal', index)}
    <span class="muted">Б ${value(meal, 'protein_g')} · Ж ${value(meal, 'fat_g')} · У ${value(meal, 'carbs_g')}</span>
  </div>`;
}

function workoutRow(workout, index) {
  const kind = workout.kind === 'cardio' ? 'Кардио' : 'Силовая';
  return `<div class="meal row">
    <div><b>${esc(workout.activity_name)}</b>
      <div class="muted">${kind} · ${workout.duration_min} мин</div>
    </div>
    ${entryButtons('workout', index)}
    <span class="muted">−${Math.round(workout.estimated_kcal)} ккал</span>
  </div>`;
}

async function today() {
  try {
    const query = selectedDate ? '?date=' + encodeURIComponent(selectedDate) : '';
    const day = await api('/api/today' + query);
    $('#status').textContent = '';
    const isToday = day.date === todayIso();
    const {entries, workouts, burned_kcal} = day;
    const counts = [
      counted(entries.length, 'блюдо', 'блюда', 'блюд'),
      counted(workouts.length, 'тренировка', 'тренировки', 'тренировок'),
    ];
    if (burned_kcal) counts.push(`сожжено ~${Math.round(burned_kcal)} ккал`);
    const meta = entries.length || workouts.length ? `<div class="muted">${counts.join(' · ')}</div>` : '';
    const balance = day.targets
      ? `<h3>Осталось до цели${burned_kcal ? ' (с учетом тренировок)' : ''}</h3>${stats(day.remaining)}`
      : '<div class="notice">Заполни «Мои цели», чтобы видеть остаток и учитывать тренировки.</div>';
    const workoutForm = isToday ? `
        <p class="muted" style="margin:0 0 8px">Добавляй только нагрузку сверх привычной активности из анкеты.</p>
        <form id="wkform" style="margin-top:8px">
          <div class="inline2">
            <div>
              <label for="wkdesc">Описание тренировки</label>
              <input id="wkdesc" name="description" placeholder="Например, бег трусцой" maxlength="200" required>
            </div>
            <div>
              <label for="wkminutes">Длительность, мин</label>
              <input id="wkminutes" name="duration_min" type="number" min="1" max="600" step="0.1" required>
            </div>
          </div>
          <div class="actions"><button class="secondary">Добавить тренировку</button></div>
        </form>` : '<p class="muted" style="margin-top:8px">Новые блюда и тренировки добавляются на сегодня.</p>';

    $('#today').innerHTML = `
      <div class="card">
        <div class="row">
          <div><h2>${isToday ? 'Сегодня' : 'Дневник'} · ${esc(formatDate(day.date))}</h2>${meta}</div>
          <div class="actions" style="margin:0">
            <input type="date" id="todaydate" value="${esc(day.date)}" style="width:auto;padding:8px 10px" aria-label="Дата дневника">
            ${isToday ? '<button onclick="show(\'add\')">+ Добавить</button>' : '<button type="button" class="secondary" id="gotoday">Сегодня</button>'}
          </div>
        </div>
        <div style="margin:18px 0">${stats(day.totals)}</div>
        ${missingNotice(day.missing_counts)}
        ${balance}
        ${entries.map(mealRow).join('') || '<p class="muted">Пока пусто. Добавь блюдо текстом, по фото или в чате.</p>'}
      </div>
      <div class="card">
        <h3>${isToday ? 'Тренировки сегодня' : 'Тренировки за ' + esc(formatDate(day.date))}</h3>
        ${workouts.map(workoutRow).join('') || '<p class="muted">Тренировок пока нет.</p>'}
        ${workoutForm}
      </div>`;
    $('#todaydate').onchange = e => { selectedDate = e.target.value || ''; today(); };
    if ($('#gotoday')) $('#gotoday').onclick = () => { selectedDate = ''; today(); };
    if ($('#wkform')) $('#wkform').onsubmit = submitWorkout;
    for (const button of document.querySelectorAll('#today [data-action]')) {
      button.onclick = () => changeEntry(button, day);
    }
  } catch (err) {
    error(err);
  }
}

async function submitWorkout(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const button = $('button', form);
  if (button.disabled) return;
  button.disabled = true;
  button.textContent = 'Считаем расход…';
  try {
    const workout = Object.fromEntries(new FormData(form));
    workout.duration_min = Number(workout.duration_min);
    await postJSON('/api/workouts', workout);
    await today();
  } catch (err) {
    button.disabled = false;
    button.textContent = 'Добавить тренировку';
    error(err);
  }
}

function ensureChatShell() {
  if ($('#chatform')) return;
  $('#chat').innerHTML = `<div class="card">
    <div class="row">
      <div><h2>Чат-ассистент</h2><div class="muted">Помогу с дневником, меню и тренировками</div></div>
      <button type="button" class="secondary" id="chatreset">Очистить</button>
    </div>
    <div id="chatlog" class="chatlog"></div>
    <div id="chatpending"></div>
    <form id="chatform" style="max-width:none">
      <label>Сообщение</label>
      <textarea name="message" placeholder="Например: добавил 200 г творога, или: бегал 30 минут, или: сколько калорий осталось?"></textarea>
      <div class="inline3">
        <div><label>Вложение</label><select name="image_kind"><option value="">Без фото</option><option value="photo">Фото блюда</option><option value="label">Фото этикетки</option></select></div>
        <div id="chatfile" class="hidden"><label>Файл (JPEG/PNG)</label><input type="file" name="image" accept="image/jpeg,image/png"></div>
        <div id="chatgrams" class="hidden"><label>Масса, г</label><input type="number" name="grams" min="0.001" step="any" placeholder="Необязательно"></div>
      </div>
      <div id="chaterror"></div>
      <div class="actions"><button id="chatsend">Отправить</button><span class="muted">Изменения сохраняются только после подтверждения.</span></div>
    </form>
  </div>`;
  const cf = $('#chatform');
  const toggleFile = () => {
    const has = cf.image_kind.value !== '';
    cf.image.disabled = cf.grams.disabled = !has;
    $('#chatfile').classList.toggle('hidden', !has);
    $('#chatgrams').classList.toggle('hidden', !has);
  };
  cf.image_kind.onchange = toggleFile;
  toggleFile();
  $('#chatreset').onclick = async () => {
    chatError(null);
    try {
      await api('/api/chat/reset', {method:'POST'});
      await chatView();
    } catch (err) {
      chatError(err);
    }
  };
  cf.onsubmit = async e => {
    e.preventDefault();
    const b = e.submitter || $('#chatsend');
    const label = b.textContent;
    const fd = new FormData(cf);
    if (b.id === 'chatrevise') fd.set('revise_draft_id', b.value);
    b.disabled = true;
    b.textContent = 'Думаю…';
    chatError(null);
    try {
      const r = await fetch('/api/chat', {method:'POST', headers:userHeaders(), body:fd});
      const res = await r.json();
      if (!r.ok) throw Error(res.error || 'Ошибка');
      cf.reset();
      toggleFile();
      renderChat(res.messages ? res : await api('/api/chat'));
    } catch (err) {
      chatError(err);
    } finally {
      b.disabled = false;
      b.textContent = label;
    }
  };
}
function renderChat(d) {
  ensureChatShell();
  const msgs = (d.messages || []).map(m => `<div class="msg ${esc(m.role)}">${esc(m.content)}</div>`).join('');
  const log = $('#chatlog');
  log.innerHTML = msgs || '<div class="muted">Напиши, что съел, приложи фото или спроси про тренировки и баланс за сегодня.</div>';
  log.scrollTop = log.scrollHeight;

  const box = $('#chatpending');
  const action = d.pending_action;
  if (!action) {
    box.innerHTML = '';
    return;
  }
  const isMeal = action.kind === 'meal';
  const p = action.payload || {};
  const canRevise = isMeal && !action.is_label;
  const queue = (action.queue || []).map(item => item.payload.product || item.payload.activity_name || item.kind);
  const labelPartial = isMeal && action.is_label && !d.pending_hint && Object.keys(names).some(k => p[k] == null);
  const hint = d.pending_hint
    ? `<div class="notice" style="margin:6px 0">${esc(d.pending_hint)}</div>`
    : (labelPartial ? '<div class="muted" style="margin:4px 0">БЖУ прочитаны не полностью. При необходимости уточни значения ниже или напиши «На 100 г: ккал б ж у».</div>' : '');
  const mealInputs = isMeal ? `
    <div id="chatmealedits" style="margin:8px 0">
      <label style="margin:4px 0 3px;font-size:13px">Название</label>
      <input name="product" type="text" value="${esc(p.product || '')}" placeholder="Название продукта">
      <div class="inline5">
        <div><label>Масса, г</label><input name="mass_g" type="number" step="any" min="0.001" value="${p.mass_g ?? ''}" placeholder="г"></div>
        ${Object.keys(names).map(k => `<div><label>${names[k][0]}</label><input name="${k}" type="number" step="any" min="0" value="${p[k] ?? ''}" placeholder="${names[k][1]}"></div>`).join('')}
      </div>
    </div>` : '';
  box.innerHTML = `<div class="pending">
    <b>Черновик на подтверждение</b>
    <div style="margin:6px 0">${esc(d.pending_summary || '')}</div>
    ${hint}
    ${mealInputs}
    ${pendingDetails(action)}
    ${queue.length ? `<div>Далее · ${esc(queue.join(', '))}</div>` : ''}
    ${canRevise ? '<div class="muted">Напиши в поле сообщения, что заменить или добавить, и нажми «Пересчитать блюдо».</div>' : ''}
    <div class="actions" style="margin-top:10px">
      ${canRevise ? `<button type="submit" form="chatform" class="secondary" id="chatrevise" value="${esc(action.draft_id)}">Пересчитать блюдо</button>` : ''}
      <button type="button" id="chatconfirm">Подтвердить и сохранить</button>
      <button type="button" class="secondary" id="chatcancel">Отменить</button>
    </div>
  </div>`;

  const confirmBtn = $('#chatconfirm');
  const cancelBtn = $('#chatcancel');
  let dirty = false;
  let productDirty = false;
  let mealFields = null;
  if (isMeal) {
    const container = $('#chatmealedits');
    mealFields = {product: container.querySelector('[name="product"]')};
    for (const key of ['mass_g', ...Object.keys(names)]) {
      mealFields[key] = container.querySelector(`[name="${key}"]`);
    }
    const syncBtn = () => {
      const hasName = mealFields.product.value.trim().length > 0;
      const m = mealFields.mass_g.value !== '' && mealFields.mass_g.valueAsNumber > 0;
      const c = mealFields.calories_kcal.value !== '' && mealFields.calories_kcal.valueAsNumber >= 0;
      confirmBtn.disabled = !(hasName && m && c);
    };
    mealFields.product.oninput = () => { productDirty = true; dirty = true; syncBtn(); };
    bindNutrientRecalc(mealFields, action.bases, () => { dirty = true; syncBtn(); });
    syncBtn();
  }

  for (const kind of ['confirm', 'cancel']) {
    $('#chat' + kind).onclick = async () => {
      confirmBtn.disabled = cancelBtn.disabled = true;
      chatError(null);
      try {
        const body = {draft_id: action.draft_id};
        if (kind === 'confirm' && isMeal && dirty && mealFields) {
          body.edits = {};
          if (productDirty) body.edits.product = mealFields.product.value.trim();
          for (const key of ['mass_g', ...Object.keys(names)]) {
            body.edits[key] = mealFields[key].value === '' ? null : mealFields[key].valueAsNumber;
          }
        }
        await postJSON('/api/chat/' + kind, body);
        await chatView();
      } catch (err) {
        await chatView();
        chatError(err);
      }
    };
  }
}
async function chatView(){try{let d=await api('/api/chat');$('#status').textContent='';renderChat(d)}catch(e){chatError(e)}}
function show(v){activeView=v;document.querySelectorAll('section').forEach(x=>x.classList.toggle('hidden',x.id!==v));document.querySelectorAll('.tab').forEach(x=>x.classList.toggle('active',x.dataset.view===v));if(v==='today')today();if(v==='chat')chatView();if(v==='targets')targets();if(v==='add')addForm();if(v==='week')weekForm();if(v==='progress')progressView()}
document.querySelectorAll('.tab').forEach(x=>x.onclick=()=>show(x.dataset.view));
function reviewMeals(items, index = 0) {
  const draft = items[index];
  const meal = draft.prediction;
  const nutrients = Object.keys(names).map(key => `
    <div>
      <label>${names[key][0]}</label>
      <input name="${key}" type="number" step="any" min="0" value="${meal[key] ?? ''}">
    </div>`).join('');
  $('#foodresult').innerHTML = `
    <div class="preview">
      <h3>Позиция ${index + 1} из ${items.length}</h3>
      <div class="food">
        <b>${esc(meal.product || 'Название не распознано')}</b>
        <div class="muted">${value(meal,'calories_kcal')} · Б ${value(meal,'protein_g')} · Ж ${value(meal,'fat_g')} · У ${value(meal,'carbs_g')}</div>
        ${draft.notes.map(note => `<p class="muted">${esc(note)}</p>`).join('')}
      </div>
      ${labelDetails(draft.label, draft.label?.estimate)}
      <form id="confirm">
        <label>Название</label><input name="product" value="${esc(meal.product || '')}" required>
        <label>Масса, г</label><input name="mass_g" type="number" step="any" min="0.001" value="${meal.mass_g ?? ''}">
        <div class="grid">${nutrients}</div>
        <div class="actions">
          <button>Сохранить в дневник</button>
          <button type="button" class="secondary" id="skipMeal">Пропустить</button>
        </div>
      </form>
    </div>`;
  function advance(saved) {
    if (index + 1 < items.length) {
      reviewMeals(items, index + 1);
    } else {
      $('#foodresult').innerHTML = '';
      if (saved) show('today');
    }
  }
  $('#skipMeal').onclick = () => advance(false);
  bindPortion($('#confirm'), draft, advance);
}

function addForm(){if($('#add').dataset.ready)return;$('#add').dataset.ready='1';$('#add').innerHTML=`<div class="card"><h2>Добавить блюдо</h2><form id="food"><label>Как добавить?</label><select name="kind"><option value="text">Написать словами</option><option value="photo">Фото блюда</option><option value="label">Фото этикетки</option></select><div id="textinput"><label>Что съел и сколько?</label><textarea name="description" placeholder="Например: 150 г яблока или ложка оливкового масла"></textarea></div><div id="fileinput" class="hidden"><label>Выбери фото (JPEG или PNG, до 15 МБ)</label><input type="file" name="image" accept="image/jpeg,image/png"><label>Вес порции, г (необязательно)</label><input type="number" name="grams" min="0.001" step="any" placeholder="Например, 250"><label>Уточнение (необязательно)</label><input name="note" maxlength="500" placeholder="Например: без сахара, жарено на масле, 2 куска"></div><div class="actions"><button>Распознать и оценить</button></div></form><div id="foodresult"></div></div>`;let f=$('#food');f.kind.onchange=()=>{f.note.disabled=f.grams.disabled=f.image.disabled=f.kind.value==='text';$('#foodresult').innerHTML='';$('#textinput').classList.toggle('hidden',f.kind.value!=='text');$('#fileinput').classList.toggle('hidden',f.kind.value==='text')};f.kind.onchange();f.onsubmit=async e=>{e.preventDefault();let b=$('button',f);b.disabled=true;b.textContent='Обрабатываю…';$('#foodresult').innerHTML='';try{let fd=new FormData(f),r=await fetch('/api/preview',{method:'POST',headers:userHeaders(),body:fd}),d=await r.json();if(!r.ok)throw Error(d.error);reviewMeals([d, ...(d.additional || [])])}catch(e){$('#foodresult').innerHTML=`<div class="notice">${esc(e.message)}</div>`}finally{b.disabled=false;b.textContent='Распознать и оценить'}}}
async function targets() {
  try {
    const d = await api('/api/profile');
    const hasProfile = Boolean(d.profile);
    const prefsCard = hasProfile ? `<div class="card">
      <h3>Предпочтения и постоянные исключения</h3>
      <p class="muted">Меняются отдельно от анкеты — дневные цели остаются прежними.</p>
      <form id="prefsform">
        <label>Что предпочитаешь?</label>
        <input name="food_preferences" value="${esc(d.profile.food_preferences || '')}" placeholder="Например, рыбу и гречку">
        <label>Постоянные исключения</label>
        <input name="food_exclusions" value="${esc(d.profile.food_exclusions || '')}" placeholder="Например, арахис">
        <div class="actions"><button class="secondary">Сохранить настройки</button></div>
      </form>
      <div id="prefsresult"></div>
    </div>` : '';
    $('#targets').innerHTML = `<div class="card">
      <h2>Мои цели</h2>
      <p class="muted">Укажи обычную активность вместе с привычными тренировками. В дневник добавляй только нагрузку сверх привычной.</p>
      <form id="profile">
        <label>Возраст</label><input type="number" name="age_years" min="18" max="78" value="${d.profile?.age_years??30}" required>
        <label>Пол для расчёта</label><select name="sex"><option value="female" ${d.profile?.sex!=='male'?'selected':''}>Женский</option><option value="male" ${d.profile?.sex==='male'?'selected':''}>Мужской</option></select>
        <label>Рост, см</label><input name="height_cm" type="number" step="any" value="${d.profile?.height_cm??170}" required>
        <label>Вес, кг</label><input name="weight_kg" type="number" step="any" value="${d.profile?.weight_kg??70}" required>
        <label>Цель</label><select name="goal"><option value="lose" ${d.profile?.goal==='lose'?'selected':''}>Снизить вес</option><option value="maintain" ${d.profile?.goal==='maintain'||!d.profile?'selected':''}>Поддерживать вес</option><option value="gain" ${d.profile?.goal==='gain'?'selected':''}>Набрать вес</option></select>
        <label>Обычная активность</label><select name="activity"><option value="low" ${d.profile?.activity==='low'?'selected':''}>В основном сидячий день</option><option value="light" ${d.profile?.activity==='light'?'selected':''}>Легкая активность</option><option value="moderate" ${d.profile?.activity==='moderate'||!d.profile?'selected':''}>Умеренные тренировки или активная работа</option><option value="high" ${d.profile?.activity==='high'?'selected':''}>Высокая нагрузка</option></select>
        ${hasProfile ? '' : '<label>Что предпочитаешь?</label><input name="food_preferences" placeholder="Например, рыбу и гречку"><label>Что исключить?</label><input name="food_exclusions" placeholder="Например, арахис">'}
        <div class="actions"><button>Рассчитать и сохранить цели</button></div>
      </form>
      <div id="targetresult">${d.targets?`<h3>Текущая цель на день</h3>${stats(d.targets)}`:''}</div>
    </div>${prefsCard}`;
    $('#profile').onsubmit = async e => {
      e.preventDefault();
      const o = Object.fromEntries(new FormData(e.target));
      o.age_years = Number(o.age_years);
      o.height_cm = Number(o.height_cm);
      o.weight_kg = Number(o.weight_kg);
      try {
        const x = await api('/api/profile', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(o)});
        $('#status').textContent = '';
        await targets();
        $('#targetresult').innerHTML = `<div class="notice">Цели рассчитаны и сохранены.</div>${stats(x.targets)}`;
      } catch (err) {
        error(err);
      }
    };
    if ($('#prefsform')) {
      $('#prefsform').onsubmit = async e => {
        e.preventDefault();
        const o = Object.fromEntries(new FormData(e.target));
        try {
          await postJSON('/api/preferences', o);
          $('#status').textContent = '';
          $('#prefsresult').innerHTML = '<div class="notice">Настройки питания сохранены. Дневные цели не изменились.</div>';
        } catch (err) {
          error(err);
        }
      };
    }
  } catch (e) {
    error(e);
  }
}
async function weekForm() {
  const section = $('#week');
  if (section.querySelector('#makeweek:disabled')) return;
  let current, plansData;
  try {
    [current, plansData] = await Promise.all([api('/api/profile'), api('/api/plans')]);
  } catch (err) {
    error(err);
    return;
  }
  const savedPlans = plansData.plans || [];
  const latestPlanId = savedPlans[0]?.plan_id || '';
  const profileKey = JSON.stringify(current);
  if (section.querySelector('#pref') && section.dataset.profile === profileKey && section.dataset.planId === latestPlanId) {
    return;
  }
  section.dataset.profile = profileKey;
  section.dataset.planId = latestPlanId;
  const {profile} = current;
  const saved = profile?.food_exclusions || 'нет';
  const latestPlan = savedPlans[0]?.payload || null;
  section.innerHTML = `<div class="card"><h2>Меню на неделю</h2>
    <p class="muted">Пожелания на эту неделю не меняют профиль.</p>
    <div id="weekprefs">
      <label>Предпочтения на неделю</label>
      <input id="pref" value="${esc(profile?.food_preferences || '')}" placeholder="Например, рыба">
      <p class="muted">Исключения профиля: ${esc(saved)}</p>
      <label>Дополнительно исключить на неделю</label>
      <input id="excl" placeholder="Например, грибы">
    </div>
    <div class="actions"><button id="makeweek">Составить меню</button></div>
    <div id="weekresult">${latestPlan ? renderWeek(latestPlan, true) : ''}</div></div>
    ${savedPlans.length ? `<div class="card"><h3>Сохранённые меню (${savedPlans.length})</h3><div id="savedplans">${savedPlans.map(p => {
      const dt = p.created_at ? new Date(p.created_at).toLocaleString('ru-RU', {day:'numeric',month:'short',hour:'2-digit',minute:'2-digit'}) : '';
      const kcal = p.payload?.daily_targets?.calories_kcal;
      return `<div class="saved-plan row"><div><b>${esc(dt || 'Меню')}</b><div class="muted">${kcal ? `Цель: ${Math.round(kcal)} ккал/день` : ''}${p.payload?.excluded_foods?.length ? ` · без: ${esc(p.payload.excluded_foods.join(', '))}` : ''}</div></div><div class="actions" style="margin:0"><button type="button" class="secondary" data-open-plan="${esc(p.plan_id)}">Открыть</button><button type="button" class="secondary danger" data-del-plan="${esc(p.plan_id)}">Удалить</button></div></div>`;
    }).join('')}</div></div>` : ''}`;
  const make = $('#makeweek'), result = $('#weekresult');
  const pref = $('#pref'), excl = $('#excl');
  pref.oninput = excl.oninput = () => result.replaceChildren();
  for (const btn of section.querySelectorAll('[data-open-plan]')) {
    btn.onclick = () => {
      const found = savedPlans.find(x => x.plan_id === btn.dataset.openPlan);
      if (found) result.innerHTML = renderWeek(found.payload, true);
    };
  }
  for (const btn of section.querySelectorAll('[data-del-plan]')) {
    btn.onclick = async () => {
      if (!confirm('Удалить это сохранённое меню?')) return;
      btn.disabled = true;
      try {
        await postJSON('/api/plans/delete', {plan_id: btn.dataset.delPlan});
        delete section.dataset.planId;
        await weekForm();
      } catch (err) {
        btn.disabled = false;
        error(err);
      }
    };
  }
  make.onclick = async () => {
    make.disabled = pref.disabled = excl.disabled = true;
    result.textContent = 'Составляю меню…';
    try {
      const {plan} = await postJSON('/api/week', {
        food_preferences:pref.value, food_exclusions:excl.value
      });
      result.innerHTML = renderWeek(plan);
      const save = $('#saveweek', result);
      save.onclick = async () => {
        save.disabled = make.disabled = pref.disabled = excl.disabled = true;
        try {
          await postJSON('/api/week/save', {plan});
          delete section.dataset.planId;
          await weekForm();
        } catch (err) {
          save.disabled = false;
          error(err);
        } finally {
          make.disabled = pref.disabled = excl.disabled = false;
        }
      };
    } catch (err) {
      result.textContent = err.message;
    } finally {
      make.disabled = pref.disabled = excl.disabled = false;
    }
  };
}
function renderWeek(p, saved=false, opts={}){const excl=p.excluded_foods?.length?`<p class="muted">Исключено: ${esc(p.excluded_foods.join(', '))}</p>`:(p.excluded_notes?`<p class="muted">Исключения из анкеты: ${esc(p.excluded_notes)}</p>`:'');const head=opts.hideHeader?'':`<div class="row">${saved?'<h3>Сохранённое меню</h3>':'<h3>Черновик меню готов</h3><button class="secondary" id="saveweek">Сохранить</button>'}</div>`;return `<div class="preview">${head}${excl}${stats(p.daily_targets)}${(p.days||[]).map(d=>{const diff=Math.round(d.difference_from_target?.calories_kcal||0);return `<div class="day"><h3>${esc(weekdays[d.weekday]||d.weekday)}</h3>${['breakfast','lunch','dinner'].map((m,i)=>{const mt=d.meal_totals?.[m];return `<div><b>${['Завтрак','Обед','Ужин'][i]}</b><div>${(d.meals?.[m]||[]).map(x=>`${esc(x.name)} <span class="muted">${Math.round(x.mass_g)} г</span>`).join(', ')}</div>${mt?`<div class="muted">${value(mt,'calories_kcal')} · Б ${value(mt,'protein_g')} · Ж ${value(mt,'fat_g')} · У ${value(mt,'carbs_g')}</div>`:''}</div>`}).join('')}<div class="muted" style="margin-top:6px">Итого: ${value(d.totals,'calories_kcal')} · Б ${value(d.totals,'protein_g')} · Ж ${value(d.totals,'fat_g')} · У ${value(d.totals,'carbs_g')} · ${diff>=0?'+':''}${diff} ккал к цели</div></div>`}).join('')}</div>`}
function weightChart(weights) {
  if (!weights || weights.length < 2) return '';
  const pts = [...weights].reverse();
  const vals = pts.map(w => w.weight_kg);
  const min = Math.min(...vals), max = Math.max(...vals);
  const span = Math.max(max - min, 0.5);
  const W = 560, H = 140, padX = 28, padY = 18;
  const x = i => padX + (pts.length === 1 ? 0 : i * (W - 2 * padX) / (pts.length - 1));
  const y = v => H - padY - ((v - min) / span) * (H - 2 * padY);
  const line = pts.map((p, i) => `${x(i).toFixed(1)},${y(p.weight_kg).toFixed(1)}`).join(' ');
  const dots = pts.map((p, i) => `<circle cx="${x(i).toFixed(1)}" cy="${y(p.weight_kg).toFixed(1)}" r="4" fill="#316747"><title>${esc(formatDate(p.entry_date))}: ${p.weight_kg} кг</title></circle>`).join('');
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="График веса">
    <line x1="${padX}" y1="${padY}" x2="${W-padX}" y2="${padY}" stroke="#e5eee4" stroke-dasharray="3 3"/>
    <line x1="${padX}" y1="${H-padY}" x2="${W-padX}" y2="${H-padY}" stroke="#e5eee4"/>
    <polyline fill="none" stroke="#316747" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" points="${line}"/>
    ${dots}
    <text x="4" y="${padY+4}" font-size="11" fill="#778178">${max.toFixed(1)}</text>
    <text x="4" y="${H-padY+4}" font-size="11" fill="#778178">${min.toFixed(1)}</text>
    <text x="${padX}" y="${H-2}" font-size="11" fill="#778178">${esc(formatShortDate(pts[0].entry_date))}</text>
    <text x="${W-padX}" y="${H-2}" font-size="11" fill="#778178" text-anchor="end">${esc(formatShortDate(pts[pts.length-1].entry_date))}</text>
  </svg>`;
}
async function progressView() {
  try {
    const [wData, pStats, profileData] = await Promise.all([
      api('/api/weights'),
      api('/api/stats?days=' + statsDays),
      api('/api/profile'),
    ]);
    $('#status').textContent = '';
    const weights = wData.weights || [];
    const targetKcal = pStats.targets?.calories_kcal || 0;
    const maxKcal = Math.max(targetKcal, ...pStats.days.map(d => d.totals.calories_kcal), 1);
    const weightRows = weights.map((w, i) => {
      const prev = weights[i + 1];
      let delta = '';
      if (prev) {
        const diff = Math.round((w.weight_kg - prev.weight_kg) * 100) / 100;
        delta = diff === 0 ? ' · без изм.' : ` · ${diff > 0 ? '+' : ''}${diff} кг`;
      }
      return `<div class="meal row"><div><b>${esc(formatDate(w.entry_date))}</b><span class="muted">${delta}</span></div><div class="actions" style="margin:0"><b>${w.weight_kg} кг</b><button type="button" class="secondary danger" data-del-weight="${esc(w.entry_date)}">Удалить</button></div></div>`;
    }).join('');
    const profWeight = profileData.profile?.weight_kg;
    const dayBars = [...pStats.days].reverse().map(d => {
      const kcal = d.totals.calories_kcal;
      const pct = Math.min(100, Math.round(kcal / maxKcal * 100));
      const over = targetKcal > 0 && kcal > targetKcal * 1.1;
      const miss = d.missing_counts?.calories_kcal > 0 ? ' *' : '';
      const wk = d.burned_kcal > 0 ? ` · −${Math.round(d.burned_kcal)}` : '';
      return `<div class="bar-row"><span class="muted">${esc(formatShortDate(d.date))}</span><div class="bar-track"><div class="bar-fill${over ? ' over' : ''}" style="width:${d.entries_count ? pct : 0}%"></div></div><span class="muted" style="text-align:right">${d.entries_count ? `${Math.round(kcal)}${miss}` : '—'}${wk}</span></div>`;
    }).join('');
    const hasMissing = pStats.days.some(d => d.missing_counts?.calories_kcal > 0);
    $('#progress').innerHTML = `
      <div class="card">
        <h2>Трекер веса</h2>
        <p class="muted" style="margin:0 0 8px">Вес в анкете и дневные цели не меняются${profWeight ? ` (сейчас в анкете: ${profWeight} кг)` : ''}. Обновить их можно на вкладке «Мои цели».</p>
        <form id="wform">
          <div class="inline2">
            <div><label for="wkg">Вес, кг</label><input id="wkg" name="weight_kg" type="number" step="0.1" min="20" max="400" value="${weights[0]?.weight_kg ?? profWeight ?? ''}" required></div>
            <div><label for="wdate">Дата</label><input id="wdate" name="entry_date" type="date" value="${todayIso()}" required></div>
          </div>
          <div class="actions"><button>Сохранить вес</button></div>
        </form>
        ${weightChart(weights)}
        <div style="margin-top:12px">${weightRows || '<p class="muted">Записей веса пока нет. Добавь первое измерение выше.</p>'}</div>
      </div>
      <div class="card">
        <div class="row">
          <h2>Статистика</h2>
          <div class="pill-row" style="margin:0">
            <button type="button" class="${statsDays === 7 ? '' : 'secondary'}" data-days="7">7 дней</button>
            <button type="button" class="${statsDays === 30 ? '' : 'secondary'}" data-days="30">30 дней</button>
          </div>
        </div>
        <p class="muted">Дней с записями: ${pStats.logged_days} из ${pStats.days_count} · Тренировок: ${pStats.total_workouts} · Сожжено: ~${Math.round(pStats.total_burned_kcal)} ккал</p>
        <h3>Среднее в день (по заполненным дням)</h3>
        ${stats(pStats.averages)}
        <h3 style="margin-top:16px">Калории по дням${targetKcal ? ` (цель ${targetKcal} ккал)` : ''}</h3>
        ${dayBars}
        ${hasMissing ? '<p class="muted">* В этот день есть блюда без указанной калорийности.</p>' : ''}
      </div>`;
    $('#wform').onsubmit = async e => {
      e.preventDefault();
      const fd = new FormData(e.target);
      try {
        await postJSON('/api/weights', {
          weight_kg: Number(String(fd.get('weight_kg')).replace(',', '.')),
          entry_date: String(fd.get('entry_date')),
        });
        await progressView();
      } catch (err) {
        error(err);
      }
    };
    for (const btn of document.querySelectorAll('[data-del-weight]')) {
      btn.onclick = async () => {
        if (!confirm(`Удалить запись веса за ${formatDate(btn.dataset.delWeight)}?`)) return;
        btn.disabled = true;
        try {
          await postJSON('/api/weights/delete', {entry_date: btn.dataset.delWeight});
          await progressView();
        } catch (err) {
          btn.disabled = false;
          error(err);
        }
      };
    }
    for (const btn of document.querySelectorAll('[data-days]')) {
      btn.onclick = () => { statsDays = Number(btn.dataset.days); progressView(); };
    }
  } catch (err) {
    error(err);
  }
}
loadUsers();
today();
</script></body></html>'''


def _json(handler: BaseHTTPRequestHandler, value: object, status: int = 200) -> None:
    raw = json.dumps(value, ensure_ascii=False).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(raw)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(raw)


def _parse_optional_grams(raw: str) -> float | None:
    text = raw.strip().replace(",", ".")
    if not text:
        return None
    try:
        grams = float(text)
    except ValueError:
        raise ValueError("Масса должна быть положительным числом.") from None
    if not math.isfinite(grams) or grams <= 0:
        raise ValueError("Масса должна быть положительным числом.")
    return grams


def _user_id(handler: BaseHTTPRequestHandler) -> str:
    raw = unquote(handler.headers.get("X-FoodBalance-User", "")).strip()
    if not raw:
        return "local"
    if len(raw) > 64 or not all(ch.isalnum() or ch in "-_." for ch in raw):
        raise ValueError("Имя профиля: до 64 символов (буквы, цифры, «-», «_», «.»).")
    return raw


class Handler(BaseHTTPRequestHandler):
    server_version = "FoodBalance/1.0"

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def _body(self) -> bytes:
        raw = self.headers.get("Content-Length", "0")
        if not raw.isascii() or not raw.isdecimal():
            raise ValueError("Некорректный Content-Length.")
        length = int(raw)
        if length > 17 * 1024 * 1024:
            raise ValueError("Запрос слишком большой.")
        return self.rfile.read(length)

    def _data(self) -> dict:
        try:
            data = json.loads(self._body() or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ValueError("Некорректный JSON в запросе.") from None
        if not isinstance(data, dict):
            raise ValueError("Ожидается JSON-объект.")
        return data

    def _multipart(self, body: bytes) -> dict[str, tuple[str, bytes, str]]:
        if self.headers.get_content_type() != "multipart/form-data" or not self.headers.get_boundary():
            raise ValueError("Ожидается multipart/form-data с параметром boundary.")
        message = BytesParser(policy=default).parsebytes(
            b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
        )
        if not message.is_multipart() or message.defects:
            raise ValueError("Некорректные данные формы.")
        values = {}
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            filename = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            values[name] = (filename or "", payload, part.get_content_type())
        return values

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/":
                raw = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            user = _user_id(self)
            if path == "/api/today":
                raw_date = parse_qs(parsed.query).get("date", [""])[0].strip()
                target_date = None
                if raw_date:
                    try:
                        target_date = date.fromisoformat(raw_date)
                    except ValueError:
                        raise ValueError("Укажи дату в формате ГГГГ-ММ-ДД, например 2026-12-03.") from None
                _json(self, get_daily_summary(user, target_date=target_date))
            elif path == "/api/workouts":
                _json(self, {"activities": list_workout_activities()})
            elif path == "/api/users":
                _json(self, {"users": list_users(db_path=DB_PATH), "current": user})
            elif path == "/api/weights":
                _json(self, {"weights": get_weight_history(user, limit=90, db_path=DB_PATH)})
            elif path == "/api/stats":
                raw_days = parse_qs(parsed.query).get("days", ["7"])[0]
                if not raw_days.isdecimal():
                    raise ValueError("Параметр days должен быть целым числом.")
                _json(self, get_period_stats(user, days=int(raw_days), db_path=DB_PATH))
            elif path == "/api/chat":
                pending = get_pending_action(user)
                _json(self, {
                    "messages": get_chat_messages(user, limit=100),
                    "pending_action": pending,
                    "pending_summary": format_pending_summary(pending),
                    "pending_hint": missing_meal_info(pending) if pending else "",
                })
            elif path == "/api/profile":
                p = get_profile(user)
                _json(self, {"profile": asdict(p) if p else None, "targets": get_saved_targets(user)})
            elif path == "/api/plans":
                plans = [p for p in get_plans(user) if p["kind"] == "week"]
                _json(self, {"plans": plans})
            else:
                _json(self, {"error": "Не найдено"}, 404)
        except ValueError as error:
            _json(self, {"error": str(error)}, 400)
        except RuntimeError as error:
            _json(self, {"error": str(error)}, 502)
        except Exception:
            self.log_error("Ошибка обработки %s %s", self.command, path)
            _json(self, {"error": "Внутренняя ошибка сервера."}, 500)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            user = _user_id(self)
            if path == "/api/preview":
                fields = self._multipart(self._body())
                kind = fields.get("kind", ("", b"text", ""))[1].decode()
                grams_raw = fields.get("grams", ("", b"", ""))[1].decode()
                grams = _parse_optional_grams(grams_raw)
                if kind == "text":
                    description = fields.get("description", ("", b"", ""))[1].decode().strip()
                    draft = describe_meal(description)
                    if grams is not None and draft.additional:
                        raise ValueError("Укажи массу каждого блюда в описании.")
                    if grams is not None:
                        draft = draft.corrected({"mass_g": grams})
                else:
                    filename, content, content_type = fields.get("image", ("", b"", ""))
                    if not filename or not content:
                        raise ValueError("Выбери изображение.")
                    suffix = Path(filename).suffix.lower()
                    if suffix not in {".jpg", ".jpeg", ".png"} or content_type not in {"image/jpeg", "image/png"}:
                        raise ValueError("Нужен файл JPEG или PNG.")
                    label_data = None
                    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
                        tmp.write(content)
                        tmp.flush()
                        note = fields.get("note", ("", b"", ""))[1].decode().strip()[:500]
                        extra = {"note": note} if note else {}
                        if kind == "photo":
                            draft = estimate_photo(tmp.name, mass_g=grams, **extra)
                        elif kind == "label":
                            label = read_label(tmp.name, **extra)
                            draft, estimated_nutrients, calculation_per_100g = draft_from_label(label, grams)
                            estimate_data = None
                            if estimated_nutrients:
                                estimate_data = {
                                    "per_100g": {"mass_g": 100, **estimated_nutrients},
                                    "calculation_per_100g": calculation_per_100g,
                                    "per_serving": None,
                                }
                                serving_mass = label.per_serving.mass_g if label.per_serving else None
                                if serving_mass:
                                    estimate_data["per_serving"] = {
                                        "mass_g": serving_mass,
                                        **{key: (value * serving_mass / 100) for key, value in estimated_nutrients.items()},
                                    }
                            label_data = {
                                "product": label.product,
                                "per_100g": ({"mass_g": label.per_100g.mass_g, **label.per_100g.nutrients} if label.per_100g else None),
                                "per_serving": ({"mass_g": label.per_serving.mass_g, **label.per_serving.nutrients} if label.per_serving else None),
                                "estimate": estimate_data,
                            }
                        else:
                            raise ValueError("Неизвестный тип добавления.")
                response = {
                    "prediction": draft.prediction,
                    "bases": [asdict(basis) for basis in draft.bases],
                    "notes": list(draft.notes),
                }
                if draft.additional:
                    response["additional"] = [
                        {"prediction": item.prediction, "bases": [asdict(b) for b in item.bases], "notes": item.notes}
                        for item in draft.additional
                    ]
                if kind == "label":
                    response["label"] = label_data
                _json(self, response)
            elif path == "/api/entries/change":
                data = self._data()
                with transaction(DB_PATH) as db:
                    change = entry_change(user, data.get("kind"), data.get("entry_id"),
                                          data.get("action"), data.get("amount"), db_path=db)
                    original = change["payload"]["before"]
                    if data.get("before") != original:
                        raise ValueError("Запись изменилась. Обнови дневник.")
                    apply_entry_change(db, user, change["payload"])
                _json(self, {"ok": True})
            elif path == "/api/save":
                prediction = self._data().get("prediction", {})
                save_prediction(user, prediction)
                _json(self, {"ok": True})
            elif path == "/api/profile":
                d = self._data()
                try:
                    age_raw = d["age_years"]
                    height_raw = float(d["height_cm"])
                    weight_raw = float(d["weight_kg"])
                    if isinstance(age_raw, bool) or not float(age_raw).is_integer():
                        raise ValueError
                    age_years = int(age_raw)
                except (KeyError, TypeError, ValueError):
                    raise ValueError("Проверь возраст, рост и вес — нужны корректные числа.") from None
                update_prefs = "food_preferences" in d
                update_excl = "food_exclusions" in d
                answers = Questionnaire(
                    age_years=age_years, sex=str(d.get("sex", "")), height_cm=height_raw,
                    weight_kg=weight_raw, goal=str(d.get("goal", "")), activity=str(d.get("activity", "")),
                    food_preferences=str(d.get("food_preferences") or "").strip(),
                    food_exclusions=str(d.get("food_exclusions") or "").strip(),
                )
                targets = daily_targets(answers)
                with transaction(DB_PATH) as db:
                    save_targets(db, user, answers, update_preferences=update_prefs, update_exclusions=update_excl)
                _json(self, {"ok": True, "targets": targets})
            elif path == "/api/preferences":
                d = self._data()
                with transaction(DB_PATH) as db:
                    profile = get_profile(user, db_path=db)
                    if not profile:
                        raise ValueError("Сначала заполни форму «Мои цели».")
                    prefs = str(d.get("food_preferences") if d.get("food_preferences") is not None else profile.food_preferences).strip()
                    excl = str(d.get("food_exclusions") if d.get("food_exclusions") is not None else profile.food_exclusions).strip()
                    draft = preference_change(profile, prefs, excl)
                    save_preferences(db, user, draft["payload"])
                _json(self, {"ok": True, "food_preferences": prefs, "food_exclusions": excl})
            elif path == "/api/weights":
                d = self._data()
                try:
                    raw_weight = d["weight_kg"]
                    if isinstance(raw_weight, bool):
                        raise ValueError
                    weight_kg = float(raw_weight)
                except (KeyError, TypeError, ValueError, OverflowError):
                    raise ValueError("Вес должен быть числом от 20 до 400 кг.") from None
                entry = save_weight(user, weight_kg, entry_date=d.get("entry_date"), db_path=DB_PATH)
                _json(self, {"ok": True, "weight": entry})
            elif path == "/api/weights/delete":
                d = self._data()
                deleted = delete_weight(user, d.get("entry_date"), db_path=DB_PATH)
                _json(self, {"ok": True, "deleted": deleted})
            elif path == "/api/plans/delete":
                d = self._data()
                deleted = delete_plan(user, d.get("plan_id"), db_path=DB_PATH)
                if not deleted:
                    raise ValueError("Меню не найдено.")
                _json(self, {"ok": True})
            elif path == "/api/workouts":
                d = self._data()
                profile = get_profile(user)
                if profile is None:
                    raise ValueError("Сначала заполни форму «Мои цели» — для расчёта калорий нужен вес.")
                try:
                    if isinstance(d.get("duration_min"), bool):
                        raise ValueError
                    duration = float(d["duration_min"])
                except (KeyError, TypeError, ValueError, OverflowError):
                    raise ValueError("Длительность тренировки должна быть числом.") from None
                entry = build_workout_entry(
                    str(d.get("activity_id") or ""),
                    duration,
                    profile.weight_kg,
                    description=d.get("description", ""),
                )
                workout_id = save_workout(user, entry)
                _json(self, {"ok": True, "workout_id": workout_id, "workout": entry})
            elif path == "/api/chat":
                fields = self._multipart(self._body())
                message = fields.get("message", ("", b"", ""))[1].decode().strip()
                image_kind = fields.get("image_kind", ("", b"", ""))[1].decode().strip() or None
                grams = _parse_optional_grams(fields.get("grams", ("", b"", ""))[1].decode())
                filename, content, content_type = fields.get("image", ("", b"", ""))
                revise_id = fields.get("revise_draft_id", ("", b"", ""))[1].decode().strip()
                if image_kind and not (filename and content):
                    raise ValueError("Выбери файл изображения или смени вложение на «Без фото».")
                if revise_id:
                    if filename and content:
                        raise ValueError("Для правки состава отправь только текст.")
                    res = chat_turn(
                        user, message, expected_draft_id=revise_id,
                        direct_tool={"id": "edit", "name": "revise_meal",
                                     "arguments": {"description": check_input(message).text}},
                    )
                elif filename and content:
                    suffix = Path(filename).suffix.lower()
                    if suffix not in {".jpg", ".jpeg", ".png"} or content_type not in {"image/jpeg", "image/png"}:
                        raise ValueError("Нужен файл JPEG или PNG.")
                    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
                        tmp.write(content)
                        tmp.flush()
                        res = chat_turn(
                            user,
                            message,
                            image_path=tmp.name,
                            image_kind=image_kind or "photo",
                            grams=grams,
                        )
                else:
                    cmd = message.split()[0].lower() if message else ""
                    pending_now = get_pending_action(user) if message else None
                    if pending_now and (cmd in {"/confirm", "/cancel", "отмена"} or message.lower() in {"да", "подтверждаю"}):
                        finish = cancel_pending_action if cmd in {"/cancel", "отмена"} else confirm_pending_action
                        res = finish(user, draft_id=pending_now["draft_id"])
                    else:
                        res = chat_turn(user, message, grams=grams)
                pending = res.get("pending_action")
                _json(self, {
                    **res,
                    "pending_summary": format_pending_summary(pending),
                    "pending_hint": missing_meal_info(pending) if pending else "",
                })
            elif path in {"/api/chat/confirm", "/api/chat/cancel"}:
                d = self._data()
                draft_id = d.get("draft_id")
                if not isinstance(draft_id, str) or not draft_id:
                    raise ValueError("Обнови чат и проверь актуальный черновик.")
                if path == "/api/chat/confirm":
                    result = confirm_pending_action(user, draft_id=draft_id, edits=d.get("edits"))
                else:
                    result = cancel_pending_action(user, draft_id=draft_id)
                _json(self, result)
            elif path == "/api/chat/reset":
                clear_chat_session(user)
                _json(self, {"ok": True})
            elif path == "/api/week":
                d = self._data()
                targets = get_saved_targets(user)
                if targets is None:
                    raise ValueError("Сначала заполни форму «Мои цели».")
                profile = get_profile(user)
                default_prefs = profile.food_preferences if profile else ""
                prefs = str(d.get("food_preferences", default_prefs) or "").strip()
                excl = merge_exclusions(profile.food_exclusions if profile else "", d.get("food_exclusions") or "")
                plan = plan_week_from_targets(targets, food_preferences=prefs, food_exclusions=excl)
                plan = {**plan, "food_preferences": prefs, "food_exclusions": excl}
                _json(self, {"ok": True, "plan": plan})
            elif path == "/api/week/save":
                plan = self._data().get("plan")
                if not isinstance(plan, dict) or not isinstance(plan.get("days"), list) or len(plan["days"]) != 7:
                    raise ValueError("Некорректный черновик меню.")
                with transaction(DB_PATH) as db:
                    save_week(db, user, plan)
                _json(self, {"ok": True})
            else:
                _json(self, {"error": "Не найдено"}, 404)
        except ValueError as error:
            _json(self, {"error": str(error)}, 400)
        except RuntimeError as error:
            _json(self, {"error": str(error)}, 502)
        except Exception:
            self.log_error("Ошибка обработки %s %s", self.command, path)
            _json(self, {"error": "Внутренняя ошибка сервера."}, 500)


def main() -> None:
    print(f"FoodBalance открыт: http://{HOST}:{PORT}")
    print("Остановить сервер: Ctrl+C")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
