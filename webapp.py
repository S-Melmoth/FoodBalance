"""Tiny local browser interface for FoodBalance."""

from __future__ import annotations

from dataclasses import asdict
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import tempfile
from urllib.parse import urlparse

from app import (
    Questionnaire,
    cancel_pending_action,
    chat_turn,
    clear_chat_session,
    confirm_pending_action,
    daily_targets,
    format_pending_summary,
    get_chat_messages,
    get_daily_summary,
    get_pending_action,
    get_plans,
    get_profile,
    list_workout_activities,
    save_prediction,
    save_workout,
)
from app.drafts import save_targets, save_week
from app.history import DB_PATH, get_saved_targets, transaction
from app.planning import merge_exclusions, plan_week_from_targets
from app.recognition import describe_meal, draft_from_label, estimate_photo, read_label
from app.workouts import build_workout_entry

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = int(os.environ.get("FOODBALANCE_PORT", "8000"))

PAGE = r'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FoodBalance</title><style>
:root{font:16px/1.5 system-ui,-apple-system,sans-serif;color:#202820;background:#f4f6f1;--green:#316747;--pale:#e5eee4;--line:#dce3da}*{box-sizing:border-box}body{margin:0}.wrap{max-width:980px;margin:auto;padding:28px 20px 60px}header{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:22px}h1{font-size:27px;margin:0}header p{margin:2px 0;color:#6b756d;font-size:14px}.nav{display:flex;gap:8px;flex-wrap:wrap}button,.tab{border:0;border-radius:12px;padding:11px 16px;background:var(--green);color:white;font:inherit;font-weight:650;cursor:pointer}.tab{background:white;color:#435249;border:1px solid var(--line)}.tab.active{background:var(--green);color:white}.card{background:white;border:1px solid var(--line);border-radius:18px;padding:20px;margin:14px 0;box-shadow:0 3px 12px #24382208}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.stat{background:#f6f8f5;border-radius:14px;padding:14px}.stat b{display:block;font-size:22px}.muted{color:#778178;font-size:14px}.row{display:flex;justify-content:space-between;align-items:center;gap:12px}.meal{padding:12px 0;border-bottom:1px solid #eef0ed}.meal:last-child{border:0}label{display:block;margin:10px 0 5px;font-weight:600}input,select,textarea{width:100%;padding:11px 12px;border:1px solid #cfd8ce;border-radius:10px;font:inherit;background:white}textarea{min-height:80px}form{max-width:620px}.actions{display:flex;gap:9px;align-items:center;margin-top:16px;flex-wrap:wrap}.secondary{background:#edf2eb;color:#304536}.danger{color:#ae3d30}.hidden{display:none}.chips{display:flex;gap:8px;flex-wrap:wrap}.notice{padding:12px 14px;background:#fff7df;border-radius:12px;color:#675326;margin:12px 0}.food{margin:12px 0;padding:14px;background:#f6f8f5;border-radius:12px}.day{padding:14px 0;border-bottom:1px solid var(--line)}h2{font-size:20px;margin:0 0 12px}h3{font-size:17px;margin:8px 0}.preview{border:1px solid var(--line);border-radius:14px;padding:16px;margin-top:15px}.chatlog{display:flex;flex-direction:column;gap:10px;max-height:460px;overflow:auto;padding:8px 0;margin-bottom:12px}.msg{max-width:82%;padding:11px 14px;border-radius:14px;white-space:pre-wrap;line-height:1.45}.msg.user{align-self:flex-end;background:var(--green);color:white}.msg.assistant{align-self:flex-start;background:#f1f5ef;color:#202820}.pending{border:1px solid #d9c585;background:#fffaf0;border-radius:14px;padding:14px;margin:12px 0}.inline3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px}.inline2{display:grid;grid-template-columns:2fr 1fr;gap:8px}@media(max-width:620px){.grid,.inline3,.inline2{grid-template-columns:repeat(2,1fr)}header{align-items:flex-start;flex-direction:column}.wrap{padding:18px 14px 45px}}
</style></head><body><main class="wrap"><header><div><h1>🥗 FoodBalance</h1><p>Дневник питания, тренировки и чат-ассистент</p></div><div class="nav"><button class="tab active" data-view="today">Сегодня</button><button class="tab" data-view="chat">Чат</button><button class="tab" data-view="add">Добавить еду</button><button class="tab" data-view="week">Меню на неделю</button><button class="tab" data-view="targets">Мои цели</button></div></header>
<div id="status" class="muted"></div><section id="today"></section><section id="chat" class="hidden"></section><section id="add" class="hidden"></section><section id="week" class="hidden"></section><section id="targets" class="hidden"></section></main>
<script>
const $=(s,root=document)=>root.querySelector(s), esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const names={calories_kcal:['Калории','ккал'],protein_g:['Белки','г'],fat_g:['Жиры','г'],carbs_g:['Углеводы','г']};
const weekdays={monday:'Понедельник',tuesday:'Вторник',wednesday:'Среда',thursday:'Четверг',friday:'Пятница',saturday:'Суббота',sunday:'Воскресенье'};
function formatDate(iso){if(!iso)return new Date().toLocaleDateString('ru-RU',{day:'numeric',month:'long'});const [y,m,d]=iso.split('-').map(Number);return new Date(Date.UTC(y,m-1,d)).toLocaleDateString('ru-RU',{day:'numeric',month:'long',timeZone:'UTC'})}
function value(n,k){let v=n?.[k];return v==null?'—':`${Math.round(v*10)/10} ${names[k][1]}`}
function stats(n){return `<div class="grid">${Object.keys(names).map(k=>`<div class="stat"><span class="muted">${names[k][0]}</span><b>${value(n,k)}</b></div>`).join('')}</div>`}
function bindPortion(form, draft) {
  const fields = form.elements;
  const mass = fields.mass_g;
  const bases = draft.bases.filter(b => b.mass_g > 0);
  const manual = new Set();
  for (const key of Object.keys(names)) {
    fields[key].oninput = () => manual.add(key);
  }
  mass.oninput = () => {
    const grams = mass.valueAsNumber;
    const basis = bases.find(b => b.mass_g === grams) || bases[0];
    for (const key of Object.keys(names)) {
      if (manual.has(key)) continue;
      const value = basis?.nutrients[key];
      fields[key].value = grams > 0 && value != null
        ? Math.round(value * grams / basis.mass_g * 1000) / 1000 : '';
    }
  };
  form.onsubmit = async event => {
    event.preventDefault();
    const button = $('button', form);
    if (button.disabled) return;
    button.disabled = true;
    const prediction = {product: fields.product.value};
    for (const key of ['mass_g', ...Object.keys(names)]) {
      prediction[key] = fields[key].value === '' ? null : fields[key].valueAsNumber;
    }
    try {
      await postJSON('/api/save', {prediction});
      $('#foodresult').innerHTML = '<div class="notice">Записал в дневник ✓</div>';
      show('today');
    } catch (err) {
      button.disabled = false;
      error(err);
    }
  };
}
function postJSON(path, data) {
  return api(path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
}
function labelDetails(l,estimate){if(!l)return '';let cols=[['На 100 г',l.per_100g],['На порцию',l.per_serving]].filter(x=>x[1]);return `<div class="food"><b>Распознано на этикетке</b>${cols.length?cols.map(([title,b])=>`<div class="meal"><b>${title}${title==='На порцию'&&b.mass_g?` · ${b.mass_g} г`:''}</b><div class="muted">${Object.keys(names).map(k=>`${names[k][0]}: ${value(b,k)}`).join(' · ')}</div></div>`).join(''):'<p class="muted">Числовые значения КБЖУ на этикетке не распознаны.</p>'}</div>${estimate?`<div class="food"><b>По названию (ориентировочно)</b><div class="muted">На 100 г: ${Object.keys(names).map(k=>`${names[k][0]}: ${value(estimate.per_100g,k)}`).join(' · ')}</div>${estimate.per_serving?`<div class="muted">На указанную порцию (${estimate.per_serving.mass_g} г): ${Object.keys(names).map(k=>`${names[k][0]}: ${value(estimate.per_serving,k)}`).join(' · ')}</div>`:''}</div>`:''}`}
function pendingDetails(a){if(!a)return '';const p=a.payload||{},notes=(a.notes||[]).map(n=>`<div class="muted">${esc(n)}</div>`).join('');if(a.kind==='meal')return `<div class="muted">Б ${value(p,'protein_g')} · Ж ${value(p,'fat_g')} · У ${value(p,'carbs_g')}</div>${notes}`;if(a.kind==='targets')return `<div class="muted">Профиль: ${esc(p.profile?.age_years)} лет, ${esc(p.profile?.height_cm)} см, ${esc(p.profile?.weight_kg)} кг</div>${p.profile?.food_preferences?`<div class="muted">Предпочтения: ${esc(p.profile.food_preferences)}</div>`:''}${p.profile?.food_exclusions?`<div class="muted">Исключения: ${esc(p.profile.food_exclusions)}</div>`:''}${notes}`;if(a.kind==='week_plan')return `<div style="max-height:220px;overflow:auto;margin-top:6px">${(p.days||[]).map(d=>`<div style="margin:6px 0"><b>${esc(weekdays[d.weekday]||d.weekday)}</b>: ${['breakfast','lunch','dinner'].map(m=>(d.meals?.[m]||[]).map(x=>`${esc(x.name)} (${Math.round(x.mass_g)} г)`).join(', ')).join(' / ')}</div>`).join('')}</div>${notes}`;return notes}
async function api(url,opts={}){let r=await fetch(url,opts),j=await r.json();if(!r.ok)throw Error(j.error||'Ошибка');return j}
function error(e){$('#status').innerHTML=`<div class="notice">${esc(e.message)}</div>`}
const plurals = new Intl.PluralRules('ru');

function counted(n, one, few, many) {
  const forms = {one, few, many};
  return `${n} ${forms[plurals.select(n)] || many}`;
}

function mealRow(meal) {
  const mass = meal.mass_g ? Math.round(meal.mass_g) + ' г · ' : '';
  return `<div class="meal row">
    <div><b>${esc(meal.product)}</b>
      <div class="muted">${mass}${value(meal, 'calories_kcal')}</div>
    </div>
    <span class="muted">Б ${value(meal, 'protein_g')} · Ж ${value(meal, 'fat_g')} · У ${value(meal, 'carbs_g')}</span>
  </div>`;
}

function workoutRow(workout) {
  const kind = workout.kind === 'cardio' ? 'Кардио' : 'Силовая';
  return `<div class="meal row">
    <div><b>${esc(workout.activity_name)}</b>
      <div class="muted">${kind} · ${workout.duration_min} мин</div>
    </div>
    <span class="muted">−${Math.round(workout.estimated_kcal)} ккал</span>
  </div>`;
}

async function today() {
  try {
    const day = await api('/api/today');
    $('#status').textContent = '';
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

    $('#today').innerHTML = `
      <div class="card">
        <div class="row">
          <div><h2>Сегодня · ${esc(formatDate(day.date))}</h2>${meta}</div>
          <button onclick="show('add')">+ Добавить</button>
        </div>
        <div style="margin:18px 0">${stats(day.totals)}</div>
        ${balance}
        ${entries.map(mealRow).join('') || '<p class="muted">Пока пусто. Добавь блюдо текстом, по фото или в чате.</p>'}
      </div>
      <div class="card">
        <h3>Тренировки сегодня</h3>
        ${workouts.map(workoutRow).join('') || '<p class="muted">Тренировок пока нет.</p>'}
        <form id="wkform" style="margin-top:12px">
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
        </form>
      </div>`;
    $('#wkform').onsubmit = submitWorkout;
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

function renderChat(d){let msgs=(d.messages||[]).map(m=>`<div class="msg ${esc(m.role)}">${esc(m.content)}</div>`).join('');let pend=d.pending_action?`<div class="pending"><b>Черновик на подтверждение</b><div style="margin:6px 0">${esc(d.pending_summary||'')}</div>${pendingDetails(d.pending_action)}<div class="actions" style="margin-top:10px"><button id="chatconfirm" ${d.pending_action.kind==='meal' && (d.pending_action.payload.mass_g==null || d.pending_action.payload.calories_kcal==null)?'disabled':''}>Подтвердить и сохранить</button><button type="button" class="secondary" id="chatcancel">Отменить</button></div></div>`:'';$('#chat').innerHTML=`<div class="card"><div class="row"><div><h2>Чат-ассистент</h2><div class="muted">Помогу с дневником, меню и тренировками</div></div><button type="button" class="secondary" id="chatreset">Очистить</button></div><div id="chatlog" class="chatlog">${msgs||'<div class="muted">Напиши, что съел, приложи фото или спроси про тренировки и баланс за сегодня.</div>'}</div>${pend}<form id="chatform" style="max-width:none"><label>Сообщение</label><textarea name="message" placeholder="Например: добавил 200 г творога, или: бегал 30 минут, или: сколько калорий осталось?"></textarea><div class="inline3"><div><label>Вложение</label><select name="image_kind"><option value="">Без фото</option><option value="photo">Фото блюда</option><option value="label">Фото этикетки</option></select></div><div id="chatfile" class="hidden"><label>Файл (JPEG/PNG)</label><input type="file" name="image" accept="image/jpeg,image/png"></div><div id="chatgrams" class="hidden"><label>Масса, г</label><input type="number" name="grams" min="0.001" step="any" placeholder="Необязательно"></div></div><div class="actions"><button id="chatsend">Отправить</button><span class="muted">Изменения сохраняются только после подтверждения.</span></div></form></div>`;let cf=$('#chatform'),toggleFile=()=>{let has=cf.image_kind.value!=='';cf.image.disabled=cf.grams.disabled=!has;$('#chatfile').classList.toggle('hidden',!has);$('#chatgrams').classList.toggle('hidden',!has)};cf.image_kind.onchange=toggleFile;toggleFile();let log=$('#chatlog');log.scrollTop=log.scrollHeight;$('#chatreset').onclick=async()=>{await api('/api/chat/reset',{method:'POST'});chatView()};if (d.pending_action) {
    for (const action of ['confirm', 'cancel']) {
      $('#chat' + action).onclick = async () => {
        $('#chatconfirm').disabled = $('#chatcancel').disabled = true;
        try {
          await postJSON('/api/chat/' + action, {draft_id:d.pending_action.draft_id});
          await chatView();
        } catch (err) {
          await chatView();
          error(err);
        }
      };
    }
  }
  $('#chatform').onsubmit=async e=>{e.preventDefault();let b=$('#chatsend');b.disabled=true;b.textContent='Думаю…';try{let fd=new FormData(e.target),r=await fetch('/api/chat',{method:'POST',body:fd}),res=await r.json();if(!r.ok)throw Error(res.error||'Ошибка');chatView()}catch(err){error(err)}finally{b.disabled=false;b.textContent='Отправить'}}}
async function chatView(){try{let d=await api('/api/chat');$('#status').textContent='';renderChat(d)}catch(e){error(e)}}
function show(v){document.querySelectorAll('section').forEach(x=>x.classList.toggle('hidden',x.id!==v));document.querySelectorAll('.tab').forEach(x=>x.classList.toggle('active',x.dataset.view===v));if(v==='today')today();if(v==='chat')chatView();if(v==='targets')targets();if(v==='add')addForm();if(v==='week')weekForm()}
document.querySelectorAll('.tab').forEach(x=>x.onclick=()=>show(x.dataset.view));
function addForm(){if($('#add').dataset.ready)return;$('#add').dataset.ready='1';$('#add').innerHTML=`<div class="card"><h2>Добавить блюдо</h2><form id="food"><label>Как добавить?</label><select name="kind"><option value="text">Написать словами</option><option value="photo">Фото блюда</option><option value="label">Фото этикетки</option></select><div id="textinput"><label>Что съел и сколько?</label><textarea name="description" placeholder="Например: 150 г яблока и чашка овсяной каши"></textarea></div><div id="fileinput" class="hidden"><label>Выбери фото (JPEG или PNG, до 15 МБ)</label><input type="file" name="image" accept="image/jpeg,image/png"><label>Вес порции, г (необязательно)</label><input type="number" name="grams" min="0.001" step="any" placeholder="Например, 250"></div><div class="actions"><button>Распознать и оценить</button></div></form><div id="foodresult"></div></div>`;let f=$('#food');f.kind.onchange=()=>{f.grams.disabled=f.image.disabled=f.kind.value==='text';$('#foodresult').innerHTML='';$('#textinput').classList.toggle('hidden',f.kind.value!=='text');$('#fileinput').classList.toggle('hidden',f.kind.value==='text')};f.kind.onchange();f.onsubmit=async e=>{e.preventDefault();let b=$('button',f);b.disabled=true;b.textContent='Обрабатываю…';$('#foodresult').innerHTML='';try{let fd=new FormData(f),r=await fetch('/api/preview',{method:'POST',body:fd}),d=await r.json();if(!r.ok)throw Error(d.error);$('#foodresult').innerHTML=`<div class="preview"><h3>Проверь результат</h3><div class="food"><b>${esc(d.prediction.product||'Название не распознано')}</b><div class="muted">${value(d.prediction,'calories_kcal')} · Б ${value(d.prediction,'protein_g')} · Ж ${value(d.prediction,'fat_g')} · У ${value(d.prediction,'carbs_g')}${d.prediction.mass_g?` · ${d.prediction.mass_g} г`:''}</div>${d.notes?.map(x=>`<p class="muted">${esc(x)}</p>`).join('')||''}</div>${labelDetails(d.label,d.label?.estimate)}<form id="confirm"><label>Название</label><input name="product" value="${esc(d.prediction.product||'')}" required><label>Масса, г</label><input name="mass_g" type="number" step="any" min="0.001" value="${d.prediction.mass_g??''}"><div class="grid">${['calories_kcal','protein_g','fat_g','carbs_g'].map(k=>`<div><label>${names[k][0]}</label><input name="${k}" type="number" step="any" value="${d.prediction[k]??''}"></div>`).join('')}</div><div class="actions"><button>Сохранить в дневник</button><button type="button" class="secondary" onclick="$('#foodresult').innerHTML='';">Отмена</button></div></form></div>`;bindPortion($('#confirm'),d)}catch(e){$('#foodresult').innerHTML=`<div class="notice">${esc(e.message)}</div>`}finally{b.disabled=false;b.textContent='Распознать и оценить'}}}
async function targets(){try{let d=await api('/api/profile');$('#targets').innerHTML=`<div class="card"><h2>Мои цели</h2><p class="muted">Нужны для расчёта дневных ориентиров. Можно изменить позже.</p><form id="profile"><label>Возраст</label><input type="number" name="age_years" min="18" max="78" value="${d.profile?.age_years??30}" required><label>Пол для расчёта</label><select name="sex"><option value="female" ${d.profile?.sex!=='male'?'selected':''}>Женский</option><option value="male" ${d.profile?.sex==='male'?'selected':''}>Мужской</option></select><label>Рост, см</label><input name="height_cm" type="number" step="any" value="${d.profile?.height_cm??170}" required><label>Вес, кг</label><input name="weight_kg" type="number" step="any" value="${d.profile?.weight_kg??70}" required><label>Цель</label><select name="goal"><option value="lose" ${d.profile?.goal==='lose'?'selected':''}>Снизить вес</option><option value="maintain" ${d.profile?.goal==='maintain'||!d.profile?'selected':''}>Поддерживать вес</option><option value="gain" ${d.profile?.goal==='gain'?'selected':''}>Набрать вес</option></select><label>Активность</label><select name="activity"><option value="low" ${d.profile?.activity==='low'?'selected':''}>Сидячий день</option><option value="light" ${d.profile?.activity==='light'?'selected':''}>Легкая активность</option><option value="moderate" ${d.profile?.activity==='moderate'||!d.profile?'selected':''}>Умеренная активность</option><option value="high" ${d.profile?.activity==='high'?'selected':''}>Высокая нагрузка</option></select><label>Что предпочитаешь?</label><input name="food_preferences" value="${esc(d.profile?.food_preferences||'')}" placeholder="Например, рыбу и гречку"><label>Что исключить?</label><input name="food_exclusions" value="${esc(d.profile?.food_exclusions||'')}" placeholder="Например, арахис"><div class="actions"><button>Рассчитать и сохранить цели</button></div></form><div id="targetresult">${d.targets?`<h3>Текущая цель на день</h3>${stats(d.targets)}`:''}</div></div>`;$('#profile').onsubmit=async e=>{e.preventDefault();let o=Object.fromEntries(new FormData(e.target));o.age_years=Number(o.age_years);o.height_cm=Number(o.height_cm);o.weight_kg=Number(o.weight_kg);try{let x=await api('/api/profile',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(o)});$('#targetresult').innerHTML=`<div class="notice">Цели рассчитаны и сохранены.</div>${stats(x.targets)}`}catch(e){error(e)}}}catch(e){error(e)}}
async function weekForm() {
  const section = $('#week');
  if (section.querySelector('#makeweek:disabled')) return;
  if (section.querySelector('#pref')) {
    try {
      const current = await api('/api/profile');
      if (section.dataset.profile === JSON.stringify(current)) return;
    } catch (err) {
      error(err);
      return;
    }
  }
  section.innerHTML = `<div class="card"><h2>Меню на неделю</h2>
    <p class="muted">Пожелания на эту неделю не меняют профиль.</p>
    <div id="weekprefs"></div>
    <div class="actions"><button id="makeweek" disabled>Составить меню</button></div>
    <div id="weekresult"></div></div>`;
  const make = $('#makeweek'), result = $('#weekresult');
  let latestPlan = null;
  try {
    const [current, plansData] = await Promise.all([api('/api/profile'), api('/api/plans')]);
    section.dataset.profile = JSON.stringify(current);
    latestPlan = plansData.plans?.[0]?.payload || null;
    const {profile} = current;
    const saved = profile?.food_exclusions || 'нет';
    $('#weekprefs').innerHTML = `<label>Предпочтения на неделю</label>
      <input id="pref" value="${esc(profile?.food_preferences || '')}" placeholder="Например, рыба">
      <p class="muted">Исключения профиля: ${esc(saved)}</p>
      <label>Дополнительно исключить на неделю</label>
      <input id="excl" placeholder="Например, грибы">`;
    if (latestPlan) result.innerHTML = renderWeek(latestPlan, true);
  } catch (err) {
    make.disabled = false;
    make.textContent = 'Повторить загрузку';
    make.onclick = weekForm;
    error(err);
    return;
  }
  make.disabled = false;
  const pref = $('#pref'), excl = $('#excl');
  pref.oninput = excl.oninput = () => result.replaceChildren();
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
          save.textContent = 'Меню сохранено ✓';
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
function renderWeek(p, saved=false){const excl=p.excluded_foods?.length?`<p class="muted">Исключено: ${esc(p.excluded_foods.join(', '))}</p>`:(p.excluded_notes?`<p class="muted">Исключения из анкеты: ${esc(p.excluded_notes)}</p>`:'');const head=saved?'<h3>Сохранённое меню</h3>':'<h3>Черновик меню готов</h3><button class="secondary" id="saveweek">Сохранить</button>';return `<div class="preview"><div class="row">${head}</div>${excl}${stats(p.daily_targets)}${p.days.map(d=>{const diff=Math.round(d.difference_from_target?.calories_kcal||0);return `<div class="day"><h3>${esc(weekdays[d.weekday]||d.weekday)}</h3>${['breakfast','lunch','dinner'].map((m,i)=>{const mt=d.meal_totals?.[m];return `<div><b>${['Завтрак','Обед','Ужин'][i]}</b><div>${d.meals[m].map(x=>`${esc(x.name)} <span class="muted">${Math.round(x.mass_g)} г</span>`).join(', ')}</div>${mt?`<div class="muted">${value(mt,'calories_kcal')} · Б ${value(mt,'protein_g')} · Ж ${value(mt,'fat_g')} · У ${value(mt,'carbs_g')}</div>`:''}</div>`}).join('')}<div class="muted" style="margin-top:6px">Итого: ${value(d.totals,'calories_kcal')} · Б ${value(d.totals,'protein_g')} · Ж ${value(d.totals,'fat_g')} · У ${value(d.totals,'carbs_g')} · ${diff>=0?'+':''}${diff} ккал к цели</div></div>`}).join('')}</div>`}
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
        path = urlparse(self.path).path
        try:
            if path == "/":
                raw = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif path == "/api/today":
                _json(self, get_daily_summary("local"))
            elif path == "/api/workouts":
                _json(self, {"activities": list_workout_activities()})
            elif path == "/api/chat":
                pending = get_pending_action("local")
                _json(self, {
                    "messages": get_chat_messages("local", limit=100),
                    "pending_action": pending,
                    "pending_summary": format_pending_summary(pending),
                })
            elif path == "/api/profile":
                p = get_profile("local")
                _json(self, {"profile": asdict(p) if p else None, "targets": get_saved_targets("local")})
            elif path == "/api/plans":
                plans = [p for p in get_plans("local") if p["kind"] == "week"]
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
            if path == "/api/preview":
                fields = self._multipart(self._body())
                kind = fields.get("kind", ("", b"text", ""))[1].decode()
                grams_raw = fields.get("grams", ("", b"", ""))[1].decode()
                grams = _parse_optional_grams(grams_raw)
                if kind == "text":
                    description = fields.get("description", ("", b"", ""))[1].decode().strip()
                    draft = describe_meal(description)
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
                        if kind == "photo":
                            draft = estimate_photo(tmp.name, mass_g=grams)
                        elif kind == "label":
                            label = read_label(tmp.name)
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
                if kind == "label":
                    response["label"] = label_data
                _json(self, response)
            elif path == "/api/save":
                prediction = self._data().get("prediction", {})
                save_prediction("local", prediction)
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
                answers = Questionnaire(
                    age_years=age_years, sex=str(d.get("sex", "")), height_cm=height_raw,
                    weight_kg=weight_raw, goal=str(d.get("goal", "")), activity=str(d.get("activity", "")),
                    food_preferences=str(d.get("food_preferences") or "").strip(),
                    food_exclusions=str(d.get("food_exclusions") or "").strip(),
                )
                targets = daily_targets(answers)
                with transaction(DB_PATH) as db:
                    save_targets(db, "local", answers, update_preferences=True, update_exclusions=True)
                _json(self, {"ok": True, "targets": targets})
            elif path == "/api/workouts":
                d = self._data()
                profile = get_profile("local")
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
                workout_id = save_workout("local", entry)
                _json(self, {"ok": True, "workout_id": workout_id, "workout": entry})
            elif path == "/api/chat":
                fields = self._multipart(self._body())
                message = fields.get("message", ("", b"", ""))[1].decode().strip()
                image_kind = fields.get("image_kind", ("", b"", ""))[1].decode().strip() or None
                grams = _parse_optional_grams(fields.get("grams", ("", b"", ""))[1].decode())
                filename, content, content_type = fields.get("image", ("", b"", ""))
                if filename and content:
                    suffix = Path(filename).suffix.lower()
                    if suffix not in {".jpg", ".jpeg", ".png"} or content_type not in {"image/jpeg", "image/png"}:
                        raise ValueError("Нужен файл JPEG или PNG.")
                    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
                        tmp.write(content)
                        tmp.flush()
                        res = chat_turn(
                            "local",
                            message,
                            image_path=tmp.name,
                            image_kind=image_kind or "photo",
                            grams=grams,
                        )
                else:
                    res = chat_turn("local", message, grams=grams)
                pending = res.get("pending_action")
                _json(self, {**res, "pending_summary": format_pending_summary(pending)})
            elif path in {"/api/chat/confirm", "/api/chat/cancel"}:
                d = self._data()
                draft_id = d.get("draft_id")
                if not isinstance(draft_id, str) or not draft_id:
                    raise ValueError("Обнови чат и проверь актуальный черновик.")
                if path == "/api/chat/confirm":
                    result = confirm_pending_action("local", draft_id=draft_id, edits=d.get("edits"))
                else:
                    result = cancel_pending_action("local", draft_id=draft_id)
                _json(self, result)
            elif path == "/api/chat/reset":
                clear_chat_session("local")
                _json(self, {"ok": True})
            elif path == "/api/week":
                d = self._data()
                targets = get_saved_targets("local")
                if targets is None:
                    raise ValueError("Сначала заполни форму «Мои цели».")
                profile = get_profile("local")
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
                    save_week(db, "local", plan)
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
