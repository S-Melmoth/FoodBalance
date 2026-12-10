"""Tiny local browser interface for FoodBalance."""

from __future__ import annotations

from dataclasses import asdict
from datetime import date
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import tempfile
from urllib.parse import urlparse

from app import Questionnaire, daily_targets, get_daily_summary, get_profile, save_plan, save_prediction, save_profile
from app.history import get_saved_targets
from app.planning import plan_week_from_targets
from app.recognition import describe_meal, draft_from_label, estimate_photo, read_label

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = int(os.environ.get("FOODBALANCE_PORT", "8000"))

PAGE = r'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FoodBalance</title><style>
:root{font:16px/1.5 system-ui,-apple-system,sans-serif;color:#202820;background:#f4f6f1;--green:#316747;--pale:#e5eee4;--line:#dce3da}*{box-sizing:border-box}body{margin:0}.wrap{max-width:980px;margin:auto;padding:28px 20px 60px}header{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:22px}h1{font-size:27px;margin:0}header p{margin:2px 0;color:#6b756d;font-size:14px}.nav{display:flex;gap:8px;flex-wrap:wrap}button,.tab{border:0;border-radius:12px;padding:11px 16px;background:var(--green);color:white;font:inherit;font-weight:650;cursor:pointer}.tab{background:white;color:#435249;border:1px solid var(--line)}.tab.active{background:var(--green);color:white}.card{background:white;border:1px solid var(--line);border-radius:18px;padding:20px;margin:14px 0;box-shadow:0 3px 12px #24382208}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.stat{background:#f6f8f5;border-radius:14px;padding:14px}.stat b{display:block;font-size:22px}.muted{color:#778178;font-size:14px}.row{display:flex;justify-content:space-between;align-items:center;gap:12px}.meal{padding:12px 0;border-bottom:1px solid #eef0ed}.meal:last-child{border:0}label{display:block;margin:10px 0 5px;font-weight:600}input,select,textarea{width:100%;padding:11px 12px;border:1px solid #cfd8ce;border-radius:10px;font:inherit;background:white}textarea{min-height:80px}form{max-width:620px}.actions{display:flex;gap:9px;align-items:center;margin-top:16px;flex-wrap:wrap}.secondary{background:#edf2eb;color:#304536}.danger{color:#ae3d30}.hidden{display:none}.chips{display:flex;gap:8px;flex-wrap:wrap}.notice{padding:12px 14px;background:#fff7df;border-radius:12px;color:#675326;margin:12px 0}.food{margin:12px 0;padding:14px;background:#f6f8f5;border-radius:12px}.day{padding:14px 0;border-bottom:1px solid var(--line)}h2{font-size:20px;margin:0 0 12px}h3{font-size:17px;margin:8px 0}.preview{border:1px solid var(--line);border-radius:14px;padding:16px;margin-top:15px}@media(max-width:620px){.grid{grid-template-columns:repeat(2,1fr)}header{align-items:flex-start;flex-direction:column}.wrap{padding:18px 14px 45px}}
</style></head><body><main class="wrap"><header><div><h1>🥗 FoodBalance</h1><p>Дневник питания и меню без командной строки</p></div><div class="nav"><button class="tab active" data-view="today">Сегодня</button><button class="tab" data-view="add">Добавить еду</button><button class="tab" data-view="week">Меню на неделю</button><button class="tab" data-view="targets">Мои цели</button></div></header>
<div id="status" class="muted"></div><section id="today"></section><section id="add" class="hidden"></section><section id="week" class="hidden"></section><section id="targets" class="hidden"></section></main>
<script>
const $=s=>document.querySelector(s), esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const names={calories_kcal:['Калории','ккал'],protein_g:['Белки','г'],fat_g:['Жиры','г'],carbs_g:['Углеводы','г']};
function value(n,k){let v=n?.[k];return v==null?'—':`${Math.round(v*10)/10} ${names[k][1]}`}
function stats(n){return `<div class="grid">${Object.keys(names).map(k=>`<div class="stat"><span class="muted">${names[k][0]}</span><b>${value(n,k)}</b></div>`).join('')}</div>`}
function portionValue(d,k){if(d.prediction[k]!=null)return d.prediction[k];let basis=d.label?.estimate?.calculation_per_100g||d.label?.per_100g||d.label?.per_serving,mass=Number(d.prediction.mass_g||d.label?.per_serving?.mass_g);return basis?.mass_g&&mass>0&&basis[k]!=null?Math.round(basis[k]*mass/basis.mass_g*1000)/1000:''}
function labelDetails(l,estimate){if(!l)return '';let cols=[['На 100 г',l.per_100g],['На порцию',l.per_serving]].filter(x=>x[1]);return `<div class="food"><b>Распознано на этикетке</b>${cols.length?cols.map(([title,b])=>`<div class="meal"><b>${title}${title==='На порцию'&&b.mass_g?` · ${b.mass_g} г`:''}</b><div class="muted">${Object.keys(names).map(k=>`${names[k][0]}: ${value(b,k)}`).join(' · ')}</div></div>`).join(''):'<p class="muted">Числовые значения КБЖУ на этикетке не распознаны.</p>'}</div>${estimate?`<div class="food"><b>Приблизительная оценка по названию</b><div class="muted">На 100 г: ${Object.keys(names).map(k=>`${names[k][0]}: ${value(estimate.per_100g,k)}`).join(' · ')}</div>${estimate.per_serving?`<div class="muted">На указанную порцию (${estimate.per_serving.mass_g} г): ${Object.keys(names).map(k=>`${names[k][0]}: ${value(estimate.per_serving,k)}`).join(' · ')}</div>`:''}</div>`:''}`}
async function api(url,opts={}){let r=await fetch(url,opts),j=await r.json();if(!r.ok)throw Error(j.error||'Ошибка');return j}
function error(e){$('#status').innerHTML=`<div class="notice">${esc(e.message)}</div>`}
async function today(){try{let d=await api('/api/today');$('#status').textContent='';let entries=d.entries.map(x=>`<div class="meal row"><div><b>${esc(x.product)}</b><div class="muted">${x.mass_g?Math.round(x.mass_g)+' г · ':''}${value(x,'calories_kcal')}</div></div><span class="muted">Б ${value(x,'protein_g')} · Ж ${value(x,'fat_g')} · У ${value(x,'carbs_g')}</span></div>`).join('');$('#today').innerHTML=`<div class="card"><div class="row"><div><h2>Сегодня · ${new Date().toLocaleDateString('ru-RU',{day:'numeric',month:'long'})}</h2><div class="muted">${d.entries.length} ${d.entries.length===1?'запись':'записей'}</div></div><button onclick="show('add')">+ Добавить</button></div><div style="margin:18px 0">${stats(d.totals)}</div>${d.targets?`<h3>Осталось до цели</h3>${stats(d.remaining)}`:`<div class="notice">Заполни цели, чтобы видеть остаток на день.</div>`}${entries||'<p class="muted">Пока пусто. Добавь блюдо текстом или по фото.</p>'}</div>`}catch(e){error(e)}}
function show(v){document.querySelectorAll('section').forEach(x=>x.classList.toggle('hidden',x.id!==v));document.querySelectorAll('.tab').forEach(x=>x.classList.toggle('active',x.dataset.view===v));if(v==='today')today();if(v==='targets')targets();if(v==='add')addForm();if(v==='week')weekForm()}
document.querySelectorAll('.tab').forEach(x=>x.onclick=()=>show(x.dataset.view));
function addForm(){if($('#add').dataset.ready)return;$('#add').dataset.ready='1';$('#add').innerHTML=`<div class="card"><h2>Добавить блюдо</h2><p class="muted">Сначала получи оценку, проверь её и только потом сохрани.</p><form id="food"><label>Как добавить?</label><select name="kind"><option value="text">Написать словами</option><option value="photo">Фото блюда</option><option value="label">Фото этикетки</option></select><div id="textinput"><label>Что съел и сколько?</label><textarea name="description" placeholder="Например: 150 г яблока и чашка овсяной каши"></textarea></div><div id="fileinput" class="hidden"><label>Выбери фото (JPEG или PNG, до 15 МБ)</label><input type="file" name="image" accept="image/jpeg,image/png"><label>Вес порции, г (необязательно)</label><input type="number" name="grams" min="1" placeholder="Например, 250"></div><div class="actions"><button>Распознать и оценить</button><span class="muted">Запрос может занять до минуты.</span></div></form><div id="foodresult"></div></div>`;let f=$('#food');f.kind.onchange=()=>{$('#textinput').classList.toggle('hidden',f.kind.value!=='text');$('#fileinput').classList.toggle('hidden',f.kind.value==='text')};f.onsubmit=async e=>{e.preventDefault();let b=$('button',f);b.disabled=true;b.textContent='Обрабатываю…';$('#foodresult').innerHTML='';try{let fd=new FormData(f),r=await fetch('/api/preview',{method:'POST',body:fd}),d=await r.json();if(!r.ok)throw Error(d.error);$('#foodresult').innerHTML=`<div class="preview"><h3>Проверь результат</h3><div class="food"><b>${esc(d.prediction.product||'Название не распознано')}</b><div class="muted">${value(d.prediction,'calories_kcal')} · Б ${value(d.prediction,'protein_g')} · Ж ${value(d.prediction,'fat_g')} · У ${value(d.prediction,'carbs_g')}${d.prediction.mass_g?` · ${d.prediction.mass_g} г`:''}</div>${d.notes?.map(x=>`<p class="muted">${esc(x)}</p>`).join('')||''}</div>${labelDetails(d.label,d.label?.estimate)}<form id="confirm"><label>Название</label><input name="product" value="${esc(d.prediction.product||'')}" required><label>Масса, г</label><input name="mass_g" type="number" step="any" value="${d.prediction.mass_g??''}"><div class="grid">${['calories_kcal','protein_g','fat_g','carbs_g'].map(k=>`<div><label>${names[k][0]}</label><input name="${k}" type="number" step="any" value="${portionValue(d,k)}"></div>`).join('')}</div><div class="actions"><button>Сохранить в дневник</button><button type="button" class="secondary" onclick="$('#foodresult').innerHTML='';">Отмена</button></div></form></div>`;let confirm=$('#confirm');if(d.label){let mass=confirm.elements.mass_g;mass.addEventListener('input',()=>{let amount=Number(mass.value),basis=d.label.estimate?.calculation_per_100g||d.label.per_100g||d.label.per_serving;if(!mass.value||!(amount>0)||!basis?.mass_g){for(let k of Object.keys(names))confirm.elements[k].value='';return}for(let k of Object.keys(names))if(basis[k]!=null)confirm.elements[k].value=Math.round(basis[k]*amount/basis.mass_g*1000)/1000})}confirm.onsubmit=async ev=>{ev.preventDefault();let obj=Object.fromEntries(new FormData(ev.target));for(let k of Object.keys(obj))obj[k]=obj[k]===''?null:(k==='product'?obj[k]:Number(obj[k]));try{await api('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prediction:obj})});$('#foodresult').innerHTML='<div class="notice">Записал в дневник ✓</div>';setTimeout(()=>show('today'),650)}catch(e){error(e)}}}catch(e){$('#foodresult').innerHTML=`<div class="notice">${esc(e.message)}</div>`}finally{b.disabled=false;b.textContent='Распознать и оценить'}}}
async function targets(){try{let d=await api('/api/profile');$('#targets').innerHTML=`<div class="card"><h2>Мои цели</h2><p class="muted">Нужны для расчёта дневных ориентиров. Можно изменить позже.</p><form id="profile"><label>Возраст</label><input type="number" name="age_years" min="19" max="78" value="${d.profile?.age_years??30}" required><label>Пол для расчёта</label><select name="sex"><option value="female" ${d.profile?.sex!=='male'?'selected':''}>Женский</option><option value="male" ${d.profile?.sex==='male'?'selected':''}>Мужской</option></select><label>Рост, см</label><input name="height_cm" type="number" step="any" value="${d.profile?.height_cm??170}" required><label>Вес, кг</label><input name="weight_kg" type="number" step="any" value="${d.profile?.weight_kg??70}" required><label>Цель</label><select name="goal"><option value="lose">Снизить вес</option><option value="maintain" ${d.profile?.goal==='maintain'||!d.profile?'selected':''}>Поддерживать вес</option><option value="gain" ${d.profile?.goal==='gain'?'selected':''}>Набрать вес</option></select><label>Активность</label><select name="activity"><option value="low">Сидячий день</option><option value="light">Легкая активность</option><option value="moderate" ${d.profile?.activity==='moderate'||!d.profile?'selected':''}>Умеренная активность</option><option value="high">Высокая нагрузка</option></select><label>Что предпочитаешь?</label><input name="food_preferences" value="${esc(d.profile?.food_preferences||'')}" placeholder="Например, рыбу и гречку"><label>Что исключить?</label><input name="food_exclusions" value="${esc(d.profile?.food_exclusions||'')}" placeholder="Например, арахис"><div class="actions"><button>Рассчитать и сохранить цели</button></div></form><div id="targetresult">${d.targets?`<h3>Текущая цель на день</h3>${stats(d.targets)}`:''}</div></div>`;$('#profile').onsubmit=async e=>{e.preventDefault();let o=Object.fromEntries(new FormData(e.target));o.age_years=Number(o.age_years);o.height_cm=Number(o.height_cm);o.weight_kg=Number(o.weight_kg);try{let x=await api('/api/profile',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(o)});$('#targetresult').innerHTML=`<div class="notice">Цели рассчитаны и сохранены.</div>${stats(x.targets)}`}catch(e){error(e)}}}catch(e){error(e)}}
function weekForm(){if($('#week').dataset.ready)return;$('#week').dataset.ready='1';$('#week').innerHTML=`<div class="card"><h2>Меню на неделю</h2><p class="muted">Меню строится по твоим дневным целям и предпочтениям.</p><div id="weekprefs"></div><div class="actions"><button id="makeweek">Составить меню</button></div><div id="weekresult"></div></div>`;api('/api/profile').then(d=>$('#weekprefs').innerHTML=`<label>Предпочтения</label><input id="pref" value="${esc(d.profile?.food_preferences||'')}" placeholder="Например, рыба"><label>Исключить</label><input id="excl" value="${esc(d.profile?.food_exclusions||'')}" placeholder="Например, грибы">`);$('#makeweek').onclick=async e=>{e.target.disabled=true;e.target.textContent='Составляю меню…';$('#weekresult').innerHTML='Подождите, генерация может занять минуту…';try{let d=await api('/api/week',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({food_preferences:$('#pref')?.value||'',food_exclusions:$('#excl')?.value||''})});$('#weekresult').innerHTML=renderWeek(d.plan)}catch(e){$('#weekresult').innerHTML=`<div class="notice">${esc(e.message)}</div>`}finally{e.target.disabled=false;e.target.textContent='Составить меню'}}}
function renderWeek(p){return `<div class="preview"><div class="row"><h3>Меню готово</h3><button class="secondary" id="saveweek">Сохранить</button></div>${stats(p.daily_targets)}${p.days.map(d=>`<div class="day"><h3>${esc(d.weekday)}</h3>${['breakfast','lunch','dinner'].map((m,i)=>`<div><b>${['Завтрак','Обед','Ужин'][i]}</b><div>${d.meals[m].map(x=>`${esc(x.name)} <span class="muted">${Math.round(x.mass_g)} г</span>`).join(', ')}</div></div>`).join('')}<div class="muted">Итого: ${value(d.totals,'calories_kcal')} · Б ${value(d.totals,'protein_g')} · Ж ${value(d.totals,'fat_g')} · У ${value(d.totals,'carbs_g')}</div></div>`).join('')}</div>`}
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


class Handler(BaseHTTPRequestHandler):
    server_version = "FoodBalance/1.0"

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def _body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 17 * 1024 * 1024:
            raise ValueError("Запрос слишком большой.")
        return self.rfile.read(length)

    def _data(self) -> dict:
        return json.loads(self._body() or b"{}")

    def _multipart(self, body: bytes) -> dict[str, tuple[str, bytes, str]]:
        message = BytesParser(policy=default).parsebytes(
            b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
        )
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
            elif path == "/api/profile":
                p = get_profile("local")
                _json(self, {"profile": asdict(p) if p else None, "targets": get_saved_targets("local")})
            else:
                _json(self, {"error": "Не найдено"}, 404)
        except Exception as e:
            _json(self, {"error": str(e)}, 400)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/api/preview":
                fields = self._multipart(self._body())
                kind = fields.get("kind", ("text", b"", ""))[1].decode()
                grams_raw = fields.get("grams", ("", b"", ""))[1].decode().strip()
                grams = float(grams_raw) if grams_raw else None
                if grams is not None and grams <= 0:
                    raise ValueError("Вес должен быть больше нуля.")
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
                    "notes": (["Проверьте рассчитанные значения КБЖУ перед сохранением."] if kind == "label" else list(draft.notes)),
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
                answers = Questionnaire(
                    age_years=int(d["age_years"]), sex=d["sex"], height_cm=float(d["height_cm"]),
                    weight_kg=float(d["weight_kg"]), goal=d["goal"], activity=d["activity"],
                    food_preferences=d.get("food_preferences", "").strip(), food_exclusions=d.get("food_exclusions", "").strip(),
                )
                targets = daily_targets(answers)
                save_profile("local", answers)
                save_plan("local", "targets", {"daily_targets": targets})
                _json(self, {"ok": True, "targets": targets})
            elif path == "/api/week":
                d = self._data()
                targets = get_saved_targets("local")
                if targets is None:
                    raise ValueError("Сначала заполни форму «Мои цели».")
                p = get_profile("local")
                prefs = d.get("food_preferences", "").strip()
                excl = d.get("food_exclusions", "").strip()
                plan = plan_week_from_targets(targets, food_preferences=prefs, food_exclusions=excl)
                save_plan("local", "week", plan)
                if p:
                    from dataclasses import replace
                    save_profile("local", replace(p, food_preferences=prefs, food_exclusions=excl))
                _json(self, {"ok": True, "plan": plan})
            else:
                _json(self, {"error": "Не найдено"}, 404)
        except Exception as e:
            _json(self, {"error": str(e)}, 400)


def main() -> None:
    print(f"FoodBalance открыт: http://{HOST}:{PORT}")
    print("Остановить сервер: Ctrl+C")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
