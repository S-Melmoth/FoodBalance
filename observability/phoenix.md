# Phoenix: трассы агента и автоматическая оценка сессий

Phoenix доступен локально по адресу `http://127.0.0.1:6006`. Проект приложения называется `foodbalance`; его данные хранятся в Docker volume `phoenix_data`, отдельно от SQLite приложения.

## Session evaluator

В проекте используется evaluator `foodbalance-dialog-quality`, привязанный через `foodbalance-dialog-session-quality` к целым сессиям (`SESSION`). Он включён на 100% и ждёт 300 секунд тишины после последнего span сессии, прежде чем оценить её. Каждый новый запрос в ту же сессию начинает период ожидания заново.

Модель берётся из `PHOENIX_EVALUATOR_MODEL` в `.env`. При старте backend `app/phoenix_evaluator.py` синхронизирует модель в новой версии сохранённого Phoenix prompt. Для первоначальной настройки или восстановления evaluator после сброса Phoenix volume запускается:

Из корня репозитория запусти в PowerShell:

```powershell
python scripts/configure_phoenix_session_evaluator.py
```

Скрипт читает настройки из `observability/dialog_session_evaluator.json`, берёт только `PHOENIX_EVALUATOR_MODEL` из окружения или `.env`, подключается к локальному Phoenix и создаёт недостающие prompt/evaluator/binding. Существующий binding приводится к заданным настройкам. Тип уже существующего binding не меняется: если имя занято evaluator другого типа, скрипт остановится с понятной ошибкой.

Проверить настройки можно в Phoenix: проект `foodbalance` → **Evaluators** → `foodbalance-dialog-session-quality`. Должны быть указаны target `SESSION`, статус enabled, sampling rate `1.0`, delay `300` секунд и mapping:

```json
{
  "input": "metadata.turns",
  "output": "metadata.turns[-1].output"
}
```

Backend помечает agent spans общим `session.id`. На каждом ходе в input записываются запрос, снимок анкеты и дневных целей; в output — ответ, статус, вызовы инструментов и guard events. Phoenix собирает ходы этой сессии, передаёт судье весь transcript и финальный ответ. Судья возвращает `good` или `needs_review` с кратким объяснением.

Важное следствие: автоматический session evaluator ставит одну оценку на сессию и оценивает финальный ответ с контекстом всей переписки. Чтобы отдельно оценить каждую реплику, нужны отдельные experiment examples по ходам, как в пилотном benchmark ниже.

## Когда оценка появится

Оценка относится к новым трассам, пришедшим после включения binding. После последнего сообщения подожди примерно пять минут без новых запросов в этой сессии. Затем открой проект `foodbalance` → **Sessions** и проверь annotations у сессии. Увеличение задержки или продолжение разговора отложит оценку.

Judge делает отдельный запрос к модели и поэтому расходует токены. Полный текст пользовательских сообщений, ответов и результатов инструментов участвует в оценке. Изображения целиком не записываются; сохраняется отметка о вложении.

## Пилотный benchmark

Пилот содержит 14 синтетических сессий и 32 отдельных ответа: три профиля с недельными дневниками, восемь корнер-кейсов и три тренировочных диалога. Экспорт с контекстом, ответами, оценками и критериями находится в [`experiments/dialog_quality/pilot_32_results.json`](../experiments/dialog_quality/pilot_32_results.json).

Запустить экспорт другого Phoenix experiment в тот же формат:

```powershell
python experiments/dialog_quality/export_results.py `
  --experiment-id RXhwZXJpbWVudDoy `
  --output experiments/dialog_quality/pilot_32_results.json
```

В этом прогоне судья поставил `good` всем 32 ответам. В JSON два ответа дополнительно отмечены для ручной проверки: вывод о развитии выносливости по длительности тренировок и чрезмерно общее объяснение набора мышц у женщин. Эти пометки не заменяют оценку Phoenix; они показывают найденные при spot-check слабые места судьи.
