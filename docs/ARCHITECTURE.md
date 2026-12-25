# Архитектура

## 1. Слои

```
┌──────────────────────────────────────────────────────────────────────────┐
│ web/  (Django: модели БД, роли, экраны, графики, PDF и CSV)                │
│   manage.py run_poller  (фоновый опрос контроллеров и метеосервиса)       │
└───────────────▲──────────────────────────────────────────────────────────┘
                │ таблицы измерений (pandas.DataFrame), простые объекты Python
┌───────────────┴──────────────────────────────────────────────────────────┐
│ coldstore/  — вычислительное ядро, не знает о Django и о базе данных      │  ← готово
│                                                                            │
│  drivers/  ──►  readings (единая модель)  ──►  quality (достоверность)     │
│  poller                                            │                       │
│                                    ┌───────────────┼──────────────┐        │
│                                    ▼               ▼              ▼        │
│                                events/         massloss       advice/      │
│                          (детектор, признаки,  (транспирация,  (режим,     │
│                           классификатор)        взвешивания)   заключение, │
│                                    │               │           очерёдность,│
│                                    └──────┬────────┘           проветр.,   │
│                                           ▼                    тревоги)    │
│                                       pipeline  ◄──── kb/ (база знаний,    │
│                                                        машина вывода)      │
│  simulator/ (модель камеры, сценарии, имитатор контроллера Modbus)         │
└──────────────────────────────────────────────────────────────────────────┘
```

Ядро получает и возвращает данные в памяти. Всё, что связано с хранением, пользователями и отображением,
принадлежит веб-слою. Так ядро проверяется обычными тестами без базы данных, а требования ТЗ к расширяемости
(новый драйвер без изменения ядра, п. 4.6.4; база знаний отдельно от кода, п. 4.6.2) выполняются конструктивно.

## 2. Единая модель измерения (`coldstore/readings.py`)

Любой источник приводит данные к таблице со столбцами:

| Столбец | Тип | Смысл |
|---|---|---|
| `ts` | `datetime64[ns, UTC]` | момент измерения, всегда UTC |
| `t_air` | float | температура воздуха, °C |
| `t_fruit` | float | температура поверхности плодов, °C (может отсутствовать) |
| `rh` | float | относительная влажность, % |
| `dew_point` | float | точка росы, °C (рассчитывается, если источник её не дал) |
| `quality` | int16 | битовая маска достоверности — появляется после `quality.assess` |

Отсутствующее значение — NaN. Таблица отсортирована по времени, метки времени не повторяются
(`readings.normalize_frame`). Наружный воздух (метеосервис) хранится в той же модели, `t_fruit` пуст.

## 3. Программный интерфейс ядра

### 3.1. Источники данных — `coldstore.drivers`

```python
drivers.kinds() -> dict[str, type[Driver]]         # все известные драйверы: код -> класс
drivers.create(kind, config) -> Driver             # проверка настройки, DriverError при ошибке
driver.fetch() -> FetchResult(frame, report)       # измерения в единой модели + сведения о загрузке
Driver.kind, .title, .scope ("chamber"|"weather"), .mode ("file"|"poll"), .params  # описание для формы
```

| Код | Назначение | Настройка |
|---|---|---|
| `csv_file` | файл регистратора CSV/TXT | `path` или `content` (байты), `delimiter` (auto), `tz` для времени без смещения, `columns` |
| `modbus` | контроллер Modbus TCP/RTU | `mode`, `host`/`port` или `serial_port`/`baudrate`/`parity`, `device_id`, `registers` (карта: адрес, таблица, scale, offset, signed, nodata), `clock` |
| `open_meteo` | метеосервис Open-Meteo | `latitude`, `longitude`, `past_days`, `forecast_days` |

Отчёт о загрузке файла (`report`): `total`, `accepted`, `rejected`, `duplicates`, `bad_values`, `first_ts`,
`last_ts`, `step_s`, `delimiter`, `time_format`, `columns`, `reasons` (причина → число строк), `errors`
(первые отклонённые строки с номером строки файла и причиной) — это и есть отчёт по ТЗ, п. 4.1.1.1.

Новый драйвер: файл в `coldstore/drivers/` с классом-наследником `Driver` и декоратором `@register`
(либо внешний пакет с точкой входа `coldstore.drivers`). Реестр находит его сам — см. тест
`test_new_driver_needs_no_core_changes`.

Опрос: `PollJob(driver, period_s, retry_s, on_data, on_error).run_once() -> задержка до следующего вызова`.
При сбое вызывается `on_error(текст)` и возвращается интервал повтора; работа не прерывается (пп. 4.2.4, 4.2.5).
`validate_poll_period` ограничивает период 10 с – 10 мин (п. 4.1.3).

### 3.2. Достоверность — `coldstore.quality`

```python
quality.assess(frame, QualityConfig.from_kb(kb)) -> (frame_с_quality, QualityReport)
quality.ok_mask(frame, "t_air" | "t_fruit" | "rh") -> булев массив «канал пригоден»
quality.describe_flags(q) -> ["влажность выше 100 %", ...]
```

Признаки (`Flag`): `RH_OVER`=1, `RH_RANGE`=2, `T_AIR_RANGE`=4, `T_FRUIT_RANGE`=8, `STUCK_T_AIR`=16,
`STUCK_T_FRUIT`=32, `STUCK_RH`=64, `GAP_BEFORE`=128. Недостоверен только затронутый канал записи.
Залипание зависит от соседних записей, поэтому маску нужно пересчитывать по ряду (хотя бы по окну в несколько
часов вокруг новых данных), а не по одной записи.

### 3.3. События — `coldstore.events`

```python
recognize(frame, weather=None, classifier=None, tz="UTC", include_other=False) -> list[Event]
Event: kind, title, start, end, confidence, trigger, model_version
CLASSES = defrost, door, ventilation, cooling_failure, power_outage, other;  TITLES — русские названия

# обучение (администратор запускает из интерфейса)
data = build_training_data(series)        # series: объекты с .frame, .labels (kind, start, end), .weather
model = train(data, kind="rf")            # перекрёстная проверка + обучение на всей выборке
model.metrics                             # точность/полнота/F1 по классам, матрица ошибок, оценка по событиям
model.save(path); EventClassifier.load(path); compare_models(data)
```

`series` — сценарии имитатора (`simulator.generate_dataset`) и/или реальные ряды камер с ручной разметкой
технолога. Модель без аргумента — `default_classifier()` из `coldstore/models/event_clf.joblib`.

Необязательные поля ряда: `partial = True` — разметка неполная, в выборку идут только участки, пересекающиеся
с метками (метка класса `other` тоже считается); `complete_other = True` — неразмеченные участки всё же считать
«прочим»; `weight` — вес участков ряда при обучении; `name` — название ряда в отчётах.
`TrainingData.concat([...])` объединяет выборки (например, имитатор и реальные ряды), `fit(model, X, y, weights)`
обучает с весами.

У распознанного события поле `review` — причина, по которой его нужно подтвердить технологу (низкая уверенность,
отказ короче 3 ч, температура плодов не росла); пусто — подтверждение не нужно. Пороги — параметры
`events.review_confidence` и `events.failure_min_hours` базы знаний (их передаёт `analyze_batch`). По
неподтверждённому отказу правило A42 поднимает предупреждение, а не аварию. В журнале событий веб-слоя
такие события стоит показывать отдельно и давать технологу подтвердить или исправить класс.

### 3.3а. Реальные данные — `coldstore.datasets.mendeley`

```python
series = mendeley.load_test(root, "t5")      # ряды датчиков теста с метками (LabeledSeries)
series = mendeley.load_all(root)             # все тесты t2–t5
mendeley.schedule_check(root)                # сверка найденных правилом оттаек с расписанием из журналов
```

Метки строятся без участия классификатора: из журналов авторов (по ключевым словам) и правилом для оттаек
на датчике подачи. Подробно — `docs/ALGORITHMS.md`, п. 3.5; проверка — `scripts/evaluate_real.py`.

### 3.4. Потери массы — `coldstore.massloss`

```python
estimate(frame, start=..., mass_kg=..., k_t=..., a_w=..., price_per_kg=..., weighings=(Weighing, ...),
         monthly_norms={месяц: %}, min_coverage=0.5, tz=..., extra_pct_month=0.0) -> MassLossResult
# extra_pct_month — потери сверх транспирации (дыхание, зачистка), % в месяц: kb.extra_loss(variety)
Weighing.from_masses(ts, initial_kg, current_kg)     # контрольная проба: масса при закладке и сейчас
MassLossResult: loss_pct, loss_kg, loss_money, norm_pct, excess_pct, k_t, calibration, coverage,
                weighings (расчёт до/после уточнения, расхождение), rmse_before/after, daily (таблица по суткам)
InsufficientDataError                                # достоверных данных меньше порога — расчёт запрещён
```

### 3.5. База знаний и вывод — `coldstore.kb`

```python
kb = KnowledgeBase.load()            # исходное наполнение; .from_yaml(text), .from_dict(dict)
kb.to_yaml() / kb.to_dict()          # выгрузка (резервная копия базы знаний)
kb.param(name), kb.set_param(name, value), kb.variety(code), kb.varieties, kb.norm_for(variety, cooled, climate_group)
kb.crops, kb.crop(variety)           # культура: k_t, a_w, формула дыхания crop.respiration(T), точка замерзания,
                                     # порог порчи от холода, этилен, прочие потери extra_loss_pct_month
kb.k_t(variety), kb.a_w(variety), kb.extra_loss(variety)   # k_t: сорт → культура → (только яблоки) общий параметр;
                                     # для культуры без коэффициента — KnowledgeBaseError, потери не считаются
kb.rules_of(group), kb.validate() -> перечень ошибок (KnowledgeBaseError при загрузке неверной базы)

inference = Engine(kb).run(facts, group)   # группы: conclusion, ranking, ventilation, alarm
inference.facts, .outputs, .of_kind("finding"|"conclusion"|"reason"|"alarm"), .chain(), .to_dict()
```

Правило: `id`, `group`, `title`, `priority`, `enabled`, `source`, условие `when`, действия `then`, текст `explain`.
Условие — `{fact, op, value | param | other}`, операции `== != < <= > >= in not_in between exists missing`,
составные `all`, `any`, `not`. Действия — `set`, `add` (значение — константа или дерево `fact`, `param`, `sum`,
`sub`, `mul`, `div`, `min`, `max`, `clip`, `round`), `emit` (`kind`, `code`, `level`, `text`). Тексты — шаблоны с
подстановкой фактов и параметров: `{t_high_hours:.1f}`.

### 3.6. Заключения и рекомендации — `coldstore.advice`

```python
check_regime(frame, variety, kb, start, end, events) -> RegimeReport   # нарушения с длительностью и причиной;
                                                                       # .condensation — участки конденсации (None без датчика плода)
find_hot_spots(sensors, kb, start, end, events, notes) -> [HotSpot(sensor, start, end, hours, rise, offset, review)]
conclude(kb, variety, frame, start, end, events, loss, hot_spots=None) -> Conclusion
    # verdict, text, findings, violations, condensation, hot_spots, chain()
batch_facts(variety, start, now, loss, conclusion, events, t_now) -> dict
rank(kb, [(id, name, facts), ...]) -> [RankedBatch(position, score, reasons, chain())]
advise(kb, variety, forecast, now, t_room, t_surface, tz) -> VentilationAdvice(hours, windows, best, text, chain())
check_alarms(kb, variety, frame, now, events, sensors=None, notes=None) -> ([Alarm(code, level, text, rule_id)], Inference)
```

Вердикты заключения: `compliant`, `minor`, `noncompliant`, `insufficient`. Статусы проветривания по часам:
`allowed`, `limited`, `forbidden`. Уровни тревог: `warning`, `critical`, `info` (очаг нагрева, требующий
подтверждения).

`sensors` — словарь «имя датчика → ряд в единой модели» по всем датчикам камеры (обычно датчики в контейнерах
или штабелях). Очаги нагрева ищутся только при трёх и более датчиках; при одном датчике факты об очагах в
заключение не попадают, и правила об очагах не срабатывают.

### 3.7. Сквозной анализ — `coldstore.pipeline`

```python
batch = BatchInfo(name, variety, start, mass_kg, price_per_kg, weighings, cooled=True, controlled_atmosphere=False)
validate_batch(batch) -> перечень ошибок ввода (масса > 0, цена ≥ 0, дата закладки не в будущем)
result = analyze_batch(kb, frame, batch, weather=None, classifier=None, events=None, tz="UTC",
                       notes=None, sensors=None)
result.quality, .events, .loss | .loss_error, .conclusion, .timings
```

Если `events` переданы (из журнала в БД), распознавание не повторяется.

## 4. Потоки данных

**Загрузка файла.** Форма → `drivers.create("csv_file", {"content": байты, "tz": пояс объекта}).fetch()` →
показать отчёт → в одной транзакции записать принятые строки (`bulk_create(..., ignore_conflicts=True)` при
`UNIQUE(chamber, ts)` — повторная загрузка не создаёт дублей, п. 4.2.3) → пересчитать достоверность и события
камеры за затронутый период.

**Опрос.** `run_poller` для каждого включённого источника создаёт `PollJob`; `on_data` пишет измерения,
`on_error` пишет строку в журнал модулей. Для метеосервиса `scope == "weather"` — записи идут в таблицу погоды объекта.

**Анализ партии.** Измерения камеры за период хранения → DataFrame → `analyze_batch` → сохранить заключение,
шаги вывода и события; экран партии и PDF строятся по сохранённому результату, пересчёт — по кнопке и при
поступлении новых данных.

**Обучение классификатора.** Администратор выбирает число сценариев имитатора и (необязательно) размеченные
реальные ряды → `build_training_data` → `train` → файл модели + запись `ClassifierModel` с метриками; активная
модель используется в `recognize`.

## 5. Схема базы данных (для Django-моделей)

| Модель | Поля | Примечания |
|---|---|---|
| `Site` | name, latitude, longitude, timezone | координаты нужны Open-Meteo |
| `Chamber` | site → Site, name, capacity_t, cooled, controlled_atmosphere | удаление запрещено при наличии партий: `Batch.chamber on_delete=PROTECT` (п. 4.2.2) |
| `Batch` | chamber → Chamber (PROTECT), variety_code, name, loaded_at, mass_kg, price_per_kg, sample_initial_kg, closed_at | проверки: масса > 0, дата ≤ сегодня, цена ≥ 0 (п. 4.2.1) |
| `Weighing` | batch → Batch, date, sample_kg | → `Weighing.from_masses(date, batch.sample_initial_kg, sample_kg)` |
| `Sensor` | chamber → Chamber, name, position (у двери, у испарителя, ряд/ярус), is_main | у камеры один основной датчик (`is_main`): по нему режим, события, потери; все датчики — для поиска очагов нагрева |
| `Measurement` | sensor → Sensor, ts, t_air, t_fruit, rh, dew_point, quality (smallint), source → DataSource | `UNIQUE(sensor, ts)`, индекс по (sensor, ts); ~350 тыс. строк на датчик за сезон |
| `WeatherReading` | site → Site, ts, t_air, rh, dew_point, is_forecast | `UNIQUE(site, ts)`; прогноз перезаписывается фактом |
| `DataSource` | chamber или site, kind, config (JSON), period_s, retry_s, enabled, last_ok_at, last_error | `kind` из `drivers.kinds()`; форма строится по `Driver.params` |
| `ImportLog` | chamber, user, file_name, report (JSON), created_at | отчёт о загрузке |
| `Event` | chamber, kind, start, end, confidence, trigger, model → ClassifierModel, confirmed_kind (правка технолога) | журнал событий; отметки на графиках; правки технолога — разметка для дообучения |
| `OperatorNote` | chamber, ts, kind (loading, setpoint, door, maintenance), comment, user | журнал работ технолога; → `notes` в `recognize`/`analyze_batch` |
| `Alarm` | chamber, code, level, text, rule_id, raised_at, acknowledged_by, acknowledged_at, closed_at | одна открытая тревога на (камера, код); квитирование |
| `KbParameter`, `KbCrop`, `KbVariety`, `KbLossNorm`, `KbRule` | поля как в `kb.model`; `when`/`then`/`monthly`/`stages` — JSON | `KnowledgeBase.from_dict(...)` собирается из таблиц; импорт/экспорт YAML; история правок |
| `Conclusion` | batch, created_at, verdict, text, facts (JSON), period_start, period_end, loss (JSON) | результат `analyze_batch` |
| `InferenceStep` | conclusion → Conclusion, order, rule_id, title, conditions (JSON), asserted (JSON), text | из `inference.to_dict()["steps"]`; цепочка вывода (п. 4.6.3) |
| `ClassifierModel` | version, kind, trained_at, n_train, metrics (JSON), file, is_active | из `EventClassifier` |
| `ModuleLog` | ts, module, level, message, details (JSON) | журнал событий и ошибок модулей |
| `User` | встроенная модель Django + группы «Технолог», «Администратор» | пароли — хеши Django |

Объём: 8 месяцев × 1 запись в минуту ≈ 350 тыс. строк на камеру; строка `Measurement` с индексом ≈ 120–150 байт,
итого 40–60 МБ на камеру за сезон при лимите 150 МБ (п. 4.1.3).

## 6. Демонстрационный режим (п. 4.6.5)

- `scripts/make_demo_dataset.py` создаёт `demo/`: `chamber_1.csv`, `weather.csv`, `events_truth.csv`, `batch.json`.
  Команда загрузки демо-набора в БД — задача веб-слоя.
- `python -m coldstore.simulator.modbus_server --port 5020 --speed 60` — имитатор контроллера; настройка
  драйвера для него — `coldstore.simulator.modbus_server.DRIVER_CONFIG` (+ host, port). Часы имитатора идут
  быстрее настоящих; драйвер берёт метку времени из регистров часов. Когда по сценарию камера обесточена,
  имитатор молчит — в журнале появляется ошибка опроса, в данных остаётся пропуск.

## 7. Безопасность и надёжность

- Правила базы знаний — данные; выражения разбираются собственным интерпретатором, `eval` не используется.
  Шаблоны текстов не допускают обращения к атрибутам и индексам.
- YAML читается через `yaml.safe_load`.
- Файл модели (`joblib`) при загрузке исполняет код: загружать только файлы, созданные самой системой
  (каталог моделей на сервере), не принимать их от пользователя.
- Все ошибки источников — `DriverError` с текстом для пользователя; расчёты при нехватке достоверных данных —
  `InsufficientDataError` / вердикт `insufficient`, а не числа «как получится».
