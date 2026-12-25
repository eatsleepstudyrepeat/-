# Интеллектуальная система контроля режима хранения плодовой продукции с оценкой потерь массы

Курсовой проект (МГТУ им. Н. Э. Баумана, ИУ6-55Б). Рабочая версия предназначена для хранения яблок в обычных
холодильных камерах. Система проверяет показания датчиков, распознаёт события, оценивает убыль партии и объясняет
заключение о режиме хранения. Технолог получает рекомендации по событиям, которые требуют действий.

## Состав

```
coldstore/   вычислительное ядро (не зависит от веб-фреймворка)
tests/       тесты ядра (pytest)
scripts/     обучение классификатора, демо-набор, проверка на реальных данных
docs/        ТЗ, архитектура, алгоритмы, результаты, источники, список задач
datasets/    открытые датасеты (в git не хранятся; описание — datasets/README.md)
demo/        демонстрационный набор (создаётся скриптом)
web/         веб-приложение Django, страницы технолога и админка
```

## Запуск веб-приложения

Откройте PowerShell в корне проекта и запустите Docker Desktop. Если в проекте уже есть `.venv`, используйте его. При установке с нуля создайте окружение Python 3.12 и установите зависимости. Последние две команды нужны, если модель и демонстрационный набор ещё не созданы.

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe scripts/train_classifier.py --container-share 0.3
./.venv/Scripts/python.exe scripts/make_demo_dataset.py
```

### PostgreSQL в Docker, Django на Windows

```powershell
docker compose -f compose.yaml -f compose.host.yaml up -d --wait db
./.venv/Scripts/python.exe manage.py migrate
./.venv/Scripts/python.exe manage.py load_demo
./.venv/Scripts/python.exe manage.py createsuperuser
./.venv/Scripts/python.exe manage.py runserver
```

Откройте [страницу входа](http://127.0.0.1:8000/) и используйте созданную учётную запись. Для отдельной учётной записи технолога создайте пользователя в админке, задайте ему пароль и добавьте в группу «Технолог хранения».

### PostgreSQL и Django в Docker

```powershell
docker compose up --build -d --wait
docker compose exec web python manage.py load_demo
docker compose exec web python manage.py createsuperuser
```

Для локального запуска Django использует PostgreSQL на порту 55432. При смене порта задайте одинаковые значения `COLDSTORE_DB_PORT` для Compose и `POSTGRES_PORT` для Django. При смене пароля базы задайте `POSTGRES_PASSWORD` перед созданием тома. Настройки запуска предназначены для локальной демонстрации.

## Сценарий демонстрации

1. Откройте демонстрационную камеру. Выберите датчик и период. Для исторического демо период по умолчанию заканчивается последним измерением.
2. Откройте список партий, выберите «Лобо, камера 1», запустите анализ. Посмотрите оценку убыли, контрольные взвешивания, распознанные события и объяснение заключения. В разделе «Предупреждения и рекомендации» видны ситуации, которые требуют проверки.
3. Скачайте PDF из карточки партии. В нём будет результат последнего расчёта с датой, пояснением и рекомендациями.
4. Для показа импорта добавьте в админке датчик и загрузите на него `demo/chamber_1.csv`. Повторите загрузку и сравните отчёты. Измерения разных датчиков хранятся независимо.

Данные имитатора синтетические. Он моделирует обычную работу камеры и заранее заданные оттайки, открытия двери, проветривания, отказы охлаждения и перерывы питания. Классификатор учится на размеченных сценариях, а контрольные взвешивания в демо сгенерированы для показа калибровки. Результаты отдельной проверки на открытых реальных данных описаны в [результатах](docs/RESULTS.md).

Дополнительный 35-дневный набор для сорта Гала находится в `demo/gala`. Его можно загрузить рядом с исходным демо:

```powershell
docker compose exec web python manage.py load_demo --directory demo/gala
```

Команда воспроизведения и загрузки при запуске Django на Windows:

```powershell
./.venv/Scripts/python.exe scripts/make_demo_dataset.py --variety gala --days 35 --seed 7 --out demo/gala
./.venv/Scripts/python.exe manage.py load_demo --directory demo/gala
```

Для Галы температура и влажность взяты из [справочника UC Davis](https://postharvest.ucdavis.edu/produce-facts-sheets/apple-gala). Для оценки убыли используется общий коэффициент яблок. Числовая норма естественной убыли для сорта появится после сверки его нормативной группы.

## Как проходит расчёт

1. Django принимает файл, привязывает его к датчику и сохраняет показания в PostgreSQL. Метка времени уникальна внутри датчика.
2. Ядро проверяет достоверность измерений и ищет участки, где режим камеры изменился. Классификатор определяет тип события по признакам этого участка.
3. База знаний связывает класс события с действием технолога. Например, оттайка попадает в историю событий. При признаках отказа охлаждения система рекомендует проверить установку, а при сомнительном результате просит подтвердить событие.
4. Убыль массы рассчитывается по модели испарения влаги. Контрольные взвешивания уточняют расчёт. Правила из YAML формируют заключение, а Django показывает результат и сработавшие правила.

Классификатор использует показания внутри камеры. Для повторного обучения выполните команду из раздела запуска.
Модель сохраняется в `coldstore/models/event_clf.joblib`, метрики по синтетическим сценариям — в
`docs/metrics_synthetic.json`.

## Проверка Modbus на имитаторе

Основной сценарий работает по архиву CSV/TXT. Для показа интеграции с контроллером создайте отдельный датчик
в админке и возьмите его номер из адреса карточки `/admin/storage/sensor/НОМЕР/change/`.

```powershell
docker compose --profile simulator up -d --build modbus-sim
docker compose exec web python manage.py read_modbus НОМЕР --simulator --host modbus-sim
```

Команда читает одно измерение и записывает его в PostgreSQL. Для своего контроллера передайте
`--config путь_к_json` с адресом и картой регистров по образцу из `coldstore/drivers/modbus.py`.

## Проверки

```powershell
./.venv/Scripts/python.exe -m pytest
./.venv/Scripts/python.exe manage.py test web.storage
```

Проверки Django используют временную тестовую базу на работающем PostgreSQL.

## Анализ партии напрямую в Python

```python
from coldstore import drivers
from coldstore.kb import KnowledgeBase
from coldstore.pipeline import BatchInfo, analyze_batch

kb = KnowledgeBase.load()
frame = drivers.create("csv_file", {"path": "demo/chamber_1.csv"}).fetch().frame
batch = BatchInfo("Лобо, камера 1", "lobo", "2025-10-01", mass_kg=40_000, price_per_kg=55)
result = analyze_batch(kb, frame, batch)

print(result.conclusion.text)               # заключение о соответствии режима
print(*result.conclusion.chain(), sep="\n")  # цепочка вывода
print(f"{result.loss.loss_pct:.2f} %, {result.loss.loss_kg:.0f} кг, {result.loss.loss_money:.0f} руб.")
```

Документация: [архитектура](docs/ARCHITECTURE.md), [алгоритмы](docs/ALGORITHMS.md),
[результаты проверки](docs/RESULTS.md), [источники](docs/SOURCES.md), [задачи](docs/TASKS.md).
