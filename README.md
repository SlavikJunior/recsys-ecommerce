# recsys-ecommerce

[![ci](https://github.com/SlavikJunior/recsys-ecommerce/actions/workflows/ci.yml/badge.svg)](https://github.com/SlavikJunior/recsys-ecommerce/actions/workflows/ci.yml)

Рекомендательная система для e-commerce на датасете
[Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
(категория `Video_Games`): классические подходы, гибрид, two-tower retrieval,
онлайн-сервис, мониторинг и CI/CD.

## Что внутри

| Слой | Состав |
|---|---|
| Данные | 5-core фильтрация, leave-last-out по времени, метаданные товаров |
| База | popularity (в т.ч. time-decayed), content-based (TF-IDF), item-CF, user-CF, hybrid (RRF) |
| Современная модель | Two-Tower retrieval (PyTorch, MPS) + FAISS |
| Блок 2, часть 2 | OneTrans (ByteDance, 2025): S/NS stack, Auto-Split, pyramid Q-tail, cross-request cache; next-item адаптация на том же сплите |
| Оценка | Recall@k, NDCG@k, MRR/MAP@k, coverage, novelty, diversity, Gini, сегменты |
| Сервис | FastAPI, Redis-кэш, fallback на популярное |
| Наблюдаемость | Prometheus + Grafana: latency, QPS, кэш, CTR-прокси, дрейф |
| CI/CD | GitHub Actions: lint → mypy → pytest → build → деплой на self-hosted runner |

## Быстрый старт

```bash
make sync
make data            # ~3 ГБ с Hugging Face
make prepare         # 5-core + сплиты -> data/processed/Video_Games
make eval            # таблица метрик -> artifacts/eval/
make serve           # http://127.0.0.1:8000/docs
```

## Протокол оценки

Один таргет на пользователя (последний товар по времени), ранжирование по
полному каталогу, просмотренное исключается, популярные модели оцениваются на
`valid` только для выбора гиперпараметров. Тест не используется при обучении и
подборе. Это стандартный протокол Amazon Reviews 2023 и он не даёт модели
подсмотреть будущее.

Почему не `All_Beauty`: после 5-core фильтрации категория схлопывается до
357 пользователей и 479 товаров (проверено в `notebooks/01_eda.ipynb`),
поэтому статистически значимые выводы на ней невозможны.

## Структура

```
src/recsys/
  data/        загрузка, подготовка, матрицы взаимодействий
  models/      popularity, heuristics, content, item_cf, user_cf, hybrid, two_tower
  eval/        метрики, сегментный анализ, запуск сравнения
  serving/     FastAPI-приложение
  monitoring/  Prometheus-метрики, дрейф
notebooks/     EDA, обучение и анализ
tests/         юнит- и интеграционные тесты
docs/          диаграммы и отчёт
```

## Результаты

Тест: leave-last-out, полный каталог, 95 268 пользователей.

| Модель | Recall@10 | NDCG@10 | Coverage@20 |
|---|---|---|---|
| hybrid (RRF, веса с valid) | 0.0555 | 0.0299 | 0.943 |
| user-CF | 0.0529 | 0.0291 | 0.830 |
| item-CF | 0.0481 | 0.0261 | 0.992 |
| two-tower | 0.0381 | 0.0197 | 0.988 |
| popularity | 0.0249 | 0.0126 | 0.001 |
| content-based | 0.0176 | 0.0088 | 0.964 |

Разница гибрида и user-CF значима (paired bootstrap, 95% CI [+0.0004; +0.0012]),
two-tower проигрывает обоим — разбор причин и ограничений в отчёте.

## Блок 2, часть 2: OneTrans

Современный production-метод — OneTrans (arXiv:2510.26104v3), а не Two-Tower.
Реализация: `src/recsys/models/onetrans.py`, признаки и кэш —
`onetrans_features.py` / `onetrans_recommender.py`, сервис —
`src/recsys/serving/onetrans_api.py`. Протокол, fidelity-матрица и ограничения:
[`docs/block2/onetrans.md`](docs/block2/onetrans.md),
[`docs/block2/fidelity.md`](docs/block2/fidelity.md).

На той же замороженной когорте (1000 пользователей, полный каталог 26 322)
OneTrans дал NDCG@10 = 0.011454 против 0.028388 у hybrid; paired Δ = −0.016934,
95% CI [−0.025100; −0.009093]. Это честный отрицательный результат небольшой
next-item адаптации, а не production A/B статьи. Отчёт части 2 собирается
отдельным PDF (`block2-recsys.pdf`) в пакете Auditor: он включает 31 статью
не ранее 2025 года, production-риски и мониторинг.

## Отчёт

- PDF: [`docs/report.pdf`](docs/report.pdf) (25 страниц, RU; блок 1, часть 3)
- Исходник: [`docs/report.md`](docs/report.md), сборка — `pandoc + tectonic`
- Диаграммы: [`docs/diagrams/`](docs/diagrams) (C4 + sequence, PlantUML)

## Наблюдаемость и деплой

```bash
./scripts/stack.sh start     # Prometheus, Grafana, Alertmanager, node_exporter
./deploy/deploy.sh           # артефакты + перезапуск API + smoke-тест
uv run python scripts/screenshot_dashboards.py
```

Дашборды — `deploy/grafana/dashboards/*.json` (генерируются кодом),
алерты — `deploy/alerts.yml`. Полный отчёт — `docs/report.pdf`.
