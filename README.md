## Задача

Сравнить влияние различных типов контентных эмбеддингов на качество рекомендаций на датасете VK-LSVD.

## Датасет

[VK-LSVD](https://huggingface.co/datasets/deepvk/VK-LSVD) — короткие видео ВКонтакте.  
Используются: 2M взаимодействий (week_00), метаданные items/users, VK pre-computed item embeddings (64-dim).

## Модели

| Скрипт | Модель | Описание |
|---|---|---|
| `03_als.py` | **ALS** | Alternating Least Squares (implicit) |
| `03_bpr.py` | **BPR** | Bayesian Personalised Ranking (implicit) |
| `05_lightfm_cf.py` | **LightFM CF** | Чистый коллаборативный фильтр |
| `05_lightfm_item_meta.py` | **LightFM + Item Meta** | + one-hot фичи айтема (автор, длительность) |
| `05_lightfm_user_meta.py` | **LightFM + User Meta** | + one-hot фичи пользователя (возраст, пол, гео) |
| `05_lightfm_vk_emb.py` | **LightFM + VK Emb** | + VK pre-computed эмбеддинги айтемов (64-dim) |
| `05_lightfm_all.py` | **LightFM + All** | + все фичи одновременно |
| `06_content_knn.py` | **Content KNN** | Профиль пользователя = взвешенное среднее VK эмб. его айтемов → kNN |
| `07_boosting.py` | **LightGBM** | Двухэтапный ранкер: ALS кандидаты → LightGBM по фичам |
| `07_boosting.py --use-content` | **LightGBM + Content** | + контентные фичи (VK dot/cosine) |

## Гиперпараметры

Каждый скрипт принимает `--feedback-type` — определение "положительного взаимодействия" для обучения:

| Значение | Описание |
|---|---|
| `any` _(default)_ | Все сохранённые взаимодействия |
| `social` | like ∣ share ∣ bookmark |
| `like` | только лайки |
| `bookmark` | только закладки |
| `share` | только шеры |
| `timespent_70` | timespent / duration > 0.7 |

**Оценка** всегда на едином определении: `like ∣ share ∣ bookmark ∣ timespent_ratio > 0.7`.

Гиперпараметры модели оптимизируются через Optuna (Bayesian TPE). Количество проб: `--n-trials N`.

## Запуск

### Полный пайплайн (~60-120 мин)
```bash
./scripts/run_all.sh
# Настройка:
N_TRIALS=20 FEEDBACK=social ./scripts/run_all.sh
```

### Отдельные скрипты
```bash
# Данные (один раз)
uv run python scripts/01_download.py
uv run python scripts/02_split.py --force          # пересоздать сплиты
uv run python scripts/04_embeddings.py             # фичи

# Обучение одной модели
uv run python scripts/03_als.py --n-trials 20 --feedback-type social
uv run python scripts/06_content_knn.py --n-trials 12
uv run python scripts/07_boosting.py --use-content --n-trials 15

# Отчёт
uv run python scripts/08_report.py
```

## Метрики и графики

`results/metrics.json` — все результаты.

`scripts/08_report.py` строит:
- `comparison.png` — сравнение моделей по NDCG/Precision/Recall
- `optuna_convergence.png` — сходимость Optuna по всем моделям на одном графике
- `metric_heatmap.png` — тепловая карта модель × метрика
- `ndcg_vs_recall.png` — scatter: NDCG vs Recall

## Структура

```
src/
  data.py       # загрузка данных, feedback types, make_eval_dict
  utils.py      # метрики, evaluate_model_factors, save_metrics
  models.py     # LightFM helpers, build_user_content_profiles
  embeddings.py # построение feature-матриц

scripts/
  01_download.py
  02_split.py           --force для регенерации
  03_als.py / 03_bpr.py
  04_embeddings.py
  05_lightfm_*.py       (5 вариантов)
  06_content_knn.py
  07_boosting.py        [--use-content]
  08_report.py
  run_all.sh
```

## Зависимости

```bash
uv sync
```

Основные: `implicit`, `lightfm`, `lightgbm`, `optuna`, `scipy`, `numpy`, `pandas`, `matplotlib`.
