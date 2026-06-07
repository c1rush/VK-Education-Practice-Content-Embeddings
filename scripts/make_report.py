"""
Generate experiment_report.docx — full experimental setup description in Russian.
"""
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


def set_col_width(cell, width_cm):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcW = OxmlElement("w:tcW")
    tcW.set(qn("w:w"), str(int(width_cm * 567)))  # 567 twips per cm
    tcW.set(qn("w:type"), "dxa")
    tcPr.append(tcW)


def shade_cell(cell, fill_hex):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def add_heading(doc, text, level, space_before=12, space_after=6):
    p = doc.add_heading(text, level=level)
    fmt = p.paragraph_format
    fmt.space_before = Pt(space_before)
    fmt.space_after = Pt(space_after)
    return p


def add_paragraph(doc, text="", bold=False, italic=False, size=11, space_after=6):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(0)
    if text:
        run = p.add_run(text)
        run.bold = bold
        run.italic = italic
        run.font.size = Pt(size)
    return p


def add_bullet(doc, text, indent_level=0):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.left_indent = Cm(0.5 + indent_level * 0.5)
    run = p.add_run(text)
    run.font.size = Pt(10.5)
    return p


def add_table(doc, headers, rows, col_widths=None, header_fill="2E75B6"):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"

    # header row
    hdr = table.rows[0]
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.text = h
        cell.paragraphs[0].runs[0].bold = True
        cell.paragraphs[0].runs[0].font.size = Pt(10)
        cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        shade_cell(cell, header_fill)
        if col_widths:
            set_col_width(cell, col_widths[i])

    for row_data in rows:
        row = table.add_row()
        for i, val in enumerate(row_data):
            cell = row.cells[i]
            cell.text = str(val)
            cell.paragraphs[0].runs[0].font.size = Pt(10)
            if col_widths:
                set_col_width(cell, col_widths[i])

    return table


def add_kv_table(doc, items, col1="Параметр", col2="Значение", w1=7, w2=8.5):
    add_table(doc,
              headers=[col1, col2],
              rows=[[k, v] for k, v in items],
              col_widths=[w1, w2])


def main():
    doc = Document()

    # ── Page margins ──────────────────────────────────────────────────────────
    for section in doc.sections:
        section.left_margin   = Cm(2.5)
        section.right_margin  = Cm(2.0)
        section.top_margin    = Cm(2.0)
        section.bottom_margin = Cm(2.0)

    # ── Styles ────────────────────────────────────────────────────────────────
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(11)

    for lvl, sz, color in [
        ("Heading 1", 16, "1F3864"),
        ("Heading 2", 13, "2E75B6"),
        ("Heading 3", 11, "2F5597"),
    ]:
        s = doc.styles[lvl]
        s.font.name = "Arial"
        s.font.size = Pt(sz)
        s.font.bold = True
        s.font.color.rgb = RGBColor(
            int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)
        )

    # ═══════════════════════════════════════════════════════════════════════════
    #  TITLE PAGE
    # ═══════════════════════════════════════════════════════════════════════════
    doc.add_paragraph()
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Описание экспериментального стенда\nдля задачи рекомендации видео")
    run.bold = True
    run.font.size = Pt(20)
    run.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.add_run("Датасет VK-LSVD · Базовые модели · Протокол оценки").font.size = Pt(13)

    doc.add_paragraph()
    date_p = doc.add_paragraph()
    date_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    date_p.add_run("Май 2026").font.size = Pt(11)

    doc.add_page_break()

    # ═══════════════════════════════════════════════════════════════════════════
    #  1. ДАТАСЕТ
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading(doc, "1. Датасет", 1)

    add_paragraph(doc,
        "В качестве основного источника данных используется открытый датасет "
        "VK-LSVD (VK Large-Scale Video Dataset), опубликованный командой ВКонтакте "
        "на платформе HuggingFace: deepvk/VK-LSVD. Датасет содержит обезличенные "
        "журналы взаимодействий пользователей с короткими видеороликами и "
        "сопроводительные метаданные."
    )

    add_heading(doc, "1.1 Состав датасета", 2)
    add_table(doc,
        headers=["Файл / часть", "Описание", "Примерный объём"],
        rows=[
            ["interactions/week_00.parquet", "Взаимодействия за 1 неделю", "~9 ГБ, ≈3 млн строк"],
            ["items_metadata.parquet", "Метаданные видеороликов (author_id, duration)", "380 841 уникальных item"],
            ["users_metadata.parquet", "Демографические данные пользователей (age, gender, geo)", "312 923 уникальных user"],
            ["item_embeddings", "64-мерные эмбеддинги роликов, вычисленные командой ВК", "380 841 × 64 float32"],
        ],
        col_widths=[5.5, 7.5, 4.0],
    )

    add_heading(doc, "1.2 Сигналы взаимодействия", 2)
    add_paragraph(doc,
        "Каждая строка датасета описывает одно взаимодействие пользователя с роликом "
        "и содержит следующие бинарные/числовые сигналы:"
    )
    add_table(doc,
        headers=["Столбец", "Тип", "Описание"],
        rows=[
            ["like", "bool", "Пользователь поставил лайк"],
            ["share", "bool", "Пользователь поделился роликом"],
            ["bookmark", "bool", "Пользователь добавил в закладки"],
            ["timespent", "float32", "Время просмотра в секундах"],
            ["duration", "uint8", "Длительность ролика в секундах (5–180 с, из items_metadata)"],
            ["timespent_ratio", "float32", "timespent / duration, обрезано в [0, 1]"],
            ["timestamp_rank", "int", "Порядковый номер события для пользователя (1 = первое)"],
        ],
        col_widths=[4.0, 2.5, 10.5],
    )

    # ═══════════════════════════════════════════════════════════════════════════
    #  2. СЭМПЛИРОВАНИЕ И ПРЕДОБРАБОТКА
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading(doc, "2. Сэмплирование и предобработка", 1)

    add_heading(doc, "2.1 Загрузка данных", 2)
    add_paragraph(doc,
        "Из файла week_00.parquet выполняется потоковая загрузка первых 2 млн строк "
        "(из ~3 млн) через Hugging Face Datasets (streaming mode). "
        "Широкий фильтр позитивного сигнала (any = любое взаимодействие) оставляет "
        "2 155 106 строк, охватывающих 312 923 пользователей и 380 841 ролик."
    )

    add_heading(doc, "2.2 Субсэмплирование пользователей", 2)
    add_paragraph(doc,
        "Для управляемого масштаба экспериментов случайным образом (seed=42) "
        "отбирается 20 000 пользователей. Оставляются только строки, "
        "где user_id принадлежит этому подмножеству. "
        "Пользователи с менее чем 3 взаимодействиями удаляются, чтобы каждому "
        "пользователю хватало истории и для обучения, и для оценки."
    )
    add_table(doc,
        headers=["Параметр", "Значение"],
        rows=[
            ["Метод субсэмплирования", "случайный выбор без замены (numpy.random, seed=42)"],
            ["Целевой размер", "20 000 пользователей"],
            ["Минимум взаимодействий на пользователя", "3"],
            ["Итоговых пользователей в датасете", "20 000"],
            ["Итоговых уникальных роликов", "определяется обучающей выборкой"],
        ],
        col_widths=[7.0, 10.0],
    )

    # ═══════════════════════════════════════════════════════════════════════════
    #  3. РАЗБИЕНИЕ НА ВЫБОРКИ
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading(doc, "3. Разбиение на обучающую, валидационную и тестовую выборки", 1)

    add_heading(doc, "3.1 Метод разбиения", 2)
    add_paragraph(doc,
        "Применяется temporal leave-last-out (хронологическое): "
        "для каждого пользователя последнее взаимодействие по времени уходит "
        "в тест, предпоследнее — в валидацию, всё остальное — в обучение. "
        "Это имитирует реальный сценарий, где модель обучается на истории "
        "и предсказывает следующий ролик."
    )

    add_heading(doc, "3.2 Размер выборок", 2)
    add_table(doc,
        headers=["Выборка", "Строк", "Пользователей", "Назначение"],
        rows=[
            ["Обучение (train)", "175 216", "20 000", "Обучение модели; для LightFM используется COO-матрица"],
            ["Валидация (val)",  "20 000",  "20 000", "Подбор гиперпараметров в Optuna"],
            ["Тест (test)",      "20 000",  "20 000", "Итоговая оценка качества"],
        ],
        col_widths=[4.0, 2.5, 3.5, 7.0],
    )

    add_heading(doc, "3.3 Охват тестовой аудитории", 2)
    add_paragraph(doc,
        "Тестовые и валидационные словари содержат только пользователей, "
        "у которых последнее / предпоследнее взаимодействие является "
        "позитивным согласно унифицированному определению (см. раздел 4.2). "
        "Таких пользователей ~11 724 (~58,6% от 20 000). "
        "Остальные пользователи не входят в расчёт метрик."
    )

    # ═══════════════════════════════════════════════════════════════════════════
    #  4. ТИПЫ ОБРАТНОЙ СВЯЗИ
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading(doc, "4. Определение позитивного сигнала", 1)

    add_heading(doc, "4.1 Типы обратной связи для обучения", 2)
    add_paragraph(doc,
        "Флаг --feedback-type определяет, какие взаимодействия считаются "
        "позитивными при формировании обучающей матрицы. "
        "Доля каждого типа в обучающей выборке указана в последнем столбце."
    )
    add_table(doc,
        headers=["feedback-type", "Условие", "Доля в train"],
        rows=[
            ["any",          "любое взаимодействие",               "100%"],
            ["social",       "like ∨ share ∨ bookmark",            "~6,7%"],
            ["like",         "like = 1",                           "~5,5%"],
            ["bookmark",     "bookmark = 1",                       "~0,3%"],
            ["share",        "share = 1",                          "~1,4%"],
            ["timespent_70", "timespent / duration > 0,7",         "~60,2%"],
        ],
        col_widths=[3.5, 8.0, 3.0],
    )

    add_heading(doc, "4.2 Унифицированное определение позитивного для оценки", 2)
    add_paragraph(doc,
        "Оценка качества (val и test) использует единое определение, "
        "независимое от выбранного --feedback-type:"
    )
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("positive = like ∨ share ∨ bookmark ∨ (timespent_ratio > 0,7)")
    run.bold = True
    run.font.size = Pt(11)
    p.paragraph_format.space_after = Pt(6)

    add_paragraph(doc,
        "Такое определение охватывает все формы явного и неявного интереса "
        "и обеспечивает сопоставимость результатов разных моделей вне зависимости "
        "от обучающего сигнала."
    )

    # ═══════════════════════════════════════════════════════════════════════════
    #  5. МАТРИЦЫ ПРИЗНАКОВ
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading(doc, "5. Матрицы признаков", 1)

    add_paragraph(doc,
        "Для моделей на основе LightFM и LightGBM строятся разреженные матрицы признаков, "
        "хранящиеся в формате .npz (scipy.sparse.csr_matrix)."
    )
    add_table(doc,
        headers=["Матрица", "Размер", "Содержание"],
        rows=[
            ["features_item_meta.npz",
             "n_items × 1011",
             "1000 наиболее частых авторов (one-hot) + 11 бинов длительности (0–180 с)"],
            ["features_user_meta.npz",
             "n_users × 93",
             "age (10 бинов) + gender (3 категории) + geo (80 регионов)"],
            ["features_vk_emb.npz",
             "n_items × 64",
             "64-мерные эмбеддинги роликов, предоставленные командой ВК (разреженные)"],
            ["features_all.npz",
             "n_items × 1075",
             "Конкатенация item_meta (1011) и vk_emb (64)"],
        ],
        col_widths=[4.5, 3.5, 9.0],
    )

    # ═══════════════════════════════════════════════════════════════════════════
    #  6. МОДЕЛИ
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading(doc, "6. Базовые модели", 1)

    add_paragraph(doc,
        "Реализованы следующие группы моделей. Каждая модель вынесена в отдельный скрипт "
        "(один запуск = одна модель), результаты сохраняются в общий файл results/metrics.json."
    )

    # --- 6.1 ALS
    add_heading(doc, "6.1 ALS — Alternating Least Squares", 2)
    add_paragraph(doc,
        "Коллаборативная фильтрация с чередующимся методом наименьших квадратов "
        "(библиотека implicit). Взаимодействия преобразуются в матрицу доверия: "
        "conf[u,i] = 1 + α × csr[u,i], где α — гиперпараметр. "
        "Скрипт: scripts/03_als.py."
    )
    add_table(doc,
        headers=["Гиперпараметр", "Пространство поиска", "Описание"],
        rows=[
            ["factors",        "[32, 64, 128, 256]",     "Размерность латентного пространства"],
            ["regularization", "[5×10⁻⁴, 2,0] (log)",   "L2-регуляризация"],
            ["iterations",     "[10, 15, 20, 30]",       "Число итераций ALS"],
            ["alpha",          "[5,0, 200,0] (log)",     "Коэффициент доверия"],
        ],
        col_widths=[4.0, 4.5, 8.5],
    )
    add_paragraph(doc,
        "Число испытаний Optuna: 15. Вывод: callback после каждой итерации ALS "
        "(val_ndcg@10, val_prec@10, val_rec@10 на 1000 пользователей).",
        space_after=4
    )

    # --- 6.2 BPR
    add_heading(doc, "6.2 BPR — Bayesian Personalised Ranking", 2)
    add_paragraph(doc,
        "Ранжирующая матричная факторизация с попарными потерями BPR "
        "(implicit.bpr.BayesianPersonalizedRanking). "
        "Скрипт: scripts/03_bpr.py."
    )
    add_table(doc,
        headers=["Гиперпараметр", "Пространство поиска", "Описание"],
        rows=[
            ["factors",        "[32, 64, 128, 256]",       "Размерность латентного пространства"],
            ["learning_rate",  "[5×10⁻⁴, 0,5] (log)",     "Шаг градиентного спуска"],
            ["regularization", "[1×10⁻⁵, 0,2] (log)",     "L2-регуляризация"],
            ["iterations",     "[20, 50, 100, 150]",       "Число эпох SGD"],
        ],
        col_widths=[4.0, 4.5, 8.5],
    )
    add_paragraph(doc,
        "Число испытаний Optuna: 15. Итоговая модель обучается с show_progress=True "
        "(tqdm отображает AUC по итерациям).",
        space_after=4
    )

    # --- 6.3 LightFM
    add_heading(doc, "6.3 LightFM — гибридные модели", 2)
    add_paragraph(doc,
        "LightFM с потерями WARP (Weighted Approximate-Rank Pairwise) "
        "поддерживает гибридный режим: помимо коллаборативных факторов "
        "модель может принимать разреженные матрицы признаков для айтемов и пользователей. "
        "Реализовано 5 вариантов конфигурации признаков:"
    )
    add_table(doc,
        headers=["Скрипт", "item_features", "user_features", "Размер"],
        rows=[
            ["05_lightfm_cf.py",        "identity (n_items×n_items)", "identity (n_users×n_users)", "чистый CF"],
            ["05_lightfm_item_meta.py", "features_item_meta (1011)",  "identity",                  "CF + мета айтемов"],
            ["05_lightfm_user_meta.py", "identity",                   "features_user_meta (93)",   "CF + мета юзеров"],
            ["05_lightfm_vk_emb.py",    "features_vk_emb (64)",       "identity",                  "CF + VK-эмбеддинги"],
            ["05_lightfm_all.py",       "features_all (1075)",        "features_user_meta (93)",   "все признаки"],
        ],
        col_widths=[4.5, 4.5, 4.5, 3.5],
    )
    add_paragraph(doc, "Единые гиперпараметры для всех вариантов LightFM:")
    add_table(doc,
        headers=["Гиперпараметр", "Пространство поиска", "Описание"],
        rows=[
            ["no_components",  "[32, 64, 128]",          "Размерность эмбеддингов"],
            ["item_alpha",     "[1×10⁻⁶, 1×10⁻²] (log)", "L2-регуляризация айтемов"],
            ["user_alpha",     "[1×10⁻⁶, 1×10⁻²] (log)", "L2-регуляризация пользователей"],
            ["epochs",         "[5, 10, 15, 20]",        "Число эпох обучения"],
        ],
        col_widths=[4.0, 5.0, 8.0],
    )
    add_paragraph(doc,
        "Число испытаний Optuna: 12 на вариант. Финальная модель обучается через "
        "fit_partial по одной эпохе с логированием val_ndcg@10 после каждой эпохи.",
        space_after=4
    )

    # --- 6.4 Content KNN
    add_heading(doc, "6.4 Content KNN — профили пользователей на VK-эмбеддингах", 2)
    add_paragraph(doc,
        "Контентная рекомендация без обучения: профиль пользователя вычисляется "
        "как взвешенное среднее 64-мерных VK-эмбеддингов просмотренных роликов. "
        "Рекомендации = ролики с наибольшим сходством с профилем. "
        "Скрипт: scripts/06_content_knn.py."
    )
    add_table(doc,
        headers=["Гиперпараметр", "Варианты", "Описание"],
        rows=[
            ["weighting",  "uniform / recency / timespent",
             "Схема взвешивания истории: равномерное; убывающее по давности; пропорционально timespent_ratio"],
            ["similarity", "cosine / dot",
             "Мера сходства профиля и ролика (cosine = L2-нормировка обеих сторон)"],
            ["n_history",  "5 / 10 / 20 / None (все)",
             "Число последних роликов для построения профиля"],
        ],
        col_widths=[3.5, 5.5, 8.0],
    )
    add_paragraph(doc,
        "Пространство поиска: 3×2×4 = 24 комбинации. Число испытаний Optuna: 12.",
        space_after=4
    )

    # --- 6.5 LightGBM Boosting
    add_heading(doc, "6.5 LightGBM — двухэтапный ранжировщик", 2)
    add_paragraph(doc,
        "Двухэтапная архитектура. Скрипт: scripts/07_boosting.py."
    )

    add_heading(doc, "Этап 1 — Генерация кандидатов (ALS)", 3)
    add_paragraph(doc,
        "Быстрый ALS (64 фактора, 20 итераций, α=40) строит список топ-200 "
        "кандидатов для каждого пользователя из множества топ-50k популярных роликов. "
        "Истинные тестовые ролики гарантированно добавляются в список кандидатов."
    )

    add_heading(doc, "Этап 2 — Переранжирование (LightGBM)", 3)
    add_paragraph(doc, "Бинарный классификатор на парах (пользователь, ролик). Признаки:")
    add_table(doc,
        headers=["Признак", "Описание", "Режим"],
        rows=[
            ["als_dot",        "Скалярное произведение ALS-факторов",       "всегда"],
            ["als_cosine",     "Косинусное сходство ALS-факторов",          "всегда"],
            ["als_u_norm",     "L2-норма вектора пользователя (ALS)",       "всегда"],
            ["als_i_norm",     "L2-норма вектора ролика (ALS)",             "всегда"],
            ["item_pop",       "log(1 + частота ролика в train)",           "всегда"],
            ["item_duration",  "Нормированная длительность [0,1]",          "всегда"],
            ["item_author",    "log(1 + частота автора)",                   "всегда"],
            ["user_age",       "Возраст / 100",                             "всегда"],
            ["user_gender",    "Категориальный (0–1)",                      "всегда"],
            ["user_geo",       "Регион / 200",                              "всегда"],
            ["c_dot",          "Скалярное произведение content-профиля и VK-эмбеддинга", "--use-content"],
            ["c_cosine",       "Косинус между content-профилем и VK-эмбеддингом",       "--use-content"],
            ["cp_norm",        "L2-норма content-профиля пользователя",                 "--use-content"],
            ["iv_norm",        "L2-норма VK-эмбеддинга ролика",                         "--use-content"],
        ],
        col_widths=[3.5, 8.5, 3.5],
    )
    add_paragraph(doc, "\nОбучающие пары формируются следующим образом:")
    for txt in [
        "Позитивные примеры: ролики из train_dict пользователя, присутствующие в top-50k кандидатах (до 60 000)",
        "Негативные примеры: случайная выборка из кандидатов, не являющихся позитивами (соотношение 4:1)",
        "Валидационные пары: аналогично на val_dict (до 10 000 позитивов)",
    ]:
        add_bullet(doc, txt)
    add_paragraph(doc, "\nГиперпараметры LightGBM:")
    add_table(doc,
        headers=["Гиперпараметр", "Пространство поиска", "Описание"],
        rows=[
            ["num_leaves",        "[16, 127] (int)",     "Максимальное число листьев"],
            ["learning_rate",     "[0,01, 0,3] (log)",   "Шаг обучения"],
            ["n_estimators",      "[50, 300] (int)",     "Число деревьев"],
            ["min_child_samples", "[5, 50] (int)",       "Мин. число образцов в листе"],
        ],
        col_widths=[4.0, 4.5, 8.5],
    )
    add_paragraph(doc,
        "Early stopping: 20 раундов (trial) / 30 раундов (финальная модель). "
        "Число испытаний Optuna: 12. "
        "Два варианта: boosting (базовые признаки) и boosting_content (+VK-эмбеддинги).",
        space_after=4
    )

    # ═══════════════════════════════════════════════════════════════════════════
    #  7. МЕТРИКИ
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading(doc, "7. Метрики качества", 1)

    add_paragraph(doc,
        "Все модели оцениваются при k=10 по трём метрикам. "
        "Для каждого пользователя u формируется список топ-k рекомендаций R(u), "
        "и множество релевантных роликов T(u) согласно унифицированному определению (раздел 4.2)."
    )

    add_heading(doc, "7.1 NDCG@k — Normalised Discounted Cumulative Gain", 2)
    p = doc.add_paragraph()
    run = p.add_run(
        "DCG@k = Σᵢ₌₁ᵏ  relᵢ / log₂(i+1)\n"
        "IDCG@k = DCG@k при идеальном ранжировании\n"
        "NDCG@k = DCG@k / IDCG@k"
    )
    run.font.name = "Courier New"
    run.font.size = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    add_paragraph(doc,
        "relᵢ = 1, если i-й рекомендованный ролик входит в T(u), иначе 0. "
        "NDCG@k ∈ [0,1], основная метрика оптимизации в Optuna."
    )

    add_heading(doc, "7.2 Precision@k", 2)
    p = doc.add_paragraph()
    run = p.add_run("Precision@k = |R(u) ∩ T(u)| / k")
    run.font.name = "Courier New"
    run.font.size = Pt(10)

    add_heading(doc, "7.3 Recall@k", 2)
    p = doc.add_paragraph()
    run = p.add_run("Recall@k = |R(u) ∩ T(u)| / |T(u)|")
    run.font.name = "Courier New"
    run.font.size = Pt(10)
    add_paragraph(doc, "Recall@k ограничен 1 если |T(u)| ≤ k.")

    add_heading(doc, "7.4 Усреднение", 2)
    add_paragraph(doc,
        "Все три метрики усредняются по пользователям в тестовом словаре "
        "(mean over users). При итерационной валидации (ALS callback, LightFM epoch) "
        "для скорости используется подвыборка из 1000 пользователей (seed=0)."
    )

    # ═══════════════════════════════════════════════════════════════════════════
    #  8. ОПТИМИЗАЦИЯ ГИПЕРПАРАМЕТРОВ
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading(doc, "8. Оптимизация гиперпараметров", 1)

    add_heading(doc, "8.1 Общий подход", 2)
    add_paragraph(doc,
        "Для каждой модели применяется библиотека Optuna с сэмплером TPE "
        "(Tree-structured Parzen Estimator, seed=42). Оптимизируется val_ndcg@10. "
        "После окончания поиска модель переобучается с лучшими параметрами "
        "на полных обучающих данных."
    )

    add_heading(doc, "8.2 Число испытаний по моделям", 2)
    add_table(doc,
        headers=["Модель", "Испытаний", "Макс. комбинаций"],
        rows=[
            ["ALS",              "15", "непрерывные параметры"],
            ["BPR",              "15", "непрерывные параметры"],
            ["LightFM (×5)",     "12", "непрерывные параметры"],
            ["Content KNN",      "12", "24 (3×2×4 категориальных)"],
            ["LightGBM Boosting","12", "непрерывные параметры"],
        ],
        col_widths=[5.0, 3.0, 8.5],
    )

    add_heading(doc, "8.3 Ведение журнала", 2)
    add_paragraph(doc,
        "После каждого испытания Optuna выводится строка вида: "
        "trial N: {params}  val_ndcg@10=X.XXXX  [best=X.XXXX]. "
        "Вся история испытаний сохраняется в metrics.json в поле optuna_trials. "
        "В финальной модели ALS — callback после каждой итерации с полным "
        "набором метрик; в LightFM — значения val после каждой эпохи."
    )

    # ═══════════════════════════════════════════════════════════════════════════
    #  9. МНОЖЕСТВО КАНДИДАТОВ
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading(doc, "9. Выбор множества кандидатов", 1)

    add_paragraph(doc,
        "Полная матрица оценок размером n_users × n_items была бы вычислительно "
        "дорогой (20 000 × 380 841 ≈ 7,6 млрд операций). "
        "Вместо этого рекомендации ограничиваются подмножеством кандидатов."
    )

    add_heading(doc, "9.1 Формирование топ-50k кандидатов", 2)
    add_paragraph(doc,
        "Из обучающего словаря (train_dict) подсчитывается число уникальных "
        "пользователей, взаимодействовавших с каждым роликом. "
        "Выбираются 50 000 наиболее популярных роликов. "
        "Эта операция реализована в utils.get_popular_items()."
    )

    add_heading(doc, "9.2 Гарантированное попадание тестовых роликов", 2)
    add_paragraph(doc,
        "Во время оценки для каждого пользователя ролики из T(u), "
        "не вошедшие в candidates, добавляются в scoring-список явно. "
        "Это гарантирует, что recall ограничен только ранжировщиком, "
        "а не выбором кандидатов."
    )

    add_heading(doc, "9.3 Применение по моделям", 2)
    add_table(doc,
        headers=["Модель", "Кандидаты при Optuna/eval", "Кандидаты при тестировании"],
        rows=[
            ["ALS, BPR, LightFM, Content KNN",
             "top-50k + true items",
             "top-50k + true items"],
            ["LightGBM (этап 1)",
             "top-200 из ALS (из top-50k)",
             "top-200 из ALS + true items"],
        ],
        col_widths=[5.0, 6.0, 6.0],
    )

    add_paragraph(doc,
        "Исключение из скоринга тренировочных взаимодействий: "
        "train items для данного пользователя получают оценку -∞ перед ранжированием.",
        space_after=4
    )

    # ═══════════════════════════════════════════════════════════════════════════
    #  10. ВОСПРОИЗВОДИМОСТЬ
    # ═══════════════════════════════════════════════════════════════════════════
    add_heading(doc, "10. Воспроизводимость и параметры среды", 1)

    add_table(doc,
        headers=["Параметр", "Значение"],
        rows=[
            ["Фиксированный seed (везде)", "42"],
            ["Seed быстрой оценки (max_users)", "0"],
            ["Python", "3.10+"],
            ["Управление зависимостями", "uv (pyproject.toml)"],
            ["implicit (ALS/BPR)", "0.7.x"],
            ["lightfm", "1.17+"],
            ["lightgbm", "4.x"],
            ["optuna", "3.x (TPE sampler)"],
            ["numpy", "1.24+"],
            ["scipy", "1.11+"],
        ],
        col_widths=[6.0, 11.0],
    )

    add_heading(doc, "Полный пайплайн", 2)
    add_paragraph(doc, "Все модели запускаются в заданном порядке через:")
    p = doc.add_paragraph()
    run = p.add_run(
        "bash scripts/run_all.sh\n"
        "# или с кастомными параметрами:\n"
        "N_TRIALS=20 FEEDBACK=social K=10 bash scripts/run_all.sh"
    )
    run.font.name = "Courier New"
    run.font.size = Pt(9.5)
    p.paragraph_format.space_after = Pt(6)

    add_paragraph(doc,
        "Примерное время выполнения полного пайплайна: ~2 часа на 8-ядерном CPU. "
        "Результаты всех моделей накапливаются в results/metrics.json; "
        "отчёт с графиками генерируется скриптом scripts/08_report.py."
    )

    # ═══════════════════════════════════════════════════════════════════════════
    #  СОХРАНЕНИЕ
    # ═══════════════════════════════════════════════════════════════════════════
    out_path = Path("results/experiment_report.docx")
    out_path.parent.mkdir(exist_ok=True)
    doc.save(str(out_path))
    print(f"Saved: {out_path.resolve()}")


if __name__ == "__main__":
    main()
