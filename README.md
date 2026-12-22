# Распознавание машинного текста на русском языке

[Отчёт](report.pdf) · [Перенос между генераторами](results/comparison.csv) · [Кросс-валидация](results/cv.csv)

## Участник 4. Ансамбль и оценка

На 438 текстах из 146 групп ансамбль получил 0,616 сбалансированной точности и 0,689 ROC-AUC в групповой кросс-валидации. [Парный интервал](results/cv_intervals.csv) разницы с символьной моделью включает ноль. В отдельном эксперименте с переносом на новые генераторы лучшая сбалансированная точность составила 0,580.

- `analysis/evaluation.py` считает метрики и доверительные интервалы по исходным текстам.
- `analysis/compare.py` обучает комбинации детекторов на Groq и проверяет перенос на Qwen и Llama.
- `analysis/cv.py` строит прогнозы на пяти отложенных частях. Исходный текст и обе генерации попадают в одну часть.
- `analysis/check.py` проверяет состав групп, прогнозы и сводные таблицы.
- `analysis/report.py` собирает PDF с графиками. ФИО и группы заполняются в [team.csv](team.csv).

## Зависимости от других частей проекта

Готовый PDF и шесть таблиц в `results/` можно открыть сразу. Для полного запуска из корня проекта нужны следующие материалы команды.

| Часть | Необходимые файлы |
|---|---|
| Данные | `corpus/`, `datasets/local.csv`, `datasets/ood_set.csv`, локальные `data/train.csv` и `data/val.csv` RuATD |
| Классические модели | `classical/`, в `results/` файлы `predictions.csv` и `metrics.csv` |
| Нейросети | В `results/` файлы `bert.csv`, `llm.csv` и `llm_metrics.csv` |

Для пересчёта по сохранённым прогнозам нужны Python 3.13, NumPy, scikit-learn и joblib. Для PDF нужны ReportLab и шрифты Arial в Windows. Команды перезаписывают результаты соответствующего этапа.

~~~powershell
python -m analysis.compare data --cached
python -m analysis.cv data
python -m analysis.check
python -m analysis.report
~~~

Для запуска без `--cached` дополнительно нужны `word.joblib`, `char.joblib` и `results/local_bert.csv`.
