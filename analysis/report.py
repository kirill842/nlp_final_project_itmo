import sys

from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from corpus.dataset import read

ink, teal, orange = "#192F44", "#00756F", "#B54D19"


def load(path, tag):
    return {
        row["model"]: row
        for row in read(path, ("split", "model"))
        if row["split"] == tag
    }


class Report:
    def __init__(self, path):
        for name, file in [("R", "arial"), ("B", "arialbd")]:
            fm.registerFont(TTFont(name, "C:/Windows/Fonts/" + file + ".ttf"))
        self.canvas = Canvas(path, pagesize=(595, 842))
        self.canvas.setTitle("Распознавание машинного текста на русском языке")
        self.valid = True
        self.y = 0

    def line(self, x, y, s, size=11, font="R", color=ink):
        self.canvas.setFillColor(color)
        self.canvas.setFont(font, size)
        self.canvas.drawString(x, y, s)

    def page(self, n):
        if n > 1:
            if self.y <= 23:
                print(f"Переполнение страницы {n - 1}", file=sys.stderr)
                self.valid = False
            self.canvas.showPage()
        self.line(54, 799, "ИТМО    /    ОБРАБОТКА ЕСТЕСТВЕННОГО ЯЗЫКА", 9, "B", teal)
        self.line(495, 799, f"{n}   /   8", 9, "B", teal)
        self.canvas.setStrokeColor(teal)
        self.canvas.line(54, 787, 541, 787)
        self.y = 754

    def paragraph(self, s, size=11, font="R", color=ink):
        for t in simpleSplit(s, font, size, 487):
            self.line(54, self.y, t, size, font, color)
            self.y -= size * 1.41
        self.y -= 7

    def heading(self, s):
        self.paragraph(s, 15, "B", teal)

    def table(self, rows):
        for name, values in [("Метод", ["Acc.", "Bal. acc.", "F1", "AUC"])] + rows:
            bold = name in ("Метод", "Ансамбль")
            if bold:
                self.canvas.setFillColor("#DCF1ED")
                self.canvas.rect(54, self.y - 5, 487, 18, fill=1, stroke=0)
            if isinstance(values, dict):
                values = [
                    f"{float(values[k]):.3f}"
                    for k in ("accuracy", "balanced", "f1", "auc")
                ]
            for x, s in zip([62, 252, 320, 405, 477], [name, *values]):
                self.line(x, self.y, s, 10, "B" if bold else "R")
            self.y -= 19
        self.y -= 11

    def dot(self, x, z, color, r=3):
        self.canvas.setFillColor(color)
        self.canvas.circle(x, z, r, fill=1, stroke=0)

    def stroke(self, x, z, a, b, color="#CEDAE1", width=0.6):
        self.canvas.setStrokeColor(color)
        self.canvas.setLineWidth(width)
        self.canvas.line(x, z, a, b)

    def link(self, label, url):
        text = f"{label}   {url}"
        self.canvas.linkURL(
            url, (54, self.y - 3, 54 + fm.stringWidth(text, "B", 9), self.y + 10)
        )
        self.paragraph(text, 9, "B", teal)

    def team(self):
        self.heading("1.1   Распределение работы в команде")
        members = read("team.csv", ("participant", "name", "group"))
        if [row["participant"] for row in members] != ["1", "2", "3", "4"]:
            print(
                "team.csv должен содержать участников с номерами от 1 до 4",
                file=sys.stderr,
            )
            self.valid = False
            return
        tasks = [
            (
                "Данные",
                "Отбор исходников RuATD, генерация ответов Llama и Qwen, проверка пересечений и отбор 146 троек.",
            ),
            (
                "Классические модели",
                "Обучение TF-IDF по словам и символам, расчёт признаков стиля, сравнение базовых детекторов.",
            ),
            (
                "Нейросети",
                "Дообучение ruBERT-tiny2, получение прогнозов, сравнение двух режимов Llama на 438 текстах.",
            ),
            (
                "Ансамбль и оценка",
                "Объединение прогнозов, кросс-валидация по исходникам, расчёт интервалов, графики и итоговый отчёт.",
            ),
        ]
        for member, (role, task) in zip(members, tasks):
            self.line(54, self.y, f"{member['participant']}   {role}", 10, "B", teal)
            self.line(199, self.y, "ФИО", 8)
            self.line(462, self.y, "Группа", 8)
            for field, x, width in [("name", 224, 228), ("group", 496, 45)]:
                value = member[field].strip()
                if value:
                    size = min(9, width / fm.stringWidth(value, "R", 1))
                    self.line(x, self.y, value, size)
                else:
                    self.stroke(x, self.y - 2, x + width, self.y - 2, ink)
            self.y -= 14
            self.paragraph(task, 9)
        self.y -= 4

    def introduction(self):
        self.page(1)
        self.paragraph("Распознавание машинного текста на русском языке", 18, "B")
        self.paragraph("Перенос детектора с RuATD на перефразы и продолжения", 13)
        self.heading("Аннотация")
        self.paragraph(
            "Мы обучили детекторы на RuATD и проверили их на 146 тройках текстов. Каждая тройка состоит из человеческого оригинала и ответов Llama и Qwen. На новых генераторах лучшая сбалансированная точность составила 58,0%. В кросс-валидации на знакомых генераторах ансамбль получил 61,6%, но ошибся на половине оригиналов."
        )
        self.link("Код проекта", "https://github.com/kirill842/nlp_final_project_itmo")
        self.heading("1   Введение")
        self.paragraph(
            "На валидации RuATD смесь трёх моделей верно классифицировала почти три четверти текстов. Сохранится ли это качество, если заменить машинные тексты ответами двух других моделей?"
        )
        self.paragraph(
            "Мы дали Llama и Qwen одинаковые задания. Это позволило сравнить ошибки на одном и том же исходном материале. При разбиении каждый оригинал и оба ответа оставались вместе."
        )
        self.team()
        self.heading("2   Предыдущие работы (Related Work)")
        self.paragraph(
            "Shamardina и соавт. [1, табл. 5] сравнили методы бинарной классификации на тесте RuATD. Логистическая регрессия после сжатия 50 000 признаков TF-IDF до 5 000 компонент методом SVD получила accuracy 0,6422. Дообучение BERT дало 0,7967, а команда MSU достигла 0,8300. Среди лидеров авторы отмечают mDeBERTa и русские версии RoBERTa. Мы сохраняем разреженные признаки и отдельно проверяем перенос моделей без адаптации к целевым генераторам."
        )
        self.paragraph(
            "Mitchell и соавт. [2] предложили DetectGPT. Метод сравнивает логарифм вероятности исходного текста и его случайных вариантов. На новостях GPT-NeoX-20B ROC-AUC вырос с 0,81 у лучшего базового метода без обучения до 0,95. Для такого анализа нужен доступ к вероятностям токенов. Для Groq доступны только тексты и метаданные, поэтому мы используем признаки самих строк."
        )

    def related_work(self):
        self.page(2)
        self.heading("2.1   Что меняется при смене генератора")
        self.paragraph(
            "Dugan и соавт. [3] проверили 12 детекторов на RAID, где представлены 11 генераторов и восемь доменов. Авторы обнаружили уязвимость к смене генератора и параметров декодирования. Мы фиксируем настройки для двух моделей и сравниваем их на одних русскоязычных исходных фрагментах.",
            10,
        )

        self.paragraph(
            "В многоязычном исследовании M4 Wang и соавт. [6] показали характерную ошибку переноса. Когда на этапе проверки меняется предметная область или модель-генератор, детекторы чаще принимают машинный текст за человеческий. Поэтому одной доли верных ответов недостаточно. В разделе 6 мы отдельно считаем, сколько генераций пропущено и сколько людей получили ошибочную машинную метку."
        )
        self.paragraph(
            "Li и соавт. [7] в MAGE варьировали как источник человеческих текстов, так и генератор. В одном из сценариев лучший детектор распознал 86,54% текстов новой модели из незнакомой области. Это доля найденных генераций. Сравнивать её напрямую с нашей сбалансированной точностью нельзя, поскольку последняя учитывает и правильные ответы на человеческих текстах."
        )
        self.paragraph(
            "В отличие от M4 и MAGE, мы ограничиваемся русским языком и даём двум генераторам одинаковые исходники. Это позволяет сравнивать их на одних темах. Однако валидация RuATD и локальный тест различаются также по длине текстов и правилам отбора, поэтому падение качества между ними нельзя объяснять только сменой модели."
        )
        self.heading("2.2   Детекция без размеченной выборки")
        self.paragraph(
            "Bao и соавт. [8] в Fast-DetectGPT заменили создание изменённых копий текста выборкой альтернативных токенов в том же контексте. Авторы сообщают об ускорении в 340 раз относительно DetectGPT в условиях своего эксперимента. Оба метода используют вероятности токенов. В нашем режиме zero-shot Llama получает инструкцию и выбирает одну из двух меток. Это другой способ детекции без обучения, и он не воспроизводит Fast-DetectGPT."
        )
        self.heading("2.3   Почему перефразы требуют отдельной проверки")
        self.paragraph(
            "Krishna и соавт. [9] применили DIPPER к уже сгенерированным текстам. При фиксированной доле ложных срабатываний 1% доля обнаруженных генераций у DetectGPT снизилась с 70,3% до 4,6%. Sadasivan и соавт. [10] проверили многократное перефразирование на фрагментах примерно по 300 токенов. Чувствительность к переписыванию различалась у нейросетевых детекторов, методов поиска и систем с водяными знаками."
        )
        self.paragraph(
            "В нашем эксперименте исходный текст всегда написан человеком. Модель либо перефразирует его, либо пишет следующее предложение. В обоих случаях для сравнения берём одни и те же 146 человеческих текстов. Для самих заданий исходники разные, поэтому на результат могут влиять и темы текстов."
        )

    def models(self):
        self.page(3)
        self.heading("3   Описание модели")
        self.paragraph(
            "Задача детектора — по одному русскому тексту определить его происхождение. Человеческие тексты обозначаем 0, машинные — 1. Для вероятностных моделей выбираем класс 1 при оценке от 0,5. Идентификаторы и названия генераторов в признаки не входят."
        )
        self.heading("3.1   Детекторы на RuATD")
        self.paragraph(
            "Модель по словам учитывает отдельные слова и соседние пары. Символьная выделяет фрагменты длиной три и четыре символа, включая пробелы и пунктуацию. Это позволяет учитывать части слов при изменении окончаний. Для каждой модели обучаем отдельный словарь TF-IDF на train и логистическую регрессию."
        )
        self.paragraph(
            "Частота t > 0 преобразуется в 1 + ln t. Обратная частота документа равна 1 + ln((N + 1)/(df + 1)), где N — размер train, df — число документов с признаком. Используем нижний регистр, L2-нормировку, до 80 000 признаков и минимум пять документов на признак. У регрессии C = 4, решатель liblinear."
        )
        self.paragraph(
            "Для контекстной модели берём ruBERT-tiny2 [5] со слоем бинарной классификации. Дообучаем все веса одну эпоху на RTX 3070 Ti. Для AdamW задали скорость обучения 0,00003 и затухание весов 0,01. Размер пакета 64, предел 96 токенов, ограничение нормы градиента 1, смешанная точность BF16. Модель видит только начало длинных текстов."
        )
        self.heading("3.2   Как объединяются прогнозы")
        self.paragraph(
            "Mean усредняет две вероятности TF-IDF. Blend присваивает половину веса RuBERT и по четверти каждой линейной модели. В обоих случаях веса заданы заранее."
        )
        self.paragraph(
            "Для адаптации обучаем логистическую регрессию на стандартизованных признаках с C = 0,1 и весами, обратно пропорциональными частотам классов. Stack использует три исходные вероятности. Style использует девять характеристик текста. Hybrid объединяет оба набора признаков."
        )
        self.paragraph(
            "Признаки стиля включают логарифм длины с добавлением единицы, долю уникальных слов, среднюю длину слова, доли заглавных букв и цифр, частоты запятых, знаков конца предложения и прочих выбранных знаков на слово, а также наличие точки в конце."
        )
        self.heading("3.3   Ансамбль для известных генераторов")
        self.paragraph(
            "Внутри каждого обучающего блока заново строим две локальные модели TF-IDF и вариант Hybrid, обозначенный Fusion. Итоговый балл равен 0,50 × Fusion + 0,25 × слова + 0,25 × символы. Локальные модели могут выучить характерные фразы генераторов, а Fusion использует знания, полученные на RuATD."
        )

    def data(self):
        self.page(4)
        self.heading("4   Данные и контроль пересечений")
        self.paragraph(
            "RuATD [1, 4] объединяет человеческие тексты и результаты генерации, перевода, перефразирования и суммаризации. В бинарной версии указаны только H и M. Из 129 066 обучающих строк удалили восемь совпадений с val и Groq после приведения регистра и нормализации пробелов. Осталось 64 528 человеческих и 64 530 машинных примеров. В val входят 10 756 и 10 755 соответственно."
        )
        self.paragraph(
            "GroqCloud. Среди 225 записей обнаружено 26 пустых ответов (9 перефразов и 17 продолжений). После их исключения осталось 75 человеческих текстов из val, 66 перефразов и 58 продолжений. Обозначение groq_a не раскрывает модель. Для Stack, Style и Hybrid это обучающие данные. Для замороженных моделей это внешняя проверка."
        )
        self.link("RuATD", "https://www.kaggle.com/competitions/ruatd-2022-bi/data")
        self.paragraph(
            "Для воспроизведения нужны train.csv и val.csv из бинарной задачи RuATD в каталоге data/. Дополнительные выборки проекта — datasets/ood_set.csv и datasets/local.csv.",
            10,
        )
        self.heading("4.1   Сбор парного набора")
        self.paragraph(
            "Из человеческой части val случайно выбрали 150 уникальных текстов длиной 55–145 символов с точкой в конце. Исключали совпадения с train, записи с http, символом @ или шестью цифрами подряд. Начальное значение генератора случайных чисел — 123. Половину исходников использовали для перефразирования, половину — для продолжения."
        )
        self.paragraph(
            "Каждый исходник передали двум локальным моделям через Ollama — Llama 3.2 1B и Qwen3 4B в формате Q4_K_M. Задания требовали сохранить смысл при перефразировании или написать следующее предложение без повтора. Температура 0,7, контекст 1 024, максимум 96 новых токенов. Для Qwen отключили рассуждения в шаблоне запроса. К seed 123 прибавляли номер исходника и номер попытки, оба с нуля."
        )
        self.paragraph(
            "Допускали до четырёх попыток. Ответ должен содержать хотя бы 12 русских букв и отличаться от исходников в списке проверки. Метка задана происхождением. Качество выполнения задания вручную не размечалось."
        )
        self.heading("4.2   Отбор для оценки")
        self.paragraph(
            "Из 150 исходников два остались без ответа Qwen. В первой версии отбора мы приняли номера строк Groq за Id из RuATD. После сверки исключили ещё две тройки. В оценку вошли 146 полных троек без совпадений с train и Groq. Сейчас код исключает пересечения до отбора. Для повторения эксперимента используем сохранённый local.csv."
        )
        self.paragraph(
            "В тесте 146 человеческих текстов, 144 перефраза и 148 продолжений. На каждого генератора приходится 146 ответов. Поскольку человеческие тексты входят в val, объединять результаты val и нового теста в одну независимую оценку нельзя."
        )
        self.paragraph("Пример запроса для продолжения", 11, "B", teal)
        self.paragraph(
            "«Напиши одно следующее предложение, не повторяя исходный текст. Верни только результат на русском языке без пояснений».",
            11,
        )

    def experiments(self):
        self.page(5)
        self.heading("5   Эксперименты")
        self.paragraph(
            "5.1   Метрики. Основная метрика — сбалансированная точность (Bal. acc.), среднее долей верных решений по каждому классу. Всегда отвечая «машина», можно получить accuracy 0,667 и F1 0,800 на локальном тесте, но Bal. acc. будет 0,500. F1 рассчитана для машинного класса. ROC-AUC оценивает ранжирование без выбора порога."
        )
        self.paragraph(
            "5.2   Протокол. Для переноса используем один запуск с seed 42 без обучения на локальных ответах. Для кросс-валидации один раз делим 146 исходников на пять частей (seed 42). Все три текста каждого исходника попадают в одну часть. Каждый из 438 текстов оцениваем один раз."
        )
        self.paragraph(
            "5.3   Базовые методы. Llama 3.2 1B определяла происхождение текста без примеров (zero-shot) и с четырьмя примерами из Groq (few-shot). В подсказке были два текста каждого класса. При температуре 0 модель выбирала между 0 и 1. Для сравнения по ROC-AUC используем только детекторы с непрерывной оценкой."
        )
        self.heading("6   Результаты")
        self.paragraph(
            "На val RuATD accuracy выросла с 0,709 у Mean до 0,736 у RuBERT и 0,745 у Blend. На 199 непустых примерах Groq у Blend accuracy равна 0,578. Официальный тест RuATD не использовался. Эти числа нельзя напрямую сопоставлять с лидербордом."
        )
        self.paragraph(
            "Таблица 1. Перенос на новые генераторы, 438 текстов.", 10, "B", teal
        )
        local = load("results/comparison.csv", "local")
        llm = load("results/llm_metrics.csv", "local")
        self.table(
            [
                (label, local[k])
                for k, label in zip(
                    [
                        "word",
                        "char",
                        "mean",
                        "bert",
                        "blend",
                        "style",
                        "hybrid",
                        "stack",
                    ],
                    [
                        "Слова",
                        "Символы",
                        "Mean",
                        "RuBERT-tiny2",
                        "Blend",
                        "Style",
                        "Hybrid",
                        "Stack",
                    ],
                )
            ]
            + [
                (
                    "Llama • " + k + "-shot",
                    [f"{float(r[t]):.3f}" for t in ("accuracy", "balanced", "f1")]
                    + ["—"],
                )
                for k, r in llm.items()
            ]
        )
        self.paragraph(
            "В обоих режимах Llama всегда выбирала «человек». Это результат конкретного запроса с ограничением формата, он не характеризует все способы применения Llama.",
            10,
        )
        self.paragraph(
            "RuBERT, Blend и Stack получили по 0,580 Bal. acc. При этом Stack распознал 103 ответа Qwen и 92 ответа Llama, ошибочно пометив 74 человеческих текста. Для Stack ROC-AUC на продолжениях выше, чем на перефразах (0,676 против 0,571). При каждом сравнении контроль составили все 146 человеческих текстов."
        )
        self.paragraph(
            "Добавление стилевых признаков к Stack снизило Bal. acc. на 2,4 п. п. Интервал разности Hybrid − Stack от −6,3 до +1,4 п. п. включает ноль. Убедительного преимущества стилевых признаков при смене генератора нет."
        )

    def results(self):
        self.page(6)
        self.heading("6.1   Обучение на известных генераторах")
        self.paragraph(
            "В каждом разбиении заново строим словари из слов и символьных фрагментов, которые встречаются хотя бы в двух обучающих документах. Используем обычные частоты и балансировку классов (C = 4). Prior получает три оценки моделей RuATD. Для сравнения берём только длину текста, затем добавляем признак точки в конце."
        )
        self.paragraph(
            "Таблица 2. Групповая кросс-валидация, пять разбиений.", 10, "B", teal
        )
        cv = load("results/cv.csv", "all")
        self.table(
            [
                (label, cv[k])
                for k, label in zip(
                    [
                        "length",
                        "format",
                        "style",
                        "word",
                        "char",
                        "prior",
                        "fusion",
                        "ensemble",
                    ],
                    [
                        "Длина",
                        "Длина и точка",
                        "Стиль",
                        "Слова",
                        "Символы",
                        "Prior",
                        "Fusion",
                        "Ансамбль",
                    ],
                )
            ]
        )
        self.paragraph(
            "Ансамбль лидирует по Bal. acc. и ROC-AUC. Символьная модель лучше по accuracy и F1. По ROC-AUC ансамбль опередил её на всех пяти разбиениях, по Bal. acc. — на трёх. Он распознал 109 ответов Llama и 105 ответов Qwen. Из 146 человеческих текстов 73 получили ложную машинную метку."
        )
        self.paragraph(
            "Для оценки неопределённости 5 000 раз выбирали 146 троек с возвращением и пересчитывали метрики на фиксированных прогнозах. Центральный 95%-й интервал для Bal. acc. ансамбля — 58,4–65,1%. Для разницы с символьной моделью он составляет от −1,9 до +6,5 п. п. Вариативность повторного обучения здесь не учитывается."
        )

    def fold_chart(self):
        self.paragraph("Рис. 1. ROC-AUC по отложенным частям выборки", 11, "B", teal)
        self.line(343, self.y + 22, "●  Символы", 9, "B", orange)
        self.line(440, self.y + 22, "●  Ансамбль", 9, "B", teal)
        top = self.y - 5

        def axis(v):
            return 174 + (v - 0.5) * 1080

        for tick in range(50, 81, 5):
            x = axis(tick / 100)
            self.stroke(x, top + 5, x, top - 96)
            self.line(x - 9, top - 110, f"{tick / 100:.2f}", 9)
        for i in range(5):
            fold = load("results/cv.csv", str(i + 1))
            a, b = [axis(float(fold[k]["auc"])) for k in ["char", "ensemble"]]
            z = top - 5 - i * 21
            self.line(55, z - 3, "Часть " + str(i + 1), 10)
            self.stroke(a, z, b, z, ink, 1)
            self.dot(a, z, orange, 3.5)
            self.dot(b, z, teal, 3.5)
        self.y = top - 133
        self.paragraph(
            "Меньше всего модели различаются в четвёртой части. Разбиения используют пересекающиеся обучающие данные, поэтому пять побед не эквивалентны пяти независимым экспериментам.",
            10,
        )

        self.paragraph(
            "Ансамбль обнаружил 94 из 144 перефразов (65,3%) и 120 из 148 продолжений (81,1%). В обоих случаях порог равен 0,5. Задания получили разные исходники, поэтому разницу нельзя объяснить только типом задания.",
            10,
        )

    def roc_chart(self):
        cv = load("results/cv.csv", "all")
        self.page(7)
        self.heading("6.2   Как порог влияет на ошибки")
        self.paragraph(
            "Рис. 2. ROC-кривые по 438 отложенным прогнозам кросс-валидации",
            11,
            "B",
            teal,
        )
        rows = read("results/cv_scores.csv")
        truth = [int(r["target"]) for r in rows]
        left, base, side = (91, self.y - 214, 208)
        for j in range(5):
            d = j * side / 4
            self.stroke(left + d, base, left + d, base + side)
            self.stroke(left, base + d, left + side, base + d)
            self.line(left + d - 7, base - 14, str(25 * j), 9)
            self.line(left - 23, base + d - 3, str(25 * j), 9)
        self.stroke(left, base, left + side, base + side, "#8496A3", 1)
        self.line(left, base - 29, "Ложные срабатывания, %", 9, "B")
        self.canvas.saveState()
        self.canvas.translate(58, base + 23)
        self.canvas.rotate(90)
        self.line(0, 0, "Обнаруженные генерации, %", 9, "B")
        self.canvas.restoreState()
        for j, (k, name, color) in enumerate(
            [
                ("char", "Символы", orange),
                ("fusion", "Fusion", "#6067A4"),
                ("ensemble", "Ансамбль", teal),
            ]
        ):
            scores = [float(r[k]) for r in rows]
            auc = roc_auc_score(truth, scores)
            if abs(auc - float(cv[k]["auc"])) >= 6e-06:
                print(f"ROC-AUC не совпадает для {k}", file=sys.stderr)
                self.valid = False
            xs, ys, _ = roc_curve(truth, scores)
            path = self.canvas.beginPath()
            path.moveTo(left, base)
            for x, z in zip(xs, ys):
                path.lineTo(left + side * x, base + side * z)
            self.canvas.setLineWidth(1.35)
            self.canvas.setStrokeColor(color)
            self.canvas.drawPath(path)
            z = base + side - 19 - j * 21
            self.stroke(322, z, 340, z, color, 2)
            self.line(348, z - 3, name, 10, "B", color)
            self.line(485, z - 3, f"{auc:.3f}", 10, "B", color)
        predicted = [float(row["ensemble"]) >= 0.5 for row in rows]
        tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
        false_alarm = fp / (tn + fp)
        recall = tp / (tp + fn)
        self.dot(left + side * false_alarm, base + side * recall, ink, 4)
        self.line(322, base + 125, "Точка на кривой ансамбля", 10, "B")
        for j, t in enumerate(
            [
                "При пороге 0,5 детектор находит",
                f"{recall:.1%} генераций, но ошибается".replace(".", ","),
                f"на {false_alarm:.0%} человеческих текстов.",
                "",
                "Диагональ соответствует",
                "случайному ранжированию.",
            ]
        ):
            self.line(322, base + 106 - j * 15, t, 10)
        self.y = base - 63

    def interval_chart(self):
        cv = load("results/cv.csv", "all")
        self.heading("6.3   Насколько устойчиво преимущество")
        self.paragraph(
            "Рис. 3. Разница сбалансированной точности в процентных пунктах",
            11,
            "B",
            teal,
        )
        self.paragraph(
            "Из оценки ансамбля вычтена оценка каждого конкурента. Отрезки показывают 95%-е интервалы парного бутстрэпа по исходным текстам.",
            10,
        )
        ci = {r["model"]: r for r in read("results/cv_intervals.csv")}
        top = self.y - 9
        for v in range(-4, 15, 2):
            x = 235 + v * 17
            self.stroke(x, top + 8, x, top - 145, ink if v == 0 else "#CEDAE1")
            self.line(x - 5, top - 160, str(v), 9)
        for j, (k, name) in enumerate(
            [
                ("fusion", "Fusion"),
                ("char", "Символы"),
                ("prior", "Prior"),
                ("style", "Стиль"),
                ("format", "Длина и точка"),
                ("length", "Длина"),
                ("word", "Слова"),
            ]
        ):
            z = top - 5 - 22 * j
            low, high = [
                float(ci[k]["ensemble_minus_model_" + suffix]) * 100
                for suffix in ("low", "high")
            ]
            delta = (float(cv["ensemble"]["balanced"]) - float(cv[k]["balanced"])) * 100
            color = teal if low > 0 else ink
            self.line(54, z - 3, name, 10)
            self.stroke(235 + 17 * low, z, 235 + 17 * high, z, color, 1.8)
            self.dot(235 + 17 * delta, z, color, 3.7)
            self.line(492, z - 3, f"{delta:+.1f}", 10, "B", color)
        self.y = top - 188
        self.paragraph(
            "У Fusion, символьной модели и Prior интервалы пересекают ноль. Наблюдаемое преимущество ансамбля над этими тремя методами остаётся неопределённым. Сравнения разведочные, без поправки на множественную проверку гипотез.",
            10,
        )

    def conclusion(self):
        self.page(8)
        self.heading("6.4   Ошибки внутри одной тройки")
        self.paragraph(
            "Только в 24 из 146 троек ансамбль правильно определил происхождение всех трёх текстов. В 66 тройках он счёл машинными и оригинал, и оба ответа. В 21 тройке все тексты получили метку «человек». Рассмотрим пример из пятого разбиения (Id 61860).",
            10,
        )
        self.paragraph(
            "Оригинал  ·  0,668     «По итогам 2013-2014 учебного года качество знаний учащихся составило 42,5%.»",
            10,
        )
        self.paragraph("Llama  ·  0,774     «Окончательная дата - 31.07.1970»", 10)
        self.paragraph(
            "Qwen  ·  0,742     «Качество знаний учащихся в 2014 году увеличилось на 1,2%.»",
            10,
        )
        self.paragraph(
            "Ансамбль поставил оригиналу самую низкую оценку в тройке. Но даже она выше порога 0,5. Поэтому модель правильно упорядочила тексты по вероятности машинного происхождения и всё же ошиблась на оригинале.",
            10,
        )
        self.heading("7   Заключение")
        self.paragraph(
            "При переносе RuBERT, Blend и Stack получили по 58,0% сбалансированной точности. В кросс-валидации на знакомых генераторах ансамбль получил 61,6%. При этом изменились и обучающие данные, и состав модели, поэтому разницу нельзя приписать только адаптации.",
            10,
        )
        self.paragraph(
            "Для проверки учебных работ особенно важны 73 ложных срабатывания на 146 оригиналах. Порог стоит подобрать на отдельной выборке, а затем проверить на новых авторах с учётом длины текстов и пунктуации.",
            10,
        )
        self.heading("Литература")
        self.paragraph(
            "[1] Shamardina T. et al. Findings of the RuATD Shared Task 2022 on Artificial Text Detection in Russian. Dialogue, 2022. https://arxiv.org/abs/2206.01583",
            9,
        )
        self.paragraph(
            "[2] Mitchell E. et al. DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature. ICML, 2023. https://arxiv.org/abs/2301.11305",
            9,
        )
        self.paragraph(
            "[3] Dugan L. et al. RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors. 2024. https://arxiv.org/abs/2405.07940",
            9,
        )
        self.paragraph(
            "[4] RuATD. Данные и базовые решения. https://github.com/dialogue-evaluation/RuATD",
            9,
        )
        self.paragraph(
            "[5] ruBERT-tiny2. Карточка модели. https://huggingface.co/cointegrated/rubert-tiny2",
            9,
        )
        self.paragraph(
            "[6] Wang Y. et al. M4: Multi-generator, Multi-domain, and Multi-lingual Black-Box Machine-Generated Text Detection. https://arxiv.org/abs/2305.14902",
            9,
        )
        self.paragraph(
            "[7] Li Y. et al. MAGE: Machine-generated Text Detection in the Wild. https://arxiv.org/abs/2305.13242",
            9,
        )
        self.paragraph(
            "[8] Bao G. et al. Fast-DetectGPT: Efficient Zero-Shot Detection of Machine-Generated Text via Conditional Probability Curvature. ICLR, 2024. https://arxiv.org/abs/2310.05130",
            9,
        )
        self.paragraph(
            "[9] Krishna K. et al. Paraphrasing evades detectors of AI-generated text, but retrieval is an effective defense. https://arxiv.org/abs/2303.13408",
            9,
        )
        self.paragraph(
            "[10] Sadasivan V. S. et al. Can AI-Generated Text be Reliably Detected? https://arxiv.org/abs/2303.11156",
            9,
        )
        self.heading("Код и данные")
        self.link("Репозиторий", "https://github.com/kirill842/nlp_final_project_itmo")
        self.paragraph(
            "Таблицы для графиков находятся в каталоге results/. Для рисунка 1 использован cv.csv, для рисунка 2 — cv_scores.csv, для рисунка 3 — cv.csv и cv_intervals.csv. Команда python -m analysis.report пересобирает отчёт без обучения моделей.",
            10,
        )

    def save(self):
        self.introduction()
        self.related_work()
        self.models()
        self.data()
        self.experiments()
        self.results()
        self.fold_chart()
        self.roc_chart()
        self.interval_chart()
        self.conclusion()
        if self.y <= 20:
            print("Переполнение последней страницы", file=sys.stderr)
            self.valid = False
        if self.valid:
            self.canvas.save()


if __name__ == "__main__":
    Report("report.pdf").save()
