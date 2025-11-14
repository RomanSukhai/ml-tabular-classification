# Titanic Survival Prediction (Tabular ML Classification)

Цей проєкт реалізує повний ML-пайплайн для класифікації табличних даних на прикладі класичного
датасету Titanic. Мета — передбачити, чи вижив пасажир (`Survived`), використовуючи демографічні та
квиткові ознаки.

## Цілі проєкту

- Провести EDA (аналіз даних)
- Побудувати sklearn-пайплайн із препроцесингом (імп’ютація, масштабування, OneHot)
- Порівняти кілька моделей (LogReg, RandomForest)
- Виконати базовий GridSearch
- Зробити висновки на основі метрик

---

## Структура репозиторію

```
.
├── data/                           
├── notebooks/
│   └── 01_eda_and_models.ipynb     
├── src/                            
├── requirements.txt
└── README.md
```

---

## EDA — основні висновки

- Таргет трохи незбалансований (61% / 39%)
- Найсильніші фічі: `Sex`, `Pclass`, `Fare`
- `Age` має багато пропусків → імп'ютація median
- `Cabin` майже повністю пропущений → не використовується
- `Embarked` має кілька пропусків → most_frequent
- Для покращення моделей потрібен feature engineering (Title, FamilySize)

---

## Моделі та результати

Для всіх моделей використовувався однаковий пайплайн препроцесингу:

- імп’ютація числових ознак (median)
- масштабування числових ознак (StandardScaler)
- імп’ютація категорій (most_frequent)
- OneHotEncoding для категоріальних фіч
- train/test split 80/20

### Порівняння моделей

| Model                      | Accuracy | F1     |
|---------------------------|----------|--------|
| Logistic Regression        | **0.8268** | **0.7634** |
| RandomForest (default)     | 0.8156   | 0.7273 |
| RandomForest (GridSearch)  | 0.8101   | 0.7167 |

### Висновки по моделях

- **Логістична регресія показала найкращий результат** — це очікувано для Titanic.
- RandomForest працює гірше без feature engineering.
- GridSearch не покращив метрики через малий обсяг даних та нестабільність CV.
- Поліпшення можливе через створення нових ознак (`Title`, `FamilySize`, `IsAlone`).

---

## Як запустити

### 1. Встановити залежності
```bash
pip install -r requirements.txt
```

### 2. Запустити ноутбук
```bash
jupyter notebook notebooks/01_eda_and_models.ipynb
```

---

## Подальші покращення

- Feature engineering (Title, FamilySize, Deck, IsAlone)
- Спробувати бустинги: XGBoost, CatBoost, LightGBM
- Балансування класів (SMOTE / class_weight)
- SHAP для інтерпретованості моделі

---


