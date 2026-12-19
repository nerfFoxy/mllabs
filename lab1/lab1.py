from pathlib import Path
import os
import pandas as pd

os.chdir(Path(__file__).resolve().parent)


pd.set_option("display.precision", 2)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# Чтение данных
data = pd.read_csv(r'titanic_train.csv', index_col='PassengerId')

print(data.head(5))

print(data.describe())

# Embarked = C
# заплатили > 200 за билет
print(data[(data['Embarked'] == 'C') & (data.Fare > 200)].head())
print(data[(data['Embarked'] == 'C') &
           (data['Fare'] > 200)].sort_values(by='Fare', ascending=False).head())


def age_category(age):
    if age < 30:
        return 1
    elif age < 55:
        return 2
    elif age >= 55:
        return 3


age_categories = [age_category(age) for age in data.Age]
data['Age_category'] = age_categories

data['Age_category'] = data['Age'].apply(age_category)


# 1) Сколько мужчин/женщин было на борту
print('\nВопрос 1')
print(data['Sex'].value_counts())


# 2) Распределение Pclass, отдельно для мужчин и женщин. Сколько людей из второго класса
print('\nВопрос 2')
print(data['Pclass'].value_counts().sort_index())
pclass_sex = pd.crosstab(data['Pclass'], data['Sex'])
print(pclass_sex)
print('Всего во 2-м классе:', pclass_sex.loc[2].sum())
print('Мужчин во 2-м классе:', pclass_sex.loc[2, 'male'])


# 3) Медиана и стандартное отклонение Fare, округлить до 2 знаков
print('\nВопрос 3')
print('Медиана Fare:', round(data['Fare'].median(), 2))
print('Стандартное отклонение Fare:', round(data['Fare'].std(), 2))


# 4) Средний возраст выживших выше, чем у погибших?
print('\nВопрос 4')
mean_age = data.groupby('Survived')['Age'].mean()
print(mean_age)
print('Средний возраст выживших выше:', mean_age[1] > mean_age[0])


# 5) Доли выживших среди моложе 30 и старше 60
print('\nВопрос 5')
young_share = data[data['Age'] < 30]['Survived'].mean()
old_share = data[data['Age'] > 60]['Survived'].mean()
print(f'Моложе 30: {young_share:.1%}')
print(f'Старше 60: {old_share:.1%}')
print('Молодые выживали чаще:', young_share > old_share)


# 6) Женщины выживали чаще мужчин? Доли выживших
print('\nВопрос 6')
survival_by_sex = data.groupby('Sex')['Survived'].mean()
print(f"Мужчины: {survival_by_sex['male']:.1%}")
print(f"Женщины: {survival_by_sex['female']:.1%}")
print('Женщины выживали чаще:', survival_by_sex['female'] > survival_by_sex['male'])


# 7) Самое популярное мужское имя
print('\nВопрос 7')
male_names = data[data['Sex'] == 'male']['Name']
first_names = (male_names
               .str.split(', ').str[1]                    # "Mr. Owen Harris"
               .str.split('. ', n=1, regex=False).str[1]  # "Owen Harris"
               .str.split().str[0])                       # "Owen"
print(first_names.value_counts().head())


# 8) Средний возраст мужчин и женщин по Pclass
print('\nВопрос 8')
age_pclass_sex = data.groupby(['Pclass', 'Sex'])['Age'].mean().unstack()
print(age_pclass_sex.round(1))
age_pclass = data.groupby('Pclass')['Age'].mean()
print(age_pclass.round(1))
print('Мужчины 1 класса старше 40:', age_pclass_sex.loc[1, 'male'] > 40)
print('Женщины 1 класса старше 40:', age_pclass_sex.loc[1, 'female'] > 40)
print('Мужчины старше женщин в каждом классе:',
      (age_pclass_sex['male'] > age_pclass_sex['female']).all())
print('1 класс > 2 класс > 3 класс:', age_pclass[1] > age_pclass[2] > age_pclass[3])
