# Тестовое задание по распознованию


**Годы разработки:** 2025

## 📌 Задание:

- Реализовать на Python приложение, которое в многопоточном (мультипроцессорном)
режиме захватывает видеопоток с камеры, накладывает фильтры (на выбор) для улучшения качества изображения,
отображает кадры и корректно завершает работу по нажатию клавиши.
---

## 🛠️ Стек технологий

- **Язык:** Python 3.11
- **Библиотеки:**  
  - `numpy`==2.26.6
  - `opencv-python`==4.12.0.88


## Установка
1. Клонируйте репозиторий:

```bash
git clone https://github.com/sergey-danilenko/camera-test.git
```
```bash
cd camera-test
```
2. Создайте виртуальное окружение и активируйте его:
```bash
python -m venv venv
```
##### Для Linux/macOS
```bash
source venv/bin/activate
```
##### Для Windows
```bash
venv\Scripts\activate
```
3. Установите зависимости:
```bash
python -m pip install --upgrade pip
```
```bash
pip install -r requirements.txt
```

## Запуск приложения

1. Запустите приложение:
```bash
python -m main
```
