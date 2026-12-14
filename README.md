# FairWork AI — אבן דרך 2

יסמין ג'רושי ונוריהאן ארשיד

FairWork AI מטפל בדיווח על עיכוב במשימה קיימת. הגרף בודק עומס, זמינות ותלויות, מציע העברה ושומר אותה לאחר אישור מנהל להצעה המסוימת. נתוני ההדגמה סינתטיים.

[Open in Colab](https://colab.research.google.com/github/arshednorhan-eng/FairWork-AI/blob/main/fairwork_milestone1.ipynb)

המחברת משכפלת את המאגר, מתקינה את התלויות, מריצה את הבדיקות ומציגה את ארבעת העקבות. ברירת המחדל היא מודל מדומה. להפעלת Gemini בהדגמה אפשר להגדיר `GEMINI_API_KEY` ב־Colab Secrets (או במשתנה סביבה בהרצה מקומית), ובמידת הצורך `GEMINI_MODEL`. הבדיקות משתמשות במודל מדומה.

## הרצה מקומית

מתוך שורש המאגר עם Python 3.11 ומעלה:

```bash
python -m pip install -r requirements.txt
python -m pytest
python -m src.graph_demo
```

ליצירת עקבות JSON מחדש בתיקיית `docs/traces/milestone2` מריצים `python -m src.graph_demo --write-traces` ללא מפתח. מזהי ההצעות נוצרים מחדש בכל הרצה. ההדגמה עובדת על עותקים זמניים של הפרויקט.

- [תיעוד הגרף](docs/milestone2.md)
- [דוח התקדמות](docs/progress_milestone2.md)
- [נספח שימוש ב־AI](docs/ai_usage_milestone2.md)
- [עקבות ההרצה](docs/traces/milestone2)
