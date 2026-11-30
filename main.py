import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# Загружаем переменные из .env
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("Не найден GEMINI_API_KEY в файле .env")

# Инициализируем клиент Gemini и приложение FastAPI
client = genai.Client(api_key=API_KEY)
app = FastAPI(
    title="AI Resume & Job Matcher API",
    description="Backend-сервис на FastAPI для анализа соответствия резюме вакансии и генерации сопроводительного письма.",
    version="1.0.0"
)

# 1. Схема входных данных (что отправляет пользователь)
class MatchRequest(BaseModel):
    resume_text: str = Field(..., min_length=30, description="Текст резюме кандидата")
    job_description: str = Field(..., min_length=30, description="Описание вакансии")

# 2. Схема выходных данных (строгий формат ответа от ИИ)
class MatchResponse(BaseModel):
    match_score: int = Field(..., ge=0, le=100, description="Оценка совпадения от 0 до 100")
    matching_skills: list[str] = Field(..., description="Навыки кандидата, которые подходят под вакансию")
    missing_skills: list[str] = Field(..., description="Навыки, которых не хватает кандидату")
    recommendations: str = Field(..., description="Краткие советы, как усилить отклик")
    cover_letter: str = Field(..., description="Готовое персонализированное сопроводительное письмо")

@app.get("/")
def health_check():
    return {"status": "ok", "message": "AI Job Matcher API is running!"}

@app.post("/api/v1/analyze", response_model=MatchResponse)
def analyze_match(payload: MatchRequest):
    prompt = f"""
    Ты — опытный технический рекрутер и тимлид в IT.
    Проанализируй резюме кандидата и описание вакансии.
    Выдай честную оценку совпадения (0-100), список совпадающих навыков, список недостающих навыков,
    краткие рекомендации и напиши сильное, лаконичное сопроводительное письмо на том же языке, на котором написана вакансия.

    РЕЗЮМЕ КАНДИДАТА:
    {payload.resume_text}

    ОПИСАНИЕ ВАКАНСИИ:
    {payload.job_description}
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=MatchResponse,
                temperature=0.3,
            ),
        )
        # Валидируем и возвращаем ответ строго по Pydantic-схеме
        return MatchResponse.model_validate_json(response.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при обращении к AI: {str(e)}")