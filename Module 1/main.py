import os
import json
from fastapi import FastAPI, File, HTTPException, UploadFile, Form, HTTPException, Header,Depends
from fastapi.responses import JSONResponse
from google import genai
from google.genai import types
from dotenv import load_dotenv
from streamlit import status
from schema import TextRequest
import jwt

load_dotenv() #Load environment variables from .env file

SECRET_KEY = os.getenv("SECRET_KEY")
ALGORITHM = os.getenv("ALGORITHM")

gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not set in the environment variables.")

model = os.getenv("CHAT_MODEL")
if not model:
    raise ValueError("CHAT_MODEL is not set in the environment variables.")

app = FastAPI(
    title="Module 1 - API Interaction of AI Tutor Project",
    description="This API allows users to generate text based on a given topic, course, and student level using the Gemini API.",
    version="1.0.0",
)

ai_client = genai.Client(api_key=gemini_api_key)


def get_current_user(token: str = Header(...)):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("username")

        if username is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token"
            )
# Text input to generate explanation for the topic, course, and student level
@app.post("/generate-text")
async def  generate_explanation(request: TextRequest,username: str = Depends(get_current_user)):
    prompt = f"""
You are an AI tutor creating study material for a student.
Topic: "{request.topic}"
Subject: "{request.course  or "Not specified"}"
Student level: "{request.student_level}"

Explain the topic clearly and accurately using language suited to the student.
Output a valid JSON response containing:
1. "topic": string
2. "lesson_content": string (clear explanation for study)
3. "key_terms": list of objects with "term" and "definition" strings
4. "example": string (a relevant example)
5. "practice_questions": list of 3 questions
""" 

    try:
        response =  ai_client.models.generate_content(
            model=model, # type: ignore
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.3,
                response_mime_type="application/json"
            )
        )

        response_json = json.loads(response.text)
        return JSONResponse(status_code=200, content=response_json)
        
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# Academic image analysis and explanation 
@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...), question: str = Form(...),username: str = Depends(get_current_user)):
    if file.content_type not in ["image/jpeg", "image/png"]:
        return JSONResponse(status_code=400, content={"error": "Invalid file type. Please upload a JPEG or  PNG image."})

    try:
        image_bytes = await file.read()
        image_input = types.Part.from_bytes(
            data=image_bytes,
            mime_type=file.content_type
        )
        prompt = f"""
You are an AI tutor analyzing an academic image.
Question: "{question}"

Provide a clear and accurate explanation of the image in relation to the question.
Output a valid JSON response containing:
1. "image_analysis": string (detailed analysis of the image)
2. "key_points": list of strings (important points from the analysis)
3. "related_concepts": list of strings (concepts related to the image and question)
"""

        response = ai_client.models.generate_content(
            model=model, 
            contents=[prompt, image_input],
            config=types.GenerateContentConfig(
                temperature=0.7,
                response_mime_type="application/json"
            )
        )

        response_json = json.loads(response.text)
        return JSONResponse(status_code=200, content=response_json)
    
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# Text Question and audio answer Evaluation
@app.post("/evaluate_audio_answer")
async def evaluate_audio_answer(file: UploadFile = File(...), question: str = Form(...),username: str = Depends(get_current_user)):
    if file.content_type not in ["audio/mpeg", "audio/wav"]:
        return JSONResponse(status_code=400, content={"error": "Invalid file type. Please upload an MP3 or WAV audio file."})

    try: 
        audio_bytes = await file.read()
        audio_input=types.Part.from_bytes(data=audio_bytes, mime_type=file.content_type)

        prompt = f"""
You are an AI tutor evaluating a student's answer to a question.
Question: "{question}"

Evaluate the student's answer provided in the audio file.
Output a valid JSON response containing:
1. "evaluation": string (detailed evaluation of the answer)
2. "score": integer (score out of 10)
3. "feedback": string (constructive feedback for improvement)
"""

        response =  ai_client.models.generate_content(
            model=model,
            contents=[prompt, audio_input],
            config=types.GenerateContentConfig(
                temperature=0.7,
                response_mime_type="application/json"
            )
        )

        response_json = json.loads(response.text) 
        return JSONResponse(status_code=200, content=response_json)

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# Video Analysis and generate 3 MCQ questions with options and answers
@app.post("/analyze-video")
async def analyze_video (file: UploadFile = File(...), question: str = Form(...),username: str = Depends(get_current_user)):
    if file.content_type not in ["video/mp4", "video/avi"]:
        return JSONResponse(status_code=400, content={"error": "Invalid file type. Please upload an MP4 or AVI video file."})

    try:
        video_bytes =  await file.read()
        video_input=types.Part.from_bytes(data=video_bytes, mime_type=file.content_type)

        prompt = f"""
You are an AI tutor analyzing an academic video.
Question: "{question}"

Provide a clear and accurate analysis of the video in relation to the question.
Generate 3 multiple-choice questions (MCQs) based on the video content, each with 4 options and the correct answer.
Output a valid JSON response containing:
1. "video_analysis": string (detailed analysis of the video)
2. "mcq_questions": list of objects with "question", "options" (list of strings), and "correct_answer" (string)
"""

        response =  ai_client.models.generate_content(
            model=model,
            contents=[prompt, video_input],
            config=types.GenerateContentConfig(
                temperature=0.7,
                response_mime_type="application/json"
            )
        )

        response_json = json.loads(response.text)
        return JSONResponse(status_code=200, content=response_json)
    
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
    
# Generate MCQ Quiz
@app.post("/generate-quiz")
async def generate_quiz(request: TextRequest, username: str = Depends(get_current_user)):
    prompt = f"""
You are an expert AI tutor.

Generate a practice quiz for a student.

Topic: "{request.topic}"
Course: "{request.course or 'Not specified'}"
Student Level: "{request.student_level}"

Generate exactly 5 multiple-choice questions.

Each question must have:
- question: The question text
- options: A list of exactly 4 options
- correct_answer: The correct option
- explanation: A clear explanation of the correct answer

Output valid JSON in this format:
{{
    "topic": "topic name",
    "total_questions": 5,
    "questions": [
        {{
            "question": "Question text",
            "options": ["A", "B", "C", "D"],
            "correct_answer": "Correct option",
            "explanation": "Explanation"
        }}
    ]
}}
"""

    try:
        response = ai_client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.5,
                response_mime_type="application/json"
            )
        )

        response_json = json.loads(response.text)

        return JSONResponse(
            status_code=200,
            content=response_json
        )

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )
# AI Socratic Tutor - Interactive Learning
@app.post("/socratic_tutor")
async def socratic_tutor(
    topic: str = Form(...),
    course: str = Form(...),
    student_level: str = Form(...),
    student_answer: str = Form(""),
    previous_context: str = Form(""),
    username: str = Depends(get_current_user)
):

    prompt = f"""
    You are an intelligent Socratic AI Tutor.

    Your goal is to help students understand concepts
    through questions, hints, and guided reasoning.

    Topic: {topic}
    Course: {course}
    Student Level: {student_level}
    Student Answer: {student_answer or "This is the first interaction."}
    Previous Conversation: {previous_context or "No previous conversation."}

    Instructions:

    1. Never immediately reveal the complete answer.
    2. Ask one meaningful question at a time.
    3. If the student's answer is correct, appreciate
       them and move to the next question.
    4. If the answer is incorrect, provide a helpful hint.
    5. Adjust question difficulty based on student level.
    6. Use simple language and real-world examples.
    7. Encourage critical thinking and understanding.
    8. If the student understands the concept,
       mark the topic as mastered.

    Return valid JSON containing:

    1. "topic": string
    2. "tutor_response": string
    3. "next_question": string
    4. "hint": string
    5. "understanding_level": string
    6. "is_topic_mastered": boolean
    """

    try:
        response = ai_client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.5,
                response_mime_type="application/json"
            )
        )

        response_json = json.loads(response.text)

        return JSONResponse(
            status_code=200,
            content=response_json
        )

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )
    # AI Diagram-to-Code Generator
@app.post("/diagram-to-code")
async def diagram_to_code(file: UploadFile = File(...), username: str = Depends(get_current_user)):

    allowed_types = ["image/jpeg", "image/png"]

    if file.content_type not in allowed_types:
        return JSONResponse(
            status_code=400,
            content={
                "error": "Invalid file type. Please upload a JPG or PNG diagram."
            }
        )

    try:
        image_bytes = await file.read()

        if not image_bytes:
            return JSONResponse(
                status_code=400,
                content={"error": "Uploaded image is empty."}
            )

        image_input = types.Part.from_bytes(
            data=image_bytes,
            mime_type=file.content_type
        )

        prompt = """
You are an expert programming tutor and flowchart analyzer.

Analyze the uploaded programming flowchart or logic diagram.

Understand all symbols, arrows, conditions, inputs and operations.

Convert the diagram into working Python code.

Return a valid JSON response containing:

1. "diagram_description": string describing the diagram.
2. "identified_components": list of identified flowchart components.
3. "algorithm_steps": list of steps in execution order.
4. "programming_language": string.
5. "generated_code": complete Python source code.
6. "code_explanation": string explaining the generated code.
7. "sample_input": string containing example input, if required.
8. "expected_output": string containing the expected output.

Important:
- Preserve the original flowchart logic.
- Do not invent missing steps or conditions.
- If the diagram is unclear, mention the uncertainty.
- Generate readable Python code.
- Return only valid JSON.
"""

        response = ai_client.models.generate_content(
            model=model,
            contents=[prompt, image_input],
            config=types.GenerateContentConfig(
                temperature=0.3,
                response_mime_type="application/json"
            )
        )

        response_json = json.loads(response.text or "{}")

        return JSONResponse(
            status_code=200,
            content=response_json
        )

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )