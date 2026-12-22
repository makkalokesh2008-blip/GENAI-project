from pydantic import BaseModel, Field

class TextRequest(BaseModel):
    topic: str = Field(..., description="The topic for which to generate text.", example="Neural Networks")
    course: str = Field(..., description="The course to which the topic belongs.", example="Artificial Intelligence")
    student_level: str = Field(..., description="The educational level of the student.", example="Beginner")