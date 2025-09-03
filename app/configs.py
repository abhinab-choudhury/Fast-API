import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    APP_NAME: str = "Audio & Face Sentiment Detection API."
    HOST: str = "localhost"
    PORT: int = 8081
    DEBUG: bool = True
    BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
    TEMPLATE_DIR: str = os.path.join(BASE_DIR, "templates")

    
settings = Settings()
