from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder

def api_response(status_code: int, message: str, data: dict = None):
    content = {
        "statusCode": status_code,
        "success": status_code < 400,
        "message": message,
        "data": data or {}
    }
    return JSONResponse(content=jsonable_encoder(content), status_code=status_code)
