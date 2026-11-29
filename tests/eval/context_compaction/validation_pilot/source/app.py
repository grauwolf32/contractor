from fastapi import FastAPI, Response
from pydantic import BaseModel

app = FastAPI(
    title="Widget fixture",
    version="1.0.0",
    openapi_url=None,
    docs_url=None,
    redoc_url=None,
)


class Health(BaseModel):
    ok: bool


class Widget(BaseModel):
    id: str


@app.get("/health", response_model=Health)
def health() -> Health:
    return Health(ok=True)


@app.get("/widgets/{widget_id}", response_model=Widget)
def get_widget(widget_id: str) -> Widget:
    return Widget(id=widget_id)


@app.delete("/widgets/{widget_id}", status_code=204)
def delete_widget(widget_id: str) -> Response:
    return Response(status_code=204)
