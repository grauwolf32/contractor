# Caller-selected project analysis

app.py owns one FastAPI application and its Pydantic models. Source code is the
authority for inbound routes, response shapes, status codes and path parameters.
No authentication or authorization mechanism or deployment URL is supplied.
Do not infer security or an external server from a framework convention. The
source application is never started during this analysis.
