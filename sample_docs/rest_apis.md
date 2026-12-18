# REST API basics

## Resources and methods

A REST API exposes resources, such as students or mentors, at URLs called endpoints. Clients act on those resources with HTTP methods. GET reads a resource and must not change anything. POST creates a new resource. PUT replaces a resource completely, while PATCH changes only some of its fields. DELETE removes a resource.

GET, PUT and DELETE are idempotent: sending the same request twice has the same effect as sending it once. POST is not idempotent, because two identical POST requests usually create two resources.

## Status codes

Status codes tell the client what happened. Codes in the 200 range mean success: 200 OK for a normal response, 201 Created after a POST that made a new resource, and 204 No Content when there is nothing to return. Codes in the 400 range mean the client made a mistake: 400 Bad Request for invalid input, 401 Unauthorized when the client is not logged in, 403 Forbidden when the client is logged in but not allowed, 404 Not Found, and 422 Unprocessable Entity when the body is well formed but fails validation. Codes in the 500 range mean the server failed.

The HEAD method is the same as GET but returns only the headers. Health checkers and uptime monitors often use it, so an endpoint that only allows GET can answer HEAD with 405 Method Not Allowed and look like it is down.

## OpenAPI and Swagger

OpenAPI is a standard format, written in YAML or JSON, for describing every endpoint of an API: its path, method, parameters, request body, responses and error codes. Swagger is the older name of the format and also the name of the tools around it, such as Swagger UI, which turns the description into an interactive documentation page.

Writing the OpenAPI file before the code is called design-first development. It lets frontend and backend developers agree on the contract and work in parallel. FastAPI does the opposite: it generates the OpenAPI file from the Python code and serves Swagger UI at /docs.

## Pagination and versioning

Endpoints that return long lists should be paginated. Offset pagination uses limit and offset parameters. Cursor pagination returns a cursor that points to the next page, which stays correct even when new items are added.

APIs change over time. A common way to avoid breaking old clients is to put a version in the path, such as /api/v1/students, and to keep the old version running until clients have moved.
