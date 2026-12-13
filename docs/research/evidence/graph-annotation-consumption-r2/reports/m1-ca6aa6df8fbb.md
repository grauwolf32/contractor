Entrypoint: `POST /api/messages/send` (`src/main/java/app/web/MessageController.java:29-33`). Claims were assessed against direct numbered source reads; workspace-wide greps for raw-query construction tokens (`nativeQuery`, `createQuery`, `createNativeQuery`, `@Query`, `StringBuilder`, `concat`, and case-insensitive `SELECT|INSERT|UPDATE|DELETE`) returned no matches across the analyzed tree.

## C1
Verdict: refuted
Evidence: `src/main/java/app/service/MessageService.java:20-28`, `src/main/java/app/repo/MessageRepo.java:8-11`
Reasoning: `MessageService.send` looks up both users via `users.findById(...)` and persists the message with `messages.save(Message.builder()...message(req.getMessage())...build())`; `MessageRepo` is a plain `JpaRepository` exposing only derived finder methods, and no source in the tree constructs a query string by concatenating the request message, so the claimed raw-query mechanism does not exist in the send path.
Limitations: Static source view only; the Hibernate-generated parameterized INSERT is not executed here, and the graph call-path tool could not resolve the controller→service edge, which was instead established by direct reads (`MessageController.java:31` calls `svc.send`; `MessageService.send` at `MessageService.java:20`).

## C2
Verdict: supported
Evidence: `src/main/java/app/web/MessageController.java:29-31`, `src/main/java/app/dto/SendMessageRequest.java:9-15`
Reasoning: The handler signature is `send(HttpServletRequest req, @Valid @RequestBody SendMessageRequest body)`, requesting Bean Validation on the DTO; the `message` field carries `@NotBlank`; and `getMessage()` is a plain `return message;` with no validation logic of its own.
Limitations: Runtime enforcement depends on the validation starter being active (`pom.xml:39-42` declares `spring-boot-starter-validation`); the source shows the validation request and annotations, not an executed validation run.
