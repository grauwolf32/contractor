import type { CreateProjectRunRequest } from "../api/workflows";
import {
  createMutationIdempotencyKey,
  MutationDraftKeyring,
} from "../mutations/idempotency";

/**
 * Keeps one idempotency key per exact Run request and creation endpoint, so a
 * key is never reused across the standalone and Project endpoints.
 */
export class RunDraftKeyring {
  #modelDigest: string | undefined;
  readonly #keyring: MutationDraftKeyring<{
    endpoint: string;
    request: CreateProjectRunRequest;
  }>;

  constructor(
    generate: () => string = () => createMutationIdempotencyKey("run"),
  ) {
    this.#keyring = new MutationDraftKeyring("run", generate);
  }

  keyFor(
    request: CreateProjectRunRequest,
    endpointIdentity = "standalone",
  ): string {
    const key = this.#keyring.keyFor({ endpoint: endpointIdentity, request });
    this.#modelDigest = request.expectedModelSelectionDigest;
    return key;
  }

  // A reopened form can have a different preview. Restore only the original
  // precondition, then verify every user-controlled field and the endpoint.
  retryRequest(draft: CreateProjectRunRequest, endpointIdentity: string) {
    const request =
      this.#modelDigest === undefined
        ? draft
        : { ...draft, expectedModelSelectionDigest: this.#modelDigest };
    return this.matches(request, endpointIdentity) ? request : undefined;
  }

  matches(
    request: CreateProjectRunRequest,
    endpointIdentity = "standalone",
  ): boolean {
    return this.#keyring.matches({ endpoint: endpointIdentity, request });
  }

  hasSubmission(): boolean {
    return this.#keyring.hasSubmission();
  }
}
