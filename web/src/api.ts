// Client typé de l'API FastAPI du mini-RAG (api.py).
// Les types reprennent les schémas Pydantic : toute dérive se voit à la compilation ou dans les tests.

export type Domain = "agro" | "pharma";

export interface AskRequest {
  question: string;
  top_k: number;
  domain: Domain | null;
}

export interface SourceOut {
  file_name: string;
  title: string;
  domain: string;
  page: string;
  score: number | null;
  extrait: string;
}

export interface AnswerOut {
  answer: string;
  refused: boolean;
  sources: SourceOut[];
}

export interface Health {
  status: string;
  chunks_indexes: number;
  llm: string;
}

/** Erreur lisible par un humain, affichée telle quelle dans l'interface. */
export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export const MIN_QUESTION_LENGTH = 3;
export const TOP_K_MIN = 1;
export const TOP_K_MAX = 10;

type Fetch = typeof fetch;

/** Vérifie la requête avant l'envoi, avec les mêmes règles que l'API (Pydantic). */
export function validateRequest(req: AskRequest): string | null {
  if (req.question.trim().length < MIN_QUESTION_LENGTH) {
    return `La question doit faire au moins ${MIN_QUESTION_LENGTH} caractères.`;
  }
  if (!Number.isInteger(req.top_k) || req.top_k < TOP_K_MIN || req.top_k > TOP_K_MAX) {
    return `Le nombre d'extraits doit être entre ${TOP_K_MIN} et ${TOP_K_MAX}.`;
  }
  return null;
}

async function errorMessage(response: Response): Promise<string> {
  if (response.status === 503) return "L'index est vide : aucun PDF n'a été indexé.";
  try {
    const body: unknown = await response.json();
    if (body && typeof body === "object" && "detail" in body) {
      const detail = (body as { detail: unknown }).detail;
      if (typeof detail === "string") return detail;
      if (Array.isArray(detail)) return "Requête refusée par l'API : " + detail.map((d) => d?.msg ?? "?").join(" ; ");
    }
  } catch {
    // corps non JSON : message générique ci-dessous
  }
  return `Erreur de l'API (HTTP ${response.status}).`;
}

async function request<T>(fetchFn: Fetch, url: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetchFn(url, init);
  } catch {
    throw new ApiError(0, "API injoignable : lancez « uvicorn api:app » et vérifiez qu'Ollama tourne.");
  }
  if (!response.ok) throw new ApiError(response.status, await errorMessage(response));
  return (await response.json()) as T;
}

export function ask(req: AskRequest, fetchFn: Fetch = fetch): Promise<AnswerOut> {
  const invalid = validateRequest(req);
  if (invalid) return Promise.reject(new ApiError(422, invalid));
  return request<AnswerOut>(fetchFn, "/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...req, question: req.question.trim() }),
  });
}

export function health(fetchFn: Fetch = fetch): Promise<Health> {
  return request<Health>(fetchFn, "/health");
}
