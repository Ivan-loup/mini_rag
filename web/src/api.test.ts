import { describe, expect, it, vi } from "vitest";
import { ApiError, type AnswerOut, ask, health, validateRequest } from "./api";

const ANSWER: AnswerOut = {
  answer: "La capacité maximale du FJ 15 est de 14 litres.",
  refused: false,
  sources: [
    { file_name: "manual.pdf", title: "Notice FJ 15", domain: "agro", page: "40", score: 0.91, extrait: "14 L" },
  ],
};

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

describe("validateRequest", () => {
  it("accepte une requête valide", () => {
    expect(validateRequest({ question: "Capacité du FJ 15 ?", top_k: 3, domain: null })).toBeNull();
  });

  it("refuse une question trop courte, même avec des espaces", () => {
    expect(validateRequest({ question: "  ab  ", top_k: 3, domain: null })).toMatch(/au moins 3/);
  });

  it.each([0, 11, 2.5])("refuse top_k = %s", (top_k) => {
    expect(validateRequest({ question: "pompe N°7", top_k, domain: null })).toMatch(/entre 1 et 10/);
  });
});

describe("ask", () => {
  it("envoie la question nettoyée en JSON et renvoie la réponse typée", async () => {
    const fetchFn = vi.fn().mockResolvedValue(jsonResponse(ANSWER));
    const result = await ask({ question: "  Capacité du FJ 15 ?  ", top_k: 3, domain: "agro" }, fetchFn);

    expect(result).toEqual(ANSWER);
    const [url, init] = fetchFn.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/ask");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body as string)).toEqual({ question: "Capacité du FJ 15 ?", top_k: 3, domain: "agro" });
  });

  it("n'appelle pas l'API si la requête est invalide", async () => {
    const fetchFn = vi.fn();
    await expect(ask({ question: "ab", top_k: 3, domain: null }, fetchFn)).rejects.toBeInstanceOf(ApiError);
    expect(fetchFn).not.toHaveBeenCalled();
  });

  it("traduit l'index vide (503) en message clair", async () => {
    const fetchFn = vi.fn().mockResolvedValue(jsonResponse({ detail: "Index vide" }, 503));
    await expect(ask({ question: "pompe N°7", top_k: 3, domain: null }, fetchFn)).rejects.toMatchObject({
      status: 503,
      message: expect.stringMatching(/index est vide/),
    });
  });

  it("reprend les messages de validation de FastAPI (422)", async () => {
    const detail = [{ msg: "String should have at least 3 characters" }];
    const fetchFn = vi.fn().mockResolvedValue(jsonResponse({ detail }, 422));
    await expect(ask({ question: "pompe N°7", top_k: 3, domain: null }, fetchFn)).rejects.toThrow(/at least 3/);
  });

  it("signale une API injoignable", async () => {
    const fetchFn = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    await expect(health(fetchFn)).rejects.toMatchObject({ status: 0, message: expect.stringMatching(/injoignable/) });
  });
});
