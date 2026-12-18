import { describe, expect, it } from "vitest";
import type { AnswerOut } from "./api";
import { domainLabel, formatScore, renderExchange, renderHealth } from "./render";

const RESULT: AnswerOut = {
  answer: "Un an après la date de péremption du lot.",
  refused: false,
  sources: [
    { file_name: "ansm.pdf", title: "Guide BPF", domain: "pharma", page: "197", score: 0.912, extrait: "Le dossier de lot" },
    { file_name: "annex1.pdf", title: "", domain: "pharma", page: "12", score: null, extrait: "Grade A" },
  ],
};

describe("renderExchange", () => {
  it("affiche la question, la réponse, les sources et le temps", () => {
    const card = renderExchange({ question: "Dossiers de lot ?", domain: "pharma", result: RESULT, seconds: 8.26 });

    expect(card.querySelector(".question")?.textContent).toBe("Dossiers de lot ?");
    expect(card.querySelector(".chip")?.textContent).toBe("Pharma");
    expect(card.querySelector(".answer-text")?.textContent).toBe(RESULT.answer);
    expect(card.querySelector(".badge")).toBeNull();
    expect(card.querySelector("h3")?.textContent).toBe("Sources (2)");
    const titles = [...card.querySelectorAll(".source-title")].map((n) => n.textContent);
    expect(titles).toEqual(["Guide BPF", "annex1.pdf"]); // titre manquant : nom du fichier
    expect(card.querySelector(".source-meta")?.textContent).toBe("page 197 · Pharma · score 0.91");
    expect(card.querySelector(".timing")?.textContent).toBe("Réponse en 8.3 s");
  });

  it("signale un refus", () => {
    const refused = { ...RESULT, refused: true, answer: "Je ne trouve pas cette information dans la documentation." };
    const card = renderExchange({ question: "Prix ?", domain: null, result: refused, seconds: 1 });
    expect(card.querySelector(".answer")?.classList.contains("refused")).toBe(true);
    expect(card.querySelector(".badge")?.textContent).toBe("Hors documentation");
    expect(card.querySelector(".chip")?.textContent).toBe("Tous les domaines");
  });

  it("n'interprète jamais le texte des documents comme du HTML", () => {
    const evil = { ...RESULT, answer: "<img src=x onerror=alert(1)>" };
    evil.sources = [{ ...RESULT.sources[0]!, extrait: "<script>alert(1)</script>" }];
    const card = renderExchange({ question: "<b>q</b>", domain: null, result: evil, seconds: 1 });
    expect(card.querySelector("img, script, b")).toBeNull();
    expect(card.querySelector(".answer-text")?.textContent).toBe("<img src=x onerror=alert(1)>");
  });
});

describe("formatage", () => {
  it("formate les scores, domaines et l'état de l'API", () => {
    expect(formatScore(null)).toBe("n/a");
    expect(domainLabel("agro")).toBe("Agroalimentaire");
    expect(domainLabel(null)).toBe("Tous les domaines");
    expect(renderHealth({ status: "ok", chunks_indexes: 2127, llm: "qwen2.5:3b" })).toMatch(/extraits indexés · LLM qwen2.5:3b/);
  });
});
