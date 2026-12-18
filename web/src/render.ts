// Construction du DOM à partir des réponses de l'API.
// Tout le texte passe par textContent : un extrait de PDF ne peut jamais injecter du HTML.

import type { AnswerOut, Domain, Health, SourceOut } from "./api";

export interface Exchange {
  question: string;
  domain: Domain | null;
  result: AnswerOut;
  seconds: number;
}

const DOMAIN_LABELS: Record<string, string> = { agro: "Agroalimentaire", pharma: "Pharma" };

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

export function domainLabel(domain: string | null): string {
  return domain ? (DOMAIN_LABELS[domain] ?? domain) : "Tous les domaines";
}

export function formatScore(score: number | null): string {
  return score === null ? "n/a" : score.toFixed(2);
}

export function renderSource(source: SourceOut, index: number): HTMLElement {
  const item = el("li", "source");
  const details = el("details");
  const summary = el("summary");
  summary.append(
    el("span", "source-rank", `${index + 1}`),
    el("span", "source-title", source.title || source.file_name),
    el("span", "source-meta", `page ${source.page} · ${domainLabel(source.domain)} · score ${formatScore(source.score)}`),
  );
  details.append(summary, el("blockquote", "source-text", source.extrait.trim() + "…"));
  item.append(details);
  return item;
}

export function renderExchange(exchange: Exchange): HTMLElement {
  const { question, domain, result, seconds } = exchange;
  const card = el("article", "exchange");

  const header = el("header", "exchange-question");
  header.append(el("p", "question", question), el("span", "chip", domainLabel(domain)));

  const answer = el("div", result.refused ? "answer refused" : "answer");
  if (result.refused) answer.append(el("span", "badge", "Hors documentation"));
  answer.append(el("p", "answer-text", result.answer));

  const sources = el("section", "sources");
  sources.append(el("h3", undefined, `Sources (${result.sources.length})`));
  const list = el("ol", "source-list");
  result.sources.forEach((s, i) => list.append(renderSource(s, i)));
  sources.append(list);

  card.append(header, answer, sources, el("p", "timing", `Réponse en ${seconds.toFixed(1)} s`));
  return card;
}

export function renderHealth(h: Health): string {
  return `${h.chunks_indexes.toLocaleString("fr-CH")} extraits indexés · LLM ${h.llm} · 100 % local`;
}
