// Point d'entrée : relie le formulaire à l'API et affiche l'historique des échanges.

import "./style.css";
import { ApiError, ask, type Domain, health } from "./api";
import { renderExchange, renderHealth } from "./render";

function byId<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Élément #${id} introuvable`);
  return node as T;
}

const form = byId<HTMLFormElement>("ask-form");
const questionInput = byId<HTMLTextAreaElement>("question");
const domainSelect = byId<HTMLSelectElement>("domain");
const topKSelect = byId<HTMLSelectElement>("top-k");
const submit = byId<HTMLButtonElement>("submit");
const status = byId<HTMLParagraphElement>("status");
const errorBox = byId<HTMLParagraphElement>("error");
const history = byId<HTMLElement>("history");
const healthLine = byId<HTMLParagraphElement>("health");

function setBusy(busy: boolean, startedAt = 0): () => void {
  submit.disabled = busy;
  questionInput.disabled = busy;
  if (!busy) {
    status.textContent = "";
    return () => undefined;
  }
  const tick = () => {
    status.textContent = `Recherche dans la documentation… ${((performance.now() - startedAt) / 1000).toFixed(0)} s`;
  };
  tick();
  const timer = window.setInterval(tick, 1000);
  return () => window.clearInterval(timer);
}

async function onSubmit(event: SubmitEvent): Promise<void> {
  event.preventDefault();
  errorBox.hidden = true;
  const question = questionInput.value;
  const domain = (domainSelect.value || null) as Domain | null;
  const startedAt = performance.now();
  const stopTimer = setBusy(true, startedAt);
  try {
    const result = await ask({ question, top_k: Number(topKSelect.value), domain });
    const seconds = (performance.now() - startedAt) / 1000;
    history.prepend(renderExchange({ question: question.trim(), domain, result, seconds }));
    questionInput.value = "";
  } catch (err) {
    errorBox.textContent = err instanceof ApiError ? err.message : "Erreur inattendue.";
    errorBox.hidden = false;
  } finally {
    stopTimer();
    setBusy(false);
    questionInput.focus();
  }
}

form.addEventListener("submit", (e) => void onSubmit(e));
// Entrée envoie, Maj+Entrée va à la ligne
questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    form.requestSubmit();
  }
});
document.querySelectorAll<HTMLButtonElement>("[data-example]").forEach((button) => {
  button.addEventListener("click", () => {
    questionInput.value = button.dataset.example ?? "";
    questionInput.focus();
  });
});

health()
  .then((h) => (healthLine.textContent = renderHealth(h)))
  .catch((err: unknown) => {
    healthLine.textContent = err instanceof ApiError ? err.message : "API injoignable.";
    healthLine.classList.add("offline");
  });
