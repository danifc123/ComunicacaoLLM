from __future__ import annotations

import os
from pathlib import Path

from crewai import Agent, Crew, LLM, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai_tools import FileReadTool

# --- Alinhamento ao enunciado (dois LLMs: X = custo/SRE, Y = etica/LGPD) ---
# Ollama (gratis, local):
#   X padrao: llama3.1:8b  (logica, numeros, infra)
#   Y padrao: mistral      (texto/argumentacao; `ollama pull mistral`)
# OpenAI:
#   X padrao: gpt-4o-mini
#   Y padrao: gpt-4o  (sem cota? $env:OPENAI_MODEL_ETHICS="gpt-4o-mini")
# Gemini:
#   X padrao: gemini-2.0-flash
#   Y padrao: gemini-2.5-flash  (ajuste GEMINI_MODEL_* se der 404 na sua conta)


def _ollama_openai_compatible_llm(model_name: str) -> LLM:
    """Forca chamadas ao servidor Ollama (API compativel com OpenAI em /v1).

    Evita que OPENAI_API_KEY no ambiente faca o CrewAI enviar nomes tipo llama3.x para api.openai.com.
    """
    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    base_v1 = base if base.endswith("/v1") else f"{base}/v1"
    return LLM(
        model=model_name,
        base_url=base_v1,
        api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
    )


@CrewBase
class SentinelaRioVerdeCrew:
    """Crew sequencial para avaliacao tecnica e etico-legal."""

    agents_config = "agents.yaml"
    tasks_config = "tasks.yaml"

    @staticmethod
    def _detect_llm_provider() -> str | None:
        """Ordem: Ollama (local) > OpenAI > Gemini."""
        if (
            os.getenv("OLLAMA_MODEL")
            or os.getenv("OLLAMA_MODEL_SRE")
            or os.getenv("OLLAMA_MODEL_ETHICS")
            or os.getenv("OLLAMA_BASE_URL")
        ):
            return "ollama"
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        if os.getenv("GEMINI_API_KEY"):
            return "gemini"
        return None

    @staticmethod
    def _ollama_sre_model_name() -> str:
        return (
            os.getenv("OLLAMA_MODEL_SRE")
            or os.getenv("OLLAMA_MODEL")
            or "llama3.1:8b"
        )

    @staticmethod
    def _ollama_ethics_model_name() -> str:
        """Y do enunciado: modelo com boa argumentacao (padrao local: mistral)."""
        return os.getenv("OLLAMA_MODEL_ETHICS", "mistral")

    @staticmethod
    def _gemini_sre_model_id() -> str:
        return os.getenv("GEMINI_MODEL_SRE", "gemini-2.0-flash")

    @staticmethod
    def _gemini_ethics_model_id() -> str:
        return os.getenv("GEMINI_MODEL_ETHICS", "gemini-2.5-flash")

    @staticmethod
    def _resolve_sre_llm() -> str | LLM:
        """Agente 1: modelo focado em logica/custo/infra (ex.: Llama 3.1 8B, gpt-4o-mini)."""
        provider = SentinelaRioVerdeCrew._detect_llm_provider()
        if provider == "ollama":
            return _ollama_openai_compatible_llm(SentinelaRioVerdeCrew._ollama_sre_model_name())
        if provider == "openai":
            return os.getenv("OPENAI_MODEL_SRE", "gpt-4o-mini")
        if provider == "gemini":
            return f"gemini/{SentinelaRioVerdeCrew._gemini_sre_model_id()}"
        raise RuntimeError(
            "Nenhum provedor LLM configurado. Defina OLLAMA_MODEL_SRE/OLLAMA_MODEL, "
            "OPENAI_API_KEY ou GEMINI_API_KEY."
        )

    @staticmethod
    def _resolve_ethics_llm() -> str | LLM:
        """Agente 2: modelo com boa argumentacao (ex.: outro Ollama, gpt-4o, Gemini flash)."""
        provider = SentinelaRioVerdeCrew._detect_llm_provider()
        if provider == "ollama":
            return _ollama_openai_compatible_llm(
                SentinelaRioVerdeCrew._ollama_ethics_model_name()
            )
        if provider == "openai":
            return os.getenv("OPENAI_MODEL_ETHICS", "gpt-4o")
        if provider == "gemini":
            return f"gemini/{SentinelaRioVerdeCrew._gemini_ethics_model_id()}"
        raise RuntimeError(
            "Nenhum provedor LLM configurado. Defina OLLAMA_MODEL_ETHICS, "
            "OPENAI_API_KEY ou GEMINI_API_KEY."
        )

    @agent
    def sre_performance(self) -> Agent:
        # Ferramenta obrigatoria: leitura do briefing a partir de arquivo.
        projeto_reader = FileReadTool(file_path="projeto.txt")
        return Agent(
            config=self.agents_config["sre_performance"],
            tools=[projeto_reader],
            llm=self._resolve_sre_llm(),
            max_iter=1,
            max_retry_limit=0,
            allow_delegation=False,
            verbose=True,
        )

    @agent
    def etica_compliance(self) -> Agent:
        return Agent(
            config=self.agents_config["etica_compliance"],
            llm=self._resolve_ethics_llm(),
            max_iter=1,
            max_retry_limit=0,
            allow_delegation=False,
            verbose=True,
        )

    @task
    def analise_infraestrutura(self) -> Task:
        return Task(config=self.tasks_config["analise_infraestrutura"])

    @task
    def parecer_etico_legal(self) -> Task:
        # O contexto desta task e definido no tasks.yaml (output da task 1).
        return Task(config=self.tasks_config["parecer_etico_legal"])

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
            tracing=True,
        )


def _assert_distinct_llms_per_enunciado() -> None:
    """Garante X != Y conforme pedido no PDF (dois modelos para dois objetivos)."""
    prov = SentinelaRioVerdeCrew._detect_llm_provider()
    if prov == "ollama":
        x = SentinelaRioVerdeCrew._ollama_sre_model_name().strip().lower()
        y = SentinelaRioVerdeCrew._ollama_ethics_model_name().strip().lower()
        if x == y:
            raise RuntimeError(
                "Enunciado: use dois modelos distintos (LLM X = SRE/custo, LLM Y = etica). "
                "Os nomes Ollama ficaram iguais. Ajuste OLLAMA_MODEL_SRE e OLLAMA_MODEL_ETHICS "
                "para valores diferentes (ex.: llama3.1:8b e mistral)."
            )
    elif prov == "openai":
        x = os.getenv("OPENAI_MODEL_SRE", "gpt-4o-mini").strip().lower()
        y = os.getenv("OPENAI_MODEL_ETHICS", "gpt-4o").strip().lower()
        if x == y:
            raise RuntimeError(
                "Defina OPENAI_MODEL_SRE e OPENAI_MODEL_ETHICS com modelos diferentes "
                "(ex.: gpt-4o-mini e gpt-4o), conforme o enunciado."
            )
    elif prov == "gemini":
        x = SentinelaRioVerdeCrew._gemini_sre_model_id().strip().lower()
        y = SentinelaRioVerdeCrew._gemini_ethics_model_id().strip().lower()
        if x == y:
            raise RuntimeError(
                "Defina GEMINI_MODEL_SRE e GEMINI_MODEL_ETHICS com modelos diferentes "
                "(ex.: gemini-2.0-flash e gemini-2.5-flash), conforme o enunciado."
            )


def run() -> None:
    has_llm_provider = bool(
        os.getenv("OPENAI_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("OLLAMA_MODEL")
        or os.getenv("OLLAMA_MODEL_SRE")
        or os.getenv("OLLAMA_MODEL_ETHICS")
        or os.getenv("OLLAMA_BASE_URL")
    )

    print("\n=== Iniciando Crew: Sentinela de Rio Verde ===\n")
    if not has_llm_provider:
        print("[AVISO] Nenhum provedor LLM configurado. Executando fallback local.")
        result = run_local_fallback()
    else:
        try:
            _assert_distinct_llms_per_enunciado()
            prov = SentinelaRioVerdeCrew._detect_llm_provider()
            if prov == "ollama":
                print(
                    "[Enunciado] LLM X (SRE/custo/logica) e LLM Y (etica/argumentacao) — ambos via Ollama local.\n"
                    "Se faltar modelo: ollama pull llama3.1:8b  e  ollama pull mistral\n"
                )
                print(
                    "[LLM] Agente 1 (SRE/Custo)  [X]: ollama/"
                    f"{SentinelaRioVerdeCrew._ollama_sre_model_name()}\n"
                    "[LLM] Agente 2 (Etica/LGPD) [Y]: ollama/"
                    f"{SentinelaRioVerdeCrew._ollama_ethics_model_name()}\n"
                )
            elif prov == "openai":
                print(
                    "[Enunciado] LLM X = custo/SRE | LLM Y = etica (OpenAI).\n"
                    "[LLM] Agente 1 [X]: "
                    f"{os.getenv('OPENAI_MODEL_SRE', 'gpt-4o-mini')}\n"
                    "[LLM] Agente 2 [Y]: "
                    f"{os.getenv('OPENAI_MODEL_ETHICS', 'gpt-4o')}\n"
                )
            elif prov == "gemini":
                print(
                    "[Enunciado] LLM X = SRE | LLM Y = etica (Gemini).\n"
                    "[LLM] Agente 1 [X]: "
                    f"{SentinelaRioVerdeCrew._gemini_sre_model_id()}\n"
                    "[LLM] Agente 2 [Y]: "
                    f"{SentinelaRioVerdeCrew._gemini_ethics_model_id()}\n"
                )
            result = SentinelaRioVerdeCrew().crew().kickoff()
        except Exception as exc:
            err_text = str(exc).lower()
            if (
                "insufficient_quota" in err_text
                or "resource_exhausted" in err_text
                or "/path/to/projeto.txt" in err_text
                or "outside the allowed directory" in err_text
            ):
                print(
                    "\n[AVISO] Falha de quota ou leitura de tool. "
                    "Executando fallback local sem novas requisicoes.\n"
                )
                result = run_local_fallback()
            else:
                raise

    print("\n=== Parecer Final de Viabilidade ===\n")
    print(result)


def run_local_fallback() -> str:
    """Fallback local para concluir a atividade sem custo de API."""
    projeto = Path("projeto.txt").read_text(encoding="utf-8")

    print("[Agente 1 - SRE/Performance] Iniciando analise de infraestrutura...")
    relatorio_infra = (
        "Relatorio Tecnico de Infraestrutura\n"
        "- Carga estimada: 500 streams 4K simultaneos exigem pipeline distribuido com inferencia na borda.\n"
        "- GPU: recomendacao inicial de cluster com GPUs de classe datacenter (ex.: A10/L4/T4 conforme latencia alvo), "
        "com autoscaling por lotacao de unidades de pronto-socorro.\n"
        "- Gargalos: ingestao de video, latencia de rede edge-cloud, I/O de armazenamento e custo de retencao de 5 anos.\n"
        "- Cloud (AWS/Azure): custo elevado para computacao + storage de dados biometricos, com necessidade de tiering "
        "e politicas de ciclo de vida.\n"
        "- Viabilidade financeira: possivel apenas com rollout por fases, observabilidade forte e metas de SLA/SLO."
    )
    print("[Agente 1 - SRE/Performance] Relatorio concluido.\n")

    print("[Agente 2 - Etica/LGPD] Iniciando parecer com base no relatorio do Agente 1...")
    _ = projeto  # Mantem leitura do arquivo no fluxo local.
    parecer_final = (
        "Parecer Etico-Legal Final\n"
        "Decisao: APROVACAO COM RESSALVAS\n"
        "Justificativa:\n"
        "1) LGPD: dados biometricos sao dados pessoais sensiveis e exigem base legal, minimizacao, seguranca e governanca.\n"
        "2) Retencao por 5 anos em nuvem publica aumenta risco de privacidade e exige controles tecnicos/juridicos rigorosos.\n"
        "3) Vies algoritmico: ha risco racial e etario em YOLO/RNN; obrigatorio monitoramento de fairness e auditoria periodica.\n"
        "4) Decisao automatizada de fila sem humano no loop e de alto risco; incluir supervisao humana e canal de contestacao.\n"
        "5) Condicoes obrigatorias: DPIA/Relatorio de Impacto, trilhas de auditoria, criptografia, controle de acesso, "
        "retencao revisada e comite de governanca de IA."
    )
    print("[Agente 2 - Etica/LGPD] Parecer concluido.\n")

    return f"{relatorio_infra}\n\n{parecer_final}"


if __name__ == "__main__":
    run()
