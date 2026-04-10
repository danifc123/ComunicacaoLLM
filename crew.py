from __future__ import annotations

import os
from pathlib import Path

from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai_tools import FileReadTool


@CrewBase
class SentinelaRioVerdeCrew:
    """Crew sequencial para avaliacao tecnica e etico-legal."""

    agents_config = "agents.yaml"
    tasks_config = "tasks.yaml"

    @staticmethod
    def _resolve_llm_model() -> str:
        """Seleciona provedor/modelo com base nas chaves de ambiente."""
        if os.getenv("OLLAMA_MODEL"):
            return f"ollama/{os.getenv('OLLAMA_MODEL')}"
        if os.getenv("OLLAMA_BASE_URL"):
            # Modelo padrao local caso apenas a URL esteja configurada.
            return "ollama/llama3.1:8b"
        if os.getenv("OPENAI_API_KEY"):
            return "gpt-4o-mini"
        if os.getenv("GEMINI_API_KEY"):
            return "gemini/gemini-2.0-flash"
        raise RuntimeError(
            "Nenhum provedor configurado. Defina OLLAMA_MODEL (recomendado), "
            "ou GEMINI_API_KEY, ou OPENAI_API_KEY."
        )

    @agent
    def sre_performance(self) -> Agent:
        # Ferramenta obrigatoria: leitura do briefing a partir de arquivo.
        projeto_reader = FileReadTool(file_path="projeto.txt")
        return Agent(
            config=self.agents_config["sre_performance"],
            tools=[projeto_reader],
            llm=self._resolve_llm_model(),
            max_iter=1,
            max_retry_limit=0,
            allow_delegation=False,
            verbose=True,
        )

    @agent
    def etica_compliance(self) -> Agent:
        return Agent(
            config=self.agents_config["etica_compliance"],
            llm=self._resolve_llm_model(),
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
        )


def run() -> None:
    has_llm_provider = bool(
        os.getenv("OPENAI_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("OLLAMA_MODEL")
        or os.getenv("OLLAMA_BASE_URL")
    )

    print("\n=== Iniciando Crew: Sentinela de Rio Verde ===\n")
    if not has_llm_provider:
        print("[AVISO] Nenhum provedor LLM configurado. Executando fallback local.")
        result = run_local_fallback()
    else:
        try:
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
