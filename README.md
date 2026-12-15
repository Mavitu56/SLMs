# Aprimoramento e Comparação Científica de SLMs

Este repositório contém experimentos em Jupyter Notebook e Python para aprimorar e avaliar cientificamente Small Language Models (SLMs), aplicando técnicas de **Destilação de Conhecimento (KD)** e **Engenharia de Prompt Avançada**.

## Principais Características

- **Destilação de Conhecimento**: Implementação de múltiplas técnicas de KD, incluindo Logit Matching e Destilação de Explicações.
- **Engenharia de Prompt**: Estratégias como Zero-Shot, Few-Shot ICL, Chain-of-Thought (CoT) e Auto-Consistência.
- **Pipeline Completo**: Configuração de dados, treinamento, avaliação sistemática e geração de relatórios (F1-Score / Exact Match).
- **Otimizado para Google Colab**: Ajustado para GPUs gratuitas como T4.

## Estrutura do Projeto

- `SLMs.ipynb` — Notebook inicial de testes e experimentação com SLMs.
- `SLM_Final (1).ipynb` — Notebook principal com o workflow completo e análises.
- `AgenticWorkflow_Integration.py` — Integração de fluxo agêntico.
- `content/` e `results/` — Artefatos auxiliares e resultados gerados.
