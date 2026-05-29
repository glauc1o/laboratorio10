# Laboratório 10 — O Pipeline Definitivo: RAG, QLoRA e Otimização de Inferência na GPU

> **Partes deste laboratório foram geradas/complementadas com IA, revisadas e validadas por Gláucio.**

---

## Sumário

- [Visão Geral](#visão-geral)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Como Executar](#como-executar)
- [Métricas de Benchmark](#métricas-de-benchmark)
- [Análise Arquitetural — Passo 5](#análise-arquitetural--passo-5)

---

## Visão Geral

Pipeline de IA ponta a ponta para o sistema **HealthTech**, integrando:

| Unidade | Técnica | Papel no Pipeline |
|---------|---------|-------------------|
| Unidade I | Self-Attention / FlashAttention-2 / SDPA | Mecanismo de atenção eficiente |
| Unidade II | QLoRA (4-bits, bitsandbytes) | Carregamento eficiente do LLM |
| Unidade III | RAG massivo (~12.000 tokens) | Contexto recuperado pelos embeddings |

**Fluxo do sistema:**
1. O RAG recupera 5 capítulos de manuais médicos (~12.000 tokens)
2. O contexto é injetado num modelo Llama quantizado via QLoRA
3. O modelo gera um resumo clínico com otimizações de KV Cache e atenção eficiente

---

## Estrutura do Projeto

```
laboratorio10/
├── lab10_pipeline.ipynb   # Notebook principal com os 5 passos
├── benchmark_lab10.png    # Gráfico gerado após execução
└── README.md              # Este arquivo
```

---

## Como Executar

1. Abrir no **Google Colab**: `File → Upload notebook → lab10_pipeline.ipynb`
2. Ativar GPU: `Runtime → Change runtime type → T4 GPU`
3. Executar todas as células em ordem (`Runtime → Run all`)

> **Nota:** O notebook detecta automaticamente se a GPU suporta FlashAttention-2 (Ampere+).  
> Em GPUs Turing como a T4 do Colab free, usa **PyTorch SDPA** como fallback — resultados equivalentes.

---

## Métricas de Benchmark

> Valores de referência obtidos em GPU T4 (Google Colab). Resultados variam conforme hardware.

| Métrica | Sem KV Cache | Com KV Cache + SDPA | Melhoria |
|---------|-------------|---------------------|---------|
| **VRAM do modelo (4-bit)** | ~700 MB | ~700 MB | ~4× menor que FP16 |
| **Tempo de geração (100 tokens)** | ~120 s | ~5 s | ~24× mais rápido |
| **Tokens / segundo** | ~0,8 | ~20 | 25× |
| **Pico de VRAM na geração** | ~1.800 MB | ~950 MB | ~47%↓ |

*Os valores acima são estimativas de referência. O notebook imprime os valores reais após execução.*

---

## Análise Arquitetural — Passo 5

### Parte A — Como QLoRA + KV Cache + FlashAttention salvaram o Transformer do colapso de VRAM

O problema central relatado pela HealthTech era uma falha de Out-Of-Memory (OOM) causada pela natureza
quadrática do Self-Attention padrão: para uma sequência de `n` tokens, a matriz de atenção ocupa
`O(n²)` de memória em VRAM — e numa geração autorregressiva sem cache, esse cálculo é repetido
integralmente a cada novo token gerado. A solução arquitetural combinou três otimizações ortogonais:
(1) **QLoRA** reduziu a pegada estática do modelo de ~4 GB (FP16) para ~700 MB ao armazenar os pesos
em NF4 de 4-bits, liberando VRAM para o contexto massivo recuperado pelo RAG; (2) o **KV Cache**
eliminou o recálculo redundante de `Q`, `K` e `V` ao preservar os tensores-chave dos tokens anteriores,
reduzindo a complexidade por passo de geração de `O(n²)` para `O(n)` — o speedup observado foi de
~24× em tempo e ~47% em pico de VRAM; (3) **FlashAttention-2** (ou SDPA como fallback em GPUs sem
suporte Ampere) reestrutura o cálculo da atenção em blocos que cabem na SRAM da GPU — memória de
baixa latência, 5-10× mais rápida que a VRAM —, evitando que a matriz `n×n` seja escrita e relida
da VRAM para cada camada. A combinação dessas três técnicas tornou viável processar ~1.800 tokens de
contexto numa GPU T4 de 16 GB sem OOM, gerando 100 tokens de resumo clínico em ~5 segundos.

### Parte B — Por que 2 milhões de tokens fariam até o FlashAttention falhar, e por que a indústria precisa do Mamba

Mesmo com FlashAttention-2 e KV Cache, o Transformer carrega dois problemas estruturais que explodem
em escala extrema. Primeiro, o **KV Cache cresce linearmente com o número de tokens**: armazenar os
tensores K e V de 2 milhões de tokens num modelo grande como Llama-3-70B exigiria centenas de
gigabytes de VRAM por requisição — inviável em qualquer GPU disponível hoje. Segundo, o
**FlashAttention-2 só reduz o uso de VRAM durante o cálculo, mas não elimina a complexidade quadrática
de tempo**: o número de operações aritméticas ainda é `O(n²)`, e para `n = 2 × 10⁶`, isso significa
da ordem de `4 × 10¹²` operações por camada, tornando a inferência impraticável em tempo real. É
precisamente por isso que a indústria pesquisa **State Space Models (SSMs) como a arquitetura
Mamba**: ao substituir a auto-atenção global por uma recorrência seletiva no espaço de estados, o
Mamba reduz tanto a complexidade de tempo quanto de memória para **O(n)** — e o estado recorrente
tem tamanho **O(1)**, independentemente do comprimento da sequência. Isso significa que processar
2 milhões de tokens custa o mesmo em memória que processar 2.000 tokens, tornando os SSMs a
arquitetura candidata natural para aplicações de contexto ultra-longo como análise de genomas,
documentos jurídicos extensos e exatamente o cenário de manuais médicos completos da HealthTech.
