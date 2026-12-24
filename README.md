# mosquito-wingbeat — "Zzzz… é Aedes?"

Detector ternário de mosquitos pelo som para armadilhas com Arduino: dada uma gravação curta (~1 s), classifica cada janela em **ruído**, **outro mosquito** ou ***Aedes aegypti***.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lciarallo/mosquito-wingbeat/blob/main/notebooks/detector_ternario_treinamento_teste_aplicacao.ipynb)

**Caderno didático (público):** [ler no GitHub](https://github.com/Lciarallo/mosquito-wingbeat/blob/main/notebooks/detector_ternario_treinamento_teste_aplicacao.ipynb) · [abrir no Google Colab](https://colab.research.google.com/github/Lciarallo/mosquito-wingbeat/blob/main/notebooks/detector_ternario_treinamento_teste_aplicacao.ipynb) · os slides estão em [`apresentacao/`](apresentacao/).

## O que há neste repositório

| Pasta / arquivo | Conteúdo |
|---|---|
| `notebooks/detector_ternario_treinamento_teste_aplicacao.ipynb` | **Caderno didático, para a pós-graduação, com o pipeline enxuto e completo da dupla campeã** (`ConvNeXt 2D` sem laço no Estágio 1 + `CNN 1D E2-ref` no Estágio 2, calibração `C2` pelo ruído da armadilha, corte aninhado `t_d`, avaliação e aplicação a um WAV novo). Cada seção explica a ideia, a teoria (com as fórmulas), o código e o que observar na saída; há células didáticas com figuras, exercícios, referências e um índice de termos. Roda em GPU NVIDIA (CUDA) ou AMD (ROCm), em CPU e no Google Colab. Tudo que reprovou ou era legado foi removido; o histórico experimental completo segue salvo no Git (commit `924a657` e anteriores). |
| `apresentacao/` | Os slides ("Zzzz… é Aedes?", 19 slides para 15 minutos e 4 de apêndice, HTML e PDF), em cinco partes: o problema em Florianópolis, os trabalhos anteriores e por que os números deles enganam, a trajetória do projeto (com validação LODO no Arduino), a solução final (dados, artigos e o detector em 4 passos com hiperparâmetros de treinamento) e o resultado no Arduino (com matriz de confusão VP/FN/FP/VN), a vigilância e o plano do TCC, com notas técnicas de pós-graduação. |
| `data/` | Os áudios (não publicados no Git) e os metadados em `data/metadata/`. |
| `requirements.txt` | Dependências mínimas do caderno (sem `onnxruntime`, `transformers` ou `huggingface_hub`). |

## Arquitetura campeã (dois estágios + calibração `C2`)

1. **Estágio 1 — `ConvNeXt 2D` sem laço (85.113 parâmetros):** opera sobre espectrograma Log-Mel 2D (`32 × 63`, 8 kHz) treinado apenas com janelas longas reais (0,992 s, sem clipes de 0,3 s repetidos em laço) + dias de treino do Arduino + tons e enxames sintéticos. Decide **"tem mosquito ou é ruído?"** (`p_m > 0,5`).
2. **Estágio 2 — `CNN 1D E2-ref` (9.889 parâmetros):** opera sobre 80 resumos espectrais (`5 resumos × 16 faixas mel até 4 kHz`) treinada nas janelas de mosquito da base pública (`usar`), nos dias de treino do Arduino e em enxames sintéticos. Decide **"é *Aedes* ou outro mosquito?"** (`p_a > t_d`).
3. **Calibração `C2`:** cada sessão do Arduino é normalizada apenas pelas suas janelas de **armadilha vazia** (ruído); cada fonte da base pública usa estatísticas balanceadas por classe.
4. **Regra de decisão:** alarme de *Aedes* se `p_m > 0,5` **e** `p_a > t_d` (`t_d` escolhido por validação aninhada nos dias internos; para uso em campo com os 4 dias, **`p_a > 0,05`**). Em 3 classes: `ruído` se `p_m ≤ 0,5`, `Aedes` se `p_m > 0,5` e `p_a > t_d`, `outro mosquito` no resto.

## Resultado principal (um dia inteiro de fora + prova limpa de 17/11, 3 sementes)

| Métrica | Resultado |
|---|---|
| Detecção de *Aedes* (geral) | **87,6%** (IC 95%: 83%–92%) |
| Detecção por dia (`05/11` / `21/10` / `30/09`) | **80,3%** / **92,8%** / **98,9%** |
| Ruído → alarme (dias de fora) | **0,5%** (1/215) |
| Outro mosquito → alarme (`07/11`) | **1,0%** (1/96) |
| AUROC com portão (`p_m > 0,5`) | **0,97** (IC 95%: 0,96–0,99) |
| 3 classes (ruído / outro / *Aedes*) | **95%** / **78%** / **88%** (acurácia balanceada **0,870**) |
| Som ambiente `21/10` → "ruído" | **100%** |
| Armadilha vazia `17/11` (fora do treino) | **0,0%** em alarme (**96%** como ruído) |
| Varredura de tom puro `17/11` (fora do treino) | **5/129** (**3,9%**) em alarme |

Cortes `t_d` escolhidos por validação aninhada: `05/11` **0,15** · `07/11` **0,05** · `21/10` **0,10** · `30/09` **0,40** · `17/11` e campo **0,05**.

Os modelos foram treinados em 28/11/2026 numa GPU AMD (ROCm); o caderno publicado foi executado no Google Colab com esses caches (`RETREINAR = False`) e reproduz os números acima exatamente. Um retreino completo do zero numa GPU NVIDIA A100 deu números um pouco diferentes (detecção 87,5%, outro mosquito 4/96, acurácia balanceada 0,851, varredura 7/129, corte de campo 0,20): é a variação entre treinos, discutida na §0.8 do caderno.

## Como reproduzir e usar em um WAV novo

1. Instale as dependências: `pip install -r requirements.txt` e tenha o `ffmpeg` no sistema. Para GPU, instale o `torch` da sua plataforma em pytorch.org: CUDA para NVIDIA, ROCm para AMD. O caderno detecta o fabricante e ajusta a configuração sozinho (§1.4).
2. Abra `notebooks/detector_ternario_treinamento_teste_aplicacao.ipynb` e execute todas as células (*Run All*). Os caches ficam em `cache_notebook/` (ignorado pelo Git); com `RETREINAR = True` (ou apagando `cache_notebook/`), tudo é treinado do zero.
3. A **§7** do caderno treina (e salva em `cache_notebook/modelo_campo_principal.pt`) o modelo final de 3 sementes e disponibiliza `prever_wav_arduino(caminho_wav, caminho_ruido_vazia)` para classificar gravações novas segundo a segundo.

**Localmente, com GPU AMD (ROCm), como na execução de 28/11:**

```bash
python3.11 -m venv .venv-rocm && source .venv-rocm/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/rocm6.4
pip install -r requirements.txt ipykernel
python -c "import torch; print(torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

A última linha deve mostrar a versão do HIP, `True` e o nome da placa. Na §1.4 o caderno imprime `Configuração da GPU: AMD (ROCm): MIOpen desligado | treino em bf16`, a mesma configuração da execução original. Com GPU NVIDIA, troque o índice do `torch` por um de CUDA (por exemplo `https://download.pytorch.org/whl/cu128`); sem GPU, `pip install torch` basta (os caches deixam a execução rápida, e o retreino em CPU é lento).

Os dados ficam fora do Git, num dataset público no **Zenodo** ([registro 24720733](https://zenodo.org/records/24720733), DOI [10.5281/zenodo.24720733](https://doi.org/10.5281/zenodo.24720733), 2,1 GB; conteúdo, licenças e citações em [`DADOS.md`](DADOS.md)). Para baixá-los localmente, abra o caderno, mude `BAIXAR_DADOS_LOCAL` para `True` na §0.9 e rode essa célula: ela baixa em fluxo, confere o SHA-256 e extrai na pasta do projeto (é preciso o programa `zstd`).

**No Google Colab:** clique no botão "Open in Colab" no topo e execute tudo (*Run All*). A primeira célula (§0.9) clona este repositório e baixa os dados do Zenodo, sem precisar de token.

## Ressalvas

- **Exploratório nos mesmos 4 dias:** a validação aninhada protege os valores de `t_d`, mas não a escolha da arquitetura, da grade nem do teto de 2%. A prova de `17/11` também não é cega: ela não treinou o modelo final, mas ajudou a escolher a receita (§0.5 do caderno). Falta confirmação cega num dia novo.
- **Espécies não vistas:** toda a classe "outro mosquito" do Arduino vem de uma única gravação (`07/11`), e o corte de campo é baixo (`p_a > 0,05`).
- **Variação entre treinos:** retreinar numa A100 mudou o corte de campo para 0,20 e alguns acertos (ver acima); o IC por bootstrap não cobre essa variação.
- **Calibração em campo:** cada nova sessão precisa gravar alguns segundos de **armadilha vazia** (sem mosquitos) em arquivo separado para a calibração `C2`.
