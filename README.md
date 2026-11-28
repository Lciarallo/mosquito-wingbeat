# mosquito-wingbeat — "Zzzz… é Aedes?"

Detector ternário de mosquitos pelo som para armadilhas com Arduino: dada uma gravação curta (~1 s), classifica cada janela em **ruído**, **outro mosquito** ou ***Aedes aegypti***.

## O que há neste repositório

| Pasta / arquivo | Conteúdo |
|---|---|
| `notebooks/detector_ternario_treinamento_teste_aplicacao.ipynb` | **Pipeline enxuto e completo da dupla campeã** (`ConvNeXt 2D` sem laço no Estágio 1 + `CNN 1D E2-ref` no Estágio 2, calibração `C2` pelo ruído da armadilha, corte aninhado `t_d`, avaliação e aplicação a um WAV novo). Tudo que reprovou ou era legado foi removido; o histórico experimental completo segue salvo no Git (commit `924a657` e anteriores). |
| `apresentacao/` | Os slides ("Zzzz… é Aedes?", HTML e PDF). |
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
| Armadilha vazia `17/11` (nunca vista) | **0,0%** em alarme (**96%** como ruído) |
| Varredura de tom puro `17/11` (nunca vista) | **5/129** (**3,9%**) em alarme |

Cortes `t_d` escolhidos por validação aninhada: `05/11` **0,15** · `07/11` **0,05** · `21/10` **0,10** · `30/09` **0,40** · `17/11` e campo **0,05**.

## Como reproduzir e usar em um WAV novo

1. Instale as dependências: `pip install -r requirements.txt` (para GPU, instale o `torch` da sua plataforma em pytorch.org) e tenha o `ffmpeg` no sistema.
2. Abra `notebooks/detector_ternario_treinamento_teste_aplicacao.ipynb` e execute todas as células (*Run All*). Os caches ficam em `cache_notebook/` (ignorado pelo Git); apague `cache_notebook/` para treinar tudo do zero.
3. A **§7** do caderno treina (e salva em `cache_notebook/modelo_campo_principal.pt`) o modelo final de 3 sementes e disponibiliza `prever_wav_arduino(caminho_wav, caminho_ruido_vazia)` para classificar gravações novas segundo a segundo.

## Ressalvas

- **Exploratório nos mesmos 4 dias:** a validação aninhada protege os valores de `t_d`, mas não a escolha da arquitetura, da grade nem do teto de 2%. Falta confirmação cega num dia novo.
- **Espécies não vistas:** toda a classe "outro mosquito" do Arduino vem de uma única gravação (`07/11`), e o corte de campo é baixo (`p_a > 0,05`).
- **Calibração em campo:** cada nova sessão precisa gravar alguns segundos de **armadilha vazia** (sem mosquitos) em arquivo separado para a calibração `C2`.
