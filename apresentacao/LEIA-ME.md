# Apresentação: "Zzzz… é Aedes?"

38 slides, na versão didática para a pós-graduação (dezembro de 2026), apoiados no caderno didático, que guarda só a dupla campeã. O slide 2 dá o roteiro em cinco partes e os objetivos de aprendizagem.

- **Slides 3 a 21, a história**, sem código: pouco texto por slide, uma ideia por vez e animações (o mosquito voando, o zumbido como onda, o som virando imagem, os exemplos entrando na "máquina", os dois especialistas, números que contam e gráficos que crescem). Nos slides 9 a 11 e 16 a 21, uma faixa **"termo técnico"** no alto liga a metáfora ao conceito e à seção do caderno: espectrograma Log-Mel, aprendizado supervisionado, cascata de classificadores, validação com um dia de fora, calibração C2, aumento de dados, ruído de rótulo, detecção e alarme falso, prova limpa.
- **Slides 22 a 34, a parte técnica**, feita para a pós-graduação em computação científica voltada à indústria. Começa pelo problema formalizado (slide 23: entrada, saída, P(Aedes | x) = p_m · p_a, unidades, objetivo, dados e dificuldade) e segue por rótulos, representação, calibração, o artigo de referência do estágio 1 (VecNet), as duas redes, treino, a ficha técnica das redes (camada por camada), validação, métricas, reprodutibilidade e uso em campo. Cada slide técnico explica os próprios termos numa faixa **"o que quer dizer"** (STFT, escala Mel, dB, GroupNorm, GELU, Dropout, AdamW, *label smoothing*, bf16, IC 95%, bootstrap, AUROC etc.). No slide 27 as técnicas do artigo vêm explicadas no próprio texto, no slide 28 as peças do bloco da ConvNeXt têm uma explicação embaixo de cada uma, e no slide 33 cada métrica tem a sua definição.
- **Slides 35 a 38, o fechamento:** cinco lições de método que valem para outros projetos (slide 35), o que falta, as referências e a conclusão.

Há botões para ouvir sons sintéticos (um zumbido, um enxame e um apito).

- `Apresentacao_Mosquito_Interpretabilidade.html`: versão animada e autocontida. Abra no navegador; setas ou clique para avançar, `f` para tela cheia. Nos slides 7, 11, 17, 19 e 21 o conteúdo aparece **em passos**, um a cada clique (há um aviso "clique ▸" no canto).
- `Apresentacao_Mosquito_Interpretabilidade.pdf`: versão estática dos 38 slides, com tudo já revelado. Para gerá-lo de novo, abra o HTML com `?static` no fim do endereço e imprima em PDF, ou rode `chromium --headless --no-pdf-header-footer --print-to-pdf=Apresentacao_Mosquito_Interpretabilidade.pdf "Apresentacao_Mosquito_Interpretabilidade.html?static"` nesta pasta.
- `videos/`: os vídeos usados nos slides (ver abaixo).
- `fotos/`: as fotos do laboratório usadas nos slides 13 a 15, já recortadas e comprimidas.
- `artigos/`: a primeira página do artigo de referência do estágio 1, usada no slide 27 (ver abaixo).

As versões anteriores continuam no histórico do Git: a versão para leigos que acompanhava o caderno completo (23 slides, commit `baa72ef`) e a versão técnica (30 slides, com modelos, métricas e código, commit `4cab181`).

**Todos os números dos slides saem do caderno** `notebooks/detector_ternario_treinamento_teste_aplicacao.ipynb`, que é a única fonte da verdade do projeto. Se os dois divergirem, vale o caderno. Uma exceção, dita no rodapé dos próprios slides: o tom do zumbido (slides 6 e 7, cerca de 400 batidas por segundo e as faixas de tom que se misturam) vem da §3 da versão completa do caderno, guardada no Git (commit `924a657`), porque o caderno enxuto não refaz essa conta. Também são ilustrações, e os slides dizem isso: a "foto do som" pintada à esquerda no slide 9, as barras do slide 17 e as ondas do slide 18. Os sons dos botões (slides 6 e 18) são sintéticos.

## Vídeos

Os quatro vídeos (`videos/`) vêm de Mukundarajan H., Hol F. J. H., Castillo E. A., Newby C., Prakash M. *Using mobile phones as acoustic sensors for high-throughput mosquito surveillance*. **eLife** 6:e27854 (2017), [doi:10.7554/eLife.27854](https://doi.org/10.7554/eLife.27854), licença **CC BY 4.0**. Foram recortados e comprimidos (vídeos 2, 3, 4 e 5 do artigo). Estão embutidos no HTML (WebM e MP4), que continua funcionando offline como arquivo único; nos slides, cada vídeo toca sozinho, sem som, quando o slide abre.

| Arquivo | Slide | Conteúdo |
|---|---|---|
| `asa_camera_lenta` | 5 | *Culex tarsalis* filmado a 10 kHz, mostrado 100× mais devagar |
| `gravando_garrafa`, `gravando_decolagem` | 8 | Gravação com celular: mosquito na garrafa e decolando |
| `espectrograma_ao_vivo` | 9 | Espectrograma de *Anopheles gambiae* sendo montado |


## Fotos e vídeo do laboratório

Os slides 13 a 15 usam dez fotos e um vídeo curto feitos no laboratório durante as gravações: a bancada, os potes da criação, o aspirador, os mosquitos adormecidos no frio, a armadilha (uma garrafa cortada com o Arduino dentro) e o computador gravando. Duas fotos mostram a data na tela do computador (05/11/2026 e 21/10/2026); o vídeo é de 05/11/2026. As fotos foram **recortadas para não mostrar o rosto de ninguém**, porque este repositório é público. O vídeo `videos/armadilha_arduino.mp4` está sem som.

## Artigo de referência

O slide 27 mostra a primeira página de Campos S., Khandelwal D., Nagaraj S. C., Nugen F., Todeschini A. *Deep Learning-Based Acoustic Mosquito Detection in Noisy Conditions Using Trainable Kernels and Augmentations*. **ACM Multimedia (MM ’22)**, Lisboa, 2022, [doi:10.1145/3503161.3551586](https://doi.org/10.1145/3503161.3551586), na versão do arXiv ([arXiv:2207.13843v2](https://arxiv.org/abs/2207.13843v2)). A página impressa traz a licença **Creative Commons BY-NC 4.0**, e o arXiv lista a versão como CC BY 4.0. A imagem (`artigos/vecnet_pagina1.jpg`) é a página 1 renderizada a 170 dpi, com as margens aparadas. No artigo, Sean Campos e Devesh Khandelwal têm contribuição igual, e Campos aparece primeiro (os metadados do arXiv invertem a ordem). O slide diz o que o artigo propõe e o que ficou no nosso estágio 1, a ConvNeXt 2D sobre o espectrograma. Não atribui ao artigo nenhum número nosso.

## Como a apresentação se liga ao caderno

| Slides | Assunto | Seção do caderno |
|---|---|---|
| 2 | roteiro em cinco partes e objetivos de aprendizagem | §0 (o mesmo mapa) |
| 6 e 7 | o zumbido é uma nota (cerca de 400 batidas por segundo); os tons das espécies se misturam | §3 da versão completa (commit `924a657`) |
| 9 | o som vira imagem: a "foto do som" de 32 × 63 pontos que o especialista 1 olha | §4 |
| 10 | aprender com exemplos: 2.167 Aedes, 3.050 outros mosquitos e 426 ruídos (5.643 gravações públicas) | §2 |
| 11 | duas perguntas, dois especialistas: "tem mosquito?" (ConvNeXt 2D, 85.113 parâmetros) e "é Aedes?" (CNN 1D, 9.889 parâmetros); só avisa quando os dois dizem sim | §4, §5 e §6 |
| 12 | hoje a placa grava e o computador decide | §7 |
| 13 a 15 | fotos e vídeo do laboratório: a criação, a preparação da armadilha e a gravação | §3 (de onde vêm as gravações) |
| 16 | a prova: um dia inteiro de fora por vez, e o limite do aviso escolhido só com os outros dias; 17/11 nunca entrou no estudo | §3 e §6 |
| 17 | truque 1: calibrar cada sessão pelo seu próprio ruído, os trechos sem mosquito (calibração C2) | §4, §5 e §7 |
| 18 | truque 2: enxames sintéticos (de 2 a 6 zumbidos somados) e tons sintéticos (35% dos ruídos) | §4 e §5 |
| 19 | truque 3: 30/09 segundo a segundo, com o gabarito automático (26 segundos de "ruído"), o de quem ouviu e a resposta da máquina com 30/09 fora do estudo (aviso em 86 dos 87 segundos de Aedes, até em 21 dos 22 "ruídos" do gabarito automático) | §3 e §6 |
| 20 | resultado no Arduino: 88% (87,6%) dos segundos de Aedes viram aviso, contra 1 em 215 do ruído e 1 em 96 do outro mosquito; por dia, 80%, 93% e 99% | §6 |
| 21 | 17/11 segundo a segundo: armadilha vazia, 0 aviso em 198 segundos; varredura de tom puro, 5 em 129 | §6 e §7 |
| 22 | parte técnica, visão geral do detector em cascata: STFT, Mel e dB → C2 → ConvNeXt 2D; 80 atributos → C2 → CNN 1D; regra p_m > 0,5 e p_a > t_d | §1 a §7 |
| 23 | o problema formalizado: entrada (0,992 s a 8 kHz), saída (3 classes), P(Aedes \| x) = p_m · p_a, unidade de decisão (janela) e de independência (dia), objetivo, dados e dificuldade | §0.2 a §0.7 |
| 24 | rótulos automáticos por soma harmônica (FFT de 8.192 pontos, f0 de 380 a 760 Hz, limiares de 12 e 8 dB); 07/11 pela linha de 1,10–1,35 kHz; 30/09 de ouvido | §3 |
| 25 | espectrograma Log-Mel (Hann de 512, salto de 128, 32 filtros Mel de 80 Hz a 4 kHz, imagem 32 × 63) e os 80 atributos (5 medidas × 16 faixas) | §2 e §4 |
| 26 | calibração C2: (x − µ_s) / σ_s, com µ e σ do ruído da sessão (Arduino) ou balanceados por classe (base pública) | §4, §5 e §7 |
| 27 | o artigo de referência do estágio 1 (VecNet, ACM MM 2022): a primeira página, o que ele propõe e o que ficou no nosso estágio 1 | artigo (ver acima) e §4 |
| 28 | estágio 1: ConvNeXt 2D compacto (85.113 parâmetros), as formas dos tensores e o bloco | §2 e §4 |
| 29 | estágio 2: CNN 1D sobre 5 × 16 (9.889 parâmetros) | §5 |
| 30 | treino: AdamW, épocas, equilíbrio por fonte, enxames e tons sintéticos, *label smoothing* e a perda | §4 e §5 |
| 31 | ficha técnica das redes: as camadas das duas redes com o formato da saída e os parâmetros de cada uma (85.113 e 9.889), os 720 passos por treino do estágio 1, a divisão em treino, validação e teste, e a ausência de *early stopping* | §4 e §5 |
| 32 | validação: um dia de fora (4 rodadas), limite t_d aninhado (6 pares, teto de 2%), bootstrap em blocos de 10 s e os 5 critérios | §4, §5 e §6 |
| 33 | métricas: matriz de confusão (205/9/1, 20/75/1 e 19/46/461), detecção, alarme falso, AUROC e acurácia balanceada | §6 |
| 34 | reprodutibilidade (ambiente, sementes, caches, 33 treinos por estágio, 3,3 min para o modelo de campo) e uso em campo com `prever_wav_arduino` | §1, §7 e §8 |
| 35 | cinco lições de método: separar pelo que é independente, escolher limiares sem olhar a prova (o "oráculo" da §6.4), procurar atalhos, conferir o gabarito, relatar a incerteza (inclusive a variação entre treinos) | §0.8, §6.4 e §8 |
| 36 | o que falta | §8 |

Na parte técnica, os hiperparâmetros vêm do código do caderno. As contas derivadas dele foram conferidas pela aritmética do próprio código: as formas dos tensores, os 33 treinos por estágio e os cerca de 95 mil parâmetros treináveis. As contagens de parâmetros batem com as que o caderno imprime. O espectro do slide 24 e as curvas do slide 26 são ilustrações, e os slides dizem isso.

As sequências segundo a segundo dos slides 19 e 21 foram recalculadas a partir das notas que o caderno guarda (`cache_notebook/principal_e1_e2.json`), com a mesma regra de decisão da §6, e os totais batem com as tabelas do caderno (461/526, 1/215, 1/96, 0/198 e 5/129). O gabarito automático de 30/09 é a regra da §3 (`separar_janelas`), que o caderno ainda calcula antes de trocar pelo rótulo de quem ouviu.

Nesta versão didática (dezembro de 2026) entraram três slides (o roteiro, o problema formalizado e as lições de método) e as faixas "termo técnico" nos slides 9 a 11 e 16 a 21; o PDF foi refeito com os 38 slides. As referências às seções do caderno continuam valendo: o caderno didático manteve a numeração §1 a §8 e ganhou subseções, a §0 (o problema e como executar, inclusive no Google Colab), a §9 (exercícios) e a §10 (referências e índice de termos).

Em relação à versão anterior, saíram os slides apoiados em seções que o caderno enxuto não tem mais: o resultado na base pública (de cada 100 avisos, 76 eram Aedes; de cada 100 Aedes, 52 avisados; antigas §11 e §12), a importância de cada faixa do som (antiga §15) e a escada 54% → 62% → 69% → 81% do Arduino (antigas §19.16 a §19.19). O slide sobre os assistentes de IA (LLMs) também saiu, a pedido do autor.

**Limites** (detalhados na §8 do caderno e ditos nos slides 20 e 36): todos os números vêm dos mesmos 4 dias usados no desenvolvimento. A validação aninhada protege o limite do aviso de cada dia (`t_d`), mas não a escolha da arquitetura, da grade de limites nem do teto de 2%. Toda a classe "outro mosquito" do Arduino vem de uma única gravação (07/11), e o limite para uso em campo é baixo (`p_a > 0,05`). Cada sessão nova precisa gravar alguns segundos de armadilha vazia, em arquivo separado, para a calibração. Falta um teste às cegas num dia novo, de preferência com outra espécie na mesma armadilha.
