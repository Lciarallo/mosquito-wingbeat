# Apresentação: "Zzzz… é Aedes?"

53 slides, na versão de dezembro de 2026, organizada em cinco partes. O slide 2 dá o roteiro e os objetivos de aprendizagem.

1. **O problema (slides 3 a 10).** O *Aedes* e as três doenças, a dengue em Florianópolis com notícias recentes (slide 4), como a cidade vigia o mosquito hoje com 1.200 ovitrampas lidas por mês (slide 5) e a proposta de uma armadilha que ouve. Depois, o zumbido: a asa em câmera lenta, a nota, por que a nota não basta e como se grava um mosquito.
2. **O que já foi feito, e por que não basta (slides 11 a 15).** As acurácias publicadas (slide 11), dois motivos para esses números enganarem, a mesma gravação dos dois lados da prova (slide 12) e as bases contaminadas (slide 13), o que acontece quando a prova é feita fora de casa (slide 14) e as cinco regras do detector próprio (slide 15).
3. **A trajetória (slides 16 a 25).** A linha do tempo de 29/09 a 01/12 (slide 16), a fase 1 com bases públicas (slide 17), o laboratório (slides 18 a 20), a regra de não colar (slide 21), a escada no Arduino de 25% a 88% (slide 22) e os três truques, cada um com a sua data (slides 23 a 25).
4. **A solução final (slides 26 a 44).** Os dados que mais ajudaram (slide 26) e os artigos que mais ajudaram (slide 27), a explicação em linguagem simples (slides 28 a 30), a parte técnica (slides 31 a 43) e uma demonstração com a saída real do caderno (slide 44).
5. **O resultado e a vigilância (slides 45 a 53).** O teste no Arduino do laboratório (slides 45 e 46), a placa (slide 47), por que uma armadilha que ouve importa para a vigilância sanitária (slide 48), as lições de método, o que falta, as referências (slides 51 e 52) e a conclusão.

Nos slides da história, uma faixa **"termo técnico"** no alto liga a metáfora ao conceito e à seção do caderno. Cada slide técnico explica os próprios termos numa faixa **"o que quer dizer"**. Há botões para ouvir sons sintéticos (um zumbido, um enxame e um apito).

- `Apresentacao_Mosquito_Interpretabilidade.html`: versão animada e autocontida. Abra no navegador; setas ou clique para avançar, `f` para tela cheia. Nos slides 9, 23, 25, 30 e 46 o conteúdo aparece **em passos**, um a cada clique (há um aviso "clique ▸" no canto).
- `Apresentacao_Mosquito_Interpretabilidade.pdf`: versão estática dos 53 slides, com tudo já revelado. Para gerá-lo de novo, abra o HTML com `?static` no fim do endereço e imprima em PDF, ou rode `chromium --headless --no-pdf-header-footer --print-to-pdf=Apresentacao_Mosquito_Interpretabilidade.pdf "Apresentacao_Mosquito_Interpretabilidade.html?static"` nesta pasta.
- `videos/`: os vídeos usados nos slides (ver abaixo).
- `fotos/`: as fotos do laboratório usadas nos slides 18 a 20 e 47, já recortadas e comprimidas.
- `artigos/`: a primeira página do artigo de referência do estágio 1, usada no slide 36 (ver abaixo).
- `figuras/`: a figura da demonstração (slide 44), copiada da saída do caderno (§7).

As referências cruzadas dentro dos slides ("slide 41", "slides 3 a 10") são calculadas pelo título de cada slide quando a página abre. Mudar a ordem dos slides não as deixa velhas.

As versões anteriores continuam no histórico do Git: a versão didática de 38 slides (commit `da5616f`), a versão para leigos que acompanhava o caderno completo (23 slides, commit `baa72ef`) e a versão técnica (30 slides, com modelos, métricas e código, commit `4cab181`).

## De onde vem cada número

**Os números do detector final saem do caderno** `notebooks/detector_ternario_treinamento_teste_aplicacao.ipynb`, que é a única fonte da verdade do resultado. Se os dois divergirem, vale o caderno.

Os outros números têm a fonte dita no rodapé de cada slide:

- **A trajetória** (slides 12 a 17, 22 e 26) vem dos relatórios e cadernos guardados no histórico do Git: os relatórios em `reports/` até o commit `8d73f3c` (29/09 a 01/11/2026) e a versão completa do caderno (commit `592fef0`), que tem as §19.1 a §19.24 com todas as tentativas no Arduino. Os cadernos da fase 1 são `mosquito_wingbeat_estudo.ipynb`, `validacao_corrigida_2026_10_01.ipynb`, `confiabilidade_binaria_aedes_2026_10_01.ipynb`, `reproducao_estudos_originais_2026_10_03.ipynb` e as versões antigas do detector ternário.
- **O tom do zumbido** (slides 8 e 9) vem da §3 da versão completa do caderno (commit `924a657`), porque o caderno enxuto não refaz essa conta.
- **As notícias** (slides 4, 5 e 48) vêm de reportagens e boletins públicos, listados no slide 51.
- **Os números dos outros trabalhos** (slides 11 a 14) são os relatados pelos autores. Os de DR-BioL e MosquitoSong+ foram reexecutados com os pesos originais em 03/10/2026 (85,26% e 92,78%), e as auditorias das partições estão no relatório `reports/reproducao_estudos_originais_2026_10_03.md` (commit `bc14545`).

São ilustrações, e os slides dizem isso: a "foto do som" pintada à esquerda no slide 28, as barras do slide 23, as ondas do slide 24 e o desenho do sorteio no slide 12. Os sons dos botões (slides 8 e 24) são sintéticos.

## Vídeos

Os quatro vídeos (`videos/`) vêm de Mukundarajan H., Hol F. J. H., Castillo E. A., Newby C., Prakash M. *Using mobile phones as acoustic sensors for high-throughput mosquito surveillance*. **eLife** 6:e27854 (2017), [doi:10.7554/eLife.27854](https://doi.org/10.7554/eLife.27854), licença **CC BY 4.0**. Foram recortados e comprimidos (vídeos 2, 3, 4 e 5 do artigo). Estão embutidos no HTML (WebM e MP4), que continua funcionando offline como arquivo único; nos slides, cada vídeo toca sozinho, sem som, quando o slide abre.

| Arquivo | Slide | Conteúdo |
|---|---|---|
| `asa_camera_lenta` | 7 | *Culex tarsalis* filmado a 10 kHz, mostrado 100× mais devagar |
| `gravando_garrafa`, `gravando_decolagem` | 10 | Gravação com celular: mosquito na garrafa e decolando |
| `espectrograma_ao_vivo` | 28 | Espectrograma de *Anopheles gambiae* sendo montado |

## Fotos e vídeo do laboratório

Os slides 18 a 20 usam dez fotos e um vídeo curto feitos no laboratório durante as gravações: a bancada, os potes da criação, o aspirador, os mosquitos adormecidos no frio, a armadilha (uma garrafa cortada com o Arduino dentro) e o computador gravando. O slide 47 usa a foto do protótipo no pote. Duas fotos mostram a data na tela do computador (05/11/2026 e 21/10/2026); o vídeo é de 05/11/2026. As fotos foram **recortadas para não mostrar o rosto de ninguém**, porque este repositório é público. O vídeo `videos/armadilha_arduino.mp4` está sem som.

## Artigo de referência

O slide 36 mostra a primeira página de Campos S., Khandelwal D., Nagaraj S. C., Nugen F., Todeschini A. *Deep Learning-Based Acoustic Mosquito Detection in Noisy Conditions Using Trainable Kernels and Augmentations*. **ACM Multimedia (MM ’22)**, Lisboa, 2022, [doi:10.1145/3503161.3551586](https://doi.org/10.1145/3503161.3551586), na versão do arXiv ([arXiv:2207.13843v2](https://arxiv.org/abs/2207.13843v2)). A página impressa traz a licença **Creative Commons BY-NC 4.0**, e o arXiv lista a versão como CC BY 4.0. A imagem (`artigos/vecnet_pagina1.jpg`) é a página 1 renderizada a 170 dpi, com as margens aparadas. No artigo, Sean Campos e Devesh Khandelwal têm contribuição igual, e Campos aparece primeiro (os metadados do arXiv invertem a ordem). O slide diz o que o artigo propõe e o que ficou no nosso estágio 1, a ConvNeXt 2D sobre o espectrograma. Não atribui ao artigo nenhum número nosso.

## Notícias e trabalhos citados

| Slide | Fonte | O que entra no slide |
|---|---|---|
| 4 | ND Mais, 11/11/2025 (dados da Secretaria Municipal de Saúde) | Florianópolis, janeiro a outubro: 11.740 casos confirmados, 283 internações e 23 mortes em 2024; 1.867, 140 e 3 em 2025 |
| 4 | ND Mais, 26/11/2026 | SC: 727 casos prováveis nas três primeiras semanas de novembro de 2026, contra 331 em 2025; a frase do secretário de Estado da Saúde sobre o El Niño |
| 4 | DIVE/SC, informe epidemiológico 09/2026 (dados até 31/08/2026) | 53.548 focos de *Aedes aegypti* em 256 municípios; 190 dos 295 municípios infestados |
| 5 e 48 | ND Mais, 11/11/2025 e 21/11/2025 (o segundo é conteúdo pago pela prefeitura) | 1.200 ovitrampas, uma a cada 300 m, palhetas analisadas em laboratório, monitoramento mensal; as armadilhas não substituem as visitas |
| 11 | Fernandes et al. (2021), MosquitoSong+ (2024), Joelianto et al. (2024), DR-BioL (Hou et al.), Paim et al. (2023), o caderno *Mosquito_v2* recebido em 14/10 e a nossa cascata de outubro | as acurácias relatadas |
| 12 | relatórios de 01/10, 03/10 e 14/10/2026 | sobreposição de gravações entre treino e prova |
| 13 | relatório v1 (29/09), reanálise v2 (20/10) e análise de 01/11/2026 | atalhos de fonte, de aparelho e de taxa de amostragem, duplicatas, grupos independentes e acurácia com classe rara |
| 14 | Hou et al., arXiv:2603.20118 (Tabela V); Gong et al., arXiv:2610.09737; relatórios de 03/10, 20/10 e 01/11/2026 | o acerto "em casa" contra o acerto num lugar novo |

## Como a apresentação se liga ao caderno

| Slides | Assunto | Seção do caderno |
|---|---|---|
| 2 | roteiro em cinco partes e objetivos de aprendizagem | §0 (o mesmo mapa técnico) |
| 8 e 9 | o zumbido é uma nota (cerca de 400 batidas por segundo); os tons das espécies se misturam | §3 da versão completa (commit `924a657`) |
| 15 | as cinco regras do detector próprio | §0 e §6 |
| 16, 17 e 22 | a trajetória e a escada no Arduino: até 25% sem o Arduino no treino, 54%, 62% (calibração C2), 69% (enxames), 81% (30/09 de ouvido), 79% (apitos), 87,6% (ConvNeXt 2D e corte aninhado) | relatórios no Git e versão completa (commit `592fef0`), §19.13 a §19.24 |
| 18 a 20 | fotos e vídeo do laboratório: a criação, a preparação da armadilha e a gravação | §3 (de onde vêm as gravações) |
| 21 | a prova: um dia inteiro de fora por vez, e o limite do aviso escolhido só com os outros dias; 17/11 nunca entrou no estudo | §3 e §6 |
| 23 | truque 1: calibrar cada sessão pelo seu próprio ruído, os trechos sem mosquito (calibração C2) | §4, §5 e §7 |
| 24 | truque 2: enxames sintéticos (de 2 a 6 zumbidos somados) e tons sintéticos (35% dos ruídos) | §4 e §5 |
| 25 | truque 3: 30/09 segundo a segundo, com o gabarito automático (26 segundos de "ruído"), o de quem ouviu e a resposta da máquina com 30/09 fora do estudo (aviso em 86 dos 87 segundos de Aedes) | §3 e §6 |
| 26 | os dados: os 4 dias do Arduino (849 janelas); as 5.643 gravações públicas do estágio 2 por fonte (Funchal 1.867 *Aedes* e 1.077 outros, Torres 300 *Aedes*, Abuzz, HumBug, MosquitoSong e UFRGS 1.973 outros e 137 ruídos, ESC-50 289 ruídos); o que atrapalhou | §2.7, §2.8 e §3; versão completa §19.13, §19.23 e §19.24 |
| 28 | o som vira imagem: a "foto do som" de 32 × 63 pontos que o especialista 1 olha | §4 |
| 29 | aprender com exemplos: 2.167 Aedes, 3.050 outros mosquitos e 426 ruídos (5.643 gravações públicas) | §2 |
| 30 | duas perguntas, dois especialistas: "tem mosquito?" (ConvNeXt 2D, 85.113 parâmetros) e "é Aedes?" (CNN 1D, 9.889 parâmetros); só avisa quando os dois dizem sim | §4, §5 e §6 |
| 31 | parte técnica, visão geral do detector em cascata | §1 a §7 |
| 32 | o problema formalizado | §0.2 a §0.7 |
| 33 | rótulos automáticos por soma harmônica | §3 |
| 34 | espectrograma Log-Mel e os 80 atributos | §2 e §4 |
| 35 | calibração C2 | §4, §5 e §7 |
| 36 | o artigo de referência do estágio 1 (VecNet, ACM MM 2022) | artigo (ver acima) e §4 |
| 37 | estágio 1: ConvNeXt 2D compacto (85.113 parâmetros) | §2 e §4 |
| 38 | estágio 2: CNN 1D sobre 5 × 16 (9.889 parâmetros) | §5 |
| 39 | treino: AdamW, épocas, equilíbrio por fonte, enxames e tons sintéticos, *label smoothing* e a perda | §4 e §5 |
| 40 | ficha técnica das redes, camada por camada | §4 e §5 |
| 41 | validação: um dia de fora (4 rodadas), limite t_d aninhado (6 pares, teto de 2%), bootstrap em blocos de 10 s e os 5 critérios | §4, §5 e §6 |
| 42 | métricas: matriz de confusão (205/9/1, 20/75/1 e 19/46/461), detecção, alarme falso, AUROC e acurácia balanceada | §6 |
| 43 | reprodutibilidade e uso em campo com `prever_wav_arduino` | §1, §7 e §8 |
| 44 | demonstração: `prever_wav_arduino(ARQ_VARR, ARQ_AMB17)`; armadilha vazia 0/198 e varredura 5/129 em alarme; a figura de p_m e p_a segundo a segundo | §7 |
| 45 | resultado no Arduino: 88% (87,6%) dos segundos de Aedes viram aviso, contra 1 em 215 do ruído e 1 em 96 do outro mosquito; por dia, 80%, 93% e 99% | §6 |
| 46 | 17/11 segundo a segundo: armadilha vazia, 0 aviso em 198 segundos; varredura de tom puro, 5 em 129 | §6 e §7 |
| 47 | hoje a placa grava e o computador decide | §7 |
| 48 | a armadilha que ouve na vigilância: 6 redes e 285 mil parâmetros (3 × 85.113 + 3 × 9.889), cerca de 285 KB em 8 bits; a placa tem 1 MB de memória de programa e 256 KB de RAM; o classificador INT8 de 892 bytes da v1 (29/09) | §7 e §8; v1 no Git (commit `8e04b88`) |
| 49 | cinco lições de método | §0.8, §6.4 e §8 |
| 50 | o que falta | §8 |

Na parte técnica, os hiperparâmetros vêm do código do caderno. As contas derivadas dele foram conferidas pela aritmética do próprio código: as formas dos tensores, os 33 treinos por estágio e os cerca de 95 mil parâmetros treináveis por semente. As contagens de parâmetros batem com as que o caderno imprime. O espectro do slide 33 e as curvas do slide 35 são ilustrações, e os slides dizem isso.

As sequências segundo a segundo dos slides 25 e 46 foram recalculadas a partir das notas que o caderno guarda (`cache_notebook/principal_e1_e2.json`), com a mesma regra de decisão da §6, e os totais batem com as tabelas do caderno (461/526, 1/215, 1/96, 0/198 e 5/129). O gabarito automático de 30/09 é a regra da §3 (`separar_janelas`), que o caderno ainda calcula antes de trocar pelo rótulo de quem ouviu.

**Limites** (detalhados na §8 do caderno e ditos nos slides 45, 48 e 50): todos os números do detector vêm dos mesmos 4 dias usados no desenvolvimento. A validação aninhada protege o limite do aviso de cada dia (`t_d`), mas não a escolha da arquitetura, da grade de limites nem do teto de 2%. Toda a classe "outro mosquito" do Arduino vem de uma única gravação (07/11), e o limite para uso em campo é baixo (`p_a > 0,05`). Cada sessão nova precisa gravar alguns segundos de armadilha vazia, em arquivo separado, para a calibração. Hoje a placa grava e o computador decide; rodar as redes na própria placa ainda não foi testado. Falta um teste às cegas num dia novo, de preferência com outra espécie na mesma armadilha.
