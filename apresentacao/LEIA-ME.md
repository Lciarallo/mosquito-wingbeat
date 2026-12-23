# Apresentação: "Zzzz… é Aedes?"

19 slides para uma apresentação de **15 minutos** (dezembro de 2026), preparada para a defesa da proposta de TCC (IFSC · Pós-graduação em Computação Científica voltada à Indústria) e organizada nos cinco pontos pedidos. Depois do "Obrigado!" vem um **apêndice com 4 slides de reserva** (A1 a A4) para as perguntas da banca, fora do tempo.

**Versão de 15 minutos (08/12/2026):** a versão anterior tinha 26 slides, e o mesmo assunto aparecia em dois ou três lugares (a calibração C2, o dia inteiro de fora, a escada de 25% a 88%, a comparação com a ovitrampa). Os slides repetidos foram fundidos e nenhum número saiu: o que não cabia no tempo foi para o apêndice. O visual continua o de caderno, refinado para projetor: textos com mais contraste e tamanho mínimo maior, sombras de papel no lugar das sombras duras, **abas coloridas no topo** com as cinco partes (no lugar do slide de roteiro e dos rótulos acima dos títulos) e as notas técnicas numa faixa tracejada no pé do slide. Publicada também no Cloudflare (Workers, sucessor do Pages): https://mosquito-wingbeat.luizeduardociarallo.workers.dev

## Os cinco pontos e o tempo de cada slide

**1 · O problema do *Aedes aegypti* e por que é preciso um algoritmo de classificação** (3 min 20 s)

| Slide | Título | Tempo |
|---|---|---|
| 1 | Capa | 15 s |
| 2 | Florianópolis: a dengue já mora aqui (um mosquito, três doenças; casos, internações e mortes; El Niño) | 50 s |
| 3 | Como a cidade vigia o mosquito hoje (ciclo da ovitrampa, fotos, 1.200 ovitrampas; e se a armadilha pudesse ouvir?, com a comparação ovitrampa × armadilha que ouve) | 60 s |
| 4 | O tom do zumbido não basta | 40 s |
| 5 | Os ecos, numa gravação real (espectrograma e espectro de um *Aedes* no Arduino: a nota em 523 Hz e os ecos em 2, 3, 4 e 5 vezes) | 35 s |

**2 · Os trabalhos já feitos e por que um detector próprio** (1 min 40 s)

| Slide | Título | Tempo |
|---|---|---|
| 6 | Nos artigos, mais de 90%. Fora de casa, não. (acurácias relatadas, vazamento, BioDCASE 2026 e MosquitoSong+ num lugar novo) | 60 s |
| 7 | Por isso, um detector próprio (as 3 regras contra vazamento, queda fora de casa e otimismo) | 40 s |

**3 · A trajetória, em ordem cronológica** (3 min 20 s)

| Slide | Título | Tempo |
|---|---|---|
| 8 | Três meses em uma linha (29/09 a 01/12, as três fases e as técnicas de cada uma) | 50 s |
| 9 | Cada rede, um resultado (gráfico com a AUROC de 10 modelos nas bases públicas e no Arduino com 1 dia de fora, quadro com 5 modelos do Estágio 2 em condições iguais e por que a cascata final) | 50 s |
| 10 | Do pote para a armadilha (as gravações no laboratório) | 30 s |
| 11 | Como validamos no Arduino (LODO em 4 rodadas + corte aninhado `t_d` + prova limpa 17/11) | 50 s |
| 12 | A escada no Arduino: de 25% a 88% (o próprio Arduino, C2, enxames, apitos, corte aninhado) | 60 s |

**4 · A solução final: dados, artigos e o detector** (1 min 50 s)

| Slide | Título | Tempo |
|---|---|---|
| 13 | O que mais ajudou: dados e artigos (Funchal como base âncora, pesos inversos por fonte, os artigos que deram dados, arquitetura e método) | 50 s |
| 14 | Por dentro da máquina (4 passos animados + decisão em 2 fases ConvNeXt 2D → CNN 1D) | 60 s |

**5 · O resultado, o Arduino para a vigilância e o plano do TCC** (3 min 50 s)

| Slide | Título | Tempo |
|---|---|---|
| 15 | No laboratório: quase 9 em cada 10 (matriz de confusão 3×3 VP/FN/FP/VN, dia a dia, ressalvas) | 60 s |
| 16 | Sem mosquito, ela fica quieta? (prova limpa de 17/11) | 35 s |
| 17 | Uma placa do tamanho de um dedo (grava → aprende → avisa; fotos das gravações) | 50 s |
| 18 | Da bancada para a armadilha: o plano do TCC | 55 s |
| 19 | Conclusão | 30 s |

Total: cerca de **14 min 40 s**, com ~20 s de folga. As estimativas contam a fala, não só a leitura: vale cronometrar um ensaio.

**Apêndice (fora do tempo, para as perguntas)**

| Slide | Título |
|---|---|
| A1 | Treino em detalhe (hiperparâmetros, sementes, dados, aumento de dados, C2, validação) |
| A2 | A mesma gravação dos dois lados (o vazamento em MosquitoSong+ e Paim et al., e a regra de Kapoor & Narayanan) |
| A3 | Ouvir a armadilha vazia (a calibração C2, passo a passo) |
| A4 | Referências |

## Arquivos

- `Apresentacao_Mosquito_Interpretabilidade.html`: versão animada e autocontida (~2,0 MB). Abra no navegador; setas, espaço ou clique para avançar, `f` para tela cheia. Os botões de navegação aparecem quando o mouse se mexe. Nos slides 5, 12 e 16 (e no A3) o conteúdo aparece **em passos**, um a cada clique (há um aviso "clique" no canto).
- `Apresentacao_Mosquito_Interpretabilidade.pdf`: versão estática com as 23 páginas (19 slides + apêndice), com tudo já revelado. Para gerá-lo de novo, abra o HTML com `?static` no fim do endereço e imprima em PDF, ou rode `chromium-browser --headless --no-pdf-header-footer --print-to-pdf=Apresentacao_Mosquito_Interpretabilidade.pdf "Apresentacao_Mosquito_Interpretabilidade.html?static"` nesta pasta.
- `fotos/` e `videos/`: as fotos e o vídeo do laboratório. Esta versão usa as do slide 10 (`aspirador`, `aspirando`, `gelo`, `arduino_na_garrafa` e o vídeo `armadilha_arduino`) e a do slide 17 (`arduino_no_pote`); as três fotos do laboratório da Vigilância (slide 3) estão embutidas no HTML.
- `artigos/`: as primeiras páginas de Mukundarajan et al., Vasconcelos et al. e do VecNet aparecem no slide 13. As outras miniaturas continuam na pasta, mas esta versão não as usa.
- `figuras/`: figura auxiliar da saída do caderno (§7), mantida no repositório como material de apoio.

### As primeiras páginas dos artigos

Cada miniatura é a página 1 do PDF publicado pelos autores ou pela revista, renderizada com `pdftoppm`. As de artigos com licença Creative Commons têm 420 px de largura. As dos preprints que estão só com a licença padrão do arXiv (sem permissão de redistribuição) têm 300 px, tamanho em que o texto não se lê: servem para identificar o trabalho citado, como uma citação. O artigo de Joelianto et al. (2024) não tem versão aberta e ficou sem miniatura.

| Arquivo | Artigo | Fonte do PDF | Licença | Slides |
|---|---|---|---|---|
| `mukundarajan_2017.jpg` | Mukundarajan et al., *eLife* 6:e27854, 2017 | eLife | CC BY 4.0 | 13 |
| `vasconcelos_2020.jpg` | Vasconcelos, Nunes e Gomes, *Scientific Data* 7:382, 2020 | Nature | CC BY 4.0 | 13 |
| `kiskin_humbugdb_2021.jpg` | Kiskin et al., HumBugDB, NeurIPS 2021 | arXiv:2110.07607 | CC BY 4.0 | — |
| `mosquitosong_2024.jpg` | Supratak et al., MosquitoSong+, *PLOS ONE* 19, 2024 | PLOS ONE | CC BY 4.0 | — |
| `fernandes_2021.jpg` | Fernandes, Cordeiro e Recamonde-Mendoza, 2021 | arXiv:2008.09024 | licença padrão do arXiv | — |
| `paim_2023.jpg` | Paim et al., 2023 | arXiv:2306.10091 | licença padrão do arXiv | — |
| `drbiol_2025.jpg` | Hou, Liu, Shen e Roberts, DR-BioL, 2025 | arXiv:2510.00346 | licença padrão do arXiv | — |
| `biodcase_2026.jpg` | Hou et al., BioDCASE 2026 | arXiv:2603.20118 | licença padrão do arXiv | — |
| `gong_2026.jpg` | Gong et al., 2026 | arXiv:2610.09737 | licença padrão do arXiv | — |
| `kapoor_narayanan_2023.jpg` | Kapoor e Narayanan, *Patterns* 4(9), 2023 (versão do arXiv) | arXiv:2207.07048 | licença padrão do arXiv | — |
| `../vecnet_pagina1.jpg` | Campos et al., VecNet, ACM MM 2022 | arXiv:2207.13843v2 | CC BY-NC 4.0 | 13 |

As fotos foram **recortadas para não mostrar o rosto de ninguém**, porque este repositório é público; o vídeo é de 05/11/2026 e está sem som. As referências cruzadas dentro dos slides ("slide 12", "apêndice A2") são calculadas pelo título de cada slide quando a página abre, e os desenhos de cada slide ficam protegidos: se um slide sair, a navegação continua funcionando.

Versões anteriores no Git: 26 slides, com roteiro (commit `9b69813`); 53 slides, com a parte técnica completa (commit `95e5193`); 20 slides (commit `802b68f`); a versão didática de 38 slides (commit `da5616f`).

## De onde vem cada número

**Os números do detector final saem do caderno** `notebooks/detector_ternario_treinamento_teste_aplicacao.ipynb`, que é a única fonte da verdade do resultado. Se os dois divergirem, vale o caderno. Os outros números têm a fonte dita no rodapé de cada slide:

- **A trajetória** (slides 6, 8 a 13, A2 e A3) vem dos relatórios e cadernos guardados no histórico do Git: os relatórios em `reports/` até o commit `8d73f3c` (29/09 a 01/11/2026) e a versão completa do caderno (commit `592fef0`), com as §19.1 a §19.24 e todas as tentativas no Arduino. Os cadernos da fase 1 são `mosquito_wingbeat_estudo.ipynb`, `validacao_corrigida_2026_10_01.ipynb`, `confiabilidade_binaria_aedes_2026_10_01.ipynb`, `reproducao_estudos_originais_2026_10_03.ipynb` e as versões antigas do detector ternário.
- **O tom do zumbido** (slide 4) vem da §3 da versão completa do caderno (commit `924a657`).
- **As notícias** (slides 2 e 3) vêm de reportagens e boletins públicos, listados no apêndice A4.
- **Os números dos outros trabalhos** (slide 6 e apêndice A2) são os relatados pelos autores. Os de DR-BioL e MosquitoSong+ foram reexecutados com os pesos originais em 03/10/2026 (85,26% e 92,78%), e as auditorias das partições estão em `reports/reproducao_estudos_originais_2026_10_03.md` (commit `bc14545`).

| Slide | Fonte | O que entra no slide |
|---|---|---|
| 2 | ND Mais, 11/11/2025 (dados da Secretaria Municipal de Saúde) | Florianópolis, janeiro a outubro: 11.740 casos confirmados, 283 internações e 23 mortes em 2024; 1.867, 140 e 3 em 2025 |
| 2 | ND Mais, 26/11/2026 | SC: +120% de casos prováveis nas três primeiras semanas de novembro (727 em 2026 contra 331 em 2025); a frase do secretário de Estado da Saúde sobre o El Niño |
| 3 | ND Mais, 11/11/2025 e 21/11/2025 (o segundo é conteúdo pago pela prefeitura) | 1.200 ovitrampas, uma a cada 300 m, palhetas analisadas em laboratório, monitoramento mensal |
| 5 | `data/external/arduino_lab_2026_11_05/…Armadilha1_v5.wav`, 28 a 40 s | espectrograma (0 a 3 kHz) e espectro médio acima do fundo (percentil 20 da gravação, como no rótulo da §3): picos em 523, 1.049, 1.578, 2.078 e 2.645 Hz; nota estimada pelo pente harmônico em 526 Hz |
| 6 | os 5 artigos/preprints citados (Fernandes 2021, MosquitoSong+ 2024, Joelianto 2024, DR-BioL 2025, Paim 2023) | as acurácias relatadas e a tarefa de cada artigo |
| 6 e A2 | relatório de 03/10/2026 (`reproducao_estudos_originais`) e Kapoor & Narayanan (2023) | sobreposição de gravações no notebook público de MosquitoSong+, risco de vazamento em Paim et al. (2023) e regra de divisão antes do corte |
| 6 | Hou et al., arXiv:2603.20118 (Tabela V); resultados BioDCASE 2026 Task 5; reexecução de MosquitoSong+ (03/10/2026) | BioDCASE baseline (0,88 → 0,18), melhor de 13 equipes (0,31) e MosquitoSong+ (92,8% → 0 de 107 em áudio mono de enxame) |
| 8 | relatórios de 29/09 a 01/11/2026 e caderno §4–§5 | linha do tempo de 63 dias, 5 versões reprovadas na Fase 1 (`v1: 49%`, `artigos: 0/107`, `v2–v4: 0 aprov.`, `ópticos: 12%`), salto na Fase 2 com C2 + enxames (30%, ±6 dB) e apitos sintéticos (35% no E1), e caderno final + Zenodo |
| 9 | versão completa do caderno (commits `5ffb57c` e `592fef0`), §10, §19.6 e §19.13 a §19.24 | AUROC nas bases públicas (§10: SVM 0,83, DANN 0,83, MLP 0,82, Bi-LSTM 0,81, árvores 0,81, LSTM 0,79, CNN 0,79, logística 0,71, CORAL 0,51; AST 0,78 e Perch 0,80 na §19.6) e resultado no Arduino com 1 dia de fora (logística AUROC 0,84 e 51%; árvores acc. bal. 0,54, fora do gráfico; SVM AUROC 0,69 (detecta 70–77% com 85–97% do outro mosquito em alarme); Perch + SVM AUROC 0,81 em 05/11 sem retreino, com 0% de detecção; CORAL 0,73; MLP 0,61; LSTM 0,44; Bi-LSTM 0,50; DANN 0,62; AST 52% do *Aedes*; Perch 29% do ruído em alarme; CNN 69% e AUROC 0,94; cascata final 87,6%, 0,5% e 1%, AUROC 0,97); quadro "em condições iguais": conferência de 23/12/2026 com o código, os dados e os caches do caderno (refeita por [`comparacao_estagio2.py`](comparacao_estagio2.py)), em que só muda o modelo do Estágio 2 (mesmos rótulos, `C2`, enxames, pesos, portão do Estágio 1 e corte aninhado). Os modelos têm as configurações da §9 da versão completa, sem novo ajuste, com média de 3 sementes. Detecção e alarmes no outro mosquito: CNN 1D 87,6% e 1/96 (notas do caderno), MLP 71,3% e 64/96, SVM RBF 70,9% e 75/96, regressão logística 66,9% e 8/96, árvores (boosting + Extra Trees) 62,9% e 75/96. A CNN foi escolhida nestes mesmos 4 dias, o que pode favorecê-la |
| 12 e A3 | caderno §4 | calibração C2 pelo ruído da própria armadilha vazia |
| 11 | caderno §2.7, §3 e §6 | protocolo LODO (4 rodadas, 849 janelas do Arduino com 1 dia inteiro fora e corte aninhado `t_d` com FPR ≤ 2%), base de apoio pública (5.643 gravações de 7 fontes, só treino) e prova limpa 17/11 (198 s vazia + 129 s varredura, nunca treinada) |
| 12 | versão completa do caderno (commit `592fef0`), §19.13 a §19.24 | a escada: até 25% sem o Arduino no treino, 54%, 62% (calibração C2), 69% (enxames), 81% (30/09 de ouvido), 79% (apitos), 87,6% (ConvNeXt 2D e corte aninhado) |
| 12 e 13 | caderno §2.7, §2.8 e §3; versão completa §19.13 | os 4 dias do Arduino (849 janelas, salto de até 25% para 54%); base âncora Funchal (1.867 *Aedes* e 1.077 *Culex* no mesmo sensor); + 2.699 outros mosquitos e ruídos balanceados com pesos inversos por fonte |
| 14 e A1 | caderno §1 a §7 | os 4 passos e a cascata: ConvNeXt 2D (85.113 parâmetros; 30 épocas, batch 64, AdamW lr 2e-3→1e-5 cosseno, wd 1e-2, label smooth 0,02) → CNN 1D (9.889 parâmetros; 60 épocas, batch 128, AdamW lr 1e-3, wd 1e-3, grad clip 3), média de 3 sementes, calibração C2 e regra `p_m > 0,5` e `p_a > 0,05` |
| 15 | caderno §6 | matriz de confusão 3×3 (`[[205, 9, 1], [20, 75, 1], [19, 46, 461]]`) com VP (461/526 = 88%), FN (65), FP ruído (1/215 = 0,5%) e FP outro (1/96 = 1%); por dia, 80%, 93% e 99%; AUROC 0,97 e acurácia balanceada 0,870 |
| 16 | caderno §0.5, §6 e §7 | 17/11: armadilha vazia, 0 aviso em 198 segundos (191 ruído, 7 outro); varredura de tom puro, 5 em 129. 17/11 não treinou o modelo final, mas ajudou a escolher a receita (§0.5 e §4.3) |
| 17 | ficha técnica do Arduino Nano 33 BLE Sense; caderno §7 e §8; v1 no Git (commit `8e04b88`) | Cortex-M4F 64 MHz, 1 MB Flash e 256 KB SRAM; 6 redes e 285 mil parâmetros (3 × 85.113 + 3 × 9.889), ~285 KB em INT8 (~95 KB para 1 semente); ativações + STFT em SRAM a validar na placa |
| 18 | caderno §8 (limites e próximos passos) | escopo da proposta de TCC: (1) teste cego e novas espécies reais (recall ≥ 80%, FPR ≤ 2%), (2) quantização INT8 / TinyML no Cortex-M4F (inferência < 1 s), (3) validação em campo com C2 automática e alertas BLE / LoRa |

A distribuição de `p_m` do slide 14 (o que é a nota e por que 0,5) usa as notas fora da amostra do E1 guardadas em `cache_notebook/principal_e1_e2.json` (`E1_oof`, 849 janelas), com os rótulos refeitos pela regra da §3. Sem as 12 janelas de referência de 30/09, ficam 215 de ruído, 96 de outro mosquito e 526 de *Aedes*. Abaixo de 0,5 ficam 205 de ruído, 20 de outro e 19 de *Aedes*, os mesmos números da matriz de confusão do slide 15.

A sequência segundo a segundo do slide 16 foi recalculada a partir das notas que o caderno guarda (`cache_notebook/principal_e1_e2.json`), com a mesma regra de decisão da §6, e os totais batem com as tabelas do caderno. São ilustrações, e os slides dizem isso: as barras do apêndice A3 (e do passo 3 do slide 14) e os esquemas de quadradinhos do apêndice A2.

**Limites** (detalhados na §8 do caderno e resumidos no slide 15): todos os números do detector vêm dos mesmos 4 dias usados no desenvolvimento. A validação aninhada protege o limite do aviso de cada dia (`t_d`), mas não a escolha da arquitetura, da grade de limites nem do teto de 2%. Toda a classe "outro mosquito" do Arduino vem de uma única gravação (07/11), e o limite para uso em campo é baixo (`p_a > 0,05`). Hoje a placa grava e o computador decide; rodar as redes na própria placa ainda não foi testado. Falta um teste às cegas num dia novo, de preferência com outra espécie na mesma armadilha.
